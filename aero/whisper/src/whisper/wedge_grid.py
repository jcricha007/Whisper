"""External Gmsh/SU2 grid sensitivity for the M2, 10-degree inviscid wedge.

This is a bounded diagnostic, not a grid-independence or GCI qualification.
Receipts detect changed bytes; they are not trusted-execution attestations.
"""
from __future__ import annotations

import math
from pathlib import Path

from . import wedge
from .execution import run_process
from .models import ExecutionStatus
from .qualification.capture import digest, local, read_json, seal, verify
from .service import write_json

FACTORS = (1, 2, 4)
GMSH_VERSION = '4.15.2'
KIND = 'supersonic-wedge-grid-study'


def definition():
    return {'schema_version': '1.0', 'case': wedge.definition(),
            'refinements': list(FACTORS), 'gmsh_version': GMSH_VERSION,
            'mesh_authority': 'Gmsh transfinite/recombined two-block 2D mesh',
            'sampling': 'Baseline x stations; fixed logical/physical plateau exclusion widths',
            'grid_independence': 'not_assessed', 'physical_validation': 'not_assessed'}


def geometry_text(factor):
    if type(factor) is not int or factor not in FACTORS:
        raise ValueError('Expected wedge refinement 1, 2 or 4.')
    return f'''// Fixed domain and corner; Gmsh owns all mesh generation.
SetFactory("Built-in");
Point(1) = {{0, 0, 0}};
Point(2) = {{0.5, 0, 0}};
Point(3) = {{1.5, {math.tan(math.radians(10)):.17g}, 0}};
Point(4) = {{1.5, 1, 0}};
Point(5) = {{0.5, 1, 0}};
Point(6) = {{0, 1, 0}};
Line(1) = {{1, 2}}; Line(2) = {{2, 3}};
Line(3) = {{3, 4}}; Line(4) = {{4, 5}};
Line(5) = {{5, 6}}; Line(6) = {{6, 1}};
Line(7) = {{2, 5}};
Curve Loop(1) = {{1, 7, 5, 6}};
Curve Loop(2) = {{2, 3, 4, -7}};
Plane Surface(1) = {{1}}; Plane Surface(2) = {{2}};
Transfinite Curve {{1, 5}} = {25*factor+1};
Transfinite Curve {{2, 4}} = {49*factor+1};
Transfinite Curve {{3, 6, 7}} = {49*factor+1};
Transfinite Surface {{1}} = {{1, 2, 5, 6}};
Transfinite Surface {{2}} = {{2, 3, 4, 5}};
Recombine Surface {{1, 2}};
Physical Curve("inlet") = {{6}};
Physical Curve("lower") = {{1, 2}};
Physical Curve("outlet") = {{3}};
Physical Curve("upper") = {{4, 5}};
Physical Surface("fluid") = {{1, 2}};
Mesh.ElementOrder = 1;
Mesh.Binary = 0;
Mesh.SaveAll = 0;
Mesh 2;
'''


def check_mesh(path, factor):
    """Independently admit the complete tensor grid, topology and four markers."""
    geometry_text(factor)
    path = Path(path)
    local(path.parent, path.name)
    if path.stat().st_size > 16*1024**2:
        raise ValueError('Oversized wedge grid.')
    lines = iter(s.strip() for s in path.read_text().splitlines() if s.strip() and not s.startswith('%'))
    def header(key):
        fields = next(lines).split('=')
        if len(fields) != 2 or fields[0].strip() != key:
            raise ValueError('Unexpected SU2 mesh structure.')
        return fields[1].strip()
    nx, ny = 74*factor+1, 49*factor+1
    try:
        if header('NDIME') != '2' or int(header('NELEM')) != (nx-1)*(ny-1):
            raise ValueError('Wrong wedge grid dimensions/inventory.')
        cells = []
        for _ in range((nx-1)*(ny-1)):
            values = list(map(int, next(lines).split()))
            if len(values) not in (5, 6) or values[0] != 9:
                raise ValueError('Expected linear quadrilateral cells.')
            cells.append(values[1:5])
        if int(header('NPOIN')) != nx*ny:
            raise ValueError('Wrong wedge point inventory.')
        points = []
        for index in range(nx*ny):
            values = next(lines).split()
            if len(values) != 3 or int(values[2]) != index:
                raise ValueError('Expected consecutive point IDs.')
            x, y = map(float, values[:2])
            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError('Nonfinite mesh point.')
            points.append((x, y))
        logical = []
        for x, y in points:
            i = round(x*50*factor) if x < .5 else 25*factor+round((x-.5)*49*factor)
            ex = i/(50*factor) if i < 25*factor else .5+(i-25*factor)/(49*factor)
            wall = max(0., ex-.5)*math.tan(math.radians(10))
            j = round((y-wall)/(1-wall)*(ny-1))
            ey = wall+(1-wall)*j/(ny-1)
            if not (0 <= i < nx and 0 <= j < ny) or abs(x-ex)>1e-7 or abs(y-ey)>1e-7:
                raise ValueError('Mesh coordinate differs from fixed wedge grid.')
            logical.append((i, j))
        if len(set(logical)) != nx*ny:
            raise ValueError('Duplicate/missing grid coordinates.')
        occupied, boundary = set(), {}
        for ids in cells:
            if len(set(ids)) != 4 or any(k < 0 or k >= len(points) for k in ids):
                raise ValueError('Invalid cell connectivity.')
            corners = [logical[k] for k in ids]
            i, j = min(a for a,b in corners), min(b for a,b in corners)
            if set(corners) != {(i,j),(i+1,j),(i+1,j+1),(i,j+1)} or (i,j) in occupied:
                raise ValueError('Nonlocal, duplicate or missing quadrilateral.')
            occupied.add((i,j))
            area2 = sum(points[a][0]*points[b][1]-points[b][0]*points[a][1] for a,b in zip(ids,ids[1:]+ids[:1]))
            if area2 <= 0:
                raise ValueError('Nonpositive/orientation-invalid cell.')
            for a,b in zip(ids,ids[1:]+ids[:1]):
                edge = tuple(sorted((a,b)))
                boundary[edge] = boundary.get(edge,0)+1
        if any(n not in (1,2) for n in boundary.values()):
            raise ValueError('Nonmanifold grid.')
        exterior = {e for e,n in boundary.items() if n == 1}
        if int(header('NMARK')) != 4:
            raise ValueError('Expected four boundary markers.')
        seen, names = set(), set()
        for _ in range(4):
            name, count = header('MARKER_TAG'), int(header('MARKER_ELEMS'))
            if name in names or name not in ('inlet','lower','outlet','upper'):
                raise ValueError('Unexpected boundary marker.')
            names.add(name)
            if count != (ny-1 if name in ('inlet','outlet') else nx-1):
                raise ValueError('Wrong boundary inventory.')
            axis, value = {'inlet':(0,0),'outlet':(0,nx-1),'lower':(1,0),'upper':(1,ny-1)}[name]
            for _ in range(count):
                vals = list(map(int,next(lines).split()))
                if len(vals)!=3 or vals[0]!=3 or any(k<0 or k>=len(points) for k in vals[1:]):
                    raise ValueError('Invalid boundary line.')
                edge = tuple(sorted(vals[1:]))
                if edge not in exterior or edge in seen or any(logical[k][axis]!=value for k in edge):
                    raise ValueError('Wrong, duplicate or interior boundary assignment.')
                seen.add(edge)
        if seen != exterior or next(lines,None) is not None:
            raise ValueError('Incomplete boundary or trailing mesh content.')
    except (StopIteration, IndexError, OverflowError) as exc:
        raise ValueError('Malformed wedge mesh.') from exc
    return {'points': nx*ny, 'quadrilaterals': (nx-1)*(ny-1), 'boundary_edges': len(seen)}


def generate_mesh(root, factor):
    """Use only the installed external Gmsh API, never a replacement mesher."""
    try:
        import gmsh
    except ImportError as exc:
        raise ValueError('Grid acquisition requires installed optional Gmsh '+GMSH_VERSION+'.') from exc
    if gmsh.__version__ != GMSH_VERSION or gmsh.isInitialized():
        raise ValueError('Requires unused installed Gmsh '+GMSH_VERSION+' context.')
    geo = geometry_text(factor)
    (root/'wedge.geo').write_text(geo, encoding='utf-8')
    gmsh.initialize()
    try:
        gmsh.option.setNumber('General.Terminal', 0)
        gmsh.logger.start()
        gmsh.open(str(root/'wedge.geo'))
        gmsh.write(str(root/'mesh_wedge_inv.su2'))
        (root/'gmsh.log').write_text('\n'.join(gmsh.logger.get()), encoding='utf-8')
    finally:
        gmsh.logger.stop()
        gmsh.finalize()
    return check_mesh(root/'mesh_wedge_inv.su2', factor)


def _assess(root, factor):
    report = wedge.assess_native(root, refinement=factor)
    report['scope'] = 'analytical agreement for one Gmsh inviscid attached-shock grid'
    report['limitations'][0] = 'One member of a grid-sensitivity study; no discretization uncertainty or grid independence.'
    return report


def _summary(reports):
    accepted = all(r['status']=='passed' for r in reports)
    changes = []
    for a,b in zip(reports,reports[1:]):
        if 'measured' not in a or 'measured' not in b:
            changes.append(None)
        else:
            changes.append({k: b['measured'][k]-a['measured'][k] for k in wedge.oblique_shock(2,10)})
    return {'status': 'passed' if accepted else 'failed', 'members': reports,
            'successive_signed_changes': changes, 'refinements': list(FACTORS),
            'grid_independence': 'not_assessed', 'physical_validation': 'not_assessed',
            'limitations': ['Pass means every individual analytical/numerical check passed, not grid independence.',
                            'No observed-order/GCI estimate: shock-location sampling and discontinuities need separate treatment.',
                            'Fixed domain only; no domain, viscous, detached-shock, real-gas or aircraft validation.',
                            'Generated grids share geometry with the tutorial but are not its pinned CGNS transcription.']}


def run_grid_study(executable, output, *, timeout_seconds=900, threads=2):
    if type(threads) is not int or threads not in (1,2) or not math.isfinite(timeout_seconds) or not 0<timeout_seconds<=900:
        raise ValueError('At most 900 seconds per grid and two threads.')
    exe = Path(executable).absolute()
    local(exe.parent,exe.name)
    executable_sha = digest(exe)
    root = wedge._fresh(output)
    write_json(root/'study.json', definition())
    outcome = run_process(command=[str(exe),'--help'], working_directory=root,
        stdout_path=root/'version.stdout', stderr_path=root/'version.stderr', timeout_seconds=10)
    if outcome.status != ExecutionStatus.COMPLETED or 'SU2 v8.5.0' not in (root/'version.stdout').read_text(errors='replace'):
        raise ValueError('Requires installed SU2 v8.5.0; probe retained.')
    version_sha = digest(root/'version.stdout')
    reports = []
    for factor in FACTORS:
        member = root/str(factor)
        member.mkdir()
        mesh = generate_mesh(member,factor)
        (member/'wedge.cfg').write_text(wedge._runtime_config('SU2'), encoding='utf-8')
        initial = {name:digest(member/name) for name in ('wedge.geo','mesh_wedge_inv.su2','wedge.cfg')}
        outcome = run_process(command=[str(exe),'wedge.cfg','-t',str(threads)], working_directory=member,
            stdout_path=member/'solver.stdout', stderr_path=member/'solver.stderr', timeout_seconds=timeout_seconds)
        if digest(exe)!=executable_sha or any(digest(member/n)!=h for n,h in initial.items()):
            raise ValueError('Solver or inputs changed during execution; unsealed evidence retained.')
        record = {'schema_version':'1.0','status':outcome.status.value,'return_code':outcome.return_code,
                  'timed_out':outcome.timed_out,'elapsed_seconds':outcome.elapsed_seconds,
                  'threads':threads,'timeout_seconds':timeout_seconds,'executable_sha256':executable_sha,
                  'version_stdout_sha256':version_sha,'inputs':initial,'mesh':mesh,'refinement':factor}
        write_json(member/'execution.json',record)
        try:
            if outcome.status != ExecutionStatus.COMPLETED:
                raise ValueError('Native solver did not complete successfully.')
            report = _assess(member,factor)
        except ValueError as exc:
            report = {'status':'blocked','reason':str(exc),'physical_validation':'not_assessed'}
        write_json(member/'report.json',report)
        reports.append(report)
    summary = _summary(reports)
    write_json(root/'report.json', summary)
    seal(root,KIND)
    return replay_grid_study(root)


def replay_grid_study(root):
    """Recompute all measurements without Gmsh/SU2; reject resealed input edits."""
    root = Path(root).absolute()
    verify(root,KIND)
    if {p.name for p in root.iterdir()} != {'study.json','report.json','version.stdout','version.stderr','receipt.json','1','2','4'}:
        raise ValueError('Unexpected study artifact inventory.')
    if read_json(root/'study.json') != definition():
        raise ValueError('Study definition differs from reviewed fixed case.')
    reports, identities = [], []
    for factor in FACTORS:
        member = root/str(factor)
        required = {'execution.json','gmsh.log','wedge.geo','mesh_wedge_inv.su2','wedge.cfg','solver.stdout','solver.stderr','report.json'}
        inventory = {p.name for p in member.iterdir() if p.is_file()}
        if not required <= inventory or inventory-required-{'history.csv','restart_flow.csv'} or any(not p.is_file() for p in member.iterdir()):
            raise ValueError('Missing or unexpected member artifacts.')
        record = read_json(member/'execution.json')
        keys = {'schema_version','status','return_code','timed_out','elapsed_seconds','threads','timeout_seconds',
                'executable_sha256','version_stdout_sha256','inputs','mesh','refinement'}
        if set(record)!=keys or record['schema_version']!='1.0' or type(record['refinement']) is not int or record['refinement']!=factor:
            raise ValueError('Malformed grid execution record.')
        # Reuse the mature outcome/version validator without changing its contract.
        validation = {k:v for k,v in record.items() if k not in ('inputs','mesh','refinement')}
        validation['package_receipt_sha256'] = digest(root/'study.json')
        wedge._verify_record(root,validation)
        identities.append((record['executable_sha256'],record['version_stdout_sha256'],record['threads'],record['timeout_seconds']))
        if (member/'wedge.geo').read_text()!=geometry_text(factor) or (member/'wedge.cfg').read_text()!=wedge._runtime_config('SU2'):
            raise ValueError('Grid geometry or solver configuration changed.')
        if record['inputs'] != {n:digest(member/n) for n in ('wedge.geo','mesh_wedge_inv.su2','wedge.cfg')}:
            raise ValueError('Grid input identity changed.')
        if check_mesh(member/'mesh_wedge_inv.su2',factor)!=record['mesh']:
            raise ValueError('Mesh inventory changed.')
        try:
            if record['status']!=ExecutionStatus.COMPLETED.value:
                raise ValueError('Native solver did not complete successfully.')
            report = _assess(member,factor)
        except ValueError as exc:
            report = {'status':'blocked','reason':str(exc),'physical_validation':'not_assessed'}
        if read_json(member/'report.json') != report:
            raise ValueError('Stored member report does not reproduce.')
        reports.append(report)
    if len(set(identities)) != 1:
        raise ValueError('Grid study changed runtime or execution budget between members.')
    summary = _summary(reports)
    if read_json(root/'report.json') != summary:
        raise ValueError('Stored grid summary does not reproduce.')
    return summary
