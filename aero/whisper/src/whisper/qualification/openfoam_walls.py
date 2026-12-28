"""Bounded, read-only staging of explicit ASCII OpenFOAM evidence.

This is not an OpenFOAM dictionary interpreter, a solver, or a layer exporter.
Unsupported syntax and geometry are rejected rather than approximated.  Native
cell centres, when present, are the authority for measured first-cell distance;
Whisper never substitutes a vertex average for a polyhedral cell centroid.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import re

from pydantic import Field
from whisper.models import StrictModel
from whisper.service import write_json
from whisper.slipstream import UPSTREAM_COMMIT
from .capture import fresh, local, read_json, seal

MAX_FILE_BYTES = 32 * 1024**2
MAX_ITEMS = 2_000_000
MAX_TOKENS = 12_000_000
MAX_AGGREGATE_BYTES = 128 * 1024**2
MAX_FACE_POINTS = 64
MAX_RELATIVE_FACE_WARP = 5e-2
NAME = re.compile(r'[A-Za-z_][A-Za-z0-9_]*\Z')
TOKEN = re.compile(r'\s+|//[^\n]*|/\*.*?\*/|"[^"\n]*"|[{}();\[\]]|[^\s{}();\[\]"]+', re.S)


class WallStageRequest(StrictModel):
    """Explicit coordinates already in metres; no implicit unit conversion."""
    case: str = Field(min_length=1, description='Portable case path relative to this JSON.')
    time: str = Field(pattern=r'^(?:0|[1-9][0-9]*)(?:\.[0-9]+)?$')
    declared_runtime: str = Field(min_length=1, description='User-reported runtime, not verified by this offline parser.')
    field_provenance: str = Field(min_length=1, description='How this written per-face yPlus field was produced; no summary tables.')
    length_unit: str = Field(pattern=r'^m$')
    coordinate: str = Field(pattern=r'^(x_over_l|eta)$')
    axis: str = Field(pattern=r'^[xyz]$')
    origin_m: float
    length_m: float = Field(gt=0)
    solver: str = Field(default='simpleFoam', pattern=r'^(simpleFoam|rhoSimpleFoam|rhoCentralFoam)$')
    flux_patches: list[str] = Field(default_factory=list, description='Explicit open patches included in the boundary-flux balance.')
    zero_flux_patches: list[str] = Field(default_factory=list, description='Explicit patch-type boundaries expected to have exactly zero phi.')
    constant_density_kg_m3: float | None = Field(default=None, gt=0, description='Explicit constant-density conversion for volumetric phi only.')
    closed_boundary_relative_tolerance: float = Field(default=1e-12, ge=0, le=1e-6, description='Allowed closed-boundary absolute transport divided by open throughput.')


class Tokens:
    def __init__(self, raw):
        try:
            text = raw.decode('ascii')
        except UnicodeDecodeError as exc:
            raise ValueError('Only uncompressed ASCII OpenFOAM files are supported.') from exc
        self.items = []
        end = 0
        for match in TOKEN.finditer(text):
            if match.start() != end:
                raise ValueError('Unsupported OpenFOAM token.')
            end = match.end()
            token = match.group()
            if token.startswith('/*') and not token.endswith('*/'):
                raise ValueError('Unterminated OpenFOAM comment.')
            if token.isspace() or token.startswith(('//', '/*')):
                continue
            if any(c in token for c in '#$'):
                raise ValueError('Dictionary directives and substitutions are not supported.')
            self.items.append(token)
            if len(self.items) > MAX_TOKENS:
                raise ValueError('OpenFOAM token bound exceeded.')
        if end != len(text):
            raise ValueError('Malformed OpenFOAM token.')
        self.i = 0

    def peek(self):
        return self.items[self.i] if self.i < len(self.items) else None

    def pop(self):
        if self.i == len(self.items):
            raise ValueError('Unexpected end of OpenFOAM input.')
        value = self.items[self.i]
        self.i += 1
        return value

    def expect(self, expected):
        if self.pop() != expected:
            raise ValueError('Expected OpenFOAM token: '+expected)

    def integer(self):
        value = self.pop()
        if not re.fullmatch(r'0|[1-9][0-9]*', value) or int(value) > MAX_ITEMS:
            raise ValueError('Expected bounded nonnegative integer.')
        return int(value)

    def scalar(self):
        value = float(self.pop())
        if not math.isfinite(value):
            raise ValueError('Nonfinite OpenFOAM scalar.')
        return value

    def dictionary(self, depth=0):
        if depth > 3:
            raise ValueError('Unsupported dictionary nesting.')
        self.expect('{')
        result = {}
        while self.peek() != '}':
            key = self.pop()
            if key in result:
                raise ValueError('Duplicate OpenFOAM dictionary key: '+key)
            if self.peek() == '{':
                result[key] = self.dictionary(depth+1)
                continue
            values = []
            while True:
                token = self.pop()
                if token == ';':
                    break
                if token in ('{', '}'):
                    raise ValueError('Unsupported nested dictionary value.')
                values.append(token)
            result[key] = values
        self.expect('}')
        return result

    def header(self, object_name, classes):
        self.expect('FoamFile')
        header = self.dictionary()
        if (header.get('format') != ['ascii'] or header.get('object') != [object_name]
                or header.get('class') not in [[c] for c in classes]
                or header.get('version') != ['2.0']):
            raise ValueError('Unsupported OpenFOAM header for '+object_name)
        return self

    def done(self):
        if self.i != len(self.items):
            raise ValueError('Unexpected trailing OpenFOAM tokens.')


def _list(tokens, read):
    count = tokens.integer()
    tokens.expect('(')
    result = [read(tokens) for _ in range(count)]
    tokens.expect(')')
    tokens.done()
    return result


def _point(t):
    t.expect('(')
    p = tuple(t.scalar() for _ in range(3))
    t.expect(')')
    return p


def _face(t):
    count = t.integer()
    if not 3 <= count <= MAX_FACE_POINTS:
        raise ValueError('Native face point count is outside the admitted bound.')
    t.expect('(')
    labels = [t.integer() for _ in range(count)]
    t.expect(')')
    if len(set(labels)) != count:
        raise ValueError('Repeated face point index.')
    return labels


def _sub(a, b):
    return tuple(x-y for x, y in zip(a, b))


def _cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def _dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def _norm(a):
    return math.hypot(*a)


def _geometry(points):
    """Area-weighted fan centroid for an admitted convex planar polygon."""
    size = max(_norm(_sub(a, b)) for a in points for b in points)
    origin=tuple(sum(p[j] for p in points)/len(points) for j in range(3))
    normal=tuple(sum(_cross(_sub(points[i],origin),_sub(points[(i+1)%len(points)],origin))[j]
                     for i in range(len(points))) for j in range(3))
    magnitude = _norm(normal)
    if not math.isfinite(size) or not math.isfinite(magnitude) or magnitude <= size*size*1e-12:
        raise ValueError('Degenerate or overflowing wall face.')
    unit = tuple(v/magnitude for v in normal)
    relative_warp=max(abs(_dot(_sub(p,origin),unit))/size for p in points)
    if relative_warp > MAX_RELATIVE_FACE_WARP:
        raise ValueError(f'Wall face exceeds the relative warp bound ({relative_warp:.3g}).')
    for i, p in enumerate(points):
        turn = _cross(_sub(points[(i+1) % len(points)], p),
                      _sub(points[(i+2) % len(points)], points[(i+1) % len(points)]))
        if _dot(turn, unit) <= size*size*1e-12:
            raise ValueError('Nonconvex, degenerate or self-crossing wall face.')
    triangles = []
    for i,point in enumerate(points):
        triangle=origin,point,points[(i+1)%len(points)]
        area = _norm(_cross(_sub(triangle[1], triangle[0]), _sub(triangle[2], triangle[0])))/2
        center = tuple(sum(p[j]/3 for p in triangle) for j in range(3))
        triangles.append((area, center))
    area = sum(a for a, _ in triangles)
    center = tuple(sum(a/area*c[j] for a, c in triangles) for j in range(3))
    if not all(math.isfinite(v) for v in (area, *center)) or area <= 0:
        raise ValueError('Invalid wall face geometry.')
    return area, center, relative_warp, unit


def _entry(data, key):
    value = data.get(key)
    if not isinstance(value, list) or len(value) != 1:
        raise ValueError('Expected scalar entry: '+key)
    return value[0]


def _scalars(tokens, count):
    if not isinstance(tokens, list):
        raise ValueError('Expected an explicit scalar field.')
    v = Tokens(' '.join(tokens).encode())
    form = v.pop()
    if form == 'uniform':
        y = v.scalar()
        v.done()
        samples = [y]*count
        if y < 0:
            raise ValueError('Negative yPlus field value.')
    elif form == 'nonuniform':
        v.expect('List<scalar>')
        samples = _list(v, lambda t: t.scalar())
        if len(samples) != count:
            raise ValueError('Scalar field count does not match mesh census.')
    else:
        raise ValueError('Unsupported scalar field representation.')
    if any(y < 0 for y in samples):
        raise ValueError('Negative yPlus field value.')
    return samples


def _signed_scalars(tokens, count):
    """Read a complete finite scalar field without applying yPlus sign rules."""
    if not isinstance(tokens, list):
        raise ValueError('Expected an explicit scalar field.')
    values = Tokens(' '.join(tokens).encode())
    form = values.pop()
    if form == 'uniform':
        samples = [values.scalar()] * count
        values.done()
    elif form == 'nonuniform':
        values.expect('List<scalar>')
        samples = _list(values, lambda item: item.scalar())
        if len(samples) != count:
            raise ValueError('Scalar field count does not match mesh census.')
    else:
        raise ValueError('Unsupported scalar field representation.')
    return samples


def _physical_flux(data, patches, internal_faces, request):
    """Return an explicitly scoped, instantaneous boundary-transport observation."""
    dimensions = data.get('dimensions')
    dimension_kind = {
        ('[','0','3','-1','0','0','0','0',']'): ('volumetric', 'm3/s'),
        ('[','1','0','-1','0','0','0','0',']'): ('mass', 'kg/s'),
    }.get(tuple(dimensions or ()))
    if dimension_kind is None:
        raise ValueError('phi must have standard volumetric-flow or mass-flow dimensions.')
    allowed = {'dimensions', 'oriented', 'internalField', 'boundaryField'}
    required = {'dimensions', 'internalField', 'boundaryField'}
    if set(data) - allowed or not required.issubset(data):
        raise ValueError('Unsupported phi field entries.')
    if 'oriented' in data and data['oriented'] != ['oriented']:
        raise ValueError('Unsupported phi orientation declaration.')
    _signed_scalars(data['internalField'], internal_faces)
    values = data['boundaryField']
    if not isinstance(values, dict) or set(values) != set(patches):
        raise ValueError('phi boundary patches must exactly match the native mesh.')
    selected = request.flux_patches
    declared_zero = request.zero_flux_patches
    if (not selected or len(set(selected)) != len(selected)
            or len(set(declared_zero)) != len(declared_zero)
            or set(selected) & set(declared_zero)
            or any(not NAME.fullmatch(name) for name in selected + declared_zero)):
        raise ValueError('Flux patch classifications must be nonempty, unique, disjoint OpenFOAM names.')
    missing = (set(selected) | set(declared_zero)) - set(patches)
    if missing:
        raise ValueError('Unknown classified flux patch: '+', '.join(sorted(missing)))
    patch_kind = {name: kind for name, (kind, _, _) in patches.items()}
    if any(patch_kind[name] != 'patch' for name in selected + declared_zero):
        raise ValueError('Explicit flux classifications apply only to patch-type boundaries.')
    unclassified = sorted(name for name, kind in patch_kind.items() if kind == 'patch'
                          and name not in set(selected) | set(declared_zero))
    if unclassified:
        raise ValueError('Every patch-type boundary must be classified as open or zero-flux: '+', '.join(unclassified))
    rows = []
    for name, (kind_value, _, count) in patches.items():
        patch = values[name]
        if not isinstance(patch, dict) or set(patch) - {'type', 'value'} or 'type' not in patch:
            raise ValueError('Every phi patch must contain a supported type.')
        field_type = _entry(patch, 'type')
        if not NAME.fullmatch(field_type):
            raise ValueError('Unsupported phi boundary field type.')
        if 'value' in patch:
            samples = _signed_scalars(patch['value'], count)
            value_source = 'written_phi'
        elif kind_value in {'empty', 'symmetry', 'symmetryPlane', 'wedge'} and field_type == kind_value:
            samples = [0.0] * count
            value_source = 'native_geometric_constraint'
        else:
            raise ValueError('Every non-geometric phi patch must contain an explicit value.')
        outward = sum(value for value in samples if value > 0)
        inward = -sum(value for value in samples if value < 0)
        if not all(math.isfinite(value) for value in (inward, outward, outward-inward, inward+outward)):
            raise ValueError('phi patch transport overflows finite evidence.')
        classification = ('open' if name in selected else
                          ('declared_zero' if name in declared_zero else 'automatic_closed_boundary'))
        rows.append({'patch': name, 'classification': classification,
                     'patch_type': patch_kind[name], 'faces': count, 'value_source':value_source,
                     'inward': inward, 'outward': outward, 'net_outward': outward-inward,
                     'absolute_transport': inward+outward})
    open_rows = [row for row in rows if row['classification'] == 'open']
    open_inward = sum(row['inward'] for row in open_rows)
    open_outward = sum(row['outward'] for row in open_rows)
    reference = max(open_inward, open_outward)
    inward = sum(row['inward'] for row in rows)
    outward = sum(row['outward'] for row in rows)
    closed_transport = sum(row['absolute_transport'] for row in rows if row['classification'] != 'open')
    closed_limit = reference * request.closed_boundary_relative_tolerance
    if not all(math.isfinite(value) for value in
               (open_inward, open_outward, reference, inward, outward, outward-inward,
                closed_transport, closed_limit)):
        raise ValueError('Aggregate phi transport overflows finite evidence.')
    reasons = []
    if closed_transport > closed_limit:
        reasons.append('closed_boundary_transport_exceeds_declared_relative_tolerance')
    if open_inward == 0 and open_outward == 0:
        reasons.append('zero_throughput')
    elif open_inward == 0 or open_outward == 0:
        reasons.append('one_sided_transport')
    kind, native_units = dimension_kind
    if request.solver == 'rhoCentralFoam':
        reasons.append('transient_solver_snapshot_not_time_averaged')
    if request.solver == 'simpleFoam' and kind != 'volumetric':
        reasons.append('unexpected_mass_flux_for_incompressible_solver')
    if request.solver in {'rhoSimpleFoam', 'rhoCentralFoam'} and kind != 'mass':
        reasons.append('unexpected_volumetric_flux_for_compressible_solver')
    if kind == 'volumetric' and request.constant_density_kg_m3 is None:
        reasons.append('constant_density_not_declared')
    if kind == 'mass' and request.constant_density_kg_m3 is not None:
        reasons.append('density_conversion_not_applicable_to_mass_phi')
    mass_factor = (1.0 if kind == 'mass' else request.constant_density_kg_m3)
    qualified = not reasons and reference > 0 and mass_factor is not None
    mass_totals = (None if mass_factor is None else
                   {'inward':inward*mass_factor,'outward':outward*mass_factor,
                    'net_outward':(outward-inward)*mass_factor,
                    'reference_throughput':reference*mass_factor})
    imbalance = abs(outward-inward)/reference if qualified else None
    if ((mass_totals is not None and not all(math.isfinite(value) for value in mass_totals.values()))
            or (imbalance is not None and not math.isfinite(imbalance))):
        raise ValueError('Density conversion or imbalance overflows finite evidence.')
    return {
        'schema_version':'1.0', 'status':'qualified_snapshot' if qualified else 'unqualified_snapshot',
        'scope':'instantaneous selected-boundary transport at the exported time',
        'time':request.time, 'solver':request.solver, 'phi_kind':kind,
        'dimensions':' '.join(dimensions), 'native_units':native_units,
        'sign_convention':'positive outward from the computational domain',
        'density_convention': ({'kind':'native_mass_flux','kg_per_m3':None} if kind == 'mass'
                               else {'kind':'explicit_constant_density' if request.constant_density_kg_m3 is not None else 'unavailable',
                                     'kg_per_m3':request.constant_density_kg_m3}),
        'patches':rows, 'selected_open_patches':list(selected),
        'declared_zero_flux_patches':list(declared_zero),
        'closed_boundary_check':{'absolute_transport':closed_transport,
                                 'relative_tolerance':request.closed_boundary_relative_tolerance,
                                 'absolute_limit':closed_limit,
                                 'passed':closed_transport <= closed_limit},
        'selected_open_totals':{'inward':open_inward,'outward':open_outward,
                                'net_outward':open_outward-open_inward},
        'native_totals':{'inward':inward,'outward':outward,'net_outward':outward-inward,
                         'reference_throughput':reference},
        'mass_totals_kg_s':mass_totals,
        'physical_mass_imbalance_fraction':imbalance,
        'reference_definition':'max(total inward transport, total outward transport)',
        'qualification_reasons':reasons,
        'limitations':['Static mesh and single-region cases only.',
                       'A transient solver snapshot is not a time-averaged conservation result.',
                       'Moving, porous, coupled, cyclic and multi-region boundaries are outside this exporter.',
                       'Closed-boundary absolute transport is admitted only within the declared fraction of open throughput.']}


def _vectors(tokens, count):
    if not isinstance(tokens, list):
        raise ValueError('Expected an explicit vector field.')
    values = Tokens(' '.join(tokens).encode())
    if values.pop() != 'nonuniform':
        raise ValueError('Cell centres must be an explicit nonuniform field.')
    values.expect('List<vector>')
    samples = _list(values, _point)
    if len(samples) != count or any(not all(math.isfinite(x) for x in row) for row in samples):
        raise ValueError('Cell-centre field count does not match the native mesh.')
    return samples


def _number(text, pattern, *, integer=False):
    match = re.search(pattern, text, re.I | re.M)
    if not match:
        return None
    value = int(match.group(1)) if integer else float(match.group(1).rstrip('.'))
    return value if math.isfinite(value) else None


def _mesh_metrics(text):
    """Parse named checkMesh observations; absence stays explicit."""
    values = {
        'cells': _number(text, r'^\s*cells:\s*(\d+)\s*$', integer=True),
        'measure_m3': _number(text, r'\bTotal\s+volume\s*=\s*([\deE+.-]+)'),
        'minimum_cell_measure_m3': _number(text, r'^\s*Min volume\s*=\s*([\deE+.-]+)'),
        'maximum_nonorthogonality_deg': _number(text, r'Mesh non-orthogonality Max:\s*([\deE+.-]+)'),
        'maximum_skewness': _number(text, r'Max skewness\s*=\s*([\deE+.-]+)'),
    }
    values['mesh_ok'] = 'Mesh OK.' in text and not re.search(r'Failed \d+ mesh checks', text)
    values['complete'] = (values['mesh_ok'] and all(values[name] is not None for name in values if name not in {'mesh_ok', 'complete'})
                          and values['cells'] > 0 and values['measure_m3'] > 0
                          and values['minimum_cell_measure_m3'] > 0)
    return values


def _coefficient_rows(text):
    header = None
    rows = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith('#'):
            candidate = line.lstrip('#').strip().split()
            if candidate and candidate[0] == 'Time':
                header = candidate
            continue
        if header is None:
            raise ValueError('Coefficient data has no Time header.')
        values = line.split()
        if len(values) != len(header):
            raise ValueError('Coefficient row width differs from its native header.')
        parsed = [float(value) for value in values]
        if not all(math.isfinite(value) for value in parsed):
            raise ValueError('Coefficient history contains a nonfinite value.')
        rows.append(dict(zip(header, parsed)))
    if not rows or any(b['Time'] <= a['Time'] for a, b in zip(rows, rows[1:])):
        raise ValueError('Coefficient times must be nonempty and strictly increasing.')
    return header, rows


def _residual_rows(text):
    rows, current, equations = [], None, {}
    continuity = None
    def finish():
        if current is not None and equations:
            all_values=[value for values in equations.values() for value in values]
            rows.append({'iteration':current,'maximum_initial_residual':max(all_values),
                         'equations':{name:max(values) for name,values in sorted(equations.items())},
                         'initial_residual_occurrences':{name:list(values) for name,values in sorted(equations.items())},
                         'local_continuity_error': continuity})
    for line in text.splitlines():
        match = re.match(r'\s*Time\s*=\s*([\deE+.-]+)\s*$', line)
        if match:
            finish();current = float(match.group(1));equations={};continuity=None
            if not math.isfinite(current): raise ValueError('Nonfinite solver time.')
            continue
        match = re.search(r'Solving for\s+([^,\s]+),\s+Initial residual\s*=\s*([^,\s]+)', line)
        if match and current is not None:
            value=float(match.group(2))
            if not math.isfinite(value) or value < 0: raise ValueError('Invalid native residual.')
            equations.setdefault(match.group(1),[]).append(value)
        match = re.search(r'continuity errors\s*:\s*sum local\s*=\s*([^,\s]+)', line)
        if match and current is not None:
            value=float(match.group(1))
            if not math.isfinite(value): raise ValueError('Invalid native continuity diagnostic.')
            continuity=value
    finish()
    if not rows or any(b['iteration'] <= a['iteration'] for a,b in zip(rows,rows[1:])):
        raise ValueError('Solver iterations must be nonempty and strictly increasing.')
    return rows


def _execution_receipt(path, solver, raw):
    if not path.is_file() or path.is_symlink():
        return {'status': 'unavailable', 'reason': 'No WHISPER owned execution receipt beside the case.'}, None
    with path.open('rb') as stream:
        receipt_bytes=stream.read(MAX_FILE_BYTES+1)
    if len(receipt_bytes)>MAX_FILE_BYTES:
        raise ValueError('WHISPER execution receipt exceeds the file bound.')
    if sum(map(len,raw.values()))+len(receipt_bytes)>MAX_AGGREGATE_BYTES:
        raise ValueError('Aggregate native evidence exceeds 128 MiB.')
    def unique_object(rows):
        result={}
        for key,value in rows:
            if key in result:
                raise ValueError('Duplicate JSON key in WHISPER execution receipt: '+key)
            result[key]=value
        return result
    receipt=json.loads(receipt_bytes.decode('utf-8-sig'),object_pairs_hook=unique_object,
                       parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Nonfinite receipt JSON: '+value)))
    if not isinstance(receipt,dict) or receipt.get('format')!='whisper-slipstream-evidence' or receipt.get('schema_version')!='1.0':
        raise ValueError('Unknown WHISPER OpenFOAM execution receipt.')
    if receipt.get('run_id')!=path.parent.name or receipt.get('upstream_commit')!=UPSTREAM_COMMIT:
        raise ValueError('WHISPER execution receipt identity does not match this run.')
    files=receipt.get('files')
    if not isinstance(files,dict) or not all(isinstance(name,str) and isinstance(value,str)
                                             and re.fullmatch(r'[0-9a-f]{64}',value)
                                             for name,value in files.items()):
        raise ValueError('WHISPER execution receipt has an invalid file inventory.')
    mismatched=[name for name,value in raw.items()
                if files.get('case/'+name)!=hashlib.sha256(value).hexdigest()]
    if mismatched:
        raise ValueError('WHISPER execution receipt does not bind admitted source bytes: '+', '.join(mismatched))
    stages=receipt.get('stages')
    if not isinstance(stages,list) or not all(isinstance(row,dict) and isinstance(row.get('command'),str)
            and isinstance(row.get('status'),str) and (row.get('return_code') is None or type(row.get('return_code')) is int)
            for row in stages):
        raise ValueError('WHISPER execution receipt has invalid stage evidence.')
    solver_stages=[row for row in stages
                   if re.search(r'(?:^| )'+re.escape(solver)+r' -parallel(?: |$)',row['command'])]
    successful=[row for row in solver_stages if row['status']=='completed' and row['return_code']==0]
    runtime=receipt.get('runtime');identities=runtime.get('identities') if isinstance(runtime,dict) else None
    if not isinstance(identities,dict) or not identities or not all(isinstance(name,str) and name
            and isinstance(value,str) and re.fullmatch(r'[0-9a-f]{64}',value) for name,value in identities.items()):
        raise ValueError('WHISPER execution receipt has invalid runtime identities.')
    phase=receipt.get('phase');error=receipt.get('error')
    if not isinstance(phase,str) or (error is not None and not isinstance(error,str)):
        raise ValueError('WHISPER execution receipt has an invalid terminal state.')
    if phase=='done' and error not in (None,''):
        raise ValueError('Completed WHISPER execution receipt contains an error.')
    verified=bool(phase=='done' and not error and successful and runtime.get('unchanged_at_terminal') is True)
    report = {'status': 'verified' if verified else 'incomplete', 'solver': solver,
              'phase':phase,'error':error,
              'successful_owned_stage': bool(successful),
              'runtime_identities':len(identities),
              'runtime_unchanged_at_terminal': runtime.get('unchanged_at_terminal'),
              'command': successful[-1].get('command') if successful else None,
              'return_code': successful[-1].get('return_code') if successful else None}
    return report, receipt_bytes


def stage_openfoam_walls(request_path, output):
    """Create a new sealed PARTIAL export; never create wall_samples or a run."""
    request_path = Path(request_path).absolute()
    local(request_path.parent, request_path.name)
    if not request_path.is_file():
        raise ValueError('Request must be a regular JSON file.')
    request = WallStageRequest.model_validate(read_json(request_path))
    case = local(request_path.parent, request.case)
    if not case.is_dir():
        raise ValueError('Missing OpenFOAM case directory.')
    if any(case.glob('processor*')) or (case/'constant'/'dynamicMeshDict').exists():
        raise ValueError('Decomposed or dynamic cases are unsupported; use a reviewed static reconstructed case.')
    if any(p.name == 'polyMesh' for p in case.glob('*/polyMesh') if p.parent.name != 'constant'):
        raise ValueError('Time-varying mesh overrides are unsupported.')
    output = Path(output).absolute()
    local(output.parent, output.name)
    if output.resolve().is_relative_to(case.resolve()):
        raise ValueError('Output must be outside the read-only native case.')
    if (case/'constant/regionProperties').exists() or any(case.glob('constant/*/polyMesh')):
        raise ValueError('Multi-region cases are unsupported.')
    raw = {}
    def read_bytes(name):
        path = local(case, name)
        if local(case, name+'.gz').exists():
            raise ValueError('Compressed or ambiguous native evidence is unsupported: '+name)
        if not path.is_file() or path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError('Missing or oversized native evidence: '+name)
        with path.open('rb') as stream:
            value = stream.read(MAX_FILE_BYTES+1)
        if len(value) > MAX_FILE_BYTES:
            raise ValueError('Native evidence grew beyond the read bound.')
        if sum(map(len, raw.values())) + len(value) > MAX_AGGREGATE_BYTES:
            raise ValueError('Aggregate native evidence exceeds 128 MiB.')
        raw[name] = value
        return value
    def read(name):
        return Tokens(read_bytes(name))
    prefix = 'constant/polyMesh/'
    points = _list(read(prefix+'points').header('points', ['vectorField']), _point)
    faces = _list(read(prefix+'faces').header('faces', ['faceList']), _face)
    owners = _list(read(prefix+'owner').header('owner', ['labelList']), lambda t: t.integer())
    neighbours = _list(read(prefix+'neighbour').header('neighbour', ['labelList']), lambda t: t.integer())
    if len(owners) != len(faces) or len(neighbours) > len(faces):
        raise ValueError('Owner/neighbour face counts disagree.')
    cells = set(owners) | set(neighbours)
    cell_count = max(cells, default=-1)+1
    if not cells or cells != set(range(cell_count)) or any(owners[i] == n for i, n in enumerate(neighbours)):
        raise ValueError('Invalid native cell labels.')
    if any(label >= len(points) for face in faces for label in face):
        raise ValueError('Face refers to missing point.')
    boundary = read(prefix+'boundary').header('boundary', ['polyBoundaryMesh'])
    count = boundary.integer()
    boundary.expect('(')
    patches = {}
    next_face = len(neighbours)
    for _ in range(count):
        name = boundary.pop()
        if not NAME.fullmatch(name) or name in patches:
            raise ValueError('Unsupported or duplicate patch name.')
        data = boundary.dictionary()
        if set(data) - {'type', 'nFaces', 'startFace', 'inGroups', 'physicalType'}:
            raise ValueError('Unsupported boundary patch metadata.')
        kind = _entry(data, 'type')
        if kind not in {'wall', 'patch', 'empty', 'symmetry', 'symmetryPlane', 'wedge'}:
            raise ValueError('Unsupported patch type: '+kind)
        n = Tokens(_entry(data, 'nFaces').encode()).integer()
        start = Tokens(_entry(data, 'startFace').encode()).integer()
        if start != next_face or start+n > len(faces):
            raise ValueError('Patch face ranges must partition all boundary faces in mesh order.')
        patches[name] = (kind, start, n)
        next_face += n
    boundary.expect(')')
    boundary.done()
    if next_face != len(faces) or not any(k == 'wall' and n for k, _, n in patches.values()):
        raise ValueError('Incomplete boundary census or no nonempty physical wall.')
    field = read(request.time+'/yPlus').header('yPlus', ['volScalarField'])
    # Reuse dictionary grammar for the remaining top-level field entries.
    field.items.insert(field.i, '{')
    field.items.append('}')
    data = field.dictionary()
    field.done()
    if set(data) != {'dimensions', 'internalField', 'boundaryField'} or data['dimensions'] != ['[', '0', '0', '0', '0', '0', '0', '0', ']']:
        raise ValueError('Expected dimensionless yPlus field with explicit boundaryField.')
    _scalars(data['internalField'], cell_count)
    values = data['boundaryField']
    if not isinstance(values, dict) or set(values) != set(patches):
        raise ValueError('yPlus boundary patches must exactly match the native mesh.')
    centres = None
    centre_name = request.time+'/C'
    if local(case, centre_name).is_file():
        centre_field = read(centre_name).header('C', ['volVectorField'])
        centre_field.items.insert(centre_field.i, '{');centre_field.items.append('}')
        centre_data = centre_field.dictionary();centre_field.done()
        if (set(centre_data) != {'dimensions','internalField','boundaryField'}
                or centre_data['dimensions'] != ['[','0','1','0','0','0','0','0',']']):
            raise ValueError('Expected a native length-dimension cell-centre field.')
        centres = _vectors(centre_data['internalField'], cell_count)
    physical_flux = None
    if request.flux_patches:
        phi = read(request.time+'/phi').header('phi', ['surfaceScalarField'])
        phi.items.insert(phi.i, '{');phi.items.append('}')
        phi_data = phi.dictionary();phi.done()
        physical_flux = _physical_flux(phi_data, patches, len(neighbours), request)
    rows, ys, heights = [], [], []
    for name, (kind, start, n) in patches.items():
        if kind != 'wall':
            patch = values[name]
            if not isinstance(patch, dict) or set(patch) - {'type', 'value'}:
                raise ValueError('Unsupported non-wall field dictionary.')
            field_type = _entry(patch, 'type')
            allowed = {'calculated', 'zeroGradient'} | ({kind} if kind != 'patch' else set())
            if field_type not in allowed or (field_type in {'calculated', 'zeroGradient'} and 'value' not in patch):
                raise ValueError('Unsupported non-wall field type/value.')
            if 'value' in patch:
                _scalars(patch['value'], n)
            continue
        patch = values[name]
        if not isinstance(patch, dict) or set(patch) != {'type', 'value'} or patch['type'] not in (['calculated'], ['zeroGradient']):
            raise ValueError('Expected explicit calculated/zeroGradient wall yPlus value.')
        samples = _scalars(patch['value'], n)
        for offset, y in enumerate(samples):
            if y < 0:
                raise ValueError('Negative yPlus field value.')
            face_id = start+offset
            face_points=[points[i] for i in faces[face_id]]
            area, center, relative_warp, unit = _geometry(face_points)
            coordinate = (center['xyz'.index(request.axis)]-request.origin_m)/request.length_m
            if not math.isfinite(coordinate) or not 0 <= coordinate <= 1:
                raise ValueError('Wall centroid lies outside declared normalization interval; no clipping.')
            rows.append((name, face_id, area, relative_warp, coordinate if request.coordinate == 'x_over_l' else 0,
                         coordinate if request.coordinate == 'eta' else 0))
            ys.append((name, face_id, y))
            if centres is not None:
                height=abs(_dot(_sub(centres[owners[face_id]],center),unit))
                if not math.isfinite(height) or height <= 0:
                    raise ValueError('Native owner cell centre gives a nonpositive wall-normal distance.')
                heights.append((name,face_id,height))
    if not rows:
        raise ValueError('Native case contains no admitted wall faces.')
    check_mesh = None
    if local(case,'log.checkMesh').is_file():
        check_mesh=_mesh_metrics(read_bytes('log.checkMesh').decode('utf-8',errors='replace'))
    residuals = None
    solver_log='log.'+request.solver
    if local(case,solver_log).is_file():
        residuals=_residual_rows(read_bytes(solver_log).decode('utf-8',errors='replace'))
    coefficient_header, coefficients = None, None
    coefficient_base=local(case,'postProcessing/forceCoeffs1')
    if coefficient_base.is_dir() and not coefficient_base.is_symlink():
        candidates=[]
        for candidate in coefficient_base.glob('*/coefficient.dat'):
            if candidate.is_symlink() or not candidate.is_file(): raise ValueError('Linked coefficient evidence is unsupported.')
            try: key=float(candidate.parent.name)
            except ValueError: continue
            candidates.append((key,candidate))
        if candidates:
            coefficient_path=max(candidates,key=lambda row:row[0])[1]
            relative=coefficient_path.relative_to(case).as_posix()
            coefficient_header,coefficients=_coefficient_rows(read_bytes(relative).decode('utf-8',errors='replace'))
    receipt_path=case.parent/'whisper-evidence.json'
    execution,receipt_bytes=_execution_receipt(receipt_path,request.solver,raw)
    # Recheck exact bytes before output. Sources must remain quiescent during staging.
    for name, original in raw.items():
        path = local(case, name)
        with path.open('rb') as stream:
            current = stream.read(len(original)+1)
        if current != original:
            raise ValueError('Native evidence changed during staging.')
    if receipt_bytes is not None:
        if receipt_path.is_symlink() or not receipt_path.is_file():
            raise ValueError('WHISPER execution receipt changed during staging.')
        with receipt_path.open('rb') as stream:
            current=stream.read(MAX_FILE_BYTES+1)
        if current!=receipt_bytes:
            raise ValueError('WHISPER execution receipt changed during staging.')
    root = fresh(output)
    for name, original in raw.items():
        target = root/'native'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(original)
    write_json(root/'request.json', request.model_dump(mode='json'))
    for name, columns, contents in (
        ('wall_inventory.csv', ['patch', 'face_id', 'area_m2', 'relative_face_warp', 'x_over_l', 'eta'], rows),
        ('wall_yplus.csv', ['patch', 'face_id', 'y_plus'], ys),
    ):
        with (root/name).open('x', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            writer.writerows(contents)
    if heights:
        with (root/'wall_first_cell_height.csv').open('x',encoding='utf-8',newline='') as stream:
            writer=csv.writer(stream);writer.writerow(['patch','face_id','first_cell_height_m']);writer.writerows(heights)
    if check_mesh is not None: write_json(root/'mesh_metrics.json',check_mesh)
    if residuals is not None:
        write_json(root/'solver_history.json',{'solver':request.solver,'iterations':residuals,
            'local_continuity_semantics':'Native algebraic local continuity diagnostic; not a physical mass-imbalance fraction.'})
    if coefficients is not None:
        with (root/'coefficient_history.csv').open('x',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=coefficient_header);writer.writeheader();writer.writerows(coefficients)
    if physical_flux is not None:
        write_json(root/'physical_flux.json', physical_flux)
    write_json(root/'execution.json',execution)
    if receipt_bytes is not None:
        (root/'native'/'whisper-evidence.json').write_bytes(receipt_bytes)
    unavailable=[]
    if centres is None: unavailable.append('measured_first_cell_height_m: native C field was not written')
    unavailable.append('measured_layer_count: no admitted standard per-face OpenFOAM field')
    if physical_flux is None:
        unavailable.append('physical_mass_imbalance_fraction: phi flux patches were not explicitly classified')
    elif physical_flux['physical_mass_imbalance_fraction'] is None:
        unavailable.append('physical_mass_imbalance_fraction: '+', '.join(physical_flux['qualification_reasons']))
    if check_mesh is None: unavailable.append('mesh_metrics: log.checkMesh absent')
    if residuals is None: unavailable.append('solver_history: native solver log absent')
    if coefficients is None: unavailable.append('coefficient_history: forceCoeffs output absent')
    if execution['status']!='verified': unavailable.append('owned_execution: '+execution.get('reason',execution['status']))
    report = {'format': 'whisper-openfoam-wall-stage', 'schema_version': '1.0',
              'status': 'partial_evidence', 'wall_faces': len(rows),
              'wall_patches': [name for name, (kind, _, _) in patches.items() if kind == 'wall'],
              'normalization': {'coordinate': request.coordinate, 'axis': request.axis,
                                'origin_m': request.origin_m, 'length_m': request.length_m,
                                'unused_coordinate': 'eta' if request.coordinate == 'x_over_l' else 'x_over_l',
                                'unused_coordinate_value': 'zero placeholder, not measured'},
              'face_id_convention': 'global zero-based polyMesh face index',
              'first_cell_height_convention': ('absolute invariant area-vector wall-face-plane to native owner-cell-centre distance'
                                               if centres is not None else 'unavailable'),
              'maximum_relative_wall_face_warp': max(row[3] for row in rows),
              'source_sha256': {name: hashlib.sha256(value).hexdigest() for name, value in raw.items()},
              'execution_receipt_sha256': (hashlib.sha256(receipt_bytes).hexdigest() if receipt_bytes is not None else None),
              'observations': {'mesh_metrics':check_mesh,'solver_iterations':len(residuals or []),
                               'coefficient_samples':len(coefficients or []),'execution':execution,
                               'physical_flux': (None if physical_flux is None else {
                                   'status':physical_flux['status'],
                                   'physical_mass_imbalance_fraction':physical_flux['physical_mass_imbalance_fraction']})},
              'missing_evidence': unavailable,
              'runtime_verification': execution['status'], 'source_authenticity': 'exporter_review_required',
              'physical_validation': 'not_assessed', 'capture_run_ready': False}
    write_json(root/'report.json', report)
    seal(root, 'openfoam-wall-stage')
    return report
