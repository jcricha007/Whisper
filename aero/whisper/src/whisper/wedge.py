"""Pinned SU2 wedge execution and independent attached-shock verification.

This narrow workflow is not an aircraft or viscous-flow validation. Receipts
establish file consistency, not trusted execution or a digital signature.
"""
from __future__ import annotations

import csv
import hashlib
import math
import shutil
import re
import statistics
import threading
from pathlib import Path

from .execution import run_process
from .models import ExecutionStatus
from .service import write_json
from .qualification.capture import digest, fresh, local, read_json, seal, verify

TUTORIAL_COMMIT = '310ae180a7789803df0bba1bf53bbe73ec2e6e1e'
MESH_SHA256 = '1a5a474245b753d540fe568efb2f5571196f960ff187f37354d1245405fb7ee0'
MESH_URL = f'https://raw.githubusercontent.com/su2code/Tutorials/{TUTORIAL_COMMIT}/compressible_flow/Inviscid_Wedge/mesh_wedge_inv.cgns'
MAX_TABLE_BYTES = 8 * 1024 * 1024
# Declared before solver execution. These are demonstration acceptance limits,
# not a universal accuracy specification; no inferred measurement uncertainty.
POLICY = {'shock_angle_abs_deg': 2.0, 'pressure_ratio_relative': .05,
          'density_ratio_relative': .05, 'downstream_mach_relative': .03,
          'density_log10_rms_max': -8.0, 'momentum_log10_rms_max': -5.0,
          'energy_log10_rms_max': -3.0, 'minimum_iterations': 20,
          'x_interval_m': [.7, 1.1], 'excluded_rows_each_side': 2,
          'minimum_columns': 12, 'max_shock_fit_rmse_m': .025}


def config_text():
    return '''SOLVER= EULER
MATH_PROBLEM= DIRECT
RESTART_SOL= NO
MACH_NUMBER= 2.0
AOA= 0.0
FREESTREAM_PRESSURE= 100000.0
FREESTREAM_TEMPERATURE= 300.0
FLUID_MODEL= STANDARD_AIR
GAMMA_VALUE= 1.4
GAS_CONSTANT= 287.058
MARKER_EULER= ( upper, lower )
MARKER_SUPERSONIC_INLET= ( inlet, 300.0, 100000.0, 694.4475790151479, 0.0, 0.0 )
MARKER_OUTLET= ( outlet, 10000.0 )
MARKER_MONITORING= ( upper, lower )
NUM_METHOD_GRAD= WEIGHTED_LEAST_SQUARES
CFL_NUMBER= 5.0
CFL_ADAPT= NO
ITER= 10000
LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_PREC= ILU
LINEAR_SOLVER_ERROR= 1E-6
LINEAR_SOLVER_ITER= 20
MGLEVEL= 3
MGCYCLE= W_CYCLE
MG_PRE_SMOOTH= ( 1, 2, 3, 3 )
MG_POST_SMOOTH= ( 0, 0, 0, 0 )
MG_CORRECTION_SMOOTH= ( 0, 0, 0, 0 )
CONV_NUM_METHOD_FLOW= HLLC
MUSCL_FLOW= YES
SLOPE_LIMITER_FLOW= NONE
TIME_DISCRE_FLOW= EULER_IMPLICIT
CONV_FIELD= RMS_DENSITY
CONV_RESIDUAL_MINVAL= -13
CONV_STARTITER= 10
MESH_FILENAME= mesh_wedge_inv.cgns
MESH_FORMAT= CGNS
TABULAR_FORMAT= CSV
CONV_FILENAME= history
RESTART_FILENAME= restart_flow
OUTPUT_FILES= (RESTART_ASCII)
OUTPUT_WRT_FREQ= 500
HISTORY_OUTPUT= (ITER, RMS_RES)
SCREEN_OUTPUT= (INNER_ITER, RMS_DENSITY, RMS_ENERGY)
'''


def definition():
    return {'schema_version': '1.0', 'case': 'su2-tutorial-inviscid-wedge',
            'tutorial_commit': TUTORIAL_COMMIT, 'mesh_sha256': MESH_SHA256,
            'mesh_url': MESH_URL, 'reference_url': 'https://www.grc.nasa.gov/WWW/BGH/oblique.html',
            'mach': 2.0, 'wedge_angle_deg': 10.0, 'gamma': 1.4,
            'pressure_pa': 100000.0, 'temperature_k': 300.0,
            'wedge_tip_m': [.5, 0.0], 'policy': POLICY,
            'scope': '2D perfect-gas inviscid attached weak shock only',
            'supported_solver_version': '8.5.0'}


def _fresh(path):
    path = Path(path).absolute()
    local(path.parent, path.name)  # Reject symlinks in every parent before mkdir.
    if any((parent/'receipt.json').exists() for parent in path.parents):
        raise ValueError('Output must not be inside an existing sealed capture.')
    return fresh(path)


def prepare_wedge(mesh, output):
    """Import the exact official mesh; no implicit network or executable install."""
    mesh = Path(mesh).absolute()
    local(mesh.parent, mesh.name)
    if mesh.stat().st_size != 180224 or digest(mesh) != MESH_SHA256:
        raise ValueError('Expected the exact pinned official SU2 wedge CGNS mesh.')
    root = _fresh(output)
    shutil.copyfile(mesh, root/'mesh_wedge_inv.cgns')
    (root/'wedge.cfg').write_text(config_text(), encoding='utf-8')
    write_json(root/'case.json', definition())
    seal(root, 'supersonic-wedge-package')
    _verify_package(root)
    return {'package': str(root), 'status': 'prepared', 'physical_validation': 'not_assessed'}


def _verify_package(root):
    root = Path(root).absolute()
    local(root.parent, root.name)
    expected = {'case.json','wedge.cfg','mesh_wedge_inv.cgns','receipt.json'}
    if (not root.is_dir() or {p.name for p in root.iterdir()} != expected
            or any(p.is_symlink() or not p.is_file() for p in root.iterdir())):
        raise ValueError('Wedge package must contain only the four expected regular files.')
    verify(root, 'supersonic-wedge-package')
    if (read_json(root/'case.json') != definition() or digest(root/'mesh_wedge_inv.cgns') != MESH_SHA256
            or (root/'wedge.cfg').read_text(encoding='utf-8') != config_text()):
        raise ValueError('Wedge package differs from the reviewed fixed case.')


def oblique_shock(mach, theta_deg, gamma=1.4):
    """Weak attached solution of theta-beta-M and normal-shock conservation."""
    if not all(math.isfinite(v) for v in (mach, theta_deg, gamma)) or mach <= 1 or not 0 < theta_deg < 90 or not 1 < gamma <= 2:
        raise ValueError('Expected supersonic perfect-gas attached-shock inputs.')
    theta = math.radians(theta_deg)
    mu = math.asin(1/mach)
    def turning(beta):
        return math.atan(2/math.tan(beta)*(mach*mach*math.sin(beta)**2-1)
                         /(mach*mach*(gamma+math.cos(2*beta))+2))
    # Locate the maximum turning angle before bracketing the weak branch.
    lo, hi = mu, math.pi/2
    for _ in range(100):
        a, b = lo+(hi-lo)/3, hi-(hi-lo)/3
        if turning(a) < turning(b): lo = a
        else: hi = b
    peak = (lo+hi)/2
    if theta >= turning(peak)-1e-10:
        raise ValueError('Detached or limiting shock is outside the weak attached envelope.')
    lo, hi = mu, peak
    for _ in range(100):
        beta = (lo+hi)/2
        if turning(beta) < theta: lo = beta
        else: hi = beta
    beta = (lo+hi)/2
    mn2 = (mach*math.sin(beta))**2
    pressure = 1+2*gamma/(gamma+1)*(mn2-1)
    density = (gamma+1)*mn2/((gamma-1)*mn2+2)
    downstream = math.sqrt((1+(gamma-1)*mn2/2)/(gamma*mn2-(gamma-1)/2))/math.sin(beta-theta)
    return {'shock_angle_deg': math.degrees(beta), 'pressure_ratio': pressure,
            'density_ratio': density, 'downstream_mach': downstream}


def _table(path, required, max_rows, *, max_bytes=MAX_TABLE_BYTES):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > max_bytes:
        raise ValueError('Missing, linked or oversized native table.')
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream)
        try: header = [s.strip().strip('"') for s in next(reader)]
        except StopIteration: raise ValueError('Empty native table.')
        if len(set(header)) != len(header) or not set(required) <= set(header):
            raise ValueError('Duplicate or missing native table columns.')
        result = []
        for fields in reader:
            if len(fields) != len(header) or len(result) >= max_rows:
                raise ValueError('Malformed or oversized native table.')
            row = dict(zip(header, map(float, fields)))
            if not all(math.isfinite(v) for v in row.values()):
                raise ValueError('Nonfinite native field.')
            result.append(row)
    if not result: raise ValueError('No native rows.')
    return result


def measure_native_field(path, *, refinement=1):
    """Measure from native conservative variables; never use reference values."""
    if type(refinement) is not int or refinement not in (1, 2, 4):
        raise ValueError('Expected wedge refinement 1, 2 or 4.')
    nx, ny = 74*refinement+1, 49*refinement+1
    rows = _table(path, ['PointID', 'x', 'y', 'Density', 'Momentum_x', 'Momentum_y', 'Energy'], nx*ny, max_bytes=MAX_TABLE_BYTES*refinement**2)
    if len(rows) != nx*ny or {r['PointID'] for r in rows} != set(range(nx*ny)):
        raise ValueError('Native point inventory does not match the pinned mesh.')
    columns = {}
    for row in rows:
        rho = row['Density']
        if rho <= 0: raise ValueError('Nonpositive native density.')
        u, v = row['Momentum_x']/rho, row['Momentum_y']/rho
        p = .4*(row['Energy']-.5*rho*(u*u+v*v))
        if p <= 0: raise ValueError('Nonpositive native pressure.')
        row.update(pressure=p, mach=math.hypot(u,v)/math.sqrt(1.4*p/rho),
                   direction_deg=math.degrees(math.atan2(v,u)))
        columns.setdefault(round(row['x'], 8), []).append(row)
    if len(columns) != nx or any(len(c) != ny for c in columns.values()):
        raise ValueError('Unsupported native coordinate layout.')
    expected_x = [i*.02/refinement for i in range(25*refinement)] + [.5+i/(49*refinement) for i in range(49*refinement+1)]
    for x, expected in zip(sorted(columns), expected_x):
        wall = max(0., expected-.5)*math.tan(math.radians(10.))
        expected_y = [wall+(1-wall)*j/(ny-1) for j in range(ny)]
        actual_y = sorted(row['y'] for row in columns[x])
        if abs(x-expected)>1e-7 or any(abs(a-b)>1e-7 for a,b in zip(actual_y,expected_y)):
            raise ValueError('Native coordinates do not match the pinned wedge geometry.')
    positions, before, after = [], [], []
    for x, column in sorted(columns.items()):
        if not POLICY['x_interval_m'][0] <= x <= POLICY['x_interval_m'][1]: continue
        # Fixed physical x stations on every nested grid.
        if refinement > 1 and min(abs(x-v) for v in [.5+i/49 for i in range(50)]) > 1e-7: continue
        column.sort(key=lambda r: r['y'])
        dy = [b['y']-a['y'] for a,b in zip(column, column[1:])]
        if min(dy) <= 0: raise ValueError('Duplicate/nonmonotone native coordinates.')
        gradients = [(a['pressure']-b['pressure'])/h for a,b,h in zip(column,column[1:],dy)]
        index = max(range(len(gradients)), key=gradients.__getitem__)
        if index < 5 or index > len(column)-7 or gradients[index] <= 0:
            raise ValueError('Shock has insufficient clean upstream/downstream samples.')
        # Separate shocks farther than two cells must not rival the primary peak.
        if any(abs(g) > .65*gradients[index] for i,g in enumerate(gradients) if abs(i-index)>2):
            raise ValueError('Multiple/ambiguous shock gradients in the sampling region.')
        y = (column[index]['y']+column[index+1]['y'])/2
        positions.append((x,y))
        after.extend(column[2*refinement:index-2*refinement])
        before.extend(column[index+4*refinement:-2*refinement])
    if len(positions) < POLICY['minimum_columns'] or min(len(before),len(after)) < 30:
        raise ValueError('Insufficient primary-shock sampling coverage.')
    slope = sum((x-.5)*y for x,y in positions)/sum((x-.5)**2 for x,y in positions)
    fit_rmse = math.sqrt(sum((y-slope*(x-.5))**2 for x,y in positions)/len(positions))
    if fit_rmse > POLICY['max_shock_fit_rmse_m']:
        raise ValueError('Primary shock is not a consistent attached straight line.')
    median = lambda records,key: statistics.median(r[key] for r in records)
    # Coarse plateau scatter gate rejects reflected/mixed regions rather than
    # producing a precise ratio from an arbitrary pooled median.
    for records in (before, after):
        for key in ('pressure','Density','mach'):
            values = sorted(r[key] for r in records)
            if (values[int(.9*(len(values)-1))]-values[int(.1*(len(values)-1))])/median(records,key) > .1:
                raise ValueError('Native plateau scatter indicates ambiguous sampling.')
    return {'shock_angle_deg': math.degrees(math.atan(slope)),
            'pressure_ratio': median(after,'pressure')/median(before,'pressure'),
            'density_ratio': median(after,'Density')/median(before,'Density'),
            'downstream_mach': median(after,'mach'), 'upstream_mach': median(before,'mach'),
            'upstream_direction_deg': median(before,'direction_deg'),
            'downstream_direction_deg': median(after,'direction_deg'),
            'upstream_pressure_pa': median(before,'pressure'),
            'upstream_density_kg_m3': median(before,'Density'),
            'shock_fit_rmse_m': fit_rmse, 'columns': len(positions),
            'upstream_samples':len(before), 'downstream_samples':len(after)}


def assess_native(root, *, refinement=1):
    root = Path(root)
    history = _table(root/'history.csv', ['Time_Iter','Outer_Iter','Inner_Iter', 'rms[Rho]', 'rms[RhoU]', 'rms[RhoV]', 'rms[RhoE]'], 10001)
    iters = [r['Inner_Iter'] for r in history]
    if (iters != list(range(len(iters)))
            or any(r['Time_Iter'] != 0 or r['Outer_Iter'] != 0 for r in history)):
        raise ValueError('Expected consecutive nonnegative integer steady iterations starting at zero.')
    numerical = (len(history) >= POLICY['minimum_iterations']
        and history[-1]['rms[Rho]'] <= POLICY['density_log10_rms_max']
        and max(history[-1]['rms[RhoU]'],history[-1]['rms[RhoV]']) <= POLICY['momentum_log10_rms_max']
        and history[-1]['rms[RhoE]'] <= POLICY['energy_log10_rms_max'])
    measured = measure_native_field(root/'restart_flow.csv', refinement=refinement)
    reference = oblique_shock(2.,10.,1.4)
    checks = {'numerical_convergence': numerical,
              'upstream_mach': abs(measured['upstream_mach']-2.) <= .02,
              'upstream_direction': abs(measured['upstream_direction_deg']) <= .5,
              'downstream_direction': abs(measured['downstream_direction_deg']-10.) <= 1.,
              'upstream_pressure': abs(measured['upstream_pressure_pa']/100000.-1) <= .02,
              'upstream_density': abs(measured['upstream_density_kg_m3']/(100000./(287.058*300))-1) <= .02,
              'shock_angle': abs(measured['shock_angle_deg']-reference['shock_angle_deg']) <= POLICY['shock_angle_abs_deg']}
    for key in ('pressure_ratio','density_ratio','downstream_mach'):
        checks[key] = abs(measured[key]/reference[key]-1) <= POLICY[key+'_relative']
    return {'status':'passed' if all(checks.values()) else 'failed', 'checks':checks,
            'measured':measured, 'reference':reference, 'policy':POLICY,
            'iterations':len(history), 'final_density_log10_rms':history[-1]['rms[Rho]'],
            'physical_validation':'not_assessed',
            'scope':'analytical agreement for the pinned inviscid attached-shock case',
            'limitations':['Single mesh; no discretization uncertainty or grid independence.',
                           'No viscous, detached-shock, real-gas or aircraft validation.',
                           'Sampling interval precedes reflected-shock interaction for this pinned geometry.']}


def run_wedge(package, executable, output, *, timeout_seconds=900, threads=2, cancel:threading.Event|None=None, mesh_format="CGNS"):
    if mesh_format not in ("CGNS", "SU2"):
        raise ValueError("Wedge mesh format must be CGNS or SU2.")
    if not math.isfinite(timeout_seconds) or not 0 < timeout_seconds <= 900 or type(threads) is not int or threads not in (1,2):
        raise ValueError('Wedge run budget is at most 900 seconds and two threads.')
    package, executable = Path(package).absolute(), Path(executable).absolute()
    _verify_package(package)
    resolved_output = Path(output).absolute().resolve()
    if resolved_output.is_relative_to(package.resolve()) or package.resolve().is_relative_to(resolved_output):
        raise ValueError('Package and output directories must not overlap.')
    local(executable.parent, executable.name)
    if not executable.is_file(): raise ValueError('Choose an installed SU2_CFD executable.')
    ascii_mesh = None
    if mesh_format == 'SU2':
        from .wedge_ascii import transcribe_pinned_wedge
        ascii_mesh = transcribe_pinned_wedge(package/'mesh_wedge_inv.cgns')
    root = _fresh(output)
    shutil.copytree(package,root/'inputs')
    _verify_package(root/'inputs')
    for name in ('wedge.cfg','mesh_wedge_inv.cgns'):
        shutil.copyfile(root/'inputs'/name,root/name)
    if ascii_mesh is not None:
        from .wedge_ascii import ASCII_FILENAME
        (root/ASCII_FILENAME).write_bytes(ascii_mesh)
        (root/'wedge.cfg').write_text(_runtime_config(mesh_format), encoding='utf-8')
    executable_sha = digest(executable)
    outcome = run_process(command=[str(executable), '--help'],working_directory=root,
        stdout_path=root/'version.stdout',stderr_path=root/'version.stderr',timeout_seconds=min(10,timeout_seconds),cancel=cancel)
    version = (root/'version.stdout').read_text(errors='replace')
    if outcome.status != ExecutionStatus.COMPLETED or 'SU2 v8.5.0' not in version:
        raise ValueError('This workflow has only been exercised with SU2 v8.5.0.')
    if digest(executable) != executable_sha:
        raise ValueError('Solver executable changed during version probe.')
    outcome = run_process(command=[str(executable),'wedge.cfg','-t',str(threads)],working_directory=root,
        stdout_path=root/'solver.stdout',stderr_path=root/'solver.stderr',timeout_seconds=timeout_seconds,cancel=cancel)
    record = {'schema_version':'1.0','status':outcome.status.value,'return_code':outcome.return_code,
              'elapsed_seconds':outcome.elapsed_seconds,'timed_out':outcome.timed_out,
              'threads':threads,'timeout_seconds':timeout_seconds,'executable_sha256':executable_sha,
              'package_receipt_sha256':digest(root/'inputs'/'receipt.json'),
              'version_stdout_sha256':digest(root/'version.stdout')}
    if mesh_format == 'SU2':
        record.update(schema_version='1.1', mesh_format='SU2')
    write_json(root/'execution.json',record)
    _verify_package(package)
    if digest(executable) != executable_sha or digest(package/'receipt.json') != record['package_receipt_sha256']:
        raise ValueError('Solver or source package changed during execution.')
    _verify_runtime_inputs(root, record)
    if outcome.status == ExecutionStatus.COMPLETED:
        try: report = assess_native(root)
        except ValueError as exc: report = {'status':'blocked','reason':str(exc),'physical_validation':'not_assessed'}
    else:
        report = {'status':'blocked','reason':'Native execution did not complete successfully.','physical_validation':'not_assessed'}
    write_json(root/'report.json',report)
    seal(root,'supersonic-wedge-run')
    return report


def replay_wedge(root):
    """Recompute a completed comparison; incomplete execution is never a pass."""
    result = inspect_wedge(root)
    if result['kind'] != 'supersonic-wedge-run' or result['execution']['status'] != ExecutionStatus.COMPLETED.value:
        raise ValueError('Incomplete native run cannot be replayed as a comparison.')
    if result['report']['status'] == 'blocked':
        raise ValueError(result['report']['reason'])
    return result['report']


def inspect_wedge(root):
    """Offline inspection for desktop/CLI/workspace, including sealed failures.

    Integrity and execution state are separate from analytical agreement. A
    blocked run may be retained, but cannot satisfy replay's comparison contract.
    No executable, network access or external source directory is needed.
    """
    root = Path(root).absolute()
    receipt = verify(root)
    kind = receipt['kind']
    if kind == 'supersonic-wedge-package':
        _verify_package(root)
        return {'kind': kind, 'integrity': 'passed', 'status': 'prepared',
                'case': definition(), 'physical_validation': 'not_assessed'}
    if kind != 'supersonic-wedge-run':
        raise ValueError('Expected a sealed supersonic wedge package or run.')
    _verify_package(root/'inputs')
    record = read_json(root/'execution.json')
    _verify_record(root, record)
    _verify_runtime_inputs(root, record)
    if digest(root/'inputs'/'receipt.json') != record.get('package_receipt_sha256'):
        raise ValueError('Native/package identity mismatch.')
    if record['status'] == ExecutionStatus.COMPLETED.value:
        try:
            report = assess_native(root)
        except ValueError as exc:
            report = {'status':'blocked','reason':str(exc),'physical_validation':'not_assessed'}
    else:
        report = {'status':'blocked','reason':'Native execution did not complete successfully.',
                  'physical_validation':'not_assessed'}
    if report != read_json(root/'report.json'):
        raise ValueError('Stored comparison does not reproduce from native fields.')
    return {'kind': kind, 'integrity': 'passed', 'execution': record,
            'report': report, 'status': report['status'], 'physical_validation': 'not_assessed'}


def _verify_completed_record(root, record):
    _verify_record(root, record)
    if record['status'] != ExecutionStatus.COMPLETED.value:
        raise ValueError('Incomplete native run cannot be replayed as a comparison.')


def _verify_record(root, record):
    expected = {'schema_version','status','return_code','elapsed_seconds','timed_out',
                'threads','timeout_seconds','executable_sha256','package_receipt_sha256',
                'version_stdout_sha256'}
    if isinstance(record, dict) and record.get('schema_version') == '1.1':
        expected.add('mesh_format')
        if record.get('mesh_format') != 'SU2':
            raise ValueError('Invalid recorded wedge mesh format.')
    if not isinstance(record,dict) or set(record)!=expected or record['schema_version'] not in ('1.0', '1.1'):
        raise ValueError('Malformed execution record.')
    statuses = {ExecutionStatus.COMPLETED.value, ExecutionStatus.FAILED.value,
                ExecutionStatus.CANCELLED.value, ExecutionStatus.TIMED_OUT.value}
    if (not isinstance(record['status'], str) or record['status'] not in statuses
            or type(record['return_code']) is not int or type(record['timed_out']) is not bool
            or record['timed_out'] != (record['status'] == ExecutionStatus.TIMED_OUT.value)
            or (record['status'] == ExecutionStatus.COMPLETED.value and record['return_code'] != 0)
            or (record['status'] == ExecutionStatus.FAILED.value and record['return_code'] == 0)):
        raise ValueError('Inconsistent native execution outcome.')
    if type(record['threads']) is not int or record['threads'] not in (1,2):
        raise ValueError('Execution thread budget is invalid.')
    for key in ('elapsed_seconds','timeout_seconds'):
        if type(record[key]) not in (float,int) or not math.isfinite(record[key]) or record[key] <= 0:
            raise ValueError('Execution timing is invalid.')
    if record['timeout_seconds'] > 900 or record['elapsed_seconds'] > record['timeout_seconds']+30:
        raise ValueError('Execution timing exceeds the recorded budget.')
    for key in ('executable_sha256','package_receipt_sha256','version_stdout_sha256'):
        if not isinstance(record[key],str) or not re.fullmatch('[0-9a-f]{64}',record[key]):
            raise ValueError('Invalid execution identity digest.')
    path=local(root,'version.stdout')
    if (path.stat().st_size > 65536 or digest(path)!=record['version_stdout_sha256']
            or 'SU2 v8.5.0' not in path.read_text(errors='replace')):
        raise ValueError('Retained solver version identity is invalid.')


def _runtime_config(mesh_format):
    text = config_text()
    if mesh_format == 'SU2':
        text = text.replace('mesh_wedge_inv.cgns', 'mesh_wedge_inv.su2').replace('MESH_FORMAT= CGNS', 'MESH_FORMAT= SU2')
    return text


def _verify_runtime_inputs(root, record):
    from .wedge_ascii import ASCII_FILENAME, ASCII_SHA256, ASCII_BYTES
    mesh_format = record.get('mesh_format', 'CGNS')
    if (root/'wedge.cfg').read_text() != _runtime_config(mesh_format) or digest(root/'mesh_wedge_inv.cgns') != MESH_SHA256:
        raise ValueError('Native run changed its input files or native/package identity.')
    if mesh_format == 'SU2':
        path = local(root, ASCII_FILENAME)
        if path.stat().st_size != ASCII_BYTES or digest(path) != ASCII_SHA256:
            raise ValueError('Native ASCII mesh differs from the pinned transcription.')
    elif (root/ASCII_FILENAME).exists():
        raise ValueError('Unrecorded native ASCII mesh.')
