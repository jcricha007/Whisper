"""Replayable SI pressure exchange for steady, dimensional Euler runs.

The fluid volume determines orientation; exported triangles point OUT of the
solid and into the fluid. Positive (absolute - reference) pressure acts inward.
This is pressure-only screening, not viscous traction or thermal coupling.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from .capacity import MAX_MESH_BYTES, MAX_NODES, MAX_CELLS

from .models import ConvergenceCriteria, ExecutionRecord, RunManifest
from .adapters.su2 import read_su2_config
from .su2_results import assess_su2_run
from .captured_project_setup import _read, _no_link_path

MAX_BYTES = MAX_MESH_BYTES
CELL_FACES = {
    10: ((0,1,2),(0,1,3),(1,2,3),(0,2,3)),
    12: ((0,1,2,3),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)),
    13: ((0,1,2),(3,4,5),(0,1,4,3),(1,2,5,4),(2,0,3,5)),
    14: ((0,1,2,3),(0,1,4),(1,2,4),(2,3,4),(3,0,4)),
}
CELL_SIZE = {10:4, 12:8, 13:6, 14:5}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def native_pressure_scale(config, freestream_pressure_pa):
    """SU2 8.5 native primitive/conservative output uses the solver's scaling.

For FREESTREAM_PRESS_EQ_ONE, p_ref=p_inf and rho_ref=rho_inf; the
ideal-gas expression formed from native conservative fields therefore returns
p/p_ref. Coordinates remain metres (SU2 length reference is one).
    """
    mode = config.get('REF_DIMENSIONALIZATION')
    if mode == 'DIMENSIONAL': return 1.
    if mode != 'FREESTREAM_PRESS_EQ_ONE':
        raise ValueError('Unsupported native pressure dimensionalization.')
    value = float(config.get('FREESTREAM_PRESSURE', 'nan'))
    if (not np.isfinite(value) or value <= 0 or not np.isclose(value, freestream_pressure_pa, rtol=1e-10, atol=0)
            or config.get('INIT_OPTION') != 'TD_CONDITIONS'
            or config.get('FLUID_MODEL') not in {'IDEAL_GAS', 'STANDARD_AIR'}):
        raise ValueError('Nondimensional pressure requires a bound ideal-gas freestream pressure.')
    return value


def read_surface(mesh_bytes, marker, *, checkpoint=lambda: None):
    """Return global IDs, points and solid-outward triangles from a linear SU2 mesh."""
    lines = iter(line.split('%', 1)[0].strip() for line in io.TextIOWrapper(io.BytesIO(mesh_bytes), encoding='utf-8-sig')
                 if line.split('%', 1)[0].strip())
    def field(name):
        key, value = next(lines).split('=', 1)
        if key.strip() != name:
            raise ValueError('Expected SU2 ' + name)
        return value.strip()
    if field('NDIME') != '3':
        raise ValueError('Pressure transfer requires a three-dimensional mesh.')
    count = int(field('NELEM'))
    if not 1 <= count <= MAX_CELLS:
        raise ValueError('Pressure exchange supports at most 250000000 volume cells.')
    cells = []
    for index in range(count):
        if index % 1024 == 0: checkpoint()
        row = list(map(int, next(lines).split()))
        if row[0] not in CELL_SIZE or len(row) not in (CELL_SIZE[row[0]]+1, CELL_SIZE[row[0]]+2):
            raise ValueError('Unsupported linear SU2 cell.')
        cells.append((row[0], row[1:1+CELL_SIZE[row[0]]]))
    count = int(field('NPOIN'))
    if not 4 <= count <= MAX_NODES:
        raise ValueError('Pressure exchange supports at most 50000000 volume points.')
    points = []
    for i in range(count):
        if i % 1024 == 0: checkpoint()
        row = next(lines).split()
        if len(row) not in (3,4) or (len(row) == 4 and int(row[3]) != i):
            raise ValueError('Sequential zero-based SU2 point IDs required.')
        points.append(list(map(float, row[:3])))
    x = np.asarray(points)
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite mesh coordinates.')
    boundaries = {}; seen = set()
    marker_count = int(field('NMARK'))
    if not 1 <= marker_count <= 1000:
        raise ValueError('Invalid marker count.')
    for _ in range(marker_count):
        checkpoint()
        name = field('MARKER_TAG')
        if name in boundaries:
            raise ValueError('Duplicate marker.')
        faces = []
        count = int(field('MARKER_ELEMS'))
        if not 1 <= count <= 400000:
            raise ValueError('Invalid boundary face count.')
        for _ in range(count):
            row = list(map(int, next(lines).split()))
            if row[0] not in (5,9) or len(row) != (4 if row[0] == 5 else 5):
                raise ValueError('Only triangular and planar quadrilateral boundaries supported.')
            face = row[1:]; key = tuple(sorted(face))
            if key in seen or len(set(face)) != len(face):
                raise ValueError('Duplicate or degenerate boundary face.')
            seen.add(key); faces.append(face)
        boundaries[name] = faces
    if list(lines):
        raise ValueError('Unexpected trailing mesh sections.')
    if marker not in boundaries:
        raise ValueError('Selected pressure marker is absent.')
    # Retain owners only for the requested marker. Building a Python entry for
    # every volume face made full-aircraft extraction unnecessarily expensive.
    wanted = {tuple(sorted(face)) for face in boundaries[marker]}
    owners = {}
    for index, (kind, cell) in enumerate(cells):
        if index % 1024 == 0: checkpoint()
        if min(cell) < 0 or max(cell) >= len(x) or len(set(cell)) != len(cell):
            raise ValueError('Invalid volume cell IDs.')
        for face in CELL_FACES[kind]:
            key = tuple(sorted(cell[i] for i in face))
            if key in wanted:
                owners.setdefault(key, []).append(np.mean(x[cell], axis=0))
    triangles = []
    for face in boundaries[marker]:
        adjacent = owners.get(tuple(sorted(face)), [])
        if len(adjacent) != 1:
            raise ValueError('Interface must be an exterior face with one fluid owner.')
        for tri in ([face] if len(face) == 3 else [face[:3], [face[0],face[2],face[3]]]):
            a,b,c = x[tri]; normal = np.cross(b-a,c-a); size = np.linalg.norm(normal)
            if size <= 1e-14 or abs(np.dot(normal, adjacent[0]-a)) < size*1e-12:
                raise ValueError('Degenerate interface face or ambiguous fluid side.')
            if len(face) == 4 and abs(np.dot(normal,x[face[3]]-a)) > size*1e-10:
                raise ValueError('Warped quadrilateral interface is unsupported.')
            if np.dot(normal,adjacent[0]-a) < 0:
                tri = [tri[0],tri[2],tri[1]]
            triangles.append(tri)
    ids = sorted({i for tri in triangles for i in tri}); local = {n:i for i,n in enumerate(ids)}
    return ids, x[ids], [[local[n] for n in tri] for tri in triangles]


def pressure_from_run(directory, marker, reference_pressure_pa, criteria=None, *, allow_initially_converged=False, checkpoint=lambda: None):
    checkpoint()
    root = Path(directory)
    if not np.isfinite(reference_pressure_pa) or reference_pressure_pa < 0:
        raise ValueError('Choose an explicit finite nonnegative opposing/reference pressure in Pa.')
    if (root/'whisper-evidence.json').is_file():
        if allow_initially_converged or criteria not in (None, ConvergenceCriteria()):
            raise ValueError('Slipstream requires its own fixed numerical review.')
        from .slipstream.pressure import pressure_from_slipstream
        return pressure_from_slipstream(root, marker, reference_pressure_pa, checkpoint)
    criteria = criteria or ConvergenceCriteria()
    capsule = (root/'receipt.json').is_file() and (root/'admission.json').is_file()
    if capsule and (root/'execution.json').exists():
        raise ValueError('Ambiguous pressure source contains both execution formats.')
    context = None
    if capsule:
        from .capsule_pressure import source_context
        context = source_context(root, criteria, checkpoint=checkpoint)
        failed = context['failed']
    else:
        assessment = assess_su2_run(root, criteria)
        failed = [g.name for g in assessment.quality_gates if not g.passed]
    checkpoint()
    if type(allow_initially_converged) is not bool:
        raise ValueError('Initial convergence policy must be boolean.')
    if allow_initially_converged and 'density_residual_drop' in failed:
        # Explicit uniform-flow policy: every recorded equation residual must
        # already meet the absolute criterion. No relaxed residual threshold.
        history = csv.DictReader(io.StringIO(_read(root/'native_case/history.csv',8*1024**2).decode('utf-8-sig')),skipinitialspace=True)
        residuals = [float(v) for row in history for k,v in row.items() if k and k.strip().lower().startswith('rms[')]
        if residuals and all(np.isfinite(v) and v <= criteria.max_final_density_residual for v in residuals):
            failed.remove('density_residual_drop')
    if failed:
        raise ValueError('CFD load release blocked by quality gates: ' + ', '.join(failed))
    config = read_su2_config(root/'inputs/case.cfg')
    if context:
        pressure_scale = native_pressure_scale(config, float(config['FREESTREAM_PRESSURE']))
        boundary_names = [name for name, role in context['roles'].items() if role == 'wall']
        output_names = context['names']
        source_binding = dict(source_kind='windows_capsule',
            source_capsule_receipt_sha256=context['receipt_sha256'], source_run_id=context['receipt_sha256'])
    else:
        execution = ExecutionRecord.model_validate_json(_read(root/'execution.json', 2*1024**2))
        manifest = RunManifest.model_validate_json(_read(root/'manifest.json', 2*1024**2))
        if (execution.schema_version != '1.2' or execution.input_snapshot_directory != 'inputs'
            or execution.config_path != 'case.cfg' or config.get('MESH_FILENAME') != 'mesh.su2'
            or config.get('SOLVER') != 'EULER' or config.get('TIME_DOMAIN','NO') != 'NO'
            or config.get('SYSTEM_MEASUREMENTS') != 'SI'
            or config.get('REF_DIMENSIONALIZATION') not in {'DIMENSIONAL', 'FREESTREAM_PRESS_EQ_ONE'}):
            raise ValueError('Use a canonical steady SI Euler run with supported pressure scaling; viscous traction is not implemented.')
        pressure_scale = native_pressure_scale(config, manifest.case.atmosphere.pressure_pa)
        if manifest.case.geometry.length_unit != 'm' or manifest.case.geometry.coordinates.model_dump(mode='json') != {'forward':'-x','up':'+z'}:
            raise ValueError('Explicit metre coordinates (+x aft, +y right, +z up) required.')
        boundary_names = manifest.case.geometry.boundary_names
        output_names = {a.path for a in execution.output_artifacts}
        source_binding = dict(source_execution_sha256=digest(_read(root/'execution.json',2*1024**2)), source_run_id=execution.run_id)
    if marker not in boundary_names or marker not in config.get('MARKER_EULER','').replace('(','').replace(')','').replace(' ','').split(','):
        raise ValueError('Select a declared Euler wall marker.')
    name = 'native_case/surface_flow.csv'
    if config.get('SURFACE_FILENAME') != 'surface_flow' or name not in output_names:
        raise ValueError('Captured native surface_flow.csv is required.')
    ids, points, triangles = read_surface(_read(root/'inputs/mesh.su2',MAX_BYTES), marker, checkpoint=checkpoint)
    raw = _read(root/name,MAX_BYTES)
    reader = csv.DictReader(io.StringIO(raw.decode('utf-8-sig')), skipinitialspace=True)
    def key(s): return ''.join(c.lower() for c in s if c.isalnum())
    columns = {key(k):k for k in reader.fieldnames or []}
    if len(columns) != len(reader.fieldnames or []):
        raise ValueError('Ambiguous duplicate surface CSV columns.')
    id_column = next((columns[k] for k in ('globalindex','pointid','point') if k in columns), None)
    conserved = {'density','momentumx','momentumy','momentumz','energy'}
    direct = 'pressure' in columns
    if not id_column or not {'x','y','z'} <= columns.keys() or (not direct and not conserved <= columns.keys()):
        raise ValueError('Surface CSV requires point IDs, coordinates and Pressure or complete ideal-gas conservative state; Cp is not accepted.')
    gamma = float(config.get('GAMMA_VALUE','1.4'))
    if not direct and (config.get('FLUID_MODEL') not in {'IDEAL_GAS','STANDARD_AIR'} or not np.isfinite(gamma) or gamma <= 1):
        raise ValueError('Conservative-state pressure requires a constant-gamma ideal gas.')
    values = {}
    for row_number, row in enumerate(reader):
        if row_number % 1024 == 0: checkpoint()
        if row_number >= 400000 or len(values) > 200000:
            raise ValueError('Surface CSV point budget exceeded.')
        if None in row or any(value is None for value in row.values()):
            raise ValueError('Malformed surface CSV row.')
        n = int(row[id_column])
        if direct:
            pressure = float(row[columns['pressure']])
        else:
            rho = float(row[columns['density']])
            momentum = np.asarray([float(row[columns[k]]) for k in ('momentumx','momentumy','momentumz')])
            energy = float(row[columns['energy']])
            if rho <= 0: raise ValueError('Nonpositive density in conservative surface state.')
            pressure = (gamma-1)*(energy-float(momentum@momentum)/(2*rho))
        record = (*[float(row[columns[k]]) for k in ('x','y','z')],pressure*pressure_scale)
        if not np.isfinite(record).all() or (n in values and values[n] != record):
            raise ValueError('Nonfinite or contradictory surface data.')
        values[n] = record
    if not set(ids) <= values.keys():
        raise ValueError('Selected marker is missing pressure samples.')
    rows = np.asarray([values[i] for i in ids])
    if not np.allclose(points, rows[:,:3], rtol=1e-7, atol=1e-10):
        raise ValueError('Surface CSV and captured mesh coordinates disagree.')
    if np.any(rows[:,3] <= 0):
        raise ValueError('Absolute pressure must be positive.')
    packet = dict(format='whisper-pressure-surface', schema_version=1, units='SI',
        frame='+x aft, +y right, +z up', normal_convention='solid_outward',
        marker=marker, reference_pressure_pa=float(reference_pressure_pa), global_point_ids=ids,
        points_m=points.tolist(), triangles=triangles, absolute_pressure_pa=rows[:,3].tolist(),
        **source_binding, criteria=criteria.model_dump(mode='json'),
        allow_initially_converged=allow_initially_converged,
        pressure_source='native Pressure' if direct else 'ideal gas: (gamma-1)*(rhoE-|rhoU|^2/(2*rho))',
        scope='steady Euler pressure only; no shear, heat transfer or physical validation')
    if config.get('REF_DIMENSIONALIZATION') != 'DIMENSIONAL':
        packet['native_pressure_scale_pa'] = pressure_scale
        packet['native_dimensionalization'] = config['REF_DIMENSIONALIZATION']
    return packet


def export_pressure(run, output, *, marker, reference_pressure_pa, criteria=None, allow_initially_converged=False, checkpoint=lambda: None):
    """Capture the recorded run, replay it, then atomically publish a fresh bundle."""
    checkpoint()
    run, output = Path(run).absolute(), Path(output).absolute()
    _no_link_path(run); _no_link_path(output.parent)
    if output.exists() or output.is_relative_to(run):
        raise ValueError('Choose a new output folder outside the run.')
    if (run/'admission.json').is_file() and not (run/'execution.json').is_file() and not (run/'receipt.json').is_file():
        raise ValueError('Run is not a finalized pressure source. Wait for owned execution and cleanup to finish; interrupted evidence cannot release loads.')
    slipstream = (run/'whisper-evidence.json').is_file()
    if slipstream and any((run/name).exists() for name in ('receipt.json', 'execution.json', 'admission.json')):
        raise ValueError('Ambiguous CFD evidence.')
    if slipstream or ((run/'receipt.json').is_file() and (run/'admission.json').is_file()):
        if slipstream:
            from .slipstream.pressure import capture as capture_job_snapshot
        else:
            from .bounded_run_evidence import capture_job_snapshot
        stage = Path(tempfile.mkdtemp(prefix='.pressure-', dir=output.parent))
        try:
            source = stage/'source'; source.mkdir()
            capture_job_snapshot(run, source, checkpoint)
            packet = pressure_from_run(source, marker, reference_pressure_pa, criteria,
                allow_initially_converged=allow_initially_converged, checkpoint=checkpoint)
            (stage/'pressure.json').write_bytes(canonical(packet))
            inspect_pressure(stage, checkpoint=checkpoint)
            checkpoint(); stage.rename(output)
            return packet
        finally:
            if stage.exists(): shutil.rmtree(stage)
    execution_raw = _read(run/'execution.json', 2*1024**2)
    execution = ExecutionRecord.model_validate_json(execution_raw)
    names = {a.path for a in execution.output_artifacts} | {'execution.json'}
    if len(names) > 256:
        raise ValueError('Run inventory exceeds 256 files.')
    stage = Path(tempfile.mkdtemp(prefix='.pressure-',dir=output.parent))
    try:
        source = stage/'source'; source.mkdir(); total = 0
        for name in sorted(names):
            checkpoint()
            relative = Path(name)
            if relative.is_absolute() or '..' in relative.parts or '\\' in name or relative.as_posix() != name:
                raise ValueError('Unsafe recorded file path.')
            raw = _read(run/relative,MAX_BYTES); total += len(raw)
            if total > MAX_BYTES:
                raise ValueError('Pressure exchange exceeds 512 MiB.')
            target = source/relative; target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes(raw)
        if (source/'execution.json').read_bytes() != execution_raw:
            raise ValueError('Execution record changed during capture.')
        packet = pressure_from_run(source,marker,reference_pressure_pa,criteria,allow_initially_converged=allow_initially_converged,checkpoint=checkpoint)
        (stage/'pressure.json').write_bytes(canonical(packet))
        inspect_pressure(stage,checkpoint=checkpoint)
        checkpoint()
        stage.rename(output)
        return packet
    finally:
        if stage.exists(): shutil.rmtree(stage)


def inspect_pressure(directory, expected_sha256=None, *, checkpoint=lambda: None):
    checkpoint()
    root = Path(directory); _no_link_path(root)
    if {p.name for p in root.iterdir()} != {'source','pressure.json'}:
        raise ValueError('Unexpected pressure bundle members.')
    raw = _read(root/'pressure.json',64*1024**2)
    if expected_sha256 is not None and digest(raw) != expected_sha256:
        raise ValueError('Pinned pressure packet changed.')
    packet = json.loads(raw)
    # Bound the snapshot before the upstream recursive replay reads anything.
    total = 0; count = 0; names = set(); entries = 0
    for path in (root/'source').rglob('*'):
        checkpoint()
        entries += 1
        _no_link_path(path)
        if path.is_file():
            count += 1; total += path.stat().st_size
            names.add(path.relative_to(root/'source').as_posix())
        if entries > 512 or count > 256 or total > MAX_BYTES:
            raise ValueError('Captured pressure source exceeds its budget.')
    if packet.get('source_kind') == 'slipstream':
        from .slipstream.pressure import inventory, LIMIT
        if total > LIMIT:
            raise ValueError('Captured Slipstream source exceeds 512 MiB.')
        expected_names = inventory(root/'source')
    elif packet.get('source_kind') == 'windows_capsule':
        receipt = json.loads(_read(root/'source/receipt.json', 1024*1024))
        expected_names = set(receipt.get('evidence_sha256') or {}) | {'receipt.json'}
    else:
        execution = ExecutionRecord.model_validate_json(_read(root/'source/execution.json',2*1024**2))
        expected_names = {a.path for a in execution.output_artifacts} | {'execution.json'}
    if names != expected_names:
        raise ValueError('Captured pressure source inventory mismatch.')
    replay = pressure_from_run(root/'source',packet['marker'],packet['reference_pressure_pa'],
                               ConvergenceCriteria.model_validate(packet['criteria']),allow_initially_converged=packet['allow_initially_converged'],checkpoint=checkpoint)
    if canonical(packet) != canonical(replay):
        raise ValueError('Pressure packet does not replay from its captured CFD source.')
    return replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path); parser.add_argument('output',type=Path)
    parser.add_argument('--marker',required=True)
    parser.add_argument('--reference-pressure-pa',type=float,required=True)
    parser.add_argument('--criteria',type=Path,help='Explicit numerical acceptance criteria JSON')
    parser.add_argument('--allow-initially-converged',action='store_true',help='Accept residual-drop gate only when every recorded equation residual already meets the absolute threshold')
    args = parser.parse_args()
    criteria = ConvergenceCriteria.model_validate_json(args.criteria.read_text()) if args.criteria else None
    packet = export_pressure(args.run,args.output,marker=args.marker,reference_pressure_pa=args.reference_pressure_pa,criteria=criteria,allow_initially_converged=args.allow_initially_converged)
    print(json.dumps({'directory':str(args.output),'points':len(packet['points_m']),'marker':packet['marker']}))


if __name__ == '__main__': main()
