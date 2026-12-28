"""Experimental native OpenCFD surface-to-layer mesh workflow; never solves.

Uses Gmsh only to tessellate STEP, then the pinned Slipstream dictionaries and
external snappyHexMesh for volume/layer generation. No custom extrusion.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

from whisper.slipstream import backend
from whisper.slipstream.layer_evidence import ensure_layer_fields, read_layer_coverage

TOOLS = ('surfaceFeatureExtract', 'blockMesh', 'snappyHexMesh', 'checkMesh')


@dataclass(frozen=True)
class LayerMeshSettings:
    unit: str = 'm'
    count: int = 3
    first_layer_m: float = .005
    expansion: float = 1.2
    surface_level: int = 2
    refinement: str = 'adaptive'
    uniform_cells_per_body_length: int = 10
    max_cells: int = 2_000_000
    timeout_seconds: float = 1800

    def validate(self):
        if self.unit not in ('m', 'cm', 'mm', 'in'):
            raise ValueError('Choose explicit source units: m, cm, mm, or in.')
        if type(self.count) is not int or not 1 <= self.count <= 20:
            raise ValueError('Layer count must be an integer from 1 to 20.')
        if type(self.surface_level) is not int or not 1 <= self.surface_level <= 6:
            raise ValueError('Surface refinement level must be from 1 to 6.')
        if self.refinement not in ('adaptive', 'uniform'):
            raise ValueError('Choose adaptive or uniform refinement.')
        if type(self.uniform_cells_per_body_length) is not int or self.uniform_cells_per_body_length < 4:
            raise ValueError('Uniform cells per body length must be an integer of at least 4.')
        if type(self.max_cells) is not int or not 1 <= self.max_cells <= 2_147_483_647:
            raise ValueError('Mesh cell budget must be a positive integer within the portable 32-bit OpenFOAM label range.')
        for name, lo, hi in (('first_layer_m', 1e-8, 1), ('expansion', 1, 2), ('timeout_seconds', 1, 86400)):
            value = getattr(self, name)
            if not math.isfinite(value) or not lo <= value <= hi:
                raise ValueError(f'{name} must be finite and between {lo} and {hi}.')


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def probe_runtime():
    if not sys.platform.startswith('linux'):
        raise ValueError('Experimental layer generation currently runs in a native Linux OpenCFD environment. Windows/WSL workbench launching is not yet qualified.')
    identity = {}
    for tool in TOOLS:
        executable = shutil.which(tool)
        if not executable:
            raise ValueError(f'{tool} is missing. Start WHISPER from a configured OpenCFD environment.')
        result = subprocess.run([executable, '-help'], capture_output=True, text=True, timeout=20)
        help_text = result.stdout + result.stderr
        version = re.search(r'Using:\s+OpenFOAM[^\n]*\((\d{4})\)', help_text)
        if result.returncode or not version or version[1] not in ('1912', '2606') or 'www.openfoam.com' not in help_text:
            raise ValueError('Mesh-only runtime requires OpenCFD v1912 or v2606; solver admission is separate.')
        identity[tool] = {'path': executable, 'sha256': _sha(executable), 'version': version[1], 'help': help_text}
    if len({x['version'] for x in identity.values()}) != 1:
        raise ValueError('Meshing utilities come from different OpenCFD versions.')
    return identity


def _surface(source, output, settings):
    import numpy as np
    import trimesh
    path = source
    if source.suffix.lower() in ('.step', '.stp'):
        import gmsh
        gmsh.initialize(interruptible=False)
        try:
            gmsh.option.setNumber('General.Terminal', 0)
            gmsh.model.occ.importShapes(str(source))
            gmsh.model.occ.synchronize()
            if len(gmsh.model.getEntities(3)) != 1:
                raise ValueError('Initial STEP layer generation requires one closed solid.')
            bounds = gmsh.model.getBoundingBox(-1, -1)
            length = max(bounds[i + 3] - bounds[i] for i in range(3))
            gmsh.option.setNumber('Mesh.MeshSizeMax', length / 40)
            gmsh.option.setNumber('Mesh.MeshSizeMin', length / 100)
            gmsh.model.mesh.generate(2)
            path = output.parent / 'tessellated.stl'
            gmsh.write(str(path))
        finally:
            gmsh.finalize()
    mesh = trimesh.load(path, file_type='stl', force='mesh')
    if (mesh.is_empty or not np.isfinite(mesh.vertices).all() or not mesh.is_watertight
            or not mesh.is_winding_consistent or len(mesh.split()) != 1 or mesh.volume <= 0):
        raise ValueError('Require one closed, consistently oriented surface with positive volume; repair the source before meshing.')
    mesh.apply_scale({'m': 1, 'cm': .01, 'mm': .001, 'in': .0254}[settings.unit])
    if min(mesh.extents) <= 0 or settings.first_layer_m * sum(settings.expansion**i for i in range(settings.count)) > min(mesh.extents) / 2:
        raise ValueError('Requested layer stack exceeds half the smallest body extent. Check source units and thickness.')
    mesh.export(output, file_type='stl')
    return {'bbox_m': mesh.bounds.tolist(), 'frontal_area_m2': float(mesh.extents[1] * mesh.extents[2]),
            'triangles': len(mesh.faces), 'centroid': mesh.bounds.mean(axis=0).tolist(),
            'frame': 'Source coordinates scaled to metres; no rotation or centring.'}


def _run(command, log, cancel, deadline):
    if cancel.is_set():
        raise InterruptedError('Layer generation cancelled; native logs retained.')
    if time.monotonic() >= deadline:
        raise TimeoutError('Layer generation exceeded its time limit; native logs retained.')
    started = time.monotonic()
    with log.open('wb') as stream:
        proc = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while proc.poll() is None:
                if cancel.is_set():
                    raise InterruptedError('Layer generation cancelled; native logs retained.')
                if time.monotonic() >= deadline:
                    raise TimeoutError('Layer generation exceeded its time limit; native logs retained.')
                cancel.wait(.1)
            if proc.returncode:
                raise RuntimeError(f'{Path(command[0]).name} exited {proc.returncode}; inspect {log.name}.')
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            proc.wait()
    return {'command': command, 'return_code': proc.returncode, 'elapsed_seconds': time.monotonic() - started,
            'log': log.name, 'log_sha256': _sha(log)}


def _quality(text):
    def number(pattern):
        match = re.search(pattern, text)
        return float(match[1].rstrip('.')) if match else None
    return {'mesh_ok': 'Mesh OK.' in text and not re.search(r'Failed\s+\d+\s+mesh checks', text),
            'diagnostics': [line.strip() for line in text.splitlines() if '***' in line or re.search(r'Failed\s+\d+\s+mesh checks', line)],
            'cells': number(r'cells:\s*(\d+)'), 'regions': number(r'Number of regions:\s*(\d+)'),
            'min_volume_m3': number(r'Min volume\s*=\s*([\deE+.-]+)'),
            'max_non_orthogonality': number(r'Mesh non-orthogonality Max:\s*([\deE+.-]+)'),
            'max_skewness': number(r'Max skewness\s*=\s*([\deE+.-]+)')}


def _mesh_parameters(model, settings):
    foam = backend('foamcase')
    params = foam.compute_params(model, {'quality': 'coarse', 'wind_speed': 1, 'layers': {'count': settings.count}})
    level = settings.surface_level if settings.refinement == 'adaptive' else 0
    params.update(surfMin=str(level), surfMax=str(level), featLevel=str(level),
        maxGlobalCells=str(settings.max_cells), layerEntries=foam.layer_entries({'model': settings.count}),
        layerThickness=f'    relativeSizes false;\n    firstLayerThickness {settings.first_layer_m:.12g};\n    expansionRatio {settings.expansion:.12g};\n    minThickness {settings.first_layer_m * .1:.12g};')
    if settings.refinement == 'uniform':
        body_length = model['bbox_m'][1][0] - model['bbox_m'][0][0]
        cell = body_length / settings.uniform_cells_per_body_length
        counts = [max(1, math.ceil((float(params['d' + axis + '1']) - float(params['d' + axis + '0'])) / cell)) for axis in 'xyz']
        params.update(dict(zip(('nx', 'ny', 'nz'), map(str, counts))))
        params['base_cell'] = cell
    params['background_cells'] = math.prod(int(params['n' + axis]) for axis in 'xyz')
    if params['background_cells'] > settings.max_cells:
        raise ValueError(f'Predicted background ({params["background_cells"]:,} cells) exceeds the configured budget ({settings.max_cells:,}). Raise the budget or reduce resolution.')
    return params


def _configure_mesh_dictionary(case, settings):
    dictionary = Path(case) / 'system/snappyHexMeshDict'
    text, count = re.subn(r'maxLocalCells\s+\d+\s*;', f'maxLocalCells {settings.max_cells};', dictionary.read_text())
    if count != 1:
        raise ValueError('Pinned template local cell budget could not be configured.')
    if settings.refinement == 'uniform':
        text, count = re.subn(r'levels\s*\(\(1E15 2\)\);', 'levels ((1E15 0));', text)
        if count != 1:
            raise ValueError('Pinned template refinement box could not be disabled for uniform mode.')
    dictionary.write_text(text)


def generate_layer_mesh(source, destination, settings=LayerMeshSettings(), *, cancel=None, progress=None):
    """Create a new owned folder. Failed geometry/checks remain reviewable."""
    settings.validate()
    source, destination = Path(source).resolve(), Path(destination).absolute()
    if source.suffix.lower() not in ('.stl', '.step', '.stp') or not source.is_file():
        raise ValueError('Choose an existing STL or STEP source.')
    if any(c.isspace() for c in str(destination)):
        raise ValueError('OpenFOAM output paths must not contain whitespace.')
    if destination.exists() or destination.is_symlink():
        raise ValueError('Choose a new output folder; existing files are never replaced.')
    runtime = probe_runtime()
    cancel = cancel or threading.Event()
    progress = progress or (lambda message: None)
    deadline = time.monotonic() + settings.timeout_seconds
    destination.mkdir(parents=True, exist_ok=False)
    report = {'format': 'whisper-layer-generation', 'schema_version': '1.0', 'status': 'preparing',
              'settings': asdict(settings), 'runtime': runtime, 'stages': [], 'physical_validation': 'not_assessed',
              'y_plus': {'status': 'not_assessed', 'reason': 'Mesh only; no flow solution or wall shear.'},
              'source_sha256': _sha(source), 'source_name': source.name,
              'limitations': ['Experimental mesh-only workflow; no solver admission.', 'Single closed external body; not an internal-flow or multi-body mesher.',
                             'Face-count coverage is not area-weighted coverage or first-cell-height validation.']}
    case = destination / 'case'
    try:
        captured = destination / ('source' + source.suffix.lower())
        shutil.copyfile(source, captured)
        if _sha(captured) != report['source_sha256'] or _sha(source) != report['source_sha256']:
            raise ValueError('Source changed during capture.')
        progress('Preparing closed surface')
        surface = destination / 'model.stl'
        request = destination / 'surface-request.json'
        request.write_text(json.dumps({'source': str(captured), 'output': str(surface), 'settings': asdict(settings)}))
        report['stages'].append(_run([sys.executable, '-m', __name__, '--surface', str(request)],
            destination / 'log.surfacePreparation', cancel, deadline))
        model = json.loads((destination / 'surface-info.json').read_text())
        report['model'] = model
        foam = backend('foamcase')
        params = _mesh_parameters(model, settings)
        report['background'] = {'refinement': settings.refinement, 'counts': [int(params['n' + axis]) for axis in 'xyz'],
            'cell_count': params['background_cells'], 'configured_budget': settings.max_cells,
            'nominal_cell_size_m': params['base_cell'], 'surface_refinement_level': int(params['surfMax'])}
        foam.generate_case(case, params)
        _configure_mesh_dictionary(case, settings)
        (case / 'constant/triSurface').mkdir(parents=True)
        shutil.copyfile(surface, case / 'constant/triSurface/model.stl')
        control = case / 'system/controlDict'
        control.write_text(re.sub(r'\bwriteFormat\s+binary\s*;', 'writeFormat ascii;', control.read_text()))
        ensure_layer_fields(case)
        report['input_files'] = {p.relative_to(case).as_posix(): _sha(p) for p in case.rglob('*') if p.is_file()}
        for tool, args in (('surfaceFeatureExtract', []), ('blockMesh', []), ('snappyHexMesh', ['-overwrite']),
                           ('checkMesh', ['-allTopology', '-allGeometry'])):
            if cancel.is_set():
                raise InterruptedError('Layer generation cancelled.')
            progress('Running ' + tool)
            report['status'] = tool
            command = [runtime[tool]['path'], '-case', str(case), *args]
            report['stages'].append(_run(command, case / ('log.' + tool), cancel, deadline))
        report['layers'] = read_layer_coverage(case)
        report['mesh_quality'] = _quality((case / 'log.checkMesh').read_text(errors='replace'))
        quality = report['mesh_quality']
        model_layers = report['layers'].get('model', {})
        report['runtime_unchanged'] = all(_sha(row['path']) == row['sha256'] for row in runtime.values())
        report['mesh_checks_passed'] = bool(quality['mesh_ok'] and quality['regions'] == 1
            and quality['min_volume_m3'] is not None and quality['min_volume_m3'] > 0
            and quality['max_non_orthogonality'] is not None and quality['max_non_orthogonality'] <= 65
            and quality['max_skewness'] is not None and quality['max_skewness'] <= 4 and report['runtime_unchanged']
            and model_layers.get('histogram', {}).get(str(settings.count), 0) == model_layers.get('faces', -1))
        report['status'] = 'mesh_checks_passed' if report['mesh_checks_passed'] else 'generated_checks_failed'
        (case / 'mesh.foam').touch(exist_ok=False)
    except Exception as exc:
        report.update(status='cancelled' if isinstance(exc, InterruptedError) else 'failed', error=str(exc))
        raise
    finally:
        report['files'] = {p.relative_to(destination).as_posix(): _sha(p) for p in destination.rglob('*') if p.is_file()}
        (destination / 'layer-generation.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--surface', type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.surface.read_text())
    settings = LayerMeshSettings(**spec['settings'])
    settings.validate()
    model = _surface(Path(spec['source']), Path(spec['output']), settings)
    (args.surface.parent / 'surface-info.json').write_text(json.dumps(model, allow_nan=False))
