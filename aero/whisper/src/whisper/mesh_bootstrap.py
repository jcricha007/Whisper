"""Fixed isolated owned-mesh child. Rendered with one embedded gate digest.

No public CLI, arbitrary module loading, site processing or caller-selected paths.
The CPython installation and OS loader are explicit trusted platform boundaries.
"""
import sys
import os
import json
import hashlib
from pathlib import Path

GATE_SHA256 = '__OWNED_MESH_GATE_SHA256__'


def _digest(path, limit=256 * 1024**2):
    if path.stat().st_size > limit: raise ValueError('Bootstrap input size exceeded')
    h = hashlib.sha256(); size = 0
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            size += len(block)
            if size > limit: raise ValueError('Bootstrap input size exceeded')
            h.update(block)
    return h.hexdigest()


def _record(path, limit):
    if path.stat().st_size > limit: raise ValueError('Bootstrap metadata limit exceeded')
    with path.open('rb') as stream: raw = stream.read(limit + 1)
    if len(raw) > limit: raise ValueError('Bootstrap metadata limit exceeded')
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result: raise ValueError('Duplicate bootstrap metadata key')
            result[key] = value
        return result
    def constant(value): raise ValueError('Nonfinite bootstrap metadata')
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def _admit_gmsh(roots):
    """Guard the reviewed wrapper's first CDLL call; forbid library fallback.

    Restore ctypes before that load/NumPy initialization. The wrapper's copied
    local CDLL symbol remains the guarded callable, not a global monkeypatch.
    """
    import ctypes
    import ctypes.util
    import importlib
    expected = Path(roots['gmsh_dll'])
    real_loader, real_find = ctypes.CDLL, ctypes.util.find_library
    seen = []
    def no_fallback(*args, **kwargs):
        raise ValueError('Gmsh fallback library discovery is unsupported')
    def exact_loader(name, *args, **kwargs):
        if type(name) is not str or Path(name).absolute() != expected:
            raise ValueError('Gmsh selected an unadmitted native library')
        seen.append(name)
        ctypes.CDLL, ctypes.util.find_library = real_loader, real_find
        return real_loader(name, *args, **kwargs)
    try:
        ctypes.CDLL, ctypes.util.find_library = exact_loader, no_fallback
        module = importlib.import_module('gmsh')
        if len(seen) != 1 or Path(module.__file__).absolute() != Path(roots['site']) / 'gmsh.py':
            raise ValueError('Gmsh did not load the captured wrapper/library')
        numpy = importlib.import_module('numpy')
        if getattr(module, '__version__', None) != '4.15.2' or getattr(numpy, '__version__', None) != '2.3.5' or Path(numpy.__file__).absolute() != Path(roots['site']) / 'numpy' / '__init__.py':
            raise ValueError('Captured Gmsh/NumPy runtime identity differs')
        return module
    finally:
        ctypes.CDLL, ctypes.util.find_library = real_loader, real_find


def main():
    root = Path(__file__).absolute().parent
    if Path.cwd() != root or sys.flags.isolated != 1 or not sys.flags.no_site or not sys.dont_write_bytecode:
        raise ValueError('Isolated fixed bootstrap required')
    if _digest(root / 'gate.json') != GATE_SHA256:
        raise ValueError('Gate changed')
    gate = _record(root / 'gate.json', 1024**2)
    if set(gate) != {'protocol', 'runtime_sha256', 'inputs'} or type(gate['protocol']) is not int or gate['protocol'] != 1:
        raise ValueError('Unsupported gate')
    if set(gate['inputs']) != {'request.json', 'admission.json', 'inputs/source.step'}:
        raise ValueError('Unsupported captured input set')
    if _digest(root / 'runtime.json') != gate['runtime_sha256']:
        raise ValueError('Runtime receipt changed')
    for relative, digest in gate['inputs'].items():
        if _digest(root / relative) != digest:
            raise ValueError('Captured input changed')
    runtime = _record(root / 'runtime.json', 4 * 1024**2)
    # This is the first stdout line. Owner checks actual process/Job membership,
    # all admitted pins and its original source guard before authorizing imports.
    print(json.dumps({'protocol': 1, 'pid': os.getpid(), 'gate_sha256': GATE_SHA256}, separators=(',', ':')), flush=True)
    if sys.stdin.buffer.readline(4) != b'GO\n':
        raise ValueError('Import authorization not received')
    # No selected third-party code was imported before the explicit GO barrier.
    for item in runtime['files']:
        if _digest(Path(item['path'])) != item['sha256']:
            raise ValueError('Admitted runtime changed')
    for relative, digest in gate['inputs'].items():
        if _digest(root / relative) != digest:
            raise ValueError('Captured input changed before import')
    roots = runtime['import_roots']
    sys.path[:] = [roots['stdlib'], roots['stdlib_dlls'], roots['site']]
    private = root / '_runtime'
    if not (private / 'home').is_dir() or not (private / 'temp').is_dir():
        raise ValueError('Owner-private home/temp missing')
    os.environ.update(HOME=str(private / 'home'), USERPROFILE=str(private / 'home'),
                      TEMP=str(private / 'temp'), TMP=str(private / 'temp'))
    # Namespace-only package admission is intentional: normal whisper.__init__
    # imports unrelated Pydantic services. These reviewed worker modules do
    # not depend on package initialization. No document can choose a module.
    import types
    for name, path in (('whisper', roots['whisper']), ('whisper.workbench', str(Path(roots['whisper']) / 'workbench'))):
        package = types.ModuleType(name)
        package.__path__ = [path]
        sys.modules[name] = package
    _admit_gmsh(roots)
    from whisper.workbench.cfd_mesh3d import Mesh3dSettings, generate_step_mesh, step_reference_length
    from whisper.capacity import MAX_MESH_BYTES
    request = _record(root / 'request.json', 1024**2)
    source = root / 'inputs' / 'source.step'
    output = root / 'outputs'
    result = dict(protocol=1, operation=request['operation'], job_id=request['job_id'],
                  request_sha256=gate['inputs']['request.json'], source_sha256=gate['inputs']['inputs/source.step'],
                  settings=request['settings'], status='failed', payload=None, error='')
    try:
        if request['operation'] == 'measure_step':
            length = step_reference_length(source, read_config_files=False)
            result.update(status='completed', payload=dict(reference_length_m=length, definition='max_bbox_extent', units='m'))
        elif request['operation'] == 'mesh3d':
            def emit(event):
                with (output / 'events.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(event, allow_nan=False) + '\n')
            metadata = generate_step_mesh(source, output, Mesh3dSettings(**request['settings']), job_id=request['job_id'], emit=emit, read_config_files=False)
            result.update(status=metadata['status'], payload=dict(mesh_sha256=_digest(output / 'mesh.su2', MAX_MESH_BYTES),
                metadata_sha256=_digest(output / 'mesh_metadata.json'), mesh_path='outputs/mesh.su2'))
        else:
            raise ValueError('Unsupported operation')
    except Exception:
        result['error'] = 'Captured STEP worker failed; inspect bounded diagnostics.'
        import traceback
        traceback.print_exc(file=sys.stderr)
    with (output / 'result.json').open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(result, allow_nan=False, sort_keys=True) + '\n')
    return 0 if result['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
