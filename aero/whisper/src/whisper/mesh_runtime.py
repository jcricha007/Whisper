"""Fixed Windows CPython runtime capture for owned STEP operations.

No Gmsh/NumPy import or process launch. The selected current interpreter and OS
loader remain trusted platform components, not a hostile-filesystem sandbox.
"""
from hashlib import sha256
import ast
import json
import os
from pathlib import Path
import re
import stat
import struct
import sys

MESH_RUNTIME_PROTOCOL = 1
MAX_FILES = 4093
MAX_FILE = 256 * 1024**2
MAX_TOTAL = 2 * 1024**3
MAX_ROOT_BYTES = 1024**3
from .mesh_capsule import WORKER_FILES


def _bytes(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def _local(path):
    path = Path(path).absolute()
    if str(path).startswith(('\\\\', '//')):
        raise ValueError('Network runtime paths are unsupported')
    if os.name == 'nt' and any(':' in part for part in path.parts[1:]):
        raise ValueError('Alternate data streams are unsupported')
    for part in (path, *path.parents):
        info = part.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise ValueError('Runtime links/reparse points are unsupported')
    return path


def _hash(path, checkpoint=lambda: None):
    path = _local(path)
    before = path.stat()
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or before.st_size > MAX_FILE:
        raise ValueError('Unsupported runtime file or byte limit')
    h = sha256(); size = 0
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            checkpoint(); size += len(block)
            if size > MAX_FILE: raise ValueError('Runtime file limit exceeded')
            h.update(block)
    after = path.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError('Runtime source changed during capture')
    return h.hexdigest()


def _read(path, limit):
    path = _local(path)
    before = path.stat()
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or before.st_size > limit:
        raise ValueError('Runtime metadata bound exceeded')
    with path.open('rb') as stream: raw = stream.read(limit + 1)
    after = path.stat()
    if len(raw) > limit or (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError('Runtime metadata changed or exceeded bound')
    return raw


def _json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result: raise ValueError('Duplicate runtime metadata key')
            result[key] = value
        return result
    def constant(value): raise ValueError('Nonfinite runtime metadata')
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def _tree(root, *, source_only=False, exclude_site=False):
    root = _local(root)
    result = []; entries = 0
    for folder, dirs, files in os.walk(root, followlinks=False):
        if len(Path(folder).relative_to(root).parts) > 16:
            raise ValueError('Runtime inventory depth limit exceeded')
        entries += len(dirs) + len(files)
        if entries > 8192: raise ValueError('Runtime inventory entry limit exceeded')
        dirs[:] = sorted(d for d in dirs if not (source_only and d == '__pycache__')
                         and not (exclude_site and Path(folder) == root and d == 'site-packages'))
        for name in dirs: _local(Path(folder) / name)
        for name in sorted(files):
            path = _local(Path(folder) / name)
            if source_only and path.suffix.lower() in ('.pyc', '.pyo', '.pth'): continue
            result.append(path)
            if len(result) > MAX_FILES: raise ValueError('Runtime inventory entry limit exceeded')
    return result


def _layout():
    if sys.implementation.name != 'cpython' or os.name != 'nt' or sys.version_info[:2] != (3, 12) or struct.calcsize('P') != 8 or getattr(sys, 'frozen', False):
        raise ValueError('Owned STEP requires non-frozen Windows x64 CPython 3.12')
    executable = _local(sys.executable)
    if executable.name.casefold() != 'python.exe':
        raise ValueError('Owned STEP requires the python.exe console entrypoint for READY/GO pipes; launch the application with python.exe, not pythonw or an alias')
    prefix, base = _local(sys.prefix), _local(sys.base_prefix)
    site = prefix / 'Lib' / 'site-packages'
    for root in {executable.parent, prefix, base}:
        if list(root.glob('*._pth')): raise ValueError('Python path override files are unsupported')
    if not (site / 'gmsh.py').is_file() or not (site / 'numpy' / '__init__.py').is_file():
        raise ValueError(
            'Install Gmsh and NumPy directly in the selected interpreter environment '
            f'({prefix}). Packages imported from another environment cannot be captured. '
            f'PowerShell: & "{executable}" -m pip install gmsh==4.15.2 numpy==2.3.5'
        )
    dlls = list((prefix / 'Lib').glob('gmsh*.dll'))
    if len(dlls) != 1: raise ValueError('Expected one installed Gmsh DLL under environment Lib')
    return dict(executable=executable, prefix=prefix, base=base, site=site, gmsh_dll=_local(dlls[0]),
                whisper=_local(Path(__file__).parent))


def _platform_files(layout):
    base, prefix = layout['base'], layout['prefix']
    files = _tree(base / 'Lib', exclude_site=True) + _tree(base / 'DLLs')
    files += [p for p in layout['executable'].parent.iterdir() if p.is_file() and p.suffix.lower() == '.dll']
    files += [p for p in base.iterdir() if p.is_file() and p.suffix.lower() in ('.exe', '.dll', '.zip', '._pth')]
    # CPython's startup archive candidates are at interpreter/prefix roots.
    # Nested stdlib ZIP fixtures are data, still inventoried and hashed above.
    startup_roots = {base, prefix, layout['executable'].parent}
    archive_name = f'python{sys.version_info[0]}{sys.version_info[1]}.zip'
    for startup_root in startup_roots:
        if any(p.name.casefold() == archive_name or p.name.casefold().endswith('._pth')
               for p in startup_root.iterdir()):
            raise ValueError('Alternate Python startup search files are unsupported')
    if prefix != base:
        config = prefix / 'pyvenv.cfg'
        content = _read(config, 16384).decode('utf-8').lower()
        if 'include-system-site-packages = false' not in content:
            raise ValueError('Venv must disable system site-packages')
        files.append(config)
    return sorted(set(files), key=str)


def _versions_and_metadata(layout):
    versions = {}; copies = []
    for package in ('gmsh', 'numpy'):
        candidates = list(layout['site'].glob(package + '-*.dist-info/METADATA'))
        if len(candidates) != 1: raise ValueError('Expected one fixed installed distribution metadata: ' + package)
        metadata = _local(candidates[0])
        if metadata.stat().st_size > 1024**2: raise ValueError('Distribution metadata too large')
        text = _read(metadata, 1024**2).decode('utf-8')
        names = re.findall(r'^Name: ([^\r\n]+)\r?$', text, re.M)
        values = re.findall(r'^Version: ([^\r\n]+)\r?$', text, re.M)
        if names != [package] or len(values) != 1 or not re.fullmatch(r'[0-9A-Za-z.+_-]{1,64}', values[0]):
            raise ValueError('Unsupported distribution metadata')
        version = values[0]
        if version != {'gmsh': '4.15.2', 'numpy': '2.3.5'}[package]:
            raise ValueError('Owned STEP requires reviewed Gmsh 4.15.2 and NumPy 2.3.5; no packages were changed')
        versions[package] = version; copies.append(metadata)
    init = _local(layout['whisper'] / '__init__.py')
    if init.stat().st_size > 1024**2: raise ValueError('Package initializer too large')
    tree = ast.parse(_read(init, 1024**2).decode('utf-8'))
    values = [node.value.value for node in tree.body if isinstance(node, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == '__version__' for t in node.targets)
              and isinstance(node.value, ast.Constant) and type(node.value.value) is str]
    if len(values) != 1: raise ValueError('Literal WHISPER package version required')
    versions['whisper'] = values[0]
    return versions, copies, init


def _warm_owner_runtime():
    """Finish trusted owner/stdlib imports before admitting bytecode inventory.

    These imports neither create a process nor import a selected native backend.
    Keep their resulting caches in the inventory; never delete or ignore caches.
    """
    from oxcart_owned_process import mesh_process  # noqa: F401
    import ctypes.wintypes  # noqa: F401
    if os.name == 'nt':
        import msvcrt  # noqa: F401


def prepare_mesh_runtime(root, *, checkpoint=lambda: None):
    """Capture only code-owned runtime locations into an already staged capsule."""
    from oxcart_owned_process import require_mesh_compatible
    require_mesh_compatible()
    root = _local(root)
    if any((root / name).exists() for name in ('runtime.json', 'gate.json', 'bootstrap.py', '_payload')):
        raise ValueError('Runtime already captured; never overwrite a staged runtime')
    from .mesh_capsule import verify_mesh
    verify_mesh(root, checkpoint=checkpoint)
    if {p.name for p in root.iterdir()} != {'inputs', 'outputs', 'request.json', 'admission.json'} or list((root / 'outputs').iterdir()):
        raise ValueError('Runtime capture requires a fresh staged capsule with empty outputs')
    layout = _layout()
    _warm_owner_runtime()
    versions, metadata, initializer = _versions_and_metadata(layout)
    if list((layout['site'] / 'numpy').glob('_distributor_init_local*')):
        raise ValueError('NumPy local distributor overrides are unsupported')
    sources = []
    copies = []
    payload = root / '_payload'
    private_site = payload / 'Lib' / 'site-packages'
    for file in [layout['site'] / 'gmsh.py', *metadata, *_tree(layout['site'] / 'numpy', source_only=True),
                 *_tree(layout['site'] / 'numpy.libs', source_only=True)]:
        copies.append((file, private_site / file.relative_to(layout['site'])))
    copies.append((layout['gmsh_dll'], payload / 'Lib' / layout['gmsh_dll'].name))
    copies.append((initializer, private_site / 'whisper' / '__init__.py'))
    for relative in WORKER_FILES:
        copies.append((layout['whisper'] / relative, private_site / 'whisper' / relative))
    originals = [p for p in _platform_files(layout) if p != layout['executable']]
    # runtime_files excludes executable/bootstrap/gate, which the plan adds.
    if len(originals) + len(copies) + 4 > MAX_FILES:
        raise ValueError('Admitted runtime exceeds file inventory limit')
    pins = []; total = 0
    root_bytes = sum(p.stat().st_size for p in _tree(root))
    if root_bytes > MAX_ROOT_BYTES: raise ValueError('Capsule root byte limit exceeded')
    executable_hash = _hash(layout['executable'], checkpoint)
    for source in originals:
        digest = _hash(source, checkpoint); total += source.stat().st_size
        if total > MAX_TOTAL: raise ValueError('Runtime aggregate byte limit exceeded')
        pins.append(dict(path=str(source), sha256=digest))
    for source, destination in copies:
        checkpoint(); digest = _hash(source, checkpoint)
        destination.parent.mkdir(parents=True, exist_ok=True)
        source_size = source.stat().st_size; copied = 0
        with source.open('rb') as inp, destination.open('xb') as out:
            for block in iter(lambda: inp.read(1024**2), b''):
                checkpoint(); copied += len(block)
                if copied > min(source_size, MAX_FILE) or root_bytes + len(block) > MAX_ROOT_BYTES or total + copied > MAX_TOTAL:
                    raise ValueError('Runtime copy byte budget exceeded')
                out.write(block); root_bytes += len(block)
        if _hash(destination, checkpoint) != digest or _hash(source, checkpoint) != digest:
            raise ValueError('Runtime changed while copying')
        total += destination.stat().st_size
        if total > MAX_TOTAL: raise ValueError('Runtime aggregate byte limit exceeded')
        sources.append(dict(path=str(source), sha256=digest))
        pins.append(dict(path=str(destination), sha256=digest))
    roots = dict(stdlib=str(layout['base'] / 'Lib'), stdlib_dlls=str(layout['base'] / 'DLLs'),
                 site=str(private_site), whisper=str(private_site / 'whisper'),
                 gmsh_dll=str(payload / 'Lib' / layout['gmsh_dll'].name))
    runtime = dict(protocol=1, kind='whisper-owned-mesh-runtime', python_version='.'.join(map(str, sys.version_info[:3])),
                   executable=str(layout['executable']), executable_sha256=executable_hash,
                   versions=versions, files=pins, source_files=sources, import_roots=roots, worker_files=list(WORKER_FILES))
    raw = _bytes(runtime)
    if len(raw) > 4 * 1024**2: raise ValueError('Runtime receipt limit exceeded')
    inputs = {name: _hash(root / name, checkpoint) for name in ('request.json', 'admission.json', 'inputs/source.step')}
    gate = _bytes(dict(protocol=1, runtime_sha256=sha256(raw).hexdigest(), inputs=inputs))
    gate_hash = sha256(gate).hexdigest()
    template = _read(Path(__file__).with_name('mesh_bootstrap.py'), 1024**2).decode('utf-8')
    if template.count('__OWNED_MESH_GATE_SHA256__') != 1: raise ValueError('Unsupported fixed bootstrap template')
    bootstrap = template.replace('__OWNED_MESH_GATE_SHA256__', gate_hash).encode()
    for name, data in (('runtime.json', raw), ('gate.json', gate), ('bootstrap.py', bootstrap)):
        checkpoint()
        with (root / name).open('xb') as stream: stream.write(data)
    # Rewalk the complete fresh root before returning executable authority.
    members = _tree(root)
    if any(p.stat().st_size > MAX_FILE for p in members) or sum(p.stat().st_size for p in members) > MAX_ROOT_BYTES:
        raise ValueError('Capsule root byte limit exceeded')
    from oxcart_owned_process.mesh_process import MeshLaunchPlan, MeshRuntimeFile
    # runtime receipt and captured input bytes are immutable launch pins too.
    extra = pins + [dict(path=str(root / name), sha256=digest) for name, digest in inputs.items()]
    extra.append(dict(path=str(root / 'runtime.json'), sha256=sha256(raw).hexdigest()))
    return MeshLaunchPlan(str(root), str(layout['executable']), executable_hash, gate_hash,
                          sha256(bootstrap).hexdigest(), tuple(MeshRuntimeFile(**p) for p in extra),
                          threads=(_json(_read(root / 'request.json', 1024**2))['settings']['threads']
                                   if _json(_read(root / 'request.json', 1024**2))['operation'] == 'mesh3d' else 1))


def verify_mesh_runtime(root, *, checkpoint=lambda: None):
    """Recheck pins AND inventory before resume/import; never import native code.

    Used as an additional owner guard. Byte hashes do not stop an adversarial
    concurrent writer; trusted single-writer runtime installation is required.
    """
    root = _local(root)
    raw = _read(root / 'runtime.json', 4 * 1024**2)
    if len(raw) > 4 * 1024**2: raise ValueError('Runtime receipt limit exceeded')
    runtime = _json(raw)
    layout = _layout()
    if runtime['executable'] != str(layout['executable']): raise ValueError('Selected interpreter changed')
    if _hash(layout['executable'], checkpoint) != runtime['executable_sha256']: raise ValueError('Interpreter changed')
    payload = root / '_payload'
    expected = {item['path']: item['sha256'] for item in runtime['files']}
    actual = {str(p) for p in _platform_files(layout) if p != layout['executable']}
    actual.update(str(p) for p in _tree(payload))
    if actual != set(expected): raise ValueError('Runtime file inventory changed')
    for path, digest in expected.items():
        if _hash(Path(path), checkpoint) != digest: raise ValueError('Runtime pin changed')
    gate = _json(_read(root / 'gate.json', 1024**2))
    if sha256(raw).hexdigest() != gate['runtime_sha256']: raise ValueError('Runtime receipt changed')
    for name, digest in gate['inputs'].items():
        if name not in ('request.json', 'admission.json', 'inputs/source.step') or _hash(root / name, checkpoint) != digest:
            raise ValueError('Captured inputs changed')
    return True
