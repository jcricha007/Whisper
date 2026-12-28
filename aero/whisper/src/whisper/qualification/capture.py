"""Fresh, relocatable captures with exact inventories and offline verification."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import threading
from urllib.request import urlopen

from whisper.service import write_json
from .catalog import catalog
from .models import RunRequest

MAX_BYTES = 8 * 1024**3  # full native mesh/archive; hashing/copying is streamed
MAX_JSON_BYTES = 8 * 1024**2


def check_cancel(cancel):
    if cancel is not None and cancel.is_set():
        raise ValueError('Qualification operation cancelled; partial output is retained.')


def local(root, name):
    """Only portable relative names, without symlinks (including parents)."""
    p = PurePosixPath(name)
    if not name or p.is_absolute() or any(s in ('..', '.') for s in p.parts) or '\\' in name or ':' in name:
        raise ValueError('Expected a portable relative evidence path: '+name)
    root = Path(root).absolute()
    if any(p.is_symlink() for p in (root, *root.parents)):
        raise ValueError('Symlink evidence root or parent is not admitted.')
    path = root
    for part in p.parts:
        path = path / part
        if path.is_symlink():
            raise ValueError('Symlink evidence is not admitted: '+name)
    return path


def digest(path):
    if not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError('Missing or oversized evidence: '+str(path))
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    def pairs(rows):
        result = {}
        for k, v in rows:
            if k in result:
                raise ValueError('Duplicate JSON key: '+k)
            result[k] = v
        return result
    if path.stat().st_size > MAX_JSON_BYTES:
        raise ValueError('JSON evidence too large.')
    return json.loads(path.read_text(encoding='utf-8-sig'), object_pairs_hook=pairs,
                      parse_constant=lambda s: (_ for _ in ()).throw(ValueError('Nonfinite JSON: '+s)))


def fresh(output):
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise ValueError('Choose a fresh output folder: '+str(output))
    output.mkdir(parents=True)
    return output


def copy_file(source, target, cancel=None):
    with source.open('rb') as stream, target.open('wb') as destination:
        while block := stream.read(1024*1024):
            check_cancel(cancel)
            destination.write(block)


def seal(root, kind):
    files = {p.relative_to(root).as_posix(): digest(p) for p in sorted(root.rglob('*')) if p.is_file()}
    write_json(root/'receipt.json', {'format': 'whisper-qualification-capture', 'schema_version': '1.0',
                                  'kind': kind, 'artifacts': files})


def verify(root, kind=None):
    root = Path(root).absolute()
    if root.is_symlink():
        raise ValueError('Symlink capture root is not admitted.')
    receipt = read_json(local(root, 'receipt.json'))
    if (set(receipt) != {'format', 'schema_version', 'kind', 'artifacts'}
            or receipt['format'] != 'whisper-qualification-capture' or receipt['schema_version'] != '1.0'
            or (kind is not None and receipt['kind'] != kind) or not isinstance(receipt['artifacts'], dict)):
        raise ValueError('Invalid capture receipt.')
    actual = set()
    for p in root.rglob('*'):
        if p.is_symlink():
            raise ValueError('Symlink in evidence capture.')
        if p.is_file() and p != root/'receipt.json':
            actual.add(p.relative_to(root).as_posix())
    if actual != set(receipt['artifacts']):
        raise ValueError('Evidence inventory mismatch.')
    for name, expected in receipt['artifacts'].items():
        if name == 'receipt.json' or digest(local(root, name)) != expected:
            raise ValueError('Evidence hash mismatch: '+name)
    return receipt


def capture_benchmark(benchmark, output, *, sources=None, cancel=None):
    """Fetch only pinned reference bytes, or import an exact offline mirror."""
    definition = catalog(benchmark)
    root = fresh(output)
    write_json(root/'benchmark.json', definition)
    for asset in definition['assets']:
        check_cancel(cancel)
        target = local(root, 'references/'+asset['path'])
        target.parent.mkdir(parents=True, exist_ok=True)
        if sources is not None:
            shutil.copyfile(local(sources, asset['path']), target)
        else:
            # Explicit capture action only. No download during catalog/review.
            with urlopen(asset['url'], timeout=10) as stream, target.open('wb') as destination:
                size = 0
                while block := stream.read(65536):
                    check_cancel(cancel)
                    size += len(block)
                    if size > 1024*1024:
                        raise ValueError('Reference asset exceeds the reviewed size bound.')
                    destination.write(block)
        if digest(target) != asset['sha256']:
            raise ValueError('Pinned reference hash mismatch: '+asset['path'])
    seal(root, 'benchmark')
    return {'capture': str(root), 'benchmark': benchmark, 'integrity': 'passed',
            'physical_validation': 'not_assessed'}


def verify_benchmark(root, benchmark):
    verify(root, 'benchmark')
    definition = read_json(Path(root)/'benchmark.json')
    if definition != catalog(benchmark):
        raise ValueError('Captured benchmark definition differs from the reviewed catalog.')
    for asset in definition['assets']:
        if digest(local(root, 'references/'+asset['path'])) != asset['sha256']:
            raise ValueError('Captured reference differs from the pinned source.')
    return definition


def capture_run(request_path, output, *, cancel=None):
    request_path = Path(request_path).absolute()
    if request_path.is_symlink():
        raise ValueError('Symlink request is not admitted.')
    request = RunRequest.model_validate(read_json(request_path))
    root = fresh(output)
    shutil.copyfile(request_path, root/'source-request.json')
    names = {}
    for role, name in request.files.model_dump().items():
        check_cancel(cancel)
        source = local(request_path.parent, name)
        before = digest(source)
        if source.stat().st_size == 0:
            raise ValueError('Empty exported evidence: '+role)
        target = root/'files'/role
        target.parent.mkdir(exist_ok=True)
        copy_file(source, target, cancel)
        if digest(source) != before or digest(target) != before:
            raise ValueError('Source changed during capture: '+role)
        names[role] = 'files/'+role
    request.files = type(request.files)(**names)
    tables = {}
    for name, declaration in request.comparison_tables.items():
        check_cancel(cancel)
        source = local(request_path.parent, declaration.path)
        before = digest(source)
        if source.stat().st_size == 0:
            raise ValueError('Empty comparison evidence: '+name)
        target = root/'files'/'comparison'/(name+'.csv')
        target.parent.mkdir(parents=True, exist_ok=True)
        copy_file(source, target, cancel)
        if digest(source) != before or digest(target) != before:
            raise ValueError('Source changed during capture: '+name)
        tables[name] = declaration.model_copy(update={'path': 'files/comparison/'+name+'.csv'})
    request.comparison_tables = tables
    write_json(root/'run.json', request.model_dump(mode='json'))
    seal(root, 'run')
    return {'capture': str(root), 'integrity': 'passed', 'purpose': request.purpose,
            'source_authenticity': 'exporter_review_required', 'physical_validation': 'not_assessed'}


def read_run(root):
    receipt = verify(root, 'run')
    original = RunRequest.model_validate(read_json(Path(root)/'source-request.json'))
    required = ({'source-request.json', 'run.json'}
                | {'files/'+n for n in RunRequest.model_fields['files'].annotation.model_fields}
                | {'files/comparison/'+name+'.csv' for name in original.comparison_tables})
    if set(receipt['artifacts']) != required:
        raise ValueError('Run capture has an incomplete or unexpected artifact inventory.')
    request = RunRequest.model_validate(read_json(Path(root)/'run.json'))
    if request.model_dump(exclude={'files', 'comparison_tables'}) != original.model_dump(exclude={'files', 'comparison_tables'}):
        raise ValueError('Captured run differs from the source declaration.')
    if request.files.model_dump() != {n: 'files/'+n for n in type(request.files).model_fields}:
        raise ValueError('Unexpected captured run paths.')
    expected_tables = {name: declaration.model_copy(update={'path': 'files/comparison/'+name+'.csv'})
                       for name, declaration in original.comparison_tables.items()}
    if request.comparison_tables != expected_tables:
        raise ValueError('Unexpected captured comparison table paths.')
    return request, receipt
