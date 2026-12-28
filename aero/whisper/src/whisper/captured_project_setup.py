"""Protocol 1 captured SU2 case preparation; no solver discovery or execution.

Paths are trusted caller-selected output authority, never request fields. Input
bytes must already have been admitted by the caller. Checkpoints are cooperative;
the existing mesh parser is not interruptible. This is not a filesystem sandbox.
"""
from __future__ import annotations

import ctypes
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile

from .manifest import _canonical_hash
from .project_setup import ProjectSetup, create_from_setup
from .projects import ProjectRecord
from .preparation import verify_prepared

CAPTURED_SETUP_PROTOCOL = 1
from .capacity import MAX_MESH_BYTES
MAX_RECORD_BYTES = 1024 * 1024
_SHA = re.compile(r'[0-9a-f]{64}\Z')
_REV = re.compile(r'sha256:[0-9a-f]{64}\Z')
_OPERATION = re.compile(r'[A-Za-z0-9_-]{1,128}\Z')
_FILES = ('project.json', 'prepared/case.json', 'prepared/recipe.json',
          'prepared/receipt.json', 'prepared/preparation.json',
          'prepared/native/case.cfg', 'prepared/native/mesh.su2')


def failure_reason(exc):
    """Return a fixed safe UI category, never native exception/path text."""
    from pydantic import ValidationError
    if isinstance(exc, InterruptedError): return 'canceled'
    if isinstance(exc, FileExistsError) or (isinstance(exc, OSError) and exc.errno in (errno.EEXIST, errno.ENOTEMPTY)):
        return 'collision'
    if isinstance(exc, ValidationError): return 'invalid_settings'
    if not isinstance(exc, ValueError): return 'unavailable'
    message = str(exc)
    if message in {
        'Assign every 3D mesh marker exactly once to wall, farfield or symmetry; wall and farfield are required.',
        'Boundary names must be safe SU2 marker tokens.',
        'Canonical monitored body boundaries must equal recipe walls.',
    }: return 'mesh_markers'
    if message in {
        'Truncated SU2 mesh.', 'Mesh sections must be nonempty.', 'Truncated mesh section.',
        'Mesh contains unsupported element dimensionality/type.',
        'Mesh element has incomplete connectivity.', 'Mesh node indices cannot be negative.',
        '3D mesh points require three coordinates.', 'Only single-zone ASCII SU2 meshes are supported.',
        'Choose a separate 3D mesh with NDIME=3.', 'Expected MARKER_TAG in SU2 mesh.',
        'Mesh marker names must be unique SU2-safe tokens.', 'Expected MARKER_ELEMS in SU2 mesh.',
        'Mesh must contain 3D cells, points and boundary markers.',
        'Mesh connectivity references a nonexistent point.',
        'Captured SU2 mesh must be nonempty bytes within 16 GiB.',
    }: return 'malformed_mesh'
    if message in {
        'Captured mesh bytes do not match admitted identity.',
        'Captured setup member differs from receipt.',
        'Captured project changed during replay.', 'Capture receipt changed during replay.',
        'Capture member changed while reading.',
    }: return 'changed'
    if message in {
        'Setup cannot supply mesh paths or revision authority.',
        'Setup values require exact JSON scalar types.',
        'Boundary marker declaration exceeds its limit.',
    }: return 'invalid_settings'
    return 'unavailable'


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _encoded(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False,
                       separators=(',', ':')) + '\n').encode('utf-8')


def _check_json(value, depth=0, budget=None):
    budget = [0] if budget is None else budget
    budget[0] += 1
    if budget[0] > 4096:
        raise ValueError('Capture request complexity exceeds its limit.')
    if depth > 8:
        raise ValueError('Capture request nesting exceeds its limit.')
    if type(value) is dict:
        if len(value) > 64 or any(type(k) is not str or len(k) > 128 for k in value):
            raise ValueError('Capture request keys exceed their limit.')
        for v in value.values(): _check_json(v, depth + 1, budget)
    elif type(value) is list:
        if len(value) > 128: raise ValueError('Capture request list exceeds its limit.')
        for v in value: _check_json(v, depth + 1, budget)
    elif type(value) is str:
        if len(value) > 1024: raise ValueError('Capture request string exceeds its limit.')
    elif type(value) is float:
        if not math.isfinite(value): raise ValueError('Capture numbers must be finite.')
    elif type(value) not in (int, bool, type(None)):
        raise ValueError('Capture request must contain JSON values only.')


def _exact(raw, cooked):
    if type(raw) is dict and type(cooked) is dict:
        return all(k in cooked and _exact(v, cooked[k]) for k, v in raw.items())
    if type(raw) is list and type(cooked) is list:
        return len(raw) == len(cooked) and all(_exact(a, b) for a, b in zip(raw, cooked))
    if type(raw) in (int, float) and type(cooked) in (int, float): return raw == cooked
    return type(raw) is type(cooked) and raw == cooked


def validate_request(request):
    """Return a detached normalized request, retaining native setup semantics."""
    _check_json(request)
    required = {'protocol', 'settings', 'lineage', 'mesh_sha256', 'operation_id'}
    if type(request) is not dict or set(request) != required or type(request['protocol']) is not int or request['protocol'] != 1:
        raise ValueError('Unsupported captured case request.')
    if type(request['mesh_sha256']) is not str or not _SHA.fullmatch(request['mesh_sha256']):
        raise ValueError('Expected an admitted mesh SHA-256.')
    if type(request['operation_id']) is not str or not _OPERATION.fullmatch(request['operation_id']):
        raise ValueError('Invalid capture operation identity.')
    lineage = request['lineage']
    if type(lineage) is not dict or set(lineage) != {'host_project_id', 'source_id', 'source_revision', 'host_revision'}:
        raise ValueError('Incomplete captured source lineage.')
    for name in ('host_project_id', 'source_id'):
        if type(lineage[name]) is not str or not 1 <= len(lineage[name]) <= 128 or any(ord(c) < 32 for c in lineage[name]):
            raise ValueError('Invalid captured source identity.')
    for name in ('source_revision', 'host_revision'):
        if type(lineage[name]) is not str or not _REV.fullmatch(lineage[name]):
            raise ValueError('Invalid captured source revision.')
    if lineage['source_revision'] != 'sha256:' + request['mesh_sha256']:
        raise ValueError('Source revision must identify the captured mesh bytes.')
    settings = request['settings']
    if type(settings) is not dict or not set(settings) <= set(ProjectSetup.model_fields) - {'mesh', 'revision'}:
        raise ValueError('Setup cannot supply mesh paths or revision authority.')
    setup = ProjectSetup.model_validate(dict(settings, mesh='mesh.su2', revision=lineage['source_revision']))
    cooked = setup.model_dump(mode='json')
    if not _exact(settings, cooked): raise ValueError('Setup values require exact JSON scalar types.')
    for name in ('walls', 'farfield', 'symmetry'):
        if len(cooked[name]) > 128 or any(len(v) > 128 for v in cooked[name]):
            raise ValueError('Boundary marker declaration exceeds its limit.')
    cooked.pop('mesh'); cooked.pop('revision')
    result = dict(request, settings=cooked, lineage=dict(lineage))
    if len(_encoded(result)) > MAX_RECORD_BYTES: raise ValueError('Capture request too large.')
    return result


def _no_link_path(path):
    for part in (path, *path.parents):
        info = part.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise ValueError('Capture paths cannot contain links or reparse points.')


def _read(path, limit):
    _no_link_path(path)
    fd = os.open(path, os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0))
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_size > limit:
            raise ValueError('Capture member is not a bounded regular file.')
        # A high allowance must not allocate that entire allowance for tiny files.
        with os.fdopen(fd, 'rb', closefd=False) as stream: raw = stream.read(before.st_size + 1)
        after = os.fstat(fd)
        identity = lambda x: (x.st_dev, x.st_ino, x.st_size, x.st_mtime_ns)
        if len(raw) != before.st_size or identity(before) != identity(after):
            raise ValueError('Capture member changed while reading.')
        return raw
    finally: os.close(fd)


def _publish_no_replace(stage, output):
    """Atomic same-filesystem publication, never replacing even an empty dir."""
    if sys.platform == 'win32':
        os.rename(stage, output)  # Windows rename refuses an existing destination.
    elif sys.platform.startswith('linux'):
        libc = ctypes.CDLL(None, use_errno=True)
        rename = getattr(libc, 'renameat2', None)
        if rename is None: raise OSError(errno.ENOTSUP, 'Atomic no-replace publication unavailable')
        rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        rename.restype = ctypes.c_int
        if rename(-100, os.fsencode(stage), -100, os.fsencode(output), 1):
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code), str(output))
    else:
        raise OSError(errno.ENOTSUP, 'Captured case publication supports Windows and Linux only')


def _prepared_inventory(output):
    # Bound admission before legacy verify_prepared's recursive inventory walk.
    # Never descend into unexpected entries, even if they are huge directories.
    for relative, expected in (
        ('prepared', {'case.json': False, 'recipe.json': False, 'receipt.json': False,
                      'preparation.json': False, 'native': True}),
        ('prepared/native', {'case.cfg': False, 'mesh.su2': False}),
    ):
        directory = output / relative
        _no_link_path(directory)
        seen = set()
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.name not in expected or entry.name in seen:
                    raise ValueError('Unexpected prepared package inventory entry.')
                info = entry.stat(follow_symlinks=False)
                if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                    raise ValueError('Prepared package cannot contain links or reparse points.')
                is_dir = stat.S_ISDIR(info.st_mode)
                if is_dir != expected[entry.name] or not (is_dir or stat.S_ISREG(info.st_mode)):
                    raise ValueError('Unexpected prepared package member type.')
                seen.add(entry.name)
        if seen != set(expected): raise ValueError('Missing prepared package member.')


def _report(capture, raw):
    request = capture['request']
    return {'protocol': 1, 'operation_id': request['operation_id'],
        'project_id': capture['project_id'], 'project_sha256': capture['files']['project.json'],
        'project_revision': 'sha256:' + capture['files']['project.json'],
        'prepared_receipt_sha256': capture['files']['prepared/receipt.json'],
        'capture_sha256': _digest(raw), 'capture_revision': 'sha256:' + _digest(raw),
        'mesh_sha256': request['mesh_sha256'], 'lineage': request['lineage'],
        'settings': request['settings'], 'solver_started': False,
        'numerical_validation': 'not_assessed', 'physical_validation': 'not_assessed'}


def inspect_captured_case(output, *, checkpoint=lambda: None):
    """Replay fixed bounded prepared inputs for recovery; call off the UI thread.

    Captured hashes establish consistency, not producer authenticity. The trusted
    output directory must not be concurrently modified by an adversarial writer.
    """
    output = Path(output).absolute(); checkpoint()
    raw = _read(output / 'capture.json', MAX_RECORD_BYTES)
    from .scoped_project_inspection import _json
    capture = _json(raw)
    if set(capture) != {'format', 'protocol', 'request', 'project_id', 'files'} or capture['format'] != 'whisper-captured-setup' or type(capture['protocol']) is not int or capture['protocol'] != 1:
        raise ValueError('Invalid captured setup receipt.')
    request = validate_request(capture['request'])
    if request != capture['request']: raise ValueError('Capture settings are not normalized.')
    if type(capture['files']) is not dict or set(capture['files']) != set(_FILES):
        raise ValueError('Invalid captured setup inventory.')
    before = {}
    for name in _FILES:
        checkpoint()
        value = _read(output / name, MAX_MESH_BYTES if name.endswith('mesh.su2') else MAX_RECORD_BYTES)
        if _digest(value) != capture['files'][name]: raise ValueError('Captured setup member differs from receipt.')
        before[name] = _digest(value)
    if before['prepared/native/mesh.su2'] != request['mesh_sha256']:
        raise ValueError('Captured mesh differs from admitted source.')
    record = ProjectRecord.model_validate_json(_read(output / 'project.json', MAX_RECORD_BYTES))
    case = json.loads(_read(output / 'prepared/case.json', MAX_RECORD_BYTES))
    if record.project_id != capture['project_id'] or record.case_sha256 != _canonical_hash(case) or record.prepared_receipt_sha256 != before['prepared/receipt.json']:
        raise ValueError('Captured project identity does not match preparation.')
    # Replay request settings as well as package hashes; a self-consistent receipt
    # must not silently describe different flow or reference settings.
    setup = ProjectSetup(**request['settings'], mesh='mesh.su2',
                         revision=request['lineage']['source_revision'])
    expected_case, expected_recipe = setup.contracts(output / 'prepared/native')
    expected_case.geometry.uri = 'native/mesh.su2'
    expected_case.physics_recipe = 'steady-3d-' + expected_recipe.solver.lower() + (
        '-' + expected_recipe.turbulence.lower() if expected_recipe.solver == 'RANS' else '')
    recipe = json.loads(_read(output / 'prepared/recipe.json', MAX_RECORD_BYTES))
    if expected_case.model_dump(mode='json') != case or expected_recipe.model_dump(mode='json') != recipe:
        raise ValueError('Prepared case settings differ from capture request.')
    checkpoint(); _prepared_inventory(output)
    verify_prepared(output / 'prepared'); checkpoint()
    for name in _FILES:
        if _digest(_read(output / name, MAX_MESH_BYTES if name.endswith('mesh.su2') else MAX_RECORD_BYTES)) != before[name]:
            raise ValueError('Captured project changed during replay.')
    if _read(output / 'capture.json', MAX_RECORD_BYTES) != raw:
        raise ValueError('Capture receipt changed during replay.')
    return _report(capture, raw)


def prepare_captured_case(request, mesh_bytes, output, *, checkpoint=lambda: None):
    """Prepare, verify and publish one fresh captured case, never run a solver.

    On pre-publication failure/cancellation only private staging is removed.
    After atomic publication success is returned without a cancellation checkpoint:
    callers must retain and register (or recover registration of) that output.
    """
    checkpoint(); request = validate_request(request)
    if type(mesh_bytes) is not bytes or not 0 < len(mesh_bytes) <= MAX_MESH_BYTES:
        raise ValueError('Captured SU2 mesh must be nonempty bytes within 16 GiB.')
    if _digest(mesh_bytes) != request['mesh_sha256']:
        raise ValueError('Captured mesh bytes do not match admitted identity.')
    output = Path(output).absolute()
    if os.path.lexists(output): raise FileExistsError('Choose a fresh captured project destination.')
    _no_link_path(output.parent)
    if not output.parent.is_dir(): raise ValueError('Capture parent must be an admitted existing directory.')
    staging = Path(tempfile.mkdtemp(prefix='.whisper-capture-', dir=output.parent))
    try:
        (staging / 'mesh.su2').write_bytes(mesh_bytes)
        checkpoint()
        setup = ProjectSetup(**request['settings'], mesh='mesh.su2', revision=request['lineage']['source_revision'])
        create_from_setup(setup, staging / 'project', base=staging)
        checkpoint()
        project = staging / 'project'
        record = ProjectRecord.model_validate_json((project / 'project.json').read_bytes())
        capture = {'format': 'whisper-captured-setup', 'protocol': 1, 'request': request,
            'project_id': record.project_id,
            'files': {name: _digest(_read(project / name, MAX_MESH_BYTES if name.endswith('mesh.su2') else MAX_RECORD_BYTES)) for name in _FILES}}
        raw = _encoded(capture); (project / 'capture.json').write_bytes(raw)
        report = inspect_captured_case(project, checkpoint=checkpoint)
        checkpoint(); _no_link_path(output.parent)
        _publish_no_replace(project, output)
        return report
    finally:
        shutil.rmtree(staging, ignore_errors=True)
