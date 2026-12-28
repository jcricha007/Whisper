"""Bounded ASCII SU2 structure inspection; never a mesh-quality qualification."""
from __future__ import annotations
import hashlib
import io
from pathlib import Path
import re

MESH_INSPECTION_PROTOCOL = 1

from .capacity import MAX_MESH_BYTES
from .capacity import MAX_LINES, MAX_NODES, MAX_CELLS, MAX_BOUNDARY_ELEMENTS
MAX_LINE_BYTES = 2048
MAX_MARKERS = 128
MAX_TOKEN_BYTES = 128


class MeshInspectionBudgetExceeded(ValueError):
    """Structural replay was not completed within its fixed resource bounds."""


def _preflight(raw, checkpoint, *, legacy=False):
    if type(raw) is not bytes or not raw:
        raise ValueError('Choose a nonempty ASCII SU2 mesh within 16 GiB.')
    byte_limit = 16*1024**2 if legacy else MAX_MESH_BYTES
    if len(raw) > byte_limit:
        raise MeshInspectionBudgetExceeded(f'Mesh bytes {len(raw):,} exceed the {byte_limit:,}-byte inspection limit.')
    return _preflight_stream(io.BytesIO(raw), checkpoint, legacy=legacy)


def _preflight_stream(stream, checkpoint, *, legacy=False):
    line_limit = 250_000 if legacy else MAX_LINES
    count_digits = 6 if legacy else 10
    markers = 0
    declared_markers = None
    rows_remaining = 0
    pending_tag = False
    for index, line in enumerate(iter(lambda: stream.readline(MAX_LINE_BYTES+1), b'')):
        if index >= line_limit:
            raise MeshInspectionBudgetExceeded(f'Mesh exceeds the {line_limit:,}-line inspection limit.')
        if len(line) > MAX_LINE_BYTES:
            raise MeshInspectionBudgetExceeded(f'Mesh line {index+1:,} exceeds {MAX_LINE_BYTES:,} bytes.')
        if index % 256 == 0: checkpoint()
        # Bound comments as well as active tokens before text decoding/parser work.
        tokens = line.split()
        if len(tokens) > 16 or any(len(token) > MAX_TOKEN_BYTES for token in tokens):
            raise MeshInspectionBudgetExceeded('Mesh token budget exceeded.')
        active = line.split(b'%', 1)[0].strip().removeprefix(b'\xef\xbb\xbf')
        if not active: continue
        if rows_remaining:
            if b'=' in active:raise ValueError('Truncated mesh section.')
            rows_remaining -= 1
            continue
        if b'=' not in active:raise ValueError('Unexpected mesh data outside a declared section.')
        key, value = (part.strip() for part in active.split(b'=', 1))
        if key not in {b'NDIME',b'NELEM',b'NPOIN',b'NMARK',b'MARKER_TAG',b'MARKER_ELEMS'}:
            raise ValueError('Unsupported mesh section; only single-zone ASCII SU2 is admitted.')
        if key == b'NDIME' and value != b'3':raise ValueError('Choose a separate 3D mesh with NDIME=3.')
        if pending_tag and key != b'MARKER_ELEMS':raise ValueError('Expected marker element count.')
        if key == b'MARKER_ELEMS' and not pending_tag:raise ValueError('Marker elements require a preceding tag.')
        if key in {b'NELEM', b'NPOIN', b'NMARK', b'MARKER_ELEMS'}:
            parts = value.split()
            if not parts or not re.fullmatch(rb'[0-9]+', parts[0]):
                raise ValueError('Mesh counts must be bounded nonnegative integers.')
            if len(parts[0]) > count_digits:
                raise MeshInspectionBudgetExceeded('Mesh count token exceeds supported budget.')
            count = int(parts[0])
            if len(parts) != 1 and not (key == b'NPOIN' and len(parts)==2 and re.fullmatch(rb'[0-9]{1,'+str(count_digits).encode()+rb'}',parts[1])):
                raise ValueError('Malformed mesh count declaration.')
            if key == b'NMARK':declared_markers=count
            else:rows_remaining=count
            if key == b'MARKER_ELEMS':pending_tag=False
            ceiling = (MAX_MARKERS if key == b'NMARK' else 250_000) if legacy else {
                b'NMARK':MAX_MARKERS, b'NELEM':MAX_CELLS, b'NPOIN':MAX_NODES,
                b'MARKER_ELEMS':MAX_BOUNDARY_ELEMENTS}[key]
            if count > ceiling:
                raise MeshInspectionBudgetExceeded(f'{key.decode()} count {count:,} exceeds the {ceiling:,} inspection limit.')
        if key == b'MARKER_TAG':
            pending_tag=True
            markers += 1
            if declared_markers is None or markers>declared_markers:raise ValueError('Marker declarations disagree with NMARK.')
            if markers > MAX_MARKERS or len(value) > 128:
                raise MeshInspectionBudgetExceeded('Mesh marker budget exceeded.')
            if not re.fullmatch(rb'[A-Za-z][A-Za-z0-9_.-]*', value) or value == b'NONE':
                raise ValueError('Mesh markers must be bounded safe preparation tokens.')
    if declared_markers != markers:raise ValueError('Marker declarations disagree with NMARK.')
    if rows_remaining or pending_tag:raise ValueError('Truncated mesh section.')
    checkpoint()


def inspect_mesh_bytes(mesh_bytes, *, expected_sha256=None, checkpoint=lambda: None, _legacy=False):
    """Inspect immutable bytes; suggestions confer no role/unit/frame authority.

    Checkpoints bound admission scanning. Existing topology parsing is synchronous
    between checkpoints; this is cooperative cancellation, not a hard deadline.
    """
    checkpoint(); _preflight(mesh_bytes, checkpoint, legacy=_legacy)
    digest = hashlib.sha256(mesh_bytes).hexdigest()
    if expected_sha256 is not None:
        if type(expected_sha256) is not str or not re.fullmatch(r'[0-9a-f]{64}', expected_sha256) or digest != expected_sha256:
            raise ValueError('Mesh changed since inspection; inspect and confirm it again.')
    from .workbench.cfd_transfer import inspect_3d_mesh
    from .workbench.cfd_run3d import suggest_boundary_assignments
    with io.TextIOWrapper(io.BytesIO(mesh_bytes), encoding='utf-8-sig') as stream:
        topology = inspect_3d_mesh(None, stream=stream, checkpoint=checkpoint)
    checkpoint()
    suggestions, _ = suggest_boundary_assignments(topology['markers'])
    return dict(protocol=1,mesh_sha256=digest,byte_count=len(mesh_bytes),
        dimension=topology['dimension'],nodes=topology['nodes'],cells=topology['cells'],
        markers=[dict(name=name,element_count=count,suggested_role=next((role for role,names in suggestions.items() if name in names),None))
                 for name,count in topology['markers'].items()],
        assignments_confirmed=False,units=None,frame=None,
        validation_scope='Bounded ASCII SU2 structural inspection; not mesh quality or physical validation.')


def inspect_mesh_file(path, *, expected_sha256=None, checkpoint=lambda: None, _legacy=False):
    """Bounded-memory inspection of a stable local file, including digest replay."""
    from .captured_project_setup import _no_link_path
    from .bounded_run_evidence import _identity, _regular, stream_capture
    from .workbench.cfd_transfer import inspect_3d_mesh
    from .workbench.cfd_run3d import suggest_boundary_assignments
    path=Path(path).absolute(); _no_link_path(path)
    info=path.lstat(); _regular(info)
    import stat
    if not stat.S_ISREG(info.st_mode) or not info.st_size:
        raise ValueError('Choose a nonempty regular local SU2 mesh.')
    limit=16*1024**2 if _legacy else MAX_MESH_BYTES
    if info.st_size>limit:
        raise MeshInspectionBudgetExceeded(f'Mesh bytes {info.st_size:,} exceed the {limit:,}-byte inspection limit.')
    identity=_identity(info)
    digest=stream_capture(path.parent,path.name,identity,checkpoint)
    if expected_sha256 is not None and digest!=expected_sha256:
        raise ValueError('Mesh changed since inspection; inspect and confirm it again.')
    with path.open('rb') as stream: _preflight_stream(stream,checkpoint,legacy=_legacy)
    topology=inspect_3d_mesh(path,checkpoint=checkpoint)
    if stream_capture(path.parent,path.name,identity,checkpoint)!=digest:
        raise ValueError('Mesh changed during structural inspection.')
    suggestions,_=suggest_boundary_assignments(topology['markers'])
    return dict(protocol=1,mesh_sha256=digest,byte_count=info.st_size,
        dimension=topology['dimension'],nodes=topology['nodes'],cells=topology['cells'],
        markers=[dict(name=name,element_count=count,suggested_role=next((role for role,names in suggestions.items() if name in names),None))
                 for name,count in topology['markers'].items()],
        assignments_confirmed=False,units=None,frame=None,
        validation_scope='Bounded ASCII SU2 structural inspection; not mesh quality or physical validation.')


def validate_marker_roles(mesh_bytes, expected_sha256, roles, *, checkpoint=lambda: None):
    """Replay exact bytes and explicit complete roles, never accept suggestions."""
    if type(expected_sha256) is not str or not re.fullmatch(r'[0-9a-f]{64}', expected_sha256):
        raise ValueError('An exact inspected mesh SHA-256 is required.')
    report = inspect_mesh_bytes(mesh_bytes,expected_sha256=expected_sha256,checkpoint=checkpoint)
    names = {marker['name'] for marker in report['markers']}
    if type(roles) is not dict or set(roles) != names or any(type(value) is not str or value not in {'wall','farfield','symmetry'} for value in roles.values()):
        raise ValueError('Explicitly assign every mesh marker exactly once to wall, farfield or symmetry.')
    if not {'wall','farfield'} <= set(roles.values()):
        raise ValueError('At least one wall and one farfield marker are required.')
    return report


def read_mesh_bytes(path):
    """Bounded trusted local input read, rejecting links/reparse components."""
    from .captured_project_setup import _no_link_path, _read
    path = Path(path).absolute()
    _no_link_path(path)
    import stat
    if not stat.S_ISREG(path.lstat().st_mode):raise ValueError('Choose a regular local mesh file.')
    return _read(path, MAX_MESH_BYTES)
