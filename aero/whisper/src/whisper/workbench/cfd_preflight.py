"""Read-only, bounded-memory visual preflight of an already prepared 3D case."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path


ROLE_COLORS = {'wall': '#f0ad4e', 'farfield': '#4aa3df', 'symmetry': '#9b7ede', 'unassigned': '#d9534f'}


def config_values(config):
    values = {}
    for line in config.splitlines():
        line = line.split('%', 1)[0].strip()
        if '=' in line:
            key, value = line.split('=', 1)
            values[key.strip()] = value.strip()
    return values


def flow_direction(settings):
    """Solver coordinate convention; no inference of CAD/body axis orientation."""
    if settings.get('SOLVER') == 'INC_RANS':
        velocity = [float(v) for v in settings['INC_VELOCITY_INIT'].strip('() ').split(',')]
        if len(velocity) != 3 or not all(math.isfinite(v) for v in velocity):
            raise ValueError('Invalid incompressible velocity vector')
        norm = math.sqrt(sum(v*v for v in velocity))
        if norm <= 0:
            raise ValueError('Incompressible velocity cannot be zero')
        return [v/norm for v in velocity]
    alpha = math.radians(float(settings.get('AOA', 0)))
    beta = math.radians(float(settings.get('SIDESLIP_ANGLE', 0)))
    if not all(math.isfinite(v) for v in (alpha, beta)):
        raise ValueError('Flow angles must be finite')
    return [math.cos(alpha)*math.cos(beta), math.sin(beta), math.sin(alpha)*math.cos(beta)]


def build_preflight(mesh, config, audit, *, checkpoint=lambda: None, sample_limit=256):
    """Return exact global extents plus explicitly sampled boundary vertices.

    The caller supplies the generated configuration and its mesh audit. SHA-256
    checks reject changed mesh/config inputs. This report never admits a solve.
    """
    if not 1 <= sample_limit <= 4096:
        raise ValueError('sample_limit must be between 1 and 4096')
    path = Path(mesh)
    settings = config_values(config)
    if hashlib.sha256(config.encode('utf-8')).hexdigest() != audit['config_sha256']:
        raise ValueError('Configuration changed after preparation')
    before = path.stat()
    from .cfd_tet_quality import point_buffer, screen
    points = quality = None
    warning = ""
    threshold = float(audit.get("tetrahedron_warning_level", .01))
    selected = {}
    bounds = [[math.inf, -math.inf] for _ in range(3)]
    marker_counts = {}
    counts = {}
    def lines(stream):
        for raw in stream:
            line = raw.split('%', 1)[0].strip()
            if line:
                yield line
    with path.open(encoding='utf-8-sig') as stream:
        rows = iter(lines(stream))
        for line in rows:
            checkpoint()
            key, _, value = line.partition('=')
            key, value = key.strip(), value.strip()
            if key == 'NELEM':
                counts['cells'] = int(value)
                for i in range(int(value)):
                    if i % 1024 == 0: checkpoint()
                    next(rows)
            elif key == 'NPOIN':
                count = int(value.split()[0])
                counts['nodes'] = count
                points = point_buffer(count)
                for i in range(count):
                    if i % 1024 == 0: checkpoint()
                    xyz = [float(v) for v in next(rows).split()[:3]]
                    if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
                        raise ValueError('Mesh contains invalid coordinates')
                    if points is not None:
                        points[i] = xyz
                    for axis, v in enumerate(xyz):
                        bounds[axis][0] = min(bounds[axis][0], v)
                        bounds[axis][1] = max(bounds[axis][1], v)
            elif key == 'NMARK':
                for _ in range(int(value)):
                    name = next(rows).split('=', 1)[1].strip()
                    count = int(next(rows).split('=', 1)[1])
                    marker_counts[name] = count
                    ids = set()
                    stride = max(1, math.ceil(count / sample_limit))
                    for i in range(count):
                        if i % 1024 == 0: checkpoint()
                        row = next(rows).split()
                        if i % stride == 0 and len(ids) < sample_limit:
                            size = {5: 3, 9: 4}[int(row[0])]
                            ids.update(int(v) for v in row[1:1+size])
                    selected[name] = sorted(ids)[:sample_limit]
    if any(not math.isfinite(v) for axis in bounds for v in axis):
        raise ValueError('Mesh has no finite extent')
    wanted = {index for indices in selected.values() for index in indices}
    coordinates = {}
    with path.open(encoding='utf-8-sig') as stream:
        rows = iter(lines(stream))
        for line in rows:
            checkpoint()
            section = line.split('=', 1)[0].strip()
            if section == 'NELEM':
                quality, warning = screen(points, rows, counts['cells'], threshold, checkpoint)
            elif section == 'NPOIN':
                for i in range(int(line.split('=', 1)[1].split()[0])):
                    if i % 1024 == 0: checkpoint()
                    row = next(rows).split()
                    if i in wanted:
                        coordinates[i] = [float(v) for v in row[:3]]
            if coordinates and (quality is not None or warning):
                break
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(1024*1024):
            checkpoint()
            sha.update(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or sha.hexdigest() != audit['mesh']['sha256']:
        raise ValueError('Mesh changed during preflight; prepare the case again')
    if any(counts.get(k) != audit['mesh'][k] for k in ('cells', 'nodes')):
        raise ValueError('Mesh counts changed after preparation')
    from .cfd_resources import memory_plan
    roles = {name: role for role, names in audit['boundaries'].items() for name in names}
    markers = [{'name': name, 'role': roles.get(name, 'unassigned'), 'faces': marker_counts[name],
                'sample': [coordinates[i] for i in ids]} for name, ids in selected.items()]
    return {'mesh': str(path.resolve()), 'mesh_sha256': sha.hexdigest(), 'config': config,
            'config_sha256': audit['config_sha256'], 'bounds': bounds,
            'dimensions': [high-low for low, high in bounds], 'markers': markers,
            'settings': settings, 'flow_direction': flow_direction(settings),
            'nodes': audit['mesh']['nodes'], 'cells': audit['mesh']['cells'],
            'memory_plan': memory_plan(counts, config),
            'tetrahedral_quality': quality, 'quality_warning': warning,
            'warnings': ([warning] if warning else []) + list(audit.get('warnings', [])),
            'units': 'm (required by this generated SI configuration; not inferred from mesh)'}
