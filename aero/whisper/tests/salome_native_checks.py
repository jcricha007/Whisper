"""Test-only checks of linear tetrahedral exports read back through SMESH.

This is a format round trip, not independent solver or physical qualification.
"""
from collections import Counter
import hashlib
from itertools import combinations
import json
import math


def snapshot(mesh, smesh):
    """Extract only the entities used by the current linear-tetra job profile."""
    groups = {}
    for group in mesh.GetGroups(smesh.FACE):
        name = group.GetName()
        if name in groups:
            raise ValueError(f"Duplicate face group: {name}")
        groups[name] = list(group.GetIDs())
    return dict(
        nodes={n: list(mesh.GetNodeXYZ(n)) for n in mesh.GetNodesId()},
        cells={e: list(mesh.GetElemNodes(e)) for e in mesh.GetElementsByType(smesh.VOLUME)},
        faces={e: list(mesh.GetElemNodes(e)) for e in mesh.GetElementsByType(smesh.FACE)},
        groups=groups,
    )


def audit(data, expected_groups):
    """Reject broken connectivity or incomplete boundary coverage.

    The coordinate digest ignores numbering and element orientation, using
    1e-10 metre rounding for these acceptance cases. Volumes are
    unsigned; this check does not certify Jacobians or element orientation.
    """
    nodes, cells, faces, groups = (data[k] for k in ("nodes", "cells", "faces", "groups"))
    if not nodes or not cells or not faces:
        raise ValueError("Empty mesh")
    if any(len(p) != 3 or not all(math.isfinite(x) for x in p) for p in nodes.values()):
        raise ValueError("Non-finite or invalid coordinates")
    bounds = [v for axis in range(3) for v in
              (min(p[axis] for p in nodes.values()), max(p[axis] for p in nodes.values()))]
    incidence, used, seen_cells, volumes = Counter(), set(), set(), []
    for element in cells.values():
        if len(element) != 4 or len(set(element)) != 4:
            raise ValueError("Expected four distinct nodes per linear tetrahedron")
        if not set(element) <= nodes.keys():
            raise ValueError("Cell references a missing node")
        key = tuple(sorted(element))
        if key in seen_cells:
            raise ValueError("Duplicate tetrahedron")
        seen_cells.add(key)
        a, b, c, d = (nodes[n] for n in element)
        u, v, w = ([p[i] - a[i] for i in range(3)] for p in (b, c, d))
        volume = abs(u[0]*(v[1]*w[2]-v[2]*w[1]) -
                     u[1]*(v[0]*w[2]-v[2]*w[0]) +
                     u[2]*(v[0]*w[1]-v[1]*w[0])) / 6
        # Use cell scale: a large external domain must not invalidate small,
        # well-shaped cells resolving aircraft features.
        cell_scale = max(math.dist(nodes[x], nodes[y]) for x, y in combinations(element, 2))
        if not math.isfinite(volume) or volume <= cell_scale**3 * 1e-15:
            raise ValueError("Degenerate tetrahedron")
        volumes.append(volume)
        used.update(element)
        incidence.update(tuple(sorted(f)) for f in combinations(element, 3))
    if used != nodes.keys():
        raise ValueError("Nodes unused by volume cells")
    if max(incidence.values()) > 2:
        raise ValueError("Non-manifold volume face")
    boundary = {f for f, count in incidence.items() if count == 1}
    surface = set()
    for element in faces.values():
        if len(element) != 3 or len(set(element)) != 3:
            raise ValueError("Expected three distinct nodes per boundary triangle")
        key = tuple(sorted(element))
        if key in surface:
            raise ValueError("Duplicate boundary triangle")
        surface.add(key)
    if surface != boundary:
        raise ValueError("Surface triangles do not exactly cover the volume boundary")
    if set(groups) != set(expected_groups):
        raise ValueError("Unexpected boundary group names")
    covered = set()
    for name, ids in groups.items():
        members = set(ids)
        if not members or len(members) != len(ids) or not members <= faces.keys():
            raise ValueError(f"Invalid face membership: {name}")
        if covered & members:
            raise ValueError("Overlapping boundary groups")
        covered.update(members)
    if covered != faces.keys():
        raise ValueError("Boundary groups do not cover all surface triangles")
    coordinates = {n: tuple(round(x, 10) for x in p) for n, p in nodes.items()}
    if len(set(coordinates.values())) != len(nodes):
        raise ValueError("Coincident nodes at the acceptance rounding tolerance")
    def canonical(element):
        return tuple(sorted(coordinates[n] for n in element))
    payload = dict(cells=sorted(canonical(e) for e in cells.values()),
                   groups={name: sorted(canonical(faces[e]) for e in ids)
                           for name, ids in groups.items()})
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return dict(nodes=len(nodes), cells=len(cells), bounds_m=bounds,
                boundary_faces={name: len(ids) for name, ids in groups.items()},
                minimum_unsigned_cell_volume_m3=min(volumes),
                total_unsigned_cell_volume_m3=math.fsum(volumes),
                coordinate_connectivity_sha256=digest)


def check_sphere_boundaries(data, wall, farfield, radius=0.1, half_width=0.5):
    """Check that names identify the intended geometry after export/import."""
    for face_id in data["groups"][wall]:
        for node in data["faces"][face_id]:
            if not math.isclose(math.dist(data["nodes"][node], (0, 0, 0)), radius, abs_tol=1e-6):
                raise ValueError("Wall group is not on the sphere")
    for face_id in data["groups"][farfield]:
        points = [data["nodes"][node] for node in data["faces"][face_id]]
        if not any(all(math.isclose(p[axis], plane, abs_tol=1e-6) for p in points)
                   for axis in range(3) for plane in (-half_width, half_width)):
            raise ValueError("Farfield triangle is not on a box plane")


def check_aircraft_boundaries(data, wall, farfield, body_bounds, domain_bounds):
    """Check wall bounds and all six outer planes; not CAD surface-distance accuracy."""
    tolerance = 1e-6
    for face_id in data["groups"][wall]:
        for node in data["faces"][face_id]:
            point = data["nodes"][node]
            if not all(body_bounds[2*a]-tolerance <= point[a] <= body_bounds[2*a+1]+tolerance
                       for a in range(3)):
                raise ValueError("Aircraft wall node is outside the imported body bounds")
    covered_planes = set()
    for face_id in data["groups"][farfield]:
        points = [data["nodes"][node] for node in data["faces"][face_id]]
        planes = {2*a+side for a in range(3) for side in range(2)
                  if all(abs(p[a]-domain_bounds[2*a+side]) <= tolerance for p in points)}
        if len(planes) != 1:
            raise ValueError("Farfield triangle must lie on exactly one outer box plane")
        covered_planes.update(planes)
    if covered_planes != set(range(6)):
        raise ValueError("Farfield group does not cover all six outer box planes")
