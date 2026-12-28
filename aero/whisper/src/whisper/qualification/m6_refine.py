"""Conforming directional refinement for the pinned SU2 M6 hexahedra only."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .su2_m6 import MESH, PINS, digest

# VTK/SU2 order, one group for each coordinate direction.
AXES = np.array([[[0,1],[3,2],[4,5],[7,6]],
                 [[0,3],[1,2],[4,7],[5,6]],
                 [[0,4],[1,5],[2,6],[3,7]]])


def read_mesh(path):
    if digest(path) != PINS[MESH]:
        raise ValueError("Expected SU2 tutorial mesh")
    with path.open() as f:
        f.readline()
        f.readline()
        cells = np.loadtxt(f, dtype=int, max_rows=43008, usecols=range(1,9))
        f.readline()
        xyz = np.loadtxt(f, max_rows=46417, usecols=range(3))
        f.readline()
        markers = {}
        for _ in range(3):
            name = f.readline().split("=")[1].strip()
            count = int(f.readline().split("=")[1])
            markers[name] = np.loadtxt(f, dtype=int, max_rows=count, usecols=range(1,5))
    return xyz, cells, markers


def edge_groups(cells):
    # Opposite edges of every quad must split together, including across blocks.
    edges, index = np.unique(np.sort(cells[:, AXES], axis=-1).reshape(-1,2),
                             axis=0, return_inverse=True)
    ids = index.reshape(-1,4)
    graph = coo_matrix((np.ones(3*len(ids), dtype=bool),
                        (ids[:,0].repeat(3), ids[:,1:].ravel())), shape=(len(edges),)*2)
    _, group = connected_components(graph, directed=False)
    return edges, group


def split(xyz, cells, markers, edges, curved_edges=None):
    """Split tensor cells and boundary quads on the same shared node map."""
    nodes = xyz.tolist()
    mids = {tuple(e): len(nodes) + i for i, e in enumerate(edges.tolist())}
    midpoint = xyz[edges].mean(axis=1)
    if curved_edges is not None:
        # Cubic midpoint along smooth nose lines. Apply to volume lines too,
        # so bending the surface does not consume the first viscous cell.
        neighbors = {}
        for a, b in curved_edges.tolist():
            neighbors.setdefault(a, []).append(b)
            neighbors.setdefault(b, []).append(a)
        for (a, b), idx in mids.items():
            if (len(neighbors.get(a, [])) != 2 or len(neighbors.get(b, [])) != 2
                    or b not in neighbors[a]):
                continue
            before = next(n for n in neighbors[a] if n != b)
            after = next(n for n in neighbors[b] if n != a)
            x, y, z = midpoint[idx - len(xyz)]
            # Fade to linear interpolation before the cap and across the farfield.
            radius = np.hypot(x - .575*y, z)
            weight = np.clip((1.19-y)/.07, 0, 1) * np.clip((.10-radius)/.05, 0, 1)
            midpoint[idx - len(xyz)] += weight*(xyz[a]+xyz[b]-xyz[before]-xyz[after])/16
    nodes.extend(midpoint.tolist())
    centers = {}

    def divide(row, axis=0):
        quad = len(row) == 4
        if axis == (2 if quad else 3):
            yield row
            return
        pairs = AXES[axis, :2 if quad else 4]
        keys = [tuple(sorted((row[i], row[j]))) for i,j in pairs]
        if keys[0] not in mids:
            yield from divide(row, axis+1)
            return
        a, b = row.copy(), row.copy()
        for (i,j), key in zip(pairs, keys):
            a[j] = b[i] = mids[key]
        # Adjacent half-cells inherit splits on transverse edges.
        for other in range(axis+1, 2 if quad else 3):
            for i,j in AXES[other, :2 if quad else 4]:
                if tuple(sorted((row[i], row[j]))) not in mids:
                    continue
                for part in (a,b):
                    key = tuple(sorted((part[i], part[j])))
                    if key not in mids:
                        # A face center must be shared even if reached along another axis.
                        support = tuple(sorted(origins[key[0]] + origins[key[1]]))
                        if support not in centers:
                            centers[support] = len(nodes)
                            origins.append(support)
                            center = (xyz[list(support)].mean(axis=0) if curved_edges is None
                                      else np.mean([nodes[k] for k in key], axis=0))
                            nodes.append(center.tolist())
                        mids[key] = centers[support]
        yield from divide(a, axis+1)
        yield from divide(b, axis+1)

    origins = [(i,) for i in range(len(xyz))] + list(mids)
    def mesh(rows):
        return np.array([child for row in rows.tolist() for child in divide(row)])
    refined = mesh(cells)
    boundary = {k: mesh(v) for k,v in markers.items()}
    return np.array(nodes), refined, boundary


def validate(xyz, cells, markers):
    """Reject cracked meshes and reversed or degenerate center Jacobians."""
    faces = np.array([[0,1,2,3],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]])
    rows = np.sort(cells[:,faces].reshape(-1,4), axis=1)
    unique, counts = np.unique(rows, axis=0, return_counts=True)
    wall = np.sort(np.concatenate(list(markers.values())), axis=1)
    if (counts.max() > 2 or len(wall) != sum(counts == 1)
            or not np.array_equal(np.unique(wall, axis=0), unique[counts == 1])):
        raise ValueError("Exterior faces do not match markers")
    vectors = (xyz[cells[:, AXES[:, :, 1]]] - xyz[cells[:, AXES[:, :, 0]]]).mean(axis=2)
    minimum = np.linalg.det(vectors).min()
    if not np.isfinite(minimum) or minimum <= 0:
        raise ValueError(f"Invalid center Jacobian {minimum}")
    return float(minimum)


def _grade_sheet(xyz, cells, markers, links, outside, cuts):
    """Insert stations from the outer end inwards, preserving shared wake nodes."""
    outward = np.isin(links, outside)
    if not (outward.sum(axis=1) == 1).all():
        raise ValueError("Ambiguous wall sheet orientation")
    inner, outer = links[~outward], links[outward]
    for fraction in reversed(cuts):
        points = xyz[inner] + fraction * (xyz[outer] - xyz[inner])
        new = np.arange(len(xyz), len(xyz) + len(inner))
        # One direction only. split appends one node per link in input order.
        links = np.sort(links, axis=1)
        xyz, cells, markers = split(xyz, cells, markers, links)
        if len(xyz) != new[-1] + 1:
            raise ValueError("Intersecting wall sheets")
        xyz[new] = points
        links = np.column_stack((inner, new))
    return xyz, cells, markers


def grade_wall(xyz, cells, markers, *, fine):
    """Subdivide the two innermost sheets on the pinned nose mesh only."""
    edges, groups = edge_groups(cells)
    lengths = np.linalg.norm(xyz[edges[:, 1]] - xyz[edges[:, 0]], axis=1)
    # Each sheet continues through the wake, where wall membership alone
    # cannot distinguish inward from outward edges. Use the next sheet.
    order = sorted(np.unique(groups), key=lambda k: np.median(lengths[groups == k]))
    first, second, third = (edges[groups == k] for k in order[:3])
    wing = markers["WING"]
    if (any(len(s) != 5063 for s in (first, second, third))
            or not np.isin(wing, first).all() or np.isin(wing, second).any()):
        raise ValueError("Unexpected nose mesh wall stack")
    cuts = (.055, .145, .295, .545) if fine else (.25, .55)
    xyz, cells, markers = _grade_sheet(xyz, cells, markers, first, second, cuts)
    xyz, cells, markers = _grade_sheet(xyz, cells, markers, second, third, (.4,))
    if not np.array_equal(markers["WING"], wing):
        raise ValueError("Wall refinement changed the wing")
    return xyz, cells, markers


def spread_wake(xyz):
    """Open the thin wake beyond the trailing edge, leaving the wing fixed."""
    x, y, z = xyz.T
    ramp = np.clip((x - 1.2) / 2.8, 0, 1)
    span = np.clip((2.0 - y) / .6, 0, 1)
    # Smooth, odd, monotone map in z. Restore roughly the original first
    # spacing downstream and reduce the displacement to zero by |z| = 0.1 m.
    out = xyz.copy()
    out[:, 2] += (18 * ramp**2 * (3 - 2*ramp) * span**2 * (3 - 2*span)
                  * z / (1 + abs(z) / .0003) * np.maximum(0, 1 - abs(z) / .1)**2)
    return out


def flagged_corners(xyz, cells):
    """Count hexes with a nonpositive trilinear Jacobian at any corner."""
    stencil = np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],
                        [0,0,1],[1,0,1],[1,1,1],[0,1,1]])
    bad = np.zeros(len(cells), dtype=bool)
    for i, corner in enumerate(stencil):
        adjacent = np.where((stencil != corner).sum(axis=1) == 1)[0]
        order = np.argsort(np.argmax(stencil[adjacent] != corner, axis=1))
        vectors = xyz[cells[:, adjacent[order]]] - xyz[cells[:, i, None]]
        bad |= np.linalg.det(vectors * (1 - 2 * corner)[None, :, None]) <= 0
    return int(bad.sum())


def refine(source, target, *, nose=False, wall=None, wake=False):
    if (wake and not nose) or (wall is not None and (not nose or wall not in ("wall", "wall-medium"))):
        raise ValueError("Wall refinement requires the nose grid")
    xyz, cells, markers = read_mesh(source)
    edges, group = edge_groups(cells)
    root = np.isin(edges, markers["WING"]).all(1) & (xyz[edges,1] == 0).all(1)
    chord = np.unique(group[root])
    # Close over entire sheets. Select span sheets by wall midpoint.
    outer = np.isin(edges, markers["WING"]).all(1) & (xyz[edges,1].mean(1) > 1.02)
    selected = np.unique(group[outer])
    selected = np.union1d(chord, selected)
    def leading(groups, links, on_root, limit):
        at_nose = on_root & (xyz[links,0].mean(1) < limit)
        return links[np.isin(groups, groups[at_nose])]

    xyz, cells, markers = split(xyz, cells, markers, edges[np.isin(group, selected)],
                                leading(group, edges, root, .06) if nose else None)
    if nose:
        validate(xyz, cells, markers)
        edges, group = edge_groups(cells)
        root = np.isin(edges, markers["WING"]).all(1) & (xyz[edges,1] == 0).all(1)
        xyz, cells, markers = split(xyz, cells, markers, leading(group, edges, root, .025),
                                    leading(group, edges, root, .04))
    if wall:
        validate(xyz, cells, markers)
        xyz, cells, markers = grade_wall(xyz, cells, markers, fine=wall != "wall-medium")
    if wake:
        shifted = spread_wake(xyz)
        if not np.array_equal(shifted[markers["WING"]], xyz[markers["WING"]]):
            raise ValueError("Wake adjustment changed the wing")
        xyz = shifted
    minimum = validate(xyz, cells, markers)
    with target.open("x", newline="\n") as f:
        f.write(f"NDIME= 3\nNELEM= {len(cells)}\n")
        np.savetxt(f, np.c_[cells, np.arange(len(cells))], fmt="12 " + " ".join(["%d"]*9))
        f.write(f"NPOIN= {len(xyz)}\n")
        np.savetxt(f, np.c_[xyz, np.arange(len(xyz))], fmt="%.16e %.16e %.16e %d")
        f.write("NMARK= 3\n")
        for name, block in markers.items():
            f.write(f"MARKER_TAG= {name}\nMARKER_ELEMS= {len(block)}\n")
            np.savetxt(f, block, fmt="9 %d %d %d %d")
    return dict(cells=len(cells), points=len(xyz), wall=len(markers["WING"]),
                minimum_center_jacobian=minimum, sheets=len(selected),
                cells_with_nonpositive_corner=flagged_corners(xyz, cells))
