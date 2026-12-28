"""Conforming local refinement with the rest of the parent mesh held fixed."""
from itertools import combinations

import numpy as np

from .capture import digest
from .m6_mixed import read_grid, validate_grid, write_grid
from .m6_surface import SEMISPAN, prism_stacks


CONTROL = "cad-series-f"
VARIANT = "cad-series-fixed"
TIP = "cad-series-tip"
LAYERS = 23


def split(rows, edges, first):
    """Subdivide marked edges in incident triangles or tets in the same order.

    Use four similar triangles on a fully marked face. In tetrahedra the
    opposite vertex remains the apex. Partial faces use longest edge first.
    """
    keys = np.sort(edges, axis=1)
    keys = keys[:, 0]*first + keys[:, 1]
    order = np.argsort(keys)
    lookup = keys[order]
    if not len(keys) or np.any(np.diff(lookup) <= 0):
        raise ValueError("Expected distinct marked edges")
    hits = {}
    for a, b in combinations(range(rows.shape[1]), 2):
        u, v = rows[:, a], rows[:, b]
        pair = np.minimum(u, v)*first + np.maximum(u, v)
        loc = np.searchsorted(lookup, pair).clip(max=len(keys)-1)
        for idx in np.flatnonzero(lookup[loc] == pair):
            hits.setdefault(idx, []).append((int(order[loc[idx]]), a, b))
    result = rows.copy()
    extra = []
    for idx, marks in sorted(hits.items()):
        original = rows[idx].tolist()
        if len(marks) >= 3:
            mid = {(a, b): first+k for k, a, b in marks}
            positions = sorted({p for edge in mid for p in edge})
            if len(positions) != 3:
                raise ValueError("Marked edges must share a single interface face")
            a, b, c = positions
            ab, ac, bc = mid[a,b], mid[a,c], mid[b,c]
            parts = []
            for triangle in ((original[a], ab, ac), (ab, original[b], bc),
                             (ac, bc, original[c]), (bc, ac, ab)):
                part = original.copy()
                part[a], part[b], part[c] = triangle
                parts.append(part)
        else:
            parts = [original.copy()]
            for k, a, b in sorted(marks):
                for part in parts:
                    if part[a] == original[a] and part[b] == original[b]:
                        other = part.copy()
                        part[a] = other[b] = first+k
                        parts.append(other)
                        break
        result[idx] = parts[0]
        extra.extend(parts[1:])
    if not extra:
        raise ValueError("No incident cells")
    return np.vstack((result, extra))


def refine(points, cells, markers, *, tip=False):
    wing = markers["WING"][5]
    x, y, z = points[wing].mean(axis=1).T
    chord = (x-.57735*y)/(.810492-.29642*y)
    if tip:
        patch = wing[(.970*SEMISPAN < y) & (y < .9965*SEMISPAN) &
                     (.13 < chord) & (chord < .235) & (z > 0)]
    else:
        patch = wing[(.16*SEMISPAN < y) & (y < .24*SEMISPAN) &
                     (.55 < chord) & (chord < .68) & (z > 0)]
    edges = np.stack([patch, np.roll(patch, -1, axis=1)], axis=-1).reshape(-1, 2)
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    lengths = np.linalg.norm(points[edges[:, 0]]-points[edges[:, 1]], axis=1)
    edges = edges[np.argsort(-lengths, kind="stable")]
    new_wing = split(wing, edges, len(points))
    stop = LAYERS*len(wing)
    stack = cells[13][:stop].reshape(LAYERS, len(wing), 6)
    prism_stacks(points, wing, cells[13][:stop])
    # Lift the exact same surface triangulation through every wall sheet.
    vertices, indices = np.unique(wing, return_index=True)
    ids = np.arange(len(points)+len(edges))
    coordinates = [points]
    levels = []
    first = len(points)
    for level in range(LAYERS+1):
        if level:
            ids[vertices] = stack[level-1, :, 3:].ravel()[indices]
        ids[len(points):] = first + np.arange(len(edges))
        top = ids[edges]
        coordinates.append(points[top].mean(axis=1))
        levels.append(ids[new_wing])
        first += len(edges)
    prisms = [np.c_[a, b] for a, b in zip(levels[:-1], levels[1:], strict=True)]
    prisms.append(cells[13][stop:])
    tets = split(cells[10], top, first-len(edges))
    return np.vstack(coordinates), {10: tets, 13: np.vstack(prisms)}, {**markers, "WING": {5: new_wing}}


def check_fixed(parent, child, *, tip=False):
    """Check saved coordinates and ordered connectivity, including transition cells."""
    old, before, original = parent
    points, after, markers = child
    if not np.array_equal(old, points[:len(old)]):
        raise ValueError("Parent coordinates changed")
    for name in ("FARFIELD", "SYMMETRY"):
        if (original[name].keys() != markers[name].keys() or
                any(not np.array_equal(rows, markers[name][k]) for k, rows in original[name].items())):
            raise ValueError("Outer boundary changed")
    limit = (.96 if tip else .30)*SEMISPAN
    protected = np.less_equal if tip else np.greater_equal
    counts = {}
    def compare(key, a, b):
        left = a[protected(old[:, 1], limit)[a].any(axis=1)]
        right = b[protected(points[:, 1], limit)[b].any(axis=1)]
        if not np.array_equal(left, right):
            raise ValueError(f"{'Inboard' if tip else 'Outer'} {key} changed")
        counts[key] = len(left)
    compare("wing_faces", original["WING"][5], markers["WING"][5])
    compare("prisms", before[13], after[13])
    compare("tetrahedra", before[10], after[10])
    new = points[len(old):]
    eta = new[:, 1]/SEMISPAN
    if tip:
        chord = (new[:, 0]-.57735*new[:, 1])/(.810492-.29642*new[:, 1])
        if (not len(new) or not np.isfinite(new).all()
                or eta.min() <= .96 or eta.max() > 1 or new[:, 2].min() <= 0
                or chord.min() < .12 or chord.max() > .245):
            raise ValueError("Unexpected tip refinement extent")
        return dict(inboard_unchanged=counts, protected_eta=.96, original_nodes=len(old),
                    added_nodes=len(new), added_eta=[float(eta.min()), float(eta.max())],
                    added_xc=[float(chord.min()), float(chord.max())])
    if not len(new) or eta.min() < .15 or eta.max() > .25 or new[:, 2].min() <= 0:
        raise ValueError("Unexpected refinement extent")
    return dict(outer_unchanged=counts, protected_eta=.30, original_nodes=len(old),
                added_nodes=len(new), added_eta=[float(eta.min()), float(eta.max())])


def fixed_grid(source, target, *, tip=False):
    from .su2_m6 import VARIANTS
    pin = VARIANTS["cad-series-interior2" if tip else CONTROL][0]
    if digest(source) != pin:
        raise ValueError("Expected pinned tip control" if tip else "Expected pinned F control")
    parent = read_grid(source)
    child = refine(*parent, tip=tip)
    write_grid(target, *child)
    del child
    result = read_grid(target)
    info = check_fixed(parent, result, tip=tip)
    points, cells, markers = result
    wing = markers["WING"][5]
    stacks = prism_stacks(points, wing, cells[13][:LAYERS*len(wing)])
    return dict(**validate_grid(*result), **info, variant=TIP if tip else VARIANT, parent=pin,
                sha256=digest(target), layers=LAYERS, stacks=stacks,
                wing_nodes=len(np.unique(wing)), wing_faces=len(wing))
