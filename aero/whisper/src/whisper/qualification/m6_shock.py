"""Fixed-skin experiments on the matched ONERA outboard mesh."""
from itertools import combinations

import numpy as np

from .capture import digest
from .m6_mixed import read_grid, validate_grid, write_grid

CONTROL = "cad-outer-cap-shock-ports"
TRIALS = {"cad-normal": (True, False), "cad-volume": (False, True),
          "cad-coupled": (True, True), "cad-nested": (True, True)}


def split_layers(x, cells, markers, count=6):
    """Bisect complete outer prism sheets, including their symmetry trace."""
    wing = markers["WING"][5]
    stack = cells[13].reshape(-1, len(wing), 6)
    rim = markers["SYMMETRY"][9].reshape(len(stack), -1, 4)
    if (not 0 < count < len(stack) or not np.array_equal(stack[0, :, :3], wing)
            or not np.array_equal(stack[1:, :, :3], stack[:-1, :, 3:])):
        raise ValueError("Invalid prism stack")
    points, layers, sides = [x], [stack[:-count].reshape(-1, 6)], [rim[:-count].reshape(-1, 4)]
    offset = len(x)
    for p, q in zip(stack[-count:], rim[-count:], strict=True):
        ids, first = np.unique(p[:, :3].ravel(), return_index=True)
        upper = p[:, 3:].ravel()[first]
        mid = np.full(len(x), -1, dtype=int)
        mid[ids] = offset + np.arange(len(ids))
        points.append(.5*(x[ids]+x[upper]))
        offset += len(ids)
        center = mid[p[:, :3]]
        side = mid[q[:, :2]]
        if side.min() < 0:
            raise ValueError("Inconsistent symmetry trace")
        layers.extend((np.c_[p[:, :3], center], np.c_[center, p[:, 3:]]))
        sides.extend((np.c_[q[:, :2], side[:, ::-1]], np.c_[side, q[:, 2:]]))
    cells[13] = np.vstack(layers)
    markers["SYMMETRY"][9] = np.vstack(sides)
    return np.vstack(points)


PAIRS = np.array(list(combinations(range(4), 2)))


def longest_first(tets, edges, first_id):
    """Split each marked edge in every incident tet, in a single global order."""
    keys = edges[:, 0]*first_id + edges[:, 1]
    order = np.argsort(keys)
    sorted_keys = keys[order]
    if not len(keys) or (edges[:, 0] >= edges[:, 1]).any() or (np.diff(sorted_keys) <= 0).any():
        raise ValueError("Missing, reversed or duplicate edges")
    ids = np.sort(tets[:, PAIRS], axis=2)
    wanted = ids[:, :, 0]*first_id + ids[:, :, 1]
    idx = np.searchsorted(sorted_keys, wanted).clip(max=len(keys)-1)
    ranks = np.where(sorted_keys[idx] == wanted, order[idx], len(keys))
    active = np.min(ranks, axis=1) < len(keys)
    children = []
    for row, rank in zip(tets[active], ranks[active], strict=True):
        parts = [row.tolist()]
        for k in sorted(rank[rank < len(keys)].tolist()):
            a, b = edges[k].tolist()
            more = []
            for part in parts:
                if a in part and b in part:
                    other = part.copy()
                    part[part.index(a)] = first_id+k
                    other[other.index(b)] = first_id+k
                    more.append(other)
            parts.extend(more)
        children.extend(parts)
    return np.vstack((tets[~active], np.asarray(children, dtype=int)))


def core_metrics(x, tets):
    p, y, z = x[tets].mean(axis=1).T
    xc = (p - .57735*y)/np.maximum(.4, .810492 - .29642*y)
    rows = tets[(y >= 1.17) & (y < 1.196) & (xc >= .14) & (xc < .22) & (z >= .019) & (z < .026)]
    edges = np.unique(np.sort(rows[:, PAIRS].reshape(-1, 2)), axis=0)
    length = np.linalg.norm(x[edges[:, 0]]-x[edges[:, 1]], axis=1)
    p50, p95 = np.quantile(length*1000, [.5, .95])
    return dict(cells=len(rows), median_mm=float(p50), p95_mm=float(p95))


def refine_volume(x, tets, prisms, markers, *, nested=False):
    """Bisect interior edges around the shock, protecting the interface and all markers."""
    protected = np.zeros(len(x), dtype=bool)
    protected[prisms.ravel()] = True
    for group in markers.values():
        for faces in group.values():
            protected[faces.ravel()] = True
    edges = np.unique(np.sort(tets[:, PAIRS].reshape(-1, 2)), axis=0)
    edges = edges[~protected[edges].all(axis=1)]
    a, b = x[edges[:, 0]], x[edges[:, 1]]
    length = np.linalg.norm(a-b, axis=1)
    mid = .5*(a+b)
    p, y, z = mid.T
    chord = np.maximum(.4, .810492 - .29642*y)
    if nested:
        distance = np.maximum.reduce([np.abs(p-.57735*y-.18*chord)-.04*chord,
                                      1.17-y, y-1.196, .019-z, z-.026])
        threshold = .00090
    else:
        distance = np.maximum.reduce([np.abs(p-.57735*y-.185*chord)-.055*chord,
                                      1.16-y, y-1.21, .014-z, z-.035])
        threshold = .00138
    selected = np.flatnonzero((distance <= .005) & (length > threshold+.55*np.maximum(0, distance)))
    ids = selected[np.argsort(-length[selected], kind="stable")]
    new_x = np.vstack((x, mid[ids]))
    new_tets = longest_first(tets, edges[ids], len(x))
    return new_x, new_tets, dict(split_edges=len(ids), before=core_metrics(x, tets),
                                 after=core_metrics(new_x, new_tets))


def shock_grid(source, target, variant):
    from .su2_m6 import VARIANTS

    pin = VARIANTS[CONTROL][0]
    if digest(source) != pin:
        raise ValueError("Unexpected outboard control")
    normal, volume = TRIALS[variant]
    x, cells, markers = read_grid(source)
    wing = markers["WING"][5]
    surface = x[wing]
    details = {}
    if volume:
        x, cells[10], details = refine_volume(x, cells[10], cells[13], markers)
    if normal:
        x = split_layers(x, cells, markers)
    if variant == "cad-nested":
        x, cells[10], details["nested"] = refine_volume(x, cells[10], cells[13], markers, nested=True)
    if not np.array_equal(surface, x[markers["WING"][5]]):
        raise ValueError("Changed wing surface")
    info = validate_grid(x, cells, markers)
    write_grid(target, x, cells, markers)
    return dict(info, **details, parent=pin, layers=len(cells[13])//len(wing),
                wing_nodes=len(np.unique(wing)), wing_faces=len(wing))


def factor_effects(skins, matched):
    """Two paired effects and their interaction on identical surface nodes."""
    from .m6_drag import sensitivity, COS, SIN
    from .m6_surface import dual_normals

    names = (CONTROL, "cad-normal", "cad-volume", "cad-coupled", "cad-nested")
    if any(n not in skins or n not in matched for n in names):
        raise ValueError("Expected the control and four matched refinement trials")
    base = matched[CONTROL]
    points, faces, cp = skins[CONTROL]
    area = base["surface_loads"]["reference_area_m2"]
    normals = dual_normals(points, faces)
    weights = -normals[:, [0, 2]]*[COS, SIN]/area
    results = []
    for name in names:
        xyz, triangles, field = skins[name]
        report = matched[name]
        change = sensitivity(base, report)
        if (not np.array_equal(points, xyz) or not np.array_equal(faces, triangles)
                or not change["equal_budget"] or area != change["area_m2"]):
            raise ValueError("Expected the same surface, area and iteration count")
        axial, vertical = (field-cp) @ weights
        if abs(axial+vertical-change["delta_pressure_cd"]) > 1.e-10:
            raise ValueError("Pressure change does not close on the fixed surface")
        ports = []
        for eta, x in ((.90, .00184), (.99, .17991)):
            value, = [v for s in report["sections"] if s["eta"] == eta and s["side"] == "upper"
                      for u, _, v in s["taps"] if u == x]
            ports.append(value)
        results.append([*ports, change["delta_cl"], axial*1e4, vertical*1e4,
                        change["delta_pressure_cd"]*1e4, change["delta_friction_cd"]*1e4,
                        change["delta_cd"]*1e4])
    keys = ("cp90", "cp99", "CL", "axial_counts", "vertical_counts", "pressure_counts",
            "friction_counts", "drag_counts")
    for label, coeff in [("normal", [-1, 1, 0, 0, 0]), ("volume", [-1, 0, 1, 0, 0]),
                         ("coupled", [-1, 0, 0, 1, 0]), ("interaction", [1, -1, -1, 1, 0]),
                         ("nested_minus_coupled", [0, 0, 0, -1, 1])]:
        yield dict(effect=label, **dict(zip(keys, np.array(coeff) @ results, strict=True)))
