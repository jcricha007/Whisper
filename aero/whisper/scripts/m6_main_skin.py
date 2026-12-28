"""Generate the two connected M6 main skins in spanwise slabs. No end caps or flow."""
import argparse
import math
from pathlib import Path
import runpy

import numpy as np

B = runpy.run_path(str(Path(__file__).with_name("m6_leading_edge.py")))
S, W, R, P, DATA = (B[key] for key in ("S", "W", "R", "P", "DATA"))
WIDTH, HALF = 8, 304
END = .995


def template(half):
    """One repeated slab. Right node IDs equal the next slab's left IDs."""
    if half < 8 or half % 4:
        raise ValueError("Both skin widths must contain complete transition blocks.")
    shape = (WIDTH, 2 * half)
    args = dict(shape=shape, transitions=B["TRANSITIONS"])
    index, cells = S["topology"](B["DEPTH"], True, **args)
    order = np.lexsort(index.T[::-1])
    index, cells = index[order], np.argsort(order)[cells].astype(np.int32)
    mask, a, b, (base, cap, side) = S["census"](index, cells, B["DEPTH"], True, **args)
    joins = W["SEC"]["connectivity"](index, cells, (a, b), base, shape=shape,
                                     cuts=((1, half-4), (1, half), (1, half+4)))
    stride = int(np.count_nonzero(index[:, 0] < WIDTH))
    if not np.array_equal(index[stride:, 1:], index[index[:, 0] == 0, 1:]):
        raise ValueError("Slab node sets differ.")
    faces = cells[:, S["FACES"]].reshape(-1, 4)
    def side_ids(x):
        ids = np.flatnonzero((index[faces, 0] == x).all(axis=1))
        return ids[np.lexsort(np.sort(faces[ids], axis=1).T[::-1])]
    left, right = side_ids(0), side_ids(WIDTH)
    reverse = faces[right, ::-1] - stride
    if (not len(left) or len(left) != len(right) or mask.flat[left].any() or mask.flat[right].any()
            or not np.logical_or.reduce([np.all(faces[left] == np.roll(reverse, i, 1), axis=1)
                                         for i in range(4)]).all()):
        raise ValueError("Slab interface orientation mismatch.")
    ends = side[np.ptp(index[side, 0], axis=1) != 0]
    if len(ends) + len(left) + len(right) != len(side):
        raise ValueError("Missing slab boundary.")
    return index, cells, mask, a, b, base, cap, ends, stride, left, right, joins


def assemble(xyz, normals, first, *, progress=False):
    """Audit each slab, then check owner and neighbour geometry across each joint."""
    if (xyz.shape != normals.shape or xyz.shape != first.shape + (3,) or first.ndim != 2
            or (len(first)-1) % WIDTH or len(first) <= WIDTH or first.shape[1] % 2 != 1
            or not np.isfinite(xyz).all() or not np.isfinite(normals).all()
            or not np.allclose(np.linalg.norm(normals, axis=2), 1, rtol=0, atol=1e-10)):
        raise ValueError("Invalid main skin dimensions or normals.")
    half = first.shape[1] // 2
    index, cells, mask, a, b, base, cap, ends, stride, left, right, joins = template(half)
    count = (len(first)-1) // WIDTH
    nodes = np.empty((stride*(count-1) + len(index), 3))
    faces = cells[:, S["FACES"]].reshape(-1, 4)
    previous = None
    rows, side = [], [faces[left]]
    i, j, k = index.T
    for block in range(count):
        offset = block * stride
        start = block * WIDTH
        sub = slice(start, start + WIDTH + 1)
        heights = W["offsets"](first[sub])
        local = xyz[sub][i, j] + normals[sub][i, j] * heights[i, j, k, None]
        if block and not np.array_equal(nodes[offset:offset+len(index)-stride], local[:len(index)-stride]):
            raise ValueError("Discontinuous slab seam.")
        nodes[offset:offset+len(index)] = local
        internal = mask.copy()
        internal.flat[left] = block > 0
        internal.flat[right] = block < count-1
        row, cc, centres, areas = S["metrics"](local, cells, internal, a, b, with_geometry=True)
        if previous is not None:
            owner, centre, area = previous
            if (not np.allclose(centre, centres[left], rtol=0, atol=1e-12)
                    or not np.allclose(area, -areas[left], rtol=0, atol=1e-15)):
                raise ValueError("Seam geometry mismatch.")
            weight, angle = S["interface_quality"](owner, cc[left // 6], centre, area)
            row["min_weight"] = min(row["min_weight"], weight)
            row["max_nonorthogonality"] = max(row["max_nonorthogonality"], angle)
        previous = cc[right // 6], centres[right], areas[right]
        if not W["SEC"]["acceptable"](row):
            raise ValueError(f"Skin slab {block} failed local checks {row}")
        for face in local[base]:
            S["_geometry"](face)
        row["wall_area_m2"] = float(np.linalg.norm(S["QUAD"](local[base])[1], axis=1).sum())
        side.append(ends + offset)
        rows.append(row)
        if progress and (block+1) % 10 == 0:
            print("Checked slabs", block+1, "/", count, flush=True)
    side.append(faces[right] + stride*(count-1))

    def repeat(group):
        return np.concatenate([group + stride*n for n in range(count)])

    boundary = repeat(base), repeat(cap), np.concatenate(side)
    total = count * len(cells)
    pairs = len(a)*count + (count-1)*len(left)
    if (6*total != 2*pairs + sum(map(len, boundary)) or len(boundary[0]) != (len(first)-1)*2*half
            or len(boundary[1])*8 != len(boundary[0]) or total != count*joins["connected_cells"]):
        raise ValueError("Inconsistent skin census.")
    metrics = {key: min(row[key] for row in rows) for key in ("min_det", "min_volume", "min_weight")}
    metrics.update(hexes=total, connected_cells=total, nodes=len(nodes), internal_faces=pairs,
                   failed=sum(r["failed"] for r in rows), coarsened=True,
                   ten_row_columns=joins["ten_row_columns"] * count, outer_faces=len(boundary[1]),
                   side_faces=len(boundary[2]), slabs=count, shared_slab_faces=(count-1)*len(left),
                   seam_faces=[count*v for v in joins["seam_faces"]],
                   min_first_m=float(first.min()), max_first_m=float(first.max()),
                   wall_area_m2=math.fsum(r["wall_area_m2"] for r in rows),
                   volume=math.fsum(r["volume"] for r in rows),
                   max_nonorthogonality=max(r["max_nonorthogonality"] for r in rows))
    return (nodes, repeat(cells), boundary), metrics


SPAN = 432
BLEND = .16


def root_positions(model, edge, v, xyz, nose):
    """Project to the actual root curve. Its parameter runs from aft to nose."""
    p = 1. - v
    for _ in range(7):
        coords = model.getValue(1, edge, p).reshape(-1, 3)
        tangent = model.getDerivative(1, edge, p).reshape(-1, 3)
        p = np.clip(p + np.sum((xyz - coords)*tangent, axis=1)/(tangent**2).sum(1), 0, 1)
    projected = model.getValue(1, edge, p).reshape(-1, 3)
    projected[nose] = model.getValue(1, 21, [0.])
    delta = float(np.linalg.norm(projected - xyz, axis=1).max())
    if (not np.isfinite(delta) or delta > 1e-5 or (projected[:, 1] != 0).any()
            or not (np.diff(p) * (1 if nose == -1 else -1) > 0).all()):
        raise ValueError("Invalid root projection.")
    return projected, delta


def chord_parameters(speed, half, graded):
    near = B["PITCH"]*np.arange(5)/speed[:, None]
    if not graded:
        far = np.linspace(near[:, -1], np.full(len(speed), END), half-3, axis=1)
        return np.concatenate([near[:, :4], far], axis=1)
    # Preserve four intervals on either side of the nose. Grade the next 16.
    weights = np.clip(1 - np.arange(1, half-3, dtype=float)/16, 0., 1.)
    step = (END - near[:, -1:] - weights.sum()*near[:, 1:2]) / (1.-weights).sum()
    far = near[:, -1:] + np.cumsum(near[:, 1:2]*weights + step*(1.-weights), axis=1)
    return np.concatenate([near, far], axis=1)


def grid(model, upper, u, points, target, slope, *, paired, graded, blend):
    if upper != 11 or np.any(np.diff(u) >= 0) or (u[-1] == 0) != paired:
        raise ValueError("Unexpected M6 skin or stations.")
    xyz, normals, shifts = [], [], []
    for t, edge, nose in ((10, 20, -1), (11, 19, 0)):
        boundary = model.getBoundary([(2, t)], oriented=False)
        if (1, 21) not in boundary or (1, edge) not in boundary:
            raise ValueError("Missing CAD seam.")
        dv = model.getDerivative(2, t, np.column_stack([u, u*0]).ravel()).reshape(-1, 2, 3)[:, 1]
        v = chord_parameters(np.linalg.norm(dv, axis=1), HALF, graded)
        if t == 10:
            v = v[:, ::-1]
        uv = np.stack([np.broadcast_to(u[:, None], v.shape), v], axis=-1)
        # The trimmed root is checked against its boundary curve directly.
        interior = uv[:-1] if paired else uv
        if model.isInside(2, t, interior.ravel(), parametric=True) != interior.size//2:
            raise ValueError("Grid leaves a trimmed STEP face.")
        x = model.getValue(2, t, uv.ravel()).reshape(len(u), -1, 3)
        n = model.getNormal(t, uv.ravel()).reshape(len(u), -1, 3)
        if paired:
            x[-1], delta = root_positions(model, edge, v[-1], x[-1], nose)
            shifts.append(delta)
        xyz.append(x)
        normals.append(n)
    xyz, n = B["join_halves"](xyz), B["join_halves"](normals)
    shared = model.getValue(1, 21, u).reshape(-1, 3)
    if not np.allclose(xyz[:, HALF], shared, rtol=0, atol=1e-7):
        raise ValueError("Skin missed the leading edge.")
    first = np.empty(xyz.shape[:2])
    for start in range(0, len(u), WIDTH):
        part = slice(start, start + WIDTH)
        values = R["interpolate"](points, target, xyz[part].reshape(-1, 3), slope=slope)
        first[part] = values.reshape(first[part].shape)
    if paired:
        # Approach the symmetry plane tangentially at every offset, including the cap.
        f = np.clip(xyz[:, :, 1]/blend, 0., 1.)
        n[:, :, 1] *= f**2 * (3 - 2*f)
        n /= np.linalg.norm(n, axis=2, keepdims=True)
    return xyz, n, first, shifts


def mirror(xyz, n, first):
    """Reverse span order as well as reflecting y, retaining one shared root plane."""
    if (np.any(xyz[-1, :, 1] != 0) or np.any(n[-1, :, 1] != 0)
            or np.any(xyz[:-1, :, 1] <= 0) or (len(first)-1) % WIDTH):
        raise ValueError("Invalid mirror plane or block alignment.")
    # All offsets are monotone. The wall and the last cap bound every intermediate y.
    cap = W["offsets"](first)[..., -1]
    if (xyz[:-1, :, 1] + cap[:-1]*n[:-1, :, 1] <= 0).any():
        raise ValueError("A layer crosses the root.")
    flip = np.array([1., -1., 1.])
    return tuple(np.concatenate([v, v[-2::-1]*sign]) for v, sign in
                 ((xyz, flip), (n, flip), (first, 1.)))


def build(gmsh, source, points, target, slope, output, *, paired):
    model = gmsh.model
    upper = S["skin"](model, source)
    limit = 0 if paired else B["BOUNDS"][0]
    stations = SPAN if paired else B["SHAPE"][0]
    u = np.linspace(B["BOUNDS"][1], limit, stations + 1)
    controls = []
    if paired:
        for graded, blend in ((False, .09), (True, BLEND)):
            root = grid(model, upper, u[-WIDTH-1:], points, target, slope,
                        paired=True, graded=graded, blend=blend)
            _, control = B["mesh"](*root[:3])
            controls.append(dict(control, graded=graded, blend_m=blend))
    print("Mapping upper and lower STEP faces", flush=True)
    xyz, n, first, shifts = grid(model, upper, u, points, target, slope,
                                 paired=paired, graded=paired, blend=BLEND)
    if paired:
        xyz, n, first = mirror(xyz, n, first)
    mesh, row = assemble(xyz, n, first, progress=True)
    if paired:
        row["root_shared_faces"] = row["shared_slab_faces"] // (row["slabs"] - 1)
        if not np.array_equal(mesh[0][:, 1] == 0, np.abs(mesh[0][:, 1]) < 1e-12):
            raise ValueError("Root nodes are ambiguous.")
    key = "both_wings" if paired else "main_skin"
    print("Checking Gmsh round trip", row, flush=True)
    row["export"] = S["export"](gmsh, output / (key + ".msh"), *mesh)
    return dict(surfaces=[10, 11], shared_edge=21, mirrored=paired, shape=[len(first)-1, 2*HALF],
                span_bounds=[limit, B["BOUNDS"][1]], end_parameter=END,
                root_shift_m=shifts, root_controls=controls, cases={key: row})


def run(root, output, *, paired):
    from functools import partial
    return B["run"](root, output, generator=partial(build, paired=paired),
                    scope="Main skins only. No tip or trailing-edge closures, exterior or flow.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--both-wings", action="store_true")
    args = cli.parse_args()
    print(run(args.archive, args.output, paired=args.both_wings)["cases"])
