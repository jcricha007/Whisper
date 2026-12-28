"""Inspect M6 prism spacing and face weights without generating a production mesh."""
import argparse
import json
import math
from pathlib import Path
import runpy

import numpy as np

from whisper.qualification.capture import digest

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent / "validation/m6_recovery"
WING = runpy.run_path(str(HERE / "m6_joined_wing.py"))
LIMIT = 0.001


def _quad(points):
    mid = points.mean(axis=1)
    other = np.roll(points, -1, axis=1)
    areas = np.linalg.norm(np.cross(points - mid[:, None], other - mid[:, None]), axis=2)
    centre = mid + ((points + other - 2 * mid[:, None]) * areas[:, :, None]).sum(axis=1) / (
        3 * areas.sum(axis=1)[:, None])
    normal = np.cross(points[:, 2] - points[:, 0], points[:, 3] - points[:, 1]) / 2
    return centre, normal


def prism_centres(points):
    # Volume-weight the five face pyramids about the mean face centre.
    faces = [(points[:, f].mean(axis=1), WING["_areas"](points[:, f]))
             for f in ([0, 2, 1], [3, 4, 5])]
    faces.extend(_quad(points[:, f]) for f in WING["PRISM_SIDES"])
    centres, normals = map(np.asarray, zip(*faces))
    ref = centres.mean(axis=0)
    weights = (normals * (centres - ref)).sum(axis=2)
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Invalid prism face pyramid.")
    return ((.75 * centres + .25 * ref) * weights[:, :, None]).sum(axis=0) / weights.sum(axis=0)[:, None]


def _low_weight(fc, normal, a, b):
    u = ((fc - a) * normal).sum(axis=1)
    v = ((b - fc) * normal).sum(axis=1)
    if not np.isfinite(u * v).all() or np.any(u * v <= 0):
        raise ValueError("Cell centres must bracket their internal face.")
    return np.minimum(abs(u), abs(v)) / (abs(u) + abs(v)) < .05


def _pairs(faces):
    ordered = np.ascontiguousarray(np.sort(faces, axis=1))
    keys = ordered.view(np.dtype((np.void, ordered.dtype.itemsize * faces.shape[1]))).ravel()
    ids = np.argsort(keys)
    pair = keys[ids[:-1]] == keys[ids[1:]]
    if (pair[1:] & pair[:-1]).any():
        raise ValueError("Non-manifold face.")
    return ids[:-1][pair], ids[1:][pair]


def weight_estimate(nodes, tets, columns, boundary_faces):
    n, depth, _ = columns.shape
    pc = np.array([prism_centres(nodes[layer]) for layer in columns.transpose(1, 0, 2)])
    tc = nodes[tets].mean(axis=1)
    faces = np.vstack([columns[:, -1, 3:], tets[:, WING["TET_FACES"]].reshape(-1, 3)])
    i, j = _pairs(faces)
    lo, hi = np.minimum(i, j), np.maximum(i, j)
    interface = lo < n
    if interface.sum() != n or (hi < n).any():
        raise ValueError("Incomplete mixed interface.")
    triangles = nodes[faces[lo]]
    left = np.empty((len(lo), 3))
    left[interface] = pc[-1, lo[interface]]
    left[~interface] = tc[(lo[~interface] - n) // 4]
    bad = _low_weight(triangles.mean(axis=1), WING["_areas"](triangles), left, tc[(hi - n) // 4])
    # The validated extrusions share the same wall edges in every row.
    edges = columns[:, 0, :3][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    a, b = _pairs(edges)
    lateral, normal = [], []
    for row, layer in enumerate(columns.transpose(1, 0, 2)):
        side = layer[:, WING["PRISM_SIDES"]].reshape(-1, 4)
        low = _low_weight(*_quad(nodes[side[a]]), pc[row, a // 3], pc[row, b // 3])
        lateral.append(int(low.sum()))
        if row:
            base = nodes[layer[:, :3]]
            low = _low_weight(base.mean(axis=1), WING["_areas"](base), pc[row - 1], pc[row])
            normal.append(int(low.sum()))
    internal = len(i) + len(a) * depth + n * (depth - 1)
    if 2 * internal + sum(boundary_faces.values()) != 5 * n * depth + 4 * len(tets):
        raise ValueError("Incomplete internal face inventory.")
    return dict(internal_faces=internal, threshold=.05, tetrahedron_pairs=int(bad[~interface].sum()),
                mixed=int(bad[interface].sum()), prism_sides_by_row=lateral, prism_caps_by_pair=normal,
                total=int(bad.sum()) + sum(lateral) + sum(normal))


def _row_quality(bottom, top, sides, is_wall):
    faces = np.concatenate((bottom, top), axis=1)[:, WING["PRISM_SIDES"]]
    side = np.cross(faces[:, :, 2] - faces[:, :, 0], faces[:, :, 3] - faces[:, :, 1]) / 2
    vectors = np.concatenate((WING["_areas"](bottom)[:, None], WING["_areas"](top)[:, None], side), axis=1)
    mask = np.zeros(vectors.shape[:2], dtype=bool)
    mask[:, 0], mask[:, 2:] = is_wall, sides
    return WING["_quality"](vectors, mask)


def _profile(bottom, outer, sides, heights):
    start = bottom
    counts = []
    failed = np.zeros(len(bottom), dtype=bool)
    for i, fraction in enumerate(np.cumsum(heights) / math.fsum(heights)):
        end = bottom + (outer - bottom) * fraction
        low = _row_quality(start, end, sides, i == 0) < LIMIT
        counts.append(int(low.sum()))
        failed |= low
        start = end
    return dict(prisms=len(bottom) * len(heights), failed=sum(counts), below_by_row=counts,
                columns_clear=int((~failed).sum()), first_height=float(heights[0]))


def spacing(nodes, columns, sides):
    heights = WING["PATCH"]["recipe"]()[1]
    total = math.fsum(heights)
    wall, top = nodes[columns[:, 0, :3]], nodes[columns[:, -1, 3:]]
    profiles = {"original": heights, "level_tail": WING["PATCH"]["level_tail"](heights),
                "fixed_first_ten": np.r_[heights[0], np.full(9, (total - heights[0]) / 9)],
                "uniform_ten": np.full(10, total / 10)}
    profiles = {name: _profile(wall, top, sides, rows) for name, rows in profiles.items()}

    # Each footprint represents one interior sample per parent triangle.
    # Scaling about the centroid is a local sensitivity check only.
    bins = WING["catalog"]("tmr-onera-m6-2308")["wall_bins"]
    span = wall.mean(axis=1)[:, 1] / WING["FULL_SEMISPAN"]
    area = np.linalg.norm(WING["_areas"](wall), axis=1)
    totals = np.histogram(span, bins, weights=area)[0]
    if np.any(totals <= 0) or not math.isclose(totals.sum(), area.sum(), rel_tol=1e-10):
        raise ValueError("Incomplete span coverage.")
    samples = []
    for factor in (1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 400, 420, 512):
        valid = np.ones(len(wall), dtype=bool)
        mask = sides if factor == 1 else np.zeros_like(sides)
        for i in range(10):
            def scaled(triangles):
                centre = triangles.mean(axis=1, keepdims=True)
                return centre + (triangles - centre) / factor

            row = columns[:, i]
            valid &= _row_quality(scaled(nodes[row[:, :3]]), scaled(nodes[row[:, 3:]]),
                                  mask, i == 0) >= LIMIT
            if not valid.any():
                break
        good = np.histogram(span[valid], bins, weights=area[valid])[0] / totals
        samples.append(dict(edge_divisor=factor, projected_prisms_ten_rows=10 * len(wall) * factor**2,
                            columns_clear=int(valid.sum()), sampled_area_by_bin=good.tolist(),
                            minimum_fraction=float(good.min())))
    return dict(profiles=profiles, span_bins=bins, samples=samples)

def _read(gmsh, path, reference):
    if path.is_symlink() or digest(path) != reference["msh_sha256"]:
        raise ValueError("Expected the recorded M6 control.")
    gmsh.clear()
    gmsh.open(str(path))
    mesh = gmsh.model.mesh
    tags, xyz, _ = mesh.getNodes()
    nodes = np.full((int(tags.max()) + 1, 3), np.nan)
    nodes[tags] = xyz.reshape(-1, 3)
    wall = np.vstack([mesh.getElementsByType(2, t)[1].reshape(-1, 3)
                      for dim, g in gmsh.model.getPhysicalGroups(2)
                      if gmsh.model.getPhysicalName(dim, g) == "wing"
                      for t in gmsh.model.getEntitiesForPhysicalGroup(dim, g)])
    columns, sides = WING["columns"](wall, mesh.getElementsByType(6)[1].reshape(-1, 6),
                                    mesh.getElementsByType(3)[1].reshape(-1, 4), reference["prism_layers"])
    tets = mesh.getElementsByType(4)[1].reshape(-1, 4)
    if digest(path) != reference["msh_sha256"]:
        raise ValueError("Control changed during review.")
    return nodes, tets, columns, sides


def run(original, exterior):
    import gmsh

    if gmsh.isInitialized() or gmsh.__version__ != "4.15.2":
        raise RuntimeError("Use an isolated Gmsh 4.15.2 process.")
    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        report = dict(scope="Diagnostic estimates. No generated refinement, solve or admission.", weights={})
        for path, name in ((original, "joined-wing"), (exterior, "exterior-wing")):
            reference = json.loads((EVIDENCE / (name + ".json")).read_bytes())
            nodes, tets, columns, sides = _read(gmsh, path, reference)
            if path == original:
                corners = nodes[columns]
                report["spacing"] = spacing(nodes, columns, sides)
                rows = report["spacing"]["profiles"]["original"]["below_by_row"]
                if rows != reference["determinant_estimate"]["prisms_below_by_layer"]:
                    raise ValueError("Failed to reproduce the original row counts.")
            elif not np.array_equal(nodes[columns], corners):
                raise ValueError("The exterior change affected prism coordinates.")
            weights = weight_estimate(nodes, tets, columns, reference["boundary_faces"])
            report["weights"][name] = dict(msh_sha256=reference["msh_sha256"], **weights)
        report["identical_prism_corners"] = True
        return report
    finally:
        gmsh.finalize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("exterior", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    output = run(args.original, args.exterior)
    with args.report.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(json.dumps(output, allow_nan=False, indent=2) + "\n")
    print("Spacing report", args.report)
