"""Connected, variable-spacing M6 wall sectors. No flow or campaign changes."""
import argparse
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "validation/m6_recovery"
BUDGET = runpy.run_path(str(HERE / "m6_wall_budget.py"))
S = BUDGET["STRIP"]
P = S["PATCH"]
NX, NY = 2 * S["NX"], S["NY"]
ROWS, TRANSITIONS = 22, 4
LOW, HIGH, PITCH, EDGE = 5., 20.5, 33., 11.
DIGEST = P["digest"]


def columns(scale, rows=ROWS):
    """Preserve local 1.3 growth through ten rows, then cap the heights at fixed thickness."""
    scale = np.asarray(scale, dtype=float)
    if scale.shape != (NX + 1,) or not np.isfinite(scale).all() or min(scale) <= 0 or rows < 10:
        raise ValueError("Invalid scale field.")
    h = scale[:, None] * 1e-6 * 1.3 ** np.arange(rows)
    target = math.fsum(P["recipe"]()[1])
    lo, hi = h[:, 9:10].copy(), h[:, -1:].copy()
    if (h.sum(1) < target).any() or (np.minimum(h, lo).sum(1) > target).any():
        raise ValueError("Cannot preserve envelope with this row count.")
    for _ in range(54):
        mid = (lo + hi) / 2
        under = np.minimum(h, mid).sum(1, keepdims=True) < target
        lo, hi = np.where(under, mid, lo), np.where(under, hi, mid)
    h = np.minimum(h, lo)
    if (not np.allclose(h.sum(1), target, atol=0, rtol=1e-12)
            or (np.diff(h, axis=1) < 0).any() or (h[:, 1:] > 1.30000001 * h[:, :-1]).any()):
        raise ValueError("Invalid layer schedule.")
    return np.c_[np.zeros(len(h)), np.cumsum(np.c_[h, h[:, -1]], axis=1)]


def axes(high=HIGH):
    half_scale = np.geomspace(LOW, high, NX // 2 + 1)
    scale = np.r_[half_scale, half_scale[-2::-1]]
    dx = np.r_[EDGE, np.full(NX - 2, PITCH), EDGE] * np.sqrt(scale[:-1] * scale[1:])
    half = np.r_[0., np.cumsum(np.r_[EDGE, np.full(NY - 2, PITCH), EDGE]) * 1e-6]
    x = np.r_[0., np.cumsum(dx * 1e-6)]
    return x - x[NX // 2], scale[:, None] * (half - half[NY // 2]), columns(scale)


def coordinates(model, surface, site, index, grid):
    x, y, offset = grid
    uv = np.asarray(P["SITES"][site])
    du, dv = model.getDerivative(2, surface, uv).reshape(2, 3)
    u = np.array([1., -np.dot(du, dv) / np.dot(dv, dv)])
    norm = model.getNormal(surface, uv)
    u *= np.sign(np.dot(np.cross(du, dv), norm)) / np.linalg.norm(u[0]*du + u[1]*dv)
    v = np.array([0., 1. / np.linalg.norm(dv)])
    ij, inverse = np.unique(index[:, :2], axis=0, return_inverse=True)
    params = (uv + x[ij[:, 0], None]*u + y[ij[:, 0], ij[:, 1], None]*v).ravel()
    if model.isInside(2, surface, params, parametric=True) != len(ij):
        raise ValueError("Sector leaves the original STEP face.")
    xyz = model.getValue(2, surface, params).reshape(-1, 3)
    normals = model.getNormal(surface, params).reshape(-1, 3)
    if not np.allclose(np.linalg.norm(normals, axis=1), 1.) or (normals @ norm <= 0).any():
        raise ValueError("Invalid surface normals.")
    height = offset[tuple(index.T)] if offset.ndim == 3 else offset[index[:, 0], index[:, 2]]
    return xyz[inverse] + normals[inverse] * height[:, None]


def connectivity(index, cells, pairs, wall, *, shape=(NX, NY), cuts=((0, 16), (0, 32), (0, 48), (1, 8))):
    """Count shared faces through the requested joins and traverse the complete cell graph."""
    a, b = pairs
    columns_ok = BUDGET["SPACING"]["straight_columns"](index, cells, wall)
    if len(columns_ok) != math.prod(shape) or not columns_ok.all():
        raise ValueError("Interrupted near-wall column.")
    seam_faces = []
    for axis, cut in cuts:
        positions = index[cells, axis]
        if ((positions.min(1) < cut) & (positions.max(1) > cut)).any():
            raise ValueError("Cell crosses a sector join.")
        faces = positions[:, S["FACES"]].reshape(-1, 4)
        seam_faces.append(int((faces[a] == cut).all(1).sum()))
    graph = [[] for _ in cells]
    for i, j in zip(a // 6, b // 6):
        graph[i].append(j)
        graph[j].append(i)
    visited, stack = {0}, [0]
    while stack:
        for neighbour in graph[stack.pop()]:
            if neighbour not in visited:
                visited.add(neighbour)
                stack.append(neighbour)
    if len(visited) != len(cells) or min(seam_faces) == 0:
        raise ValueError("Disconnected sector.")
    return dict(connected_cells=len(visited), seam_faces=seam_faces, ten_row_columns=len(columns_ok))


def estimate(faces, joined, stack, cap):
    """Use local density on the measured wall and reserve the area difference at minimum scale."""
    if not faces or not all(math.isfinite(a) and a > 0 and math.isfinite(k) and k >= LOW for a, k in faces):
        raise ValueError("Invalid measured area or scale.")
    area = math.fsum(a for a, _ in faces)
    extra = max(0., joined["wall"]["measured_area"] - area)
    # Lower quarter-step rounding keeps the requested thickness under each proxy.
    weighted = math.fsum(a / min(HIGH, math.floor(k * 4) / 4)**2 for a, k in faces)
    footprint = ((NX - 2)*PITCH + 2*EDGE) * ((NY - 2)*PITCH + 2*EDGE) * 1e-12
    sectors = math.ceil((weighted + extra / LOW**2) / footprint)
    # Extrapolate the original joined exterior using two triangles per cap quad.
    per_cap = math.ceil(2 * joined["tetrahedra"] / joined["interface_triangles"])
    exterior = sectors * cap * per_cap
    total = sectors * stack + exterior
    arrays = BUDGET["BYTES"] + BUDGET["SYSTEM_BYTES"]
    allowance = math.ceil(arrays * 1.25)
    reserve = 8 * 2**30
    planned = total * allowance + reserve
    return dict(measured_area=area, area_difference_at_minimum_scale=extra, equivalent_sectors=sectors,
                cells_first_ten=sectors * NX * NY * 10, cells_stack_with_cap=sectors * stack,
                exterior_per_cap=per_cap, exterior_cells=exterior, cells_total=total,
                array_bytes_per_cell=arrays, budget_bytes_per_cell=allowance, host_reserve_gib=8,
                estimated_gib=planned / 2**30, margin_gib=64 - planned / 2**30,
                max_bytes_per_cell=(64 * 2**30 - reserve) // total,
                stress_320_gib=total * 320 / 2**30 + 8, within_modeled_budget=planned <= 64 * 2**30)


def acceptable(metrics):
    return (metrics["failed"] == 0 and metrics["min_det"] >= .001
            and metrics["min_weight"] >= .05 and metrics["max_nonorthogonality"] < 65
            and metrics["min_volume"] > 0)


def geometry(model, surface, site, high=HIGH, transitions=TRANSITIONS):
    index, cells = S["topology"](ROWS + 1, True, shape=(NX, NY), transitions=transitions)
    mask, a, b, boundary = S["census"](index, cells, ROWS + 1, True, shape=(NX, NY), transitions=transitions)
    details = connectivity(index, cells, (a, b), boundary[0])
    nodes = coordinates(model, surface, site, index, axes(high))
    for face in nodes[boundary[0]]:
        S["_geometry"](face)
    metrics = S["metrics"](nodes, cells, mask, a, b)
    return (nodes, cells, boundary), dict(**metrics, **details, outer_faces=len(boundary[1]),
                                        coarsened=True, site=site, high=high, transitions=transitions)


def run(root, output):
    import gmsh

    source = root / "geometry.stp"
    pin = P["read_json"](DATA / "achieved-wall.json")["source_receipt_sha256"]
    if DIGEST(root / "receipt.json") != pin or DIGEST(source) != P["STEP_SHA256"]:
        raise ValueError("Expected retained level 4 solution and geometry.")
    wall = P["inspect_wing"](root)["wall"]
    faces = BUDGET["projections"](wall, 1e-6)
    if gmsh.isInitialized() or gmsh.__version__ != "4.15.2":
        raise RuntimeError("Use isolated Gmsh 4.15.2.")
    output = S["fresh"](output)
    cases, rejected = {}, []
    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.option.setString("Geometry.OCCTargetUnit", "M")
        surface = S["skin"](gmsh.model, source)
        original = gmsh.model.getCurrent()
        for high, steps in ((21., 4), (HIGH, 5)):
            _, row = geometry(gmsh.model, surface, "nose", high, steps)
            if acceptable(row):
                raise ValueError("Recheck the retained non-orthogonality controls.")
            rejected.append(row)
        for site in P["SITES"]:
            gmsh.model.setCurrent(original)
            mesh, row = geometry(gmsh.model, surface, site)
            if not acceptable(row):
                raise ValueError(f"Failed sector at {site}: {row}")
            key = "sector_" + site
            row["export"] = S["export"](gmsh, output / (key + ".msh"), *mesh)
            gmsh.model.remove()
            cases[key] = row
            print(key, row["hexes"], row["seam_faces"], row["min_det"], flush=True)
    finally:
        gmsh.finalize()
    P["verify"](root, P["KIND"])
    if DIGEST(root / "receipt.json") != pin or DIGEST(source) != P["STEP_SHA256"]:
        raise ValueError("Historical capture changed.")
    joined = DATA / "joined-wing.json"
    sizes = {(case["hexes"], case["outer_faces"]) for case in cases.values()}
    (stack, cap), = sizes
    report = dict(scope="Connected sectors on one STEP face. Frozen friction estimate only.",
                  source_receipt_sha256=pin, step_sha256=P["STEP_SHA256"], gmsh=gmsh.__version__,
                  joined_sha256=DIGEST(joined), measured_faces=len(faces),
                  unsupported_faces=len(wall["geometry_issues"]), rows_without_cap=ROWS,
                  wall_shape=[NX, NY], scales=[LOW, HIGH], interior_pitch=PITCH, edge_pitch=EDGE,
                  wall_thickness=math.fsum(P["recipe"]()[1]), rejected=rejected, cases=cases,
                  memory=estimate(faces, P["read_json"](joined), stack, cap),
                  full_wing_admitted=False, flow_started=False)
    with (output / "manifest.json").open("x", encoding="utf8", newline="\n") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print("Historical array model only. Use check_m6_memory.py for solver memory planning.")
    print(json.dumps(run(args.archive, args.output)["memory"], indent=2))
