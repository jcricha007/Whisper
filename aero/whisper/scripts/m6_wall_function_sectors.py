"""Experimental wall-function M6 sectors. Separate from all wall-resolved gates."""
import argparse
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
SEC = runpy.run_path(str(HERE / "m6_wall_sectors.py"))
S, P, DATA = SEC["S"], SEC["P"], SEC["DATA"]
SHAPE = (8, 4)
DEPTH = 17  # ten straight rows, three two-row transitions, external cap
TRANSITIONS = 3
MINIMUM, MAXIMUM = .0012, .0024
PITCH = (.003, .0022)
ENVELOPE = (DEPTH - 1) * MAXIMUM


def axes(first):
    """Vary both pitches and local first height while meeting one outer surface."""
    first = np.asarray(first, dtype=float)
    if first.shape not in ((9,), (9, 5)):
        raise ValueError("Unsupported modeled-wall thickness.")
    dx = PITCH[0] * np.array([.90, .96, 1.04, 1.10, 1.10, 1.04, .96, .90])
    x = np.r_[0., np.cumsum(dx)]
    y = np.tile(PITCH[1] * np.array([-2., -.95, 0., .95, 2.]), (9, 1))
    return x - x[4], y, offsets(first)


def offsets(first):
    """Give every wall node a separate growth ratio with the same final distance."""
    first = np.asarray(first, dtype=float)
    if (not first.size or not np.isfinite(first).all()
            or first.min() < MINIMUM or first.max() > MAXIMUM):
        raise ValueError("Unsupported modeled-wall thickness.")
    shape = first.shape
    first = first.ravel()
    lo, hi = np.ones_like(first), np.full_like(first, 1.3)
    for _ in range(52):
        ratio = (lo + hi) / 2
        short = (first[:, None] * ratio[:, None] ** np.arange(DEPTH-1)).sum(1) < ENVELOPE
        lo, hi = np.where(short, ratio, lo), np.where(short, hi, ratio)
    offsets = np.cumsum(np.c_[np.zeros_like(first), first[:, None] * lo[:, None] ** np.arange(DEPTH)], axis=1)
    if not np.allclose(offsets[:, -2], ENVELOPE, rtol=1e-12, atol=0):
        raise ValueError("Variable columns miss the common envelope.")
    return offsets.reshape(*shape, DEPTH + 1)


def geometry(model, surface, site, first):
    index, cells = S["topology"](DEPTH, True, shape=SHAPE, transitions=TRANSITIONS)
    mask, a, b, boundary = S["census"](index, cells, DEPTH, True, shape=SHAPE, transitions=TRANSITIONS)
    joins = SEC["connectivity"](index, cells, (a, b), boundary[0], shape=SHAPE, cuts=((0, 4), (1, 2)))
    nodes = SEC["coordinates"](model, surface, site, index, axes(first))
    for face in nodes[boundary[0]]:
        S["_geometry"](face)
    area = np.linalg.norm(S["QUAD"](nodes[boundary[0]])[1], axis=1).sum()
    metrics = S["metrics"](nodes, cells, mask, a, b)
    if not SEC["acceptable"](metrics) or not math.isfinite(area) or area <= 0:
        raise ValueError(f"Rejected modeled-wall sector at {site}: {metrics}")
    return (nodes, cells, boundary), dict(**metrics, **joins, site=site, wall_area_m2=float(area),
                                          outer_faces=len(boundary[1]), coarsened=True)


def estimate(cases, joined):
    """Extrapolate the smallest site footprint over the original joined wall."""
    if set(cases) != {"modeled_" + site for site in P["SITES"]}:
        raise ValueError("Missing modeled-wall sectors.")
    area = joined["wall"]["measured_area"]
    footprint = min(case["wall_area_m2"] for case in cases.values())
    (stack, cap), = {(c["hexes"], c["outer_faces"]) for c in cases.values()}
    if not 0 < footprint < area or not math.isfinite(area):
        raise ValueError("Invalid measured area.")
    count = math.ceil(area / footprint)
    exterior = cap * math.ceil(2 * joined["tetrahedra"] / joined["interface_triangles"])
    return dict(measured_area=area, equivalent_sectors=count, smallest_sector_m2=footprint,
                cells_first_ten=count * math.prod(SHAPE) * 10, cells_stack_with_cap=count * stack,
                exterior_cells=count * exterior, cells_total=count * (stack + exterior),
                budget_bytes_per_cell=260, host_reserve_gib=8)


def run(source, output):
    import gmsh

    if P["digest"](source) != P["STEP_SHA256"] or gmsh.isInitialized() or gmsh.__version__ != "4.15.2":
        raise ValueError("Expected the pinned wing STEP and isolated Gmsh 4.15.2.")
    output = S["fresh"](output)
    half = np.linspace(MINIMUM, MAXIMUM, 5)
    first = np.r_[half, half[-2::-1]]
    cases = {}
    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.option.setString("Geometry.OCCTargetUnit", "M")
        surface = S["skin"](gmsh.model, source)
        original = gmsh.model.getCurrent()
        for site in P["SITES"]:
            gmsh.model.setCurrent(original)
            mesh, row = geometry(gmsh.model, surface, site, first)
            row["endpoint_checks"] = [geometry(gmsh.model, surface, site, np.full(9, value))[1]
                                      for value in (MINIMUM, MAXIMUM)]
            key = "modeled_" + site
            row["export"] = S["export"](gmsh, output / (key + ".msh"), *mesh)
            cases[key] = row
            gmsh.model.remove()
    finally:
        gmsh.finalize()
    joined = DATA / "joined-wing.json"
    result = dict(scope="Modeled-wall spacing controls only. No wing, solved y+ or wall-resolved credit.",
                  step_sha256=P["STEP_SHA256"], gmsh=gmsh.__version__, joined_sha256=P["digest"](joined),
                  shape=list(SHAPE), first_heights_m=first.tolist(), envelope_m=ENVELOPE,
                  transitions=TRANSITIONS, wall_treatment="wall_function", y_plus_band=[30, 300],
                  cases=cases, memory=estimate(cases, json.loads(joined.read_bytes())),
                  full_wing_admitted=False, flow_started=False)
    with (output / "manifest.json").open("x", encoding="utf8", newline="\n") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
        stream.write("\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original reference geometry.stp before normalization")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print("Array counts only. Use check_m6_memory.py --wall-function for solver memory planning.")
    print(json.dumps(run(args.source, args.output)["memory"], indent=2))
