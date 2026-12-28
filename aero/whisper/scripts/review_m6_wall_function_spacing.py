"""Screen a spatial first-height field on the M6 wall-function controls only."""
import argparse
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.spatial import cKDTree

from whisper.qualification.wing_fields import mesh_data

WF = runpy.run_path(str(Path(__file__).with_name("m6_wall_function_sectors.py")))
S, P, DATA = WF["S"], WF["P"], WF["DATA"]
LOW, HIGH = WF["MINIMUM"], WF["MAXIMUM"]
SLOPE = .04


def neighborhood(points, query, slope, omit_self):
    points, query = (np.asarray(v, dtype=float) for v in (points, query))
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 2 or query.ndim != 2
            or query.shape[1] != 3 or not len(query) or not np.isfinite(slope) or slope <= 0
            or not np.isfinite(points).all() or not np.isfinite(query).all()
            or (omit_self and not np.array_equal(query, points))):
        raise ValueError("Invalid wall samples.")
    tree = cKDTree(points)
    nearest = tree.query(query, k=[2 if omit_self else 1])[0].max()
    # A farther point cannot change either extremum once its extra distance
    # penalty exceeds the entire allowed range of target thicknesses.
    radius = nearest + (HIGH - LOW) / slope
    pairs = cKDTree(query).sparse_distance_matrix(tree, radius, output_type="coo_matrix")
    i, j, delta = pairs.row, pairs.col, slope * pairs.data
    if omit_self:
        keep = i != j
        i, j, delta = i[keep], j[keep], delta[keep]
    return i, j, delta, len(points), len(query)


def evaluate(neighbors, target):
    """Midpoint of lower and upper cones, with a bounded spatial gradient."""
    i, j, delta, n, size = neighbors
    target = np.asarray(target, dtype=float)
    if target.shape != (n,) or not np.isfinite(target).all() or target.min() < LOW or target.max() > HIGH:
        raise ValueError("Invalid wall targets.")
    lower = np.full(size, -np.inf)
    upper = np.full(size, np.inf)
    np.maximum.at(lower, i, target[j] - delta)
    np.minimum.at(upper, i, target[j] + delta)
    height = .5 * (lower + upper)
    if not np.isfinite(height).all():
        raise ValueError("Missing support for wall thickness.")
    return np.clip(height, LOW, HIGH)


def interpolate(points, target, query, *, omit_self=False, slope=SLOPE):
    return evaluate(neighborhood(points, query, slope, omit_self), target)


def fractions(wall, predicted):
    """Measured area only. Missing faces and actual layer coverage remain separate gates."""
    area = np.array([r["area_m2"] for r in wall["rows"]])
    eta = np.array([r["eta"] for r in wall["rows"]])
    if predicted.shape != eta.shape or not np.isfinite(predicted).all() or predicted.min() <= 0:
        raise ValueError("Invalid predicted y+.")
    result = []
    for region in wall["regions"][1:]:
        lo, hi = region["span_bounds"]
        keep = (eta >= lo) & ((eta < hi) | ((hi == 1) & (eta == 1)))
        if not keep.any() or not np.isclose(area[keep].sum(), region["area_m2"], rtol=1e-10, atol=0):
            raise ValueError("Inconsistent measured span bin.")
        within = (predicted >= 30) & (predicted <= 300)
        result.append(float(area[keep & within].sum() / area[keep].sum()))
    return dict(fraction_by_bin=result, minimum_fraction=min(result),
                minimum_y_plus=float(predicted.min()), maximum_y_plus=float(predicted.max()))


def choose(wall, points, k):
    """Exploratory fit on one archive. Each predicted face excludes its own target."""
    trials = []
    for slope in (.015, .020, .025, .030, .035, .040, .045, .050, .060, .070):
        neighbors = neighborhood(points, points, slope, True)
        for aim in (100, 110, 120, 130, 140, 145, 150, 155, 160, 165, 170):
            y = evaluate(neighbors, np.clip(aim * k, LOW, HIGH)) / k
            scores = [fractions(wall, multiplier * y)["minimum_fraction"]
                      for multiplier in (.8, 1., 1.2)]
            trials.append(dict(slope=slope, target=aim, minimum_fractions=scores))
    def rank(row):
        scores = row["minimum_fractions"]
        return min(scores), scores[1], -row["slope"], -row["target"]
    return max(trials, key=rank), trials


def mapped_sites(source, points, target, slope):
    import gmsh

    if gmsh.isInitialized() or gmsh.__version__ != "4.15.2":
        raise ValueError("Use isolated Gmsh 4.15.2.")
    sites = {}
    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.option.setString("Geometry.OCCTargetUnit", "M")
        surface = S["skin"](gmsh.model, source)
        index = np.array([(i, j, 0) for i in range(9) for j in range(5)])
        grid = WF["axes"](np.full(9, LOW))
        for site in P["SITES"]:
            xyz = WF["SEC"]["coordinates"](gmsh.model, surface, site, index, grid)
            first = interpolate(points, target, xyz, slope=slope).reshape(9, 5)
            _, row = WF["geometry"](gmsh.model, surface, site, first)
            sites[site] = dict(row, min_first_m=float(first.min()), max_first_m=float(first.max()))
    finally:
        gmsh.finalize()
    return sites


def samples(root):
    pin = P["read_json"](DATA / "achieved-wall.json")["source_receipt_sha256"]
    source = root / "geometry.stp"
    if P["digest"](root / "receipt.json") != pin or P["digest"](source) != P["STEP_SHA256"]:
        raise ValueError("Expected original M6 level 4 capture.")
    wall = P["inspect_wing"](root)["wall"]
    # k is the extrapolated full first cell thickness for y+ = 1 in metres.
    measured = WF["SEC"]["BUDGET"]["projections"](wall, 1e-6)
    k = np.array([factor * 1e-6 for _, factor in measured])
    vertices, faces, _, _, _ = mesh_data(root / "case")
    points = np.array([S["_geometry"]([vertices[i] for i in faces[r["face_id"]]])[1]
                       for r in wall["rows"]])
    return pin, source, wall, points, k


def study(root):
    pin, source, wall, points, k = samples(root)
    selected, trials = choose(wall, points, k)
    slope = selected["slope"]
    target = np.clip(selected["target"] * k, LOW, HIGH)
    predicted = interpolate(points, target, points, slope=slope) / k
    withheld = interpolate(points, target, points, omit_self=True, slope=slope) / k
    sites = mapped_sites(source, points, target, slope)
    P["verify"](root, P["KIND"])
    if P["digest"](root / "receipt.json") != pin:
        raise ValueError("Historical capture changed during review.")
    return dict(scope="Frozen-friction spacing diagnostic. No measured y+ for this layout.",
                source_receipt_sha256=pin, step_sha256=P["STEP_SHA256"], selected=selected,
                friction_multipliers=[.8, 1., 1.2], trials=trials,
                measured_faces=len(points), unsupported_faces=len(wall["geometry_issues"]),
                span_bins=[r["span_bounds"] for r in wall["regions"][1:]],
                uniform_1_7_mm=fractions(wall, .0017 / k), local=fractions(wall, predicted),
                leave_one_out=fractions(wall, withheld), lower_friction=fractions(wall, .8 * withheld),
                higher_friction=fractions(wall, 1.2 * withheld), sites=sites,
                full_wing_admitted=False, flow_started=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = study(args.archive)
    with args.output.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
        stream.write("\n")
    for key in ("uniform_1_7_mm", "local", "leave_one_out", "lower_friction", "higher_friction"):
        print(key, result[key]["minimum_fraction"])
