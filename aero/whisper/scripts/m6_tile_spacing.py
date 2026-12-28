"""Measure the cost of starting 4-to-2 transitions earlier on the M6 skin."""
import argparse
import json
import math
from pathlib import Path
import runpy

import numpy as np

from whisper.qualification.capture import digest
from whisper.qualification.wing_case import STEP_SHA256

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "validation/m6_recovery"
STRIP = runpy.run_path(str(HERE / "m6_wall_strip.py"))


def straight_columns(index, cells, wall):
    """Find wall faces whose next ten cells each span exactly one logical interval."""
    # The strip census already checked node uniqueness and face pairing.
    corners = index[cells]
    unit = (np.ptp(corners, axis=1) == 1).all(axis=1)
    origins = corners[unit].min(axis=1)
    expected = {(int(i), int(j), int(k)) for i, j, k in origins if k < 10}
    starts = index[wall].min(axis=1)
    return np.array([all((i, j, k) in expected for k in range(10)) for i, j, _ in starts])


def budget(heights, area):
    """Optimistic row-by-row estimate. Disregard side faces and transition costs."""
    if (len(heights) < 10 or not np.isfinite(heights[:10]).all()
            or min(heights[:10]) <= 0 or not math.isfinite(area) or area <= 0):
        raise ValueError("Invalid layer heights or wall area.")
    bounds = STRIP["PATCH"]["_aspect_bounds"]
    limits = [bounds((2, 2, 1))[0]] + [bounds((2, 2, 2))[0]] * 9
    pitch = [float(h / r) for h, r in zip(heights[:10], limits)]
    rows = [math.ceil(.99 * area / x**2) for x in pitch]
    return dict(area=area, coverage=.99, max_square_pitch=pitch, cells_by_row=rows,
                cells=sum(rows), one_scalar_gib=sum(rows) * 8 / 2**30,
                three_velocity_components_gib=sum(rows) * 24 / 2**30)


def study(model, surface, heights, start, *, pitch_scale=1., transitions=6):
    index, cells = STRIP["topology"](len(heights), True, start=start, transitions=transitions)
    mask, a, b, groups = STRIP["census"](index, cells, len(heights), True, transitions=transitions)
    wall = groups[0]
    columns = straight_columns(index, cells, wall)
    sites = {}
    for site in STRIP["PATCH"]["SITES"]:
        nodes = STRIP["coordinates"](model, surface, site, index, heights,
                                     tiled=True, pitch_scale=pitch_scale)
        metrics = STRIP["metrics"](nodes, cells, mask, a, b)
        _, normals = STRIP["QUAD"](nodes[wall])
        areas = np.linalg.norm(normals, axis=1)
        sites[site] = dict(ten_original_rows_area=float(areas[columns].sum() / areas.sum()),
                           **{k: metrics[k] for k in ("failed", "min_det", "min_weight", "max_nonorthogonality")})
    return dict(start_after=start, hexes=len(cells), wall_faces=len(wall),
                ten_original_rows=int(columns.sum()), sites=sites)


def run(source):
    import gmsh

    if digest(source) != STEP_SHA256:
        raise ValueError("Expected the pinned M6 STEP.")
    if gmsh.isInitialized() or gmsh.__version__ != "4.15.2":
        raise RuntimeError("Use isolated Gmsh 4.15.2.")
    manifest = DATA / "wall-tiles.json"
    pinned = json.loads(manifest.read_bytes())
    pin, heights = STRIP["schedule"]()
    if pin != pinned["recipe_sha256"] or heights.tolist() != pinned["heights_including_cap"]:
        raise ValueError("Tile schedule changed.")
    area = json.loads((DATA / "joined-wing.json").read_bytes())["wall"]["measured_area"]
    report = dict(scope="Curved geometry predictions only. No OpenFOAM layer measurement or flow.",
                  gmsh=gmsh.__version__, step_sha256=STEP_SHA256, controls_sha256=digest(manifest),
                  independent_square_rows=budget(heights, area), cases=[])
    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.option.setString("Geometry.OCCTargetUnit", "M")
        surface = STRIP["skin"](gmsh.model, source)
        for start in range(1, 11):
            row = study(gmsh.model, surface, heights, start)
            report["cases"].append(row)
            sites = row["sites"].values()
            print(start, row["hexes"], row["ten_original_rows"], sum(s["failed"] for s in sites),
                  round(max(s["max_nonorthogonality"] for s in sites), 3), flush=True)
        for site, metrics in report["cases"][-1]["sites"].items():
            reference = pinned["cases"]["tiled_transition_" + site]
            for key in ("failed", "min_det", "min_weight", "max_nonorthogonality"):
                if not math.isclose(metrics[key], reference[key], rel_tol=1e-10):
                    raise ValueError("Ten-row reference changed.")
        if digest(source) != STEP_SHA256:
            raise ValueError("M6 input changed during screening.")
        return report
    finally:
        gmsh.finalize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", type=Path)
    parser.add_argument("output", type=Path, help="New JSON file")
    args = parser.parse_args()
    data = run(args.step)
    with args.output.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
