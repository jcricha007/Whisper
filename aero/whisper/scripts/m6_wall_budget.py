"""Screen M6 tile costs using the archived wall only. No admission or solver."""
import argparse
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "validation/m6_recovery"
SPACING = runpy.run_path(str(HERE / "m6_tile_spacing.py"))
STRIP = SPACING["STRIP"]
PATCH = STRIP["PATCH"]
# Three quad faces per interior hex, four vertex indices and owner/neighbour
# per face, one XYZ point, velocity, pressure and two turbulence scalars.
BYTES = 3 * 6 * 4 + (3 + 3 + 1 + 2) * 8
# Illustrative nonsymmetric scalar system. Diagonal, RHS and two off-diagonal
# coefficients per internal face at three internal faces per cell.
SYSTEM_BYTES = (1 + 1 + 2 * 3) * 8


def schedule(heights, scale):
    """Rescale ten rows and the pitch together. Limit the tail to preserve thickness."""
    if not math.isfinite(scale) or scale < 1:
        raise ValueError("Expected a scale of at least one.")
    if scale == 1:
        return heights.copy()
    total = math.fsum(heights[:-1])  # exclude the external cap
    rows = heights[:-1] * scale
    lo, hi = rows[9], rows[-1]
    if math.fsum(np.minimum(rows, lo)) > total:
        raise ValueError("Ten scaled rows and a nondecreasing tail exceed the envelope.")
    for _ in range(60):
        limit = (lo + hi) / 2
        if math.fsum(np.minimum(rows, limit)) > total:
            hi = limit
        else:
            lo = limit
    rows = np.minimum(rows, lo)
    return np.r_[rows, rows[-1]]


def projections(wall, first):
    """Freeze local friction velocity and viscosity. Assume a centred first cell."""
    rows = wall["rows"]
    if (wall["y_plus_band"] != [0, 1] or len(rows) != wall["measured_wall_faces"]
            or len({r["face_id"] for r in rows}) != len(rows) or not rows
            or len(rows) + len(wall["geometry_issues"]) != wall["native_wall_faces"]):
        raise ValueError("Unexpected historical wall accounting.")
    result = []
    for row in rows:
        area, distance, y = (row[k] for k in ("area_m2", "first_cell_height_m", "y_plus"))
        if not all(math.isfinite(x) and x > 0 for x in (area, distance, y, first)):
            raise ValueError("Invalid historical wall input.")
        limit = (2 * distance / y) / first
        if not math.isfinite(limit) or limit < 5:
            raise ValueError("A measured face does not support the fivefold trial.")
        result.append((area, limit))
    if not math.isclose(math.fsum(a for a, _ in result), wall["regions"][0]["area_m2"], rel_tol=1e-10):
        raise ValueError("Historical area mismatch.")
    return result


def costs(faces, trials, first):
    """Extrapolate nominal footprints. Omit seam adjustments, exterior and overhead."""
    x, y = STRIP["tile_axes"]()
    footprint = float(np.ptp(x) * np.ptp(y))
    groups = {}
    for area, limit in faces:
        factor = min(18, math.floor(limit))
        groups.setdefault(factor, []).append(area)
    subareas = {k: math.fsum(v) for k, v in sorted(groups.items())}
    total = math.fsum(subareas.values())

    def estimate(areas):
        ten = math.ceil(math.fsum(area * trials[k]["wall_faces"] * 10 / (footprint * k**2)
                                  for k, area in areas.items()))
        stack = math.ceil(math.fsum(area * trials[k]["hexes"] / (footprint * k**2)
                                    for k, area in areas.items()))
        return dict(first_ten_cells=ten, stack_with_cap_cells=stack,
                    partial_stack_gib=stack * BYTES / 2**30,
                    stack_with_one_system_gib=stack * (BYTES + SYSTEM_BYTES) / 2**30,
                    bytes_per_cell_at_64_gib=64 * 2**30 / stack)

    return dict(measured_area=total, first_height=first, min_proxy_scale=min(v for _, v in faces),
                measured_area_by_integer_scale={str(k): v for k, v in subareas.items()},
                bytes_per_cell=BYTES, system_bytes_per_cell=SYSTEM_BYTES,
                original=estimate({1: total}), uniform_five=estimate({5: total}),
                local_integer=estimate(subareas))


def screen(model, surface, base, controls):
    cases, selected = [], {}
    for scale in [1, *range(5, 19)]:
        # Preset counts. Keep two more aggressive negative controls for comparison.
        count = 6 if scale <= 8 else 4 if scale <= 12 else 2
        heights = schedule(base, scale)
        for steps in ([count + 2, count] if scale in (10, 18) else [count]):
            study = SPACING["study"](model, surface, heights, 10, pitch_scale=scale, transitions=steps)
            sites = study["sites"]
            if scale == 1:
                for site, metrics in sites.items():
                    ref = controls["cases"]["tiled_transition_" + site]
                    for key in ("min_det", "failed", "max_nonorthogonality", "min_weight"):
                        if not math.isclose(metrics[key], ref[key], rel_tol=1e-10):
                            raise ValueError("Unscaled tile changed.")
            if (study["ten_original_rows"] != study["wall_faces"] or study["wall_faces"] != 512
                    or len(sites) != 5 or any(s["ten_original_rows_area"] != 1 for s in sites.values())):
                raise ValueError("Ten-row coverage changed.")
            failures = sum(s["failed"] for s in sites.values())
            row = dict(scale=scale, transitions=steps, hexes=study["hexes"], wall_faces=study["wall_faces"],
                       failures=failures, min_det=min(s["min_det"] for s in sites.values()),
                       min_weight=min(s["min_weight"] for s in sites.values()),
                       max_nonorthogonality=max(s["max_nonorthogonality"] for s in sites.values()),
                       for_estimate=steps == count)
            if steps == count:
                if failures:
                    raise ValueError("Cannot cost a preset with failed determinants.")
                selected[scale] = row
            cases.append(row)
    return cases, selected


def run(root):
    import gmsh

    source = root / "geometry.stp"
    pin = PATCH["read_json"](DATA / "achieved-wall.json")["source_receipt_sha256"]
    digest = PATCH["digest"]
    if digest(root / "receipt.json") != pin or digest(source) != PATCH["STEP_SHA256"]:
        raise ValueError("Expected the archived level 4 solve and STEP.")
    wall = PATCH["inspect_wing"](root)["wall"]
    recipe, heights = STRIP["schedule"]()
    manifest = DATA / "wall-tiles.json"
    controls = PATCH["read_json"](manifest)
    if recipe != controls["recipe_sha256"] or heights.tolist() != controls["heights_including_cap"]:
        raise ValueError("Unexpected tile schedule.")
    faces = projections(wall, float(heights[0]))
    if gmsh.isInitialized() or gmsh.__version__ != "4.15.2":
        raise RuntimeError("Use isolated Gmsh 4.15.2.")
    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.option.setString("Geometry.OCCTargetUnit", "M")
        surface = STRIP["skin"](gmsh.model, source)
        cases, selected = screen(gmsh.model, surface, heights, controls)
    finally:
        gmsh.finalize()
    PATCH["verify"](root, PATCH["KIND"])
    if digest(root / "receipt.json") != pin or digest(source) != PATCH["STEP_SHA256"]:
        raise ValueError("Archived inputs changed during screening.")
    return dict(scope="Sensitivity only. Frozen friction, measured faces only. No new y+, admission or flow.",
                source_receipt_sha256=pin, step_sha256=PATCH["STEP_SHA256"], gmsh=gmsh.__version__,
                controls_sha256=digest(manifest), sites=list(PATCH["SITES"]), cases=cases,
                measured_faces=len(faces), unsupported_faces=len(wall["geometry_issues"]),
                envelope_without_cap=math.fsum(heights[:-1]), cost=costs(faces, selected, float(heights[0])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = run(args.archive)
    with args.output.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report["cost"], indent=2))
