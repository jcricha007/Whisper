"""Report achieved M6 owner distances and y+ by span and measured layer count."""
import argparse
import json
import math
from pathlib import Path

from . import native_wing, wing_flow
from .capture import digest, local, read_json, verify


def _bucket(rows):
    if not rows:
        return None
    area = math.fsum(row["area_m2"] for row in rows)
    result = dict(faces=len(rows), area_m2=area)
    for field in ("first_cell_height_m", "y_plus"):
        values = [row[field] for row in rows]
        if any(v is None or not math.isfinite(v) or v < 0 for v in values):
            raise ValueError("Missing or invalid solved wall measurements.")
        mean = math.fsum(r["area_m2"] * r[field] for r in rows) / area
        result[field] = dict(minimum=min(values), area_weighted_mean=mean, maximum=max(values))
    return result


def distribution(wall):
    rows = wall["rows"]
    issues = wall["geometry_issues"]
    ids = {r["face_id"] for r in rows + issues}
    if (len(rows) != wall["measured_wall_faces"] or len(rows) + len(issues) != wall["native_wall_faces"]
            or len(ids) != wall["native_wall_faces"]):
        raise ValueError("Every wall face must appear exactly once.")
    if any(not math.isfinite(r["area_m2"]) or r["area_m2"] <= 0 or
           not 0 <= r["eta"] <= 1 or type(r["layer_count"]) is not int or r["layer_count"] < 0 for r in rows):
        raise ValueError("Invalid wall area, span or measured layer count.")
    groups = []
    for region in wall["regions"]:
        lo, hi = region["span_bounds"]
        segment = [r for r in rows if lo <= r["eta"] < hi or hi == 1 and r["eta"] == 1]
        if len(segment) != region["faces"] or not math.isclose(
                math.fsum(r["area_m2"] for r in segment), region["area_m2"], rel_tol=1e-9):
            raise ValueError("Measured wall area does not match the native span bin.")
        groups.append(dict(span=[lo, hi], measured_area_m2=region["area_m2"],
                           no_layers=_bucket([r for r in segment if not r["layer_count"]]),
                           below_target=_bucket([r for r in segment if 0 < r["layer_count"] < 10]),
                           ten_or_more=_bucket([r for r in segment if r["layer_count"] >= 10])))
    return dict(native_faces=wall["native_wall_faces"], unsupported_faces=len(issues),
                y_plus_band=wall["y_plus_band"], regions=groups,
                scope="Measured area only. The whole-span row overlaps individual bins. "
                      "Distance is the wall-normal owner-centre projection in the normalized case. "
                      "No missing face is credited or inferred.")


def report(source):
    source = Path(source).absolute()
    pin = digest(local(source, "receipt.json"))
    kind = read_json(source / "receipt.json")["kind"]
    if kind == native_wing.KIND:
        native = native_wing.inspect_wing(source)
    elif kind == wing_flow.KIND:
        native = wing_flow.inspect_wing_flow(source)["native"]
    else:
        raise ValueError("Choose a sealed M6 solver capture.")
    if not native["wall"] or not native["history"]:
        raise ValueError("Solved wall and iteration histories are required.")
    summary = distribution(native["wall"])
    verify(source, kind)
    if digest(source / "receipt.json") != pin:
        raise ValueError("Solver capture changed during wall review.")
    return dict(source_receipt_sha256=pin, iterations=native["history"]["iterations"],
                gates=native["gates"], wall=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(report(args.capture), indent=2, allow_nan=False))
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
