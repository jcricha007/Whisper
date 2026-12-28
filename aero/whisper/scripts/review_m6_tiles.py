"""Replay the returned M6 tile comparison. Never invoke WSL, a mesher or a solver."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "validation/m6_recovery"
CHECK = runpy.run_path(str(HERE / "check_m6_wall_patches.py"))
REPORT_SHA256 = "bd8f5ccb92d3432345e414fb544b02a2440b39fcf8f82a3562afe36aa16c9799"


def validate(report, controls):
    """Recompute the agreement checks independently of the recorded verdicts."""
    expected = controls["cases"]
    cases = report["cases"]
    if len(expected) != 6 or {key + ".msh" for key in expected} != set(cases):
        raise ValueError("Expected the six tile controls.")
    minima = []
    for key, ref in expected.items():
        name = key + ".msh"
        result = cases[name]
        metrics = result["extended_metrics"]
        positive = ref["coarsened"]
        count = ref["failed"]
        if (ref["export"]["file"] != name or result["msh_sha256"] != ref["export"]["sha256"]
                or result["overrides"] != [] or result["prediction_matches"] is not True
                or result["volume_matches"] is not True or metrics["cells"] != ref["hexes"]
                or metrics["complete"] is not positive or metrics["mesh_ok"] is not positive
                or not 0 < metrics["minimum_cell_measure_m3"] <= metrics["measure_m3"]
                or not math.isclose(metrics["measure_m3"], ref["volume"], rel_tol=1e-4)):
            raise ValueError("Invalid import or volume evidence for " + name)
        if (result["native_count"] != count or result["predicted_count"] != count
                or (count == 0) != positive or result["predicted_min"] != ref["min_det"]
                or not math.isclose(result["native_min"], ref["min_det"], rel_tol=1e-4)
                or (result["native_min"] >= .001) != positive):
            raise ValueError("Invalid determinant evidence for " + name)
        messages = result["messages"]
        if positive:
            if messages:
                raise ValueError("Unexpected extended check message for " + name)
            minima.append(result["native_min"])
        elif (key != "tiled_straight_mid" or len(messages) != 1
              or not re.fullmatch(r"\*\*\*Cells with small determinant \(< 0\.001\) found, number of cells: "
                                  + str(count), messages[0])):
            raise ValueError("Unexpected straight control failure.")
    if len(minima) != 5:
        raise ValueError("Missing positive controls.")
    return min(minima)


def review(exports=None, capture=None):
    raw = (DATA / "wall-tiles-native.json").read_bytes()
    if sha256(raw).hexdigest() != REPORT_SHA256:
        raise ValueError("Expected the reviewed Windows report.")
    report = json.loads(raw)
    pin = json.loads((DATA / "level5-stages.json").read_bytes())["runtime_sha256"]
    prior = json.loads((DATA / "wall-strips-native.json").read_bytes())["receipt_sha256"]
    controls = (DATA / "wall-tiles.json").read_bytes()
    if (report["controls_sha256"] != sha256(controls).hexdigest()
            or report["runtime_sha256"] != pin or report["conversion_option"] != "-keepOrientation"
            or report["prior_strips"] != dict(status="verified", receipt_sha256=prior)):
        raise ValueError("Unexpected M6 controls, runtime or prior receipt.")
    minimum = validate(report, json.loads(controls))
    if exports is not None:
        CHECK["strip_controls"](exports, tiled=True)
    if capture is not None:
        from whisper.qualification.capture import digest, read_json, verify
        verify(capture, "whisper-m6-wall-tiles-v1")
        if (digest(capture / "receipt.json") != report.pop("receipt_sha256")
                or read_json(capture / "result.json") != report):
            raise ValueError("Linux tile capture differs from the returned report.")
    return dict(scope="Tile controls only. Full wing remains blocked.", minimum_passing_det=minimum,
                passing=5, straight_failures=report["cases"]["tiled_straight_mid.msh"]["native_count"],
                exports_verified=exports is not None, capture_verified=capture is not None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exports", type=Path, help="Check the original six MSH files")
    parser.add_argument("--capture", type=Path, help="Also verify every file in the sealed Linux capture")
    args = parser.parse_args()
    try:
        print(json.dumps(review(args.exports, args.capture), allow_nan=False, indent=2))
    except (ImportError, ValueError, OSError, TypeError, KeyError) as exc:
        parser.error(str(exc))
