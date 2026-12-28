"""Check the archived engineering smoke test independently of installed test logs."""
import csv
import hashlib
import json
import math
from pathlib import Path

import pytest

from whisper.workbench.cfd_layer_sizing import DEFAULT_PLAN, MANUAL, size_layers

ROOT = Path(__file__).parents[2] / "validation" / "layer_sizing"


def test_actual_wall_heights_and_samples(tmp_path):
    summary = json.loads((ROOT/"summary.json").read_text(encoding="utf-8"))
    first, second = summary["results"]
    assert first["target"] == 1 and second["target"] == .5
    assert first["config_sha256"] == second["config_sha256"]
    assert first["mesh_sha256"] != second["mesh_sha256"]
    for case in (first, second):
        target = case["target"]
        plan = size_layers({}, dict(DEFAULT_PLAN, source=MANUAL, target=str(target), length="1", reynolds="5e6"))
        folder = ROOT / f"target-{target:g}"
        for filename in ("layers.json", "wall.csv"):
            data = (folder/filename).read_bytes()
            if filename == "layers.json":
                # Source archives can normalize the original Windows export.
                data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            assert hashlib.sha256(data).hexdigest() == case["artifacts"][filename]
        saved = json.loads((folder/"layers.json").read_text(encoding="utf-8"))
        export = tmp_path / f"layers-{target:g}.json"
        plan.export(export)
        assert saved["layers"] == json.loads(export.read_text(encoding="utf-8"))["layers"]
        assert saved["layers"][0]["outer_distance_m"] == case["first_m"]
        assert plan.count == case["layers"] and case["cells"] == 136 * 96
        assert case["iterations"] == 7500 and all(map(math.isfinite, case["last"].values()))
        assert case["nonfinite_other_fields"] == {"Buffet": 7500}
        with (folder/"wall.csv").open(encoding="utf-8") as f:
            wall = [(float(r["x_m"]), float(r["y_plus"])) for r in csv.DictReader(f)]
        assert len(wall) == 113 and all(p[0] < q[0] for p, q in zip(wall, wall[1:]))
        assert all(math.isfinite(v) and v >= 0 for _, v in wall)
        assert wall[56] == (1, case["measured_at_1m"])
        assert max(v for _, v in wall) == case["max_yplus"]
        assert sum(v > target for _, v in wall) == case["samples_above"]
        assert sum(v > 1 for _, v in wall) == (36 if target == 1 else 1)
    assert second["first_m"] == pytest.approx(first["first_m"] / 2)
    assert second["measured_at_1m"] < first["measured_at_1m"]
    assert second["max_yplus"] < first["max_yplus"]


def test_corrected_plate_replays_guidance_and_meets_requested_peak(tmp_path):
    from whisper.workbench.cfd_layer_sizing import corrective_plan
    from whisper.workbench.cfd_results import read_result_table

    def windows_digest(path):
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")).hexdigest()

    record = json.loads((ROOT/"summary.json").read_bytes())
    initial = record["results"][0]
    folder = ROOT/"corrected"
    revised = json.loads((folder/"summary.json").read_bytes())
    assert revised["baseline_sha256"] == windows_digest(ROOT/"summary.json")
    assert revised["solver_sha256"] == record["solver_sha256"]
    actual, = revised["results"]
    assert actual["config_sha256"] == initial["config_sha256"]
    assert actual["mesh_sha256"] != initial["mesh_sha256"]
    assert actual["cells"] == initial["cells"] and actual["iterations"] == 7500
    assert actual["nonfinite_other_fields"] == {"Buffet": 7500}
    assert windows_digest(folder/"layers.json") == actual["artifacts"]["layers.json"]
    assert hashlib.sha256((folder/"wall.csv").read_bytes()).hexdigest() == actual["artifacts"]["wall.csv"]
    initial_plan = size_layers({}, dict(DEFAULT_PLAN, source=MANUAL, length="1", reynolds="5e6"))

    def table(source):
        file = tmp_path/"wall.csv"
        file.write_text((source/"wall.csv").read_text().replace("x_m,y_plus", "x,y_plus"))
        return read_result_table(file)

    before, after = table(ROOT/"target-1"), table(folder)
    plan = corrective_plan(before, initial_plan, initial["first_m"]*1000)
    plan.export(tmp_path/"request.json")
    assert json.loads((tmp_path/"request.json").read_bytes()) == json.loads((folder/"layers.json").read_bytes())
    assert revised["correction"] == plan.correction
    assert plan.count == actual["layers"] == 41
    assert plan.first_mm/1000 == actual["first_m"]
    assert before.numeric["x"] == after.numeric["x"] and len(after.rows) == 113
    assert max(after.numeric["y_plus"]) == actual["max_yplus"] < actual["target"] == 1
    assert actual["samples_above"] == 0
    assert abs(actual["max_yplus"] - plan.correction["estimated_peak"]) < .01


def test_installed_wing_review_matches_independent_qualification_reader():
    result = json.loads((ROOT/"corrected/wing.json").read_bytes())
    tip = ROOT.parent/"su2_m6"/"tip"
    mesh = json.loads((tip/"mesh.json").read_bytes())
    with (tip/"summary.csv").open() as stream:
        run = list(csv.DictReader(stream))[-1]
    assert result["source_sha256"] == mesh["sha256"] == run["mesh_sha256"]
    assert result["receipt_sha256"] == run["receipt_sha256"]
    data = result["coverage"]
    wall = data["markers"]["WING"]
    stacks = mesh["stacks"]
    area = sum(r["area_m2"] for r in stacks)
    assert wall["area_m2"] == pytest.approx(area)
    assert wall["faces"] == wall["requested_faces"] == sum(s["faces"] for s in stacks)
    assert {s["layers"] for s in stacks} == {data["requested_layers"]} == {23}
    assert wall["first_mm"]["mean"] == pytest.approx(
        1000*sum(s["area_m2"]*s["first_mean_m"] for s in stacks)/area)
    assert wall["first_mm"]["min"] == pytest.approx(1000*min(s["first_min_m"] for s in stacks))
    assert wall["total_mm"]["max"] == pytest.approx(1000*max(s["total_max_m"] for s in stacks))
    assert data["solved"]["vertices"] == mesh["wing_nodes"]
    assert data["solved"]["peak"] == float(run["yplus_max"])
    assert wall["requested_area"] == wall["y_plus_area"] == float(run["fraction_le_one"]) == 1
    assert wall["above_growth_area"] == 1 and wall["below_total_area"] > 0
    assert {r["gate"]: r["status"] for r in result["checks"]} == {
        "topology": "passed", "wall_layers": "warning", "quality": "not_assessed", "y_plus": "passed"}
