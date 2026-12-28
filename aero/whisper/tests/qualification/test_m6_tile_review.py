"""Returned native controls and a separate, predictive M6 sizing study."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import runpy

import pytest

np = pytest.importorskip("numpy")
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "validation/m6_recovery"
REVIEW = runpy.run_path(str(ROOT / "scripts/review_m6_tiles.py"))
BUDGET = runpy.run_path(str(ROOT / "scripts/m6_wall_budget.py"))


def read(name):
    return json.loads((DATA / (name + ".json")).read_bytes())


def test_native_tiles_have_the_reviewed_identity():
    result = REVIEW["review"]()
    assert result["passing"] == 5 and result["straight_failures"] == 184
    assert result["minimum_passing_det"] == pytest.approx(.001779523328615085, rel=1e-10)
    assert not result["exports_verified"] and not result["capture_verified"]
    report = read("wall-tiles-native")
    for name, key in (("check_m6_wall_patches", "checker_sha256"), ("m6_stage_study", "stage_sha256")):
        data = (ROOT / "scripts" / (name + ".py")).read_bytes().replace(b"\r\n", b"\n")
        assert sha256(data).hexdigest() == report[key]


@pytest.mark.parametrize("key, value", [
    ("native_count", 1), ("native_min", .00099), ("prediction_matches", False),
    ("messages", ["unexpected"]), ("overrides", ["0/polyMesh/points"]),
    ("msh_sha256", "0" * 64), ("volume_matches", False),
])
def test_review_rejects_misleading_positive(key, value):
    report = read("wall-tiles-native")
    report["cases"]["tiled_transition_mid.msh"][key] = value
    with pytest.raises(ValueError):
        REVIEW["validate"](report, read("wall-tiles"))


def test_review_requires_negative_control():
    report = read("wall-tiles-native")
    case = report["cases"].pop("tiled_straight_mid.msh")
    with pytest.raises(ValueError, match="six"):
        REVIEW["validate"](report, read("wall-tiles"))
    case["messages"] = ["other failure"]
    report["cases"]["tiled_straight_mid.msh"] = case
    with pytest.raises(ValueError, match="straight"):
        REVIEW["validate"](report, read("wall-tiles"))


def test_resealed_different_capture_cannot_replace_native(tmp_path):
    from whisper.qualification.capture import seal

    (tmp_path / "result.json").write_text("{}")
    seal(tmp_path, "whisper-m6-wall-tiles-v1")
    with pytest.raises(ValueError, match="differs"):
        REVIEW["review"](capture=tmp_path)
    with pytest.raises((OSError, ValueError)):
        REVIEW["review"](exports=tmp_path)


def test_pinned_bytes_required(tmp_path, monkeypatch):
    (tmp_path / "wall-tiles-native.json").write_bytes(b"{}")
    monkeypatch.setitem(REVIEW["review"].__globals__, "DATA", tmp_path)
    with pytest.raises(ValueError, match="reviewed Windows"):
        REVIEW["review"]()


def test_scaled_schedule_keeps_ten_rows_and_envelope():
    _, base = BUDGET["STRIP"]["schedule"]()
    for k in [1, *range(5, 19)]:
        heights = BUDGET["schedule"](base, k)
        np.testing.assert_array_equal(heights[:10], base[:10] * k)
        assert heights[-1] == heights[-2]
        assert (np.diff(heights) >= 0).all()
        assert (heights[1:] <= heights[:-1] * 1.30000001).all()
        assert math.fsum(heights[:-1]) == pytest.approx(math.fsum(base[:-1]), rel=1e-12)
    for bad in (.5, math.nan, 19):
        with pytest.raises(ValueError):
            BUDGET["schedule"](base, bad)


def test_historical_projection_and_incomplete_census():
    face = dict(face_id=7, y_plus=100., area_m2=3., first_cell_height_m=.00027)
    wall = dict(rows=[face], regions=[dict(area_m2=3.)], measured_wall_faces=1,
                native_wall_faces=2, geometry_issues=[{}], y_plus_band=[0, 1])
    assert BUDGET["projections"](wall, 1e-6)[0][1] == pytest.approx(5.4)
    for bad in (0, 120., math.nan, math.inf):
        with pytest.raises(ValueError):
            BUDGET["projections"](dict(wall, rows=[dict(face, y_plus=bad)]), 1e-6)
    with pytest.raises(ValueError, match="accounting"):
        BUDGET["projections"](dict(wall, native_wall_faces=1), 1e-6)


def test_cost_groups_round_down_and_cap():
    trials = {i: dict(wall_faces=512, hexes=6720) for i in (1, 5, 18)}
    cost = BUDGET["costs"]([(2., 5.99), (3., 40.)], trials, 1e-6)
    assert cost["measured_area_by_integer_scale"] == {"5": 2., "18": 3.}
    expected = math.ceil(5120 * (2 / 25 + 3 / 324) / (.000864 * .000384))
    assert cost["local_integer"]["first_ten_cells"] == expected


def test_cost_report_keeps_failed_controls():
    report = read("wall-budget")
    assert report["measured_faces"] == 9672 and report["unsupported_faces"] == 51
    assert report["source_receipt_sha256"] == read("achieved-wall")["source_receipt_sha256"]
    assert report["controls_sha256"] == sha256((DATA / "wall-tiles.json").read_bytes()).hexdigest()
    rows = report["cases"]
    assert [(r["scale"], r["transitions"], r["failures"]) for r in rows if not r["for_estimate"]] == [
        (10, 6, 39), (18, 4, 21)]
    assert [r["scale"] for r in rows if r["for_estimate"]] == [1, *range(5, 19)]
    assert all(r["min_det"] > .001 and r["failures"] == 0 for r in rows if r["for_estimate"])
    cost = report["cost"]
    assert cost["local_integer"]["stack_with_one_system_gib"] == pytest.approx(
        372808902 * 208 / 2**30)
    assert cost["original"]["first_ten_cells"] == 36587493078
    assert cost["uniform_five"]["first_ten_cells"] == 1463499724
    assert cost["local_integer"]["first_ten_cells"] == 255744432
    assert math.fsum(cost["measured_area_by_integer_scale"].values()) == pytest.approx(cost["measured_area"])
    assert cost["local_integer"]["partial_stack_gib"] == pytest.approx(
        cost["local_integer"]["stack_with_cap_cells"] * 144 / 2**30)


@pytest.mark.skipif(not os.getenv("WHISPER_WING_REPLAY"), reason="Requires the archived level 4 solve")
def test_live_cost_screen():
    expected = read("wall-budget")
    actual = BUDGET["run"](Path(os.environ["WHISPER_WING_REPLAY"]))
    cases = actual.pop("cases")
    refs = expected.pop("cases")
    assert actual == expected
    assert len(cases) == len(refs)
    for row, reference in zip(cases, refs):
        assert row == pytest.approx(reference, rel=1e-10)
