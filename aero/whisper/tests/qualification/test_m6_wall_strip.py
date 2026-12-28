"""The strip experiment is diagnostic only, even on a clean native import."""
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import runpy
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "validation/m6_recovery"
STRIP = runpy.run_path(str(ROOT / "scripts/m6_wall_strip.py"))
SPEC = importlib.util.spec_from_file_location("checker", ROOT / "scripts/check_m6_wall_patches.py")
checker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(checker)


def record(name):
    return json.loads((DATA / (name + ".json")).read_bytes())


def pin(name):
    return sha256((DATA / (name + ".json")).read_bytes()).hexdigest()


def test_six_orientation_pairs_keep_quality_failures():
    result = record("wall-orientation-native")
    prior = record("wall-patches-native")
    assert result["conversion_option"] == "-keepOrientation"
    assert result["baseline_sha256"] == pin("wall-patches-native")
    assert result["controls_sha256"] == pin("wall-patches")
    assert result["runtime_sha256"] == prior["runtime_sha256"]
    assert len(result["cases"]) == 6
    for name, row in result["cases"].items():
        base = prior["cases"][name]
        assert base["msh_sha256"] == row["msh_sha256"] and not row["overrides"]
        assert row["prediction_matches"] and row["positive_volume_check"]
        assert row["extended_metrics"]["minimum_cell_measure_m3"] > 0
        assert not row["extended_metrics"]["complete"]
        assert row["native_count"] == base["native_count"] > 0
        match = re.search(r"Number of negative volume cells: (\d+)", " ".join(base["messages"]))
        assert row["previous_negative_volumes"] == int(match[1])
    assert sum(r["previous_negative_volumes"] for r in result["cases"].values()) == 2498


def test_native_exterior_repair_isolated_from_prisms():
    current = record("exterior-wing-native")
    original = record("joined-wing-native")
    reference = record("exterior-wing")
    assert current["controls_sha256"] == pin("exterior-wing")
    assert current["runtime_sha256"] == original["runtime_sha256"]
    assert current["partitioner_sha256"] == original["partitioner_sha256"]
    row, old = current["cases"]["exterior.msh"], original["cases"]["joined.msh"]
    assert row["msh_sha256"] == reference["msh_sha256"]
    assert row["prediction_matches"] and row["partition_matches"] and not row["overrides"]
    assert row["extended_metrics"]["cells"] == reference["total_cells"]
    assert not row["extended_metrics"]["complete"]
    assert row["native_partition"]["tets_below"] == 0
    assert row["native_partition"]["prisms_below_by_layer"] == old["native_partition"]["prisms_below_by_layer"]
    assert row["native_count"] == old["native_count"] - 207 == 506931
    assert [m for m in row["messages"] if "determinant" not in m] == [
        m for m in old["messages"] if "determinant" not in m]


def test_schedule_and_first_ten_rows_identical():
    pin, heights = STRIP["schedule"]()
    original_pin, original = STRIP["PATCH"]["recipe"]()
    assert pin == original_pin
    np.testing.assert_array_equal(heights[:10], original[:10])
    assert math.isclose(math.fsum(heights[:-1]), math.fsum(original), rel_tol=1e-12)
    assert heights[-2] == heights[-1] and max(heights[1:] / heights[:-1]) <= 1.30000001
    a, b = STRIP["topology"](len(heights), False)
    x, y = STRIP["topology"](len(heights), True)
    assert (len(b), len(y)) == (16896, 6720)
    np.testing.assert_array_equal(a[b[:5120]], x[y[:5120]])
    mask, left, right, groups = STRIP["census"](x, y, len(heights), True)
    assert len(groups[0]) == 512 and len(groups[1]) == 8
    assert len(left) == len(right) and mask.sum() == 2 * len(right)
    assert 6 * len(y) == 2 * len(left) + sum(map(len, groups))


@pytest.mark.parametrize("fault", ["crack", "flip", "repeat", "collapse", "reused"])
def test_reject_inconsistent_transitions(fault):
    x, y = STRIP["topology"](33, True)
    if fault == "crack":
        y = np.delete(y, 5128, axis=0)
    elif fault == "flip":
        y[5128] = y[5128, [4, 5, 6, 7, 0, 1, 2, 3]]
    elif fault == "repeat":
        y = np.vstack((y, y[5128]))
    elif fault == "collapse":
        y[5128, 0] = y[5128, 1]
    else:
        x[1] = x[0]
    with pytest.raises(ValueError):
        STRIP["census"](x, y, 33, True)


def test_control_volume_and_prediction_are_independent(tmp_path):
    expected = record("wall-strips")["cases"]["transition_mid"]
    (tmp_path / "log.full").write_text(
        "cells: 6720\nMin volume = 1e-16. Max volume = 1e-13. Total volume = 1e-11.\n"
        "Mesh non-orthogonality Max: 1 average: 0.2\nMax skewness = 1.1 OK.\n"
        f"Cell determinant (wellposedness) : minimum: {expected['min_det']} average: 1\nMesh OK.\n")
    result = checker.compare(tmp_path, expected)
    assert result["prediction_matches"] and not result["volume_matches"]
    cases = {"example": (expected, b"")}
    assert not checker._comparison_complete("wall-strips", cases, {"example": result})


@pytest.mark.parametrize("fault", ["none", "unrun", "missing", "quality", "volume", "control", "mismatch"])
@pytest.mark.parametrize("study", ["wall-strips", "wall-tiles"])
def test_comparison_requires_one_negative_and_five_clean(fault, study):
    cases = {k.removeprefix("tiled_"): (row, b"") for k, row in record(study)["cases"].items()}
    results = {k: dict(extended_metrics={"complete": e["coarsened"]}, volume_matches=True,
                       prediction_matches=True) for k, (e, _) in cases.items()}
    if fault == "unrun":
        results["transition_aft"] = dict(status="not_run")
    if fault == "missing":
        del results["transition_tip_side"]
    if fault == "quality":
        results["transition_mid"]["extended_metrics"]["complete"] = False
    if fault == "volume":
        results["transition_mid"]["volume_matches"] = False
    if fault == "control":
        results["straight_mid"]["extended_metrics"]["complete"] = True
    if fault == "mismatch":
        results["straight_mid"]["prediction_matches"] = False
    assert checker._comparison_complete(study, cases, results) == (fault == "none")


def test_windows_strip_dispatch_is_explicit(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(checker.subprocess, "run", lambda args: calls.append(args) or SimpleNamespace(returncode=2))
    with pytest.raises(ValueError):
        checker.main([str(tmp_path), "--strips", "--native"])
    assert not calls
    monkeypatch.setattr(checker, "strip_controls", lambda folder: {"case": ({}, b"x")})
    monkeypatch.setattr(checker, "os", SimpleNamespace(name="nt"))
    monkeypatch.setitem(checker.LAUNCH, "_mapped", lambda prefix, path: path.name)
    assert checker.main([str(tmp_path), "--strips"]) == 0 and not calls
    assert checker.main([str(tmp_path), "--strips", "--native"]) == 2
    assert calls[0][-3:] == [tmp_path.name, "--native", "--strips"]


@pytest.mark.skipif(not os.getenv("WHISPER_WING_REPLAY"), reason="Requires the historical STEP")
def test_live_strip_generation(tmp_path):
    folder = tmp_path / "strips"
    summary = STRIP["run"](Path(os.environ["WHISPER_WING_REPLAY"]) / "geometry.stp", folder)
    assert len(checker.strip_controls(folder)) == len(summary["cases"]) == 6
    assert summary == record("wall-strips")
    mesh = folder / "transition_tip_side.msh"
    mesh.write_bytes(mesh.read_bytes() + b" ")
    with pytest.raises(ValueError, match="differs"):
        checker.strip_controls(folder)


def test_strip_console_agrees_with_pinned_predictions():
    summary = record("wall-strips-console")
    expected = record("wall-strips")["cases"]
    assert summary["controls_sha256"] == pin("wall-strips")
    assert summary["runtime_sha256"] == record("level5-stages")["runtime_sha256"]
    assert set(summary["cases"]) == {name + ".msh" for name in expected}
    for name, case in expected.items():
        row = summary["cases"][name + ".msh"]
        assert row["prediction_matches"] and row["volume_matches"]
        assert row["extended_passed"] == case["coarsened"]
        assert row["native_count"] == case["failed"]
        assert math.isclose(row["native_min"], case["min_det"], rel_tol=1e-4)


def test_flat_footprint_screen():
    screen = record("wall-footprint-screen")
    assert screen["controls_sha256"] == pin("wall-strips")
    assert screen["threshold"] == .001 and screen["unchanged_rows"] == 10
    assert len(screen["cases"]) == 6
    _, heights = STRIP["schedule"]()
    z = np.r_[0., np.cumsum(heights)]
    for row in screen["cases"].values():
        x, y = STRIP["tile_axes"](*row["tile_shape"], *row["edge_pitch_microchords"],
                                repeats=row["repeats_per_axis"])
        np.testing.assert_allclose([np.ptp(x), np.ptp(y)],
                                   np.array([432, 192]) * row["repeats_per_axis"] * 1e-6)
        steps = row["transitions"]
        options = dict(shape=(len(x) - 1, len(y) - 1), transitions=steps)
        index, cells = STRIP["topology"](len(heights), bool(steps), **options)
        mask, a, b, groups = STRIP["census"](index, cells, len(heights), bool(steps), **options)
        nodes = np.column_stack([axis[index[:, i]] for i, axis in enumerate((x, y, z))])
        stats = STRIP["metrics"](nodes, cells, mask, a, b)
        assert len(groups[0]) == row["wall_faces"] and len(groups[1]) == row["outer_faces"]
        assert len(a) == len(b) == row["internal_faces"]
        assert stats["hexes"] == row["hexes"] and stats["failed"] == row["failed"]
        assert math.isclose(stats["volume"], np.ptp(x) * np.ptp(y) * z[-1], rel_tol=1e-10)
        for key in ("min_det", "min_weight", "max_nonorthogonality"):
            assert math.isclose(stats[key], row[key], rel_tol=1e-8, abs_tol=1e-5 if key.startswith("max") else 0)
        # Direct box formula on the uninterrupted wall rows, including perimeter faces.
        dx, dy, dz = np.meshgrid(np.diff(x), np.diff(y), heights[:10], indexing="ij")
        faces = np.full((*dx.shape, 3), 2)
        faces[[0, -1], :, :, 0] = 1
        faces[:, [0, -1], :, 1] = 1
        faces[:, :, 0, 2] = 1
        areas = np.stack((dy * dz, dx * dz, dx * dy), axis=-1)
        mean = (faces * areas).sum(axis=-1) / faces.sum(axis=-1)
        determinant = faces.prod(axis=-1) / 8 * (areas.prod(axis=-1) / mean**3)**2
        assert math.isclose(determinant.min(), row["first_ten_min"], rel_tol=1e-9)
        assert (determinant < .001).sum() == row["first_ten_failures"]
        if row["repeats_per_axis"] == 2:
            details = STRIP["tile_census"](index, cells, a, bool(steps))
            assert details == dict(seam_faces=row["seam_faces"], ten_row_columns=512)


def test_tile_census_rejects_missing_seam_and_interrupted_column():
    index, cells = STRIP["topology"](33, True)
    _, paired, _, _ = STRIP["census"](index, cells, 33, True)
    with pytest.raises(ValueError, match="Incomplete tile seam"):
        STRIP["tile_census"](index, cells, paired[:0], True)
    cells[512, 0] = cells[0, 0]
    with pytest.raises(ValueError, match="Interrupted tile column"):
        STRIP["tile_census"](index, cells, paired, True)


@pytest.mark.skipif(not os.getenv("WHISPER_WING_REPLAY"), reason="Requires the historical STEP")
def test_live_tile_generation_is_separate(tmp_path):
    folder = tmp_path / "tiles"
    summary = STRIP["run"](Path(os.environ["WHISPER_WING_REPLAY"]) / "geometry.stp", folder, tiled=True)
    assert set(summary["cases"]) == {"tiled_" + name for name in record("wall-strips")["cases"]}
    assert summary == record("wall-tiles")
    assert len(checker.strip_controls(folder, tiled=True)) == 6
    for case in summary["cases"].values():
        assert case["ten_row_columns"] == 512
        assert case["seam_faces"] == ([252, 480] if case["coarsened"] else [528, 1056])
        assert (case["failed"] == 0) == case["coarsened"]
    with pytest.raises(ValueError, match="Missing or invalid patch"):
        checker.strip_controls(folder)

    mesh = folder / "tiled_transition_nose.msh"
    mesh.write_bytes(mesh.read_bytes() + b" ")
    with pytest.raises(ValueError, match="differs"):
        checker.strip_controls(folder, tiled=True)


def test_original_strip_report_matches_all_six_exports():
    result, summary = record("wall-strips-native"), record("wall-strips-console")
    for key in ("controls_sha256", "checker_sha256", "runtime_sha256", "stage_sha256"):
        assert result[key] == summary[key]
    assert result["conversion_option"] == "-keepOrientation"
    assert re.fullmatch("[a-f0-9]{64}", result["receipt_sha256"])
    cases = {k + ".msh": (v, b"") for k, v in record("wall-strips")["cases"].items()}
    assert checker._comparison_complete("wall-strips", cases, result["cases"])
    for name, (case, _) in cases.items():
        row = result["cases"][name]
        metrics = row["extended_metrics"]
        assert row["msh_sha256"] == case["export"]["sha256"] and not row["overrides"]
        assert row["native_count"] == row["predicted_count"] == case["failed"]
        assert row["native_min"] == summary["cases"][name]["native_min"]
        assert metrics["cells"] == case["hexes"] and metrics["minimum_cell_measure_m3"] > 0
        assert math.isclose(metrics["measure_m3"], case["volume"], rel_tol=1e-4)


def test_windows_tile_dispatch(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(checker.subprocess, "run", lambda args: calls.append(args) or SimpleNamespace(returncode=0))
    with pytest.raises(ValueError, match="Missing or invalid patch"):
        checker.main([str(tmp_path), "--tiles", "--native"])
    with pytest.raises(SystemExit):
        checker.main([str(tmp_path), "--tiles", "--strips"])
    assert not calls
    monkeypatch.setattr(checker, "strip_controls", lambda folder, *, tiled: {"tiles": ({}, b"x")} if tiled else {})
    monkeypatch.setattr(checker, "os", SimpleNamespace(name="nt"))
    monkeypatch.setitem(checker.LAUNCH, "_mapped", lambda prefix, path: path.name)
    assert checker.main([str(tmp_path), "--tiles"]) == 0 and not calls
    assert checker.main([str(tmp_path), "--tiles", "--native"]) == 0
    assert calls[0][-3:] == [tmp_path.name, "--native", "--tiles"]


def test_retained_strip_receipt(tmp_path, monkeypatch):
    from whisper.qualification.capture import digest, seal

    name = record("wall-strips-console")["source_file"]
    monkeypatch.setattr(checker, "EVIDENCE", tmp_path)
    (tmp_path / "wall-strips-console.json").write_text(json.dumps(dict(source_file=name)))
    assert checker.verify_prior_strips(tmp_path) == {"status": "unavailable"}
    root = tmp_path / Path(name).stem
    root.mkdir()
    (root / "result.json").write_text('{"checks": 6}')
    seal(root, "whisper-m6-wall-strips-v1")
    expected = digest(root / "receipt.json")
    report = tmp_path / "wall-strips-native.json"
    report.write_text(json.dumps(dict(checks=6, receipt_sha256=expected)))
    assert checker.verify_prior_strips(tmp_path) == dict(status="verified", receipt_sha256=expected)
    report.write_text(json.dumps(dict(checks=5, receipt_sha256=expected)))
    with pytest.raises(ValueError, match="differs"):
        checker.verify_prior_strips(tmp_path)
    (root / "result.json").write_text('{"checks": 5}')
    with pytest.raises(ValueError, match="hash mismatch"):
        checker.verify_prior_strips(tmp_path)


TILE_SCREEN = runpy.run_path(str(ROOT / "scripts/m6_tile_spacing.py"))


def test_earlier_transitions_change_the_prescribed_columns():
    screen = record("tile-spacing")
    assert screen["controls_sha256"] == pin("wall-tiles")
    assert [c["start_after"] for c in screen["cases"]] == list(range(1, 11))
    for case in screen["cases"]:
        start = case["start_after"]
        index, cells = STRIP["topology"](33, True, start=start)
        _, _, _, groups = STRIP["census"](index, cells, 33, True)
        columns = TILE_SCREEN["straight_columns"](index, cells, groups[0])
        expected = 512 if start == 10 else 256 if start == 9 else 0
        assert columns.sum() == case["ten_original_rows"] == expected
        assert case["hexes"] == len(cells)
        assert set(case["sites"]) == set(STRIP["PATCH"]["SITES"])
        for site, stats in case["sites"].items():
            assert stats["failed"] == (184 if start == 1 else 0)
            assert (stats["max_nonorthogonality"] < 65) == (start >= 7)
            if start == 9:
                assert .5449 < stats["ten_original_rows_area"] < .5451
            if start == 10:
                assert stats["ten_original_rows_area"] == 1
                reference = record("wall-tiles")["cases"]["tiled_transition_" + site]
                assert stats["min_det"] == reference["min_det"]
    with pytest.raises(ValueError, match="Invalid strip dimensions"):
        STRIP["topology"](33, True, start=0)


def test_independent_square_row_budget():
    area = record("joined-wing")["wall"]["measured_area"]
    _, heights = STRIP["schedule"]()
    estimate = TILE_SCREEN["budget"](heights, area)
    assert estimate == record("tile-spacing")["independent_square_rows"]
    assert sum(estimate["cells_by_row"]) == estimate["cells"] == 6034245609
    assert estimate["three_velocity_components_gib"] > 128
    for i, (width, cells) in enumerate(zip(estimate["max_square_pitch"], estimate["cells_by_row"])):
        faces = (2, 2, 1 if not i else 2)
        determinant = STRIP["PATCH"]["STAGE"]["_box_determinant"]
        assert math.isclose(determinant((width, width, heights[i]), faces), .001, rel_tol=1e-10)
        assert determinant((1.001 * width, 1.001 * width, heights[i]), faces) < .001
        assert (cells - 1) * width**2 < .99 * area <= cells * width**2
    with pytest.raises(ValueError):
        TILE_SCREEN["budget"](heights[:9], area)


@pytest.mark.skipif(not os.getenv("WHISPER_WING_REPLAY"), reason="Requires the historical STEP")
def test_live_tile_spacing():
    result = TILE_SCREEN["run"](Path(os.environ["WHISPER_WING_REPLAY"]) / "geometry.stp")
    assert result == record("tile-spacing")
