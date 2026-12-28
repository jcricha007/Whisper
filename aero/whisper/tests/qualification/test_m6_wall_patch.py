"""M6 upper-skin diagnostic. Native qualification is a separate workflow."""
import importlib.util
import json
import math
import os
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("m6_wall_patch", ROOT / "scripts/m6_wall_patch.py")
patch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(patch)
CHECK = importlib.util.spec_from_file_location("check_m6_wall_patches", ROOT / "scripts/check_m6_wall_patches.py")
checker = importlib.util.module_from_spec(CHECK)
CHECK.loader.exec_module(checker)


def record(name):
    return json.loads((ROOT / "validation/m6_recovery" / (name + ".json")).read_bytes())


def test_recipe_and_tail_keep_first_spacing_and_total_height():
    pin, heights = patch.recipe()
    assert record("level5-stages")["cases"]["baseline"]["recipe_sha256"] == pin
    alt = patch.level_tail(heights)
    assert len(alt) == 34 and len(heights) == 28
    np.testing.assert_array_equal(alt[:23], heights[:23])
    assert math.isclose(math.fsum(alt), math.fsum(heights), rel_tol=1e-15)
    assert np.all(np.diff(alt) >= 0) and np.all(alt[23:] == alt[-1])
    assert alt[-1] < 30 * patch.PITCHES["edge_control"] < heights[23]


def test_limits_include_internal_faces_and_tall_end_of_stack():
    _, heights = patch.recipe()
    for n in (10, 28):
        limits = patch.pitch_window(heights[:n], 1.0)
        assert limits["min_limited_by_layer"] == n
        assert limits["max_limited_by_layer"] == 2
        assert limits["max_pitch"] == pytest.approx(3.40125e-5, rel=1e-5)
        for key, multiplier in (("min_pitch", 0.999), ("max_pitch", 1.001)):
            p = limits[key]
            def minimum(pitch):
                return min(patch.STAGE["_box_determinant"]((pitch, pitch, h), (2, 2, 2 if i else 1))
                           for i, h in enumerate(heights[:n]))
            assert minimum(p) == pytest.approx(0.001)
            assert minimum(p * multiplier) < 0.001
    assert patch.pitch_window([1e-6, 2], 1)["columns_for_99pct_measured_area"] is None


@pytest.mark.parametrize("heights", [[], [0], [1, -2], [math.nan], [math.inf]])
def test_invalid_heights(heights):
    with pytest.raises(ValueError):
        patch.pitch_window(heights, 1)


def block():
    n = patch.N
    xyz = np.array([(x, y, z) for z in (0, 0.05, 0.20, 0.50)
                    for y in range(n + 1) for x in range(n + 1)])
    first = np.array([i + (n+1)*j for j in range(n) for i in range(n)])
    wall = first[:, None] + np.array([0, 1, n+2, n+1])
    hexes = np.hstack((wall, wall + (n+1)**2))
    return wall, np.vstack([hexes + i*(n+1)**2 for i in range(3)]), xyz


def test_tensor_on_rotated_hexes_with_shuffled_elements():
    wall, hexes, xyz = block()
    rotation, _ = np.linalg.qr(np.array([[1, 3, 4], [2, -1, 4], [2, 6, -1]]))
    columns = patch._columns(wall, hexes[::-1], 3)
    values, interior = patch._determinants(columns, xyz @ rotation)
    assert interior.sum() == (patch.N - 2)**2
    for k, (height, vertical) in enumerate(((0.05, 1), (0.15, 2), (0.3, 1))):
        for col, sides in ((0, (1, 1)), (1, (2, 1)), (patch.N + 1, (2, 2))):
            expected = patch.STAGE["_box_determinant"]((1, 1, height), (*sides, vertical))
            assert values[k, col] == pytest.approx(expected, rel=1e-10)


def test_disconnected_column_is_rejected():
    wall, hexes, _ = block()
    hexes[-1, 0] += 1
    with pytest.raises(ValueError, match="interface"):
        patch._columns(wall, hexes, 3)


def test_broken_side_is_rejected():
    wall, hexes, xyz = block()
    columns = patch._columns(wall, hexes, 3)
    columns[-1, 0, 6] += 2
    with pytest.raises(ValueError, match="connectivity"):
        patch._determinants(columns, xyz)


def test_wrong_solve_receipt_is_rejected_before_replay(tmp_path):
    (tmp_path / "receipt.json").write_text("{}")
    with pytest.raises(ValueError, match="historical"):
        patch.wall_history(tmp_path)


def test_record_reconciles_native_faces_and_reports_cap_separately():
    report = record("wall-patches")
    history = report["native_level4"]
    assert history["receipt_sha256"] == record("achieved-wall")["source_receipt_sha256"]
    rows = history["by_layers"]
    assert sum(r["faces"] for r in rows.values()) + history["unsupported"] == history["native_faces"]
    assert sum(rows[str(n)]["faces_with_failed_owner"] for n in (7, 8, 9)) == 955
    assert all(row["min_y_plus"] > 1 for row in rows.values())
    for label, count in (("graded", 27), ("level5", 25), ("level6", 22)):
        assert report["patches"][label + "_mid"]["interior_layers_with_failures"] == list(range(1, count+1))
        assert report["level_tail"]["patches"][label + "_mid"]["failed_interior"] > 0
    for site in patch.SITES:
        key = "edge_control_" + site
        assert report["patches"][key]["failed_cap"] == patch.N**2
        example = report["level_tail"]["patches"][key]
        assert example["failed_interior"] == example["failed_perimeter"] == example["failed_cap"] == 0
        assert min(example["min_det"], example["min_cap_det"]) >= patch.THRESHOLD


def test_export_never_reuses_a_directory_or_writes_inside_capture(tmp_path):
    pytest.importorskip("gmsh")
    capture = tmp_path / "capture"
    capture.mkdir()
    with pytest.raises(ValueError, match="outside"):
        patch.run(capture, capture / "export")
    assert not list(capture.iterdir())
    with pytest.raises(FileExistsError):
        patch.run(capture, tmp_path)


@pytest.mark.skipif(not os.getenv("WHISPER_WING_REPLAY"), reason="Requires the retained level 4 solve")
def test_live_replay_and_gmsh_controls(tmp_path):
    pytest.importorskip("gmsh")
    expected = record("wall-patches")
    folder = tmp_path / "patches"
    actual = patch.run(Path(os.environ["WHISPER_WING_REPLAY"]), folder)
    assert len(list(folder.glob("*.msh"))) == 18
    assert actual["native_level4"] == expected["native_level4"]
    assert actual["ideal_square_windows"] == expected["ideal_square_windows"]
    for controls, recorded in ((actual, expected), (actual["level_tail"], expected["level_tail"])):
        assert controls["patches"].keys() == recorded["patches"].keys()
        for name, case in controls["patches"].items():
            assert case["min_jacobian"] > 0
            path = folder / case["export"]["file"]
            assert patch.digest(path) == case["export"]["sha256"]
            assert path.read_text().splitlines()[1] == "2.2 0 8"
            for key in ("hexes", "failed_interior", "failed_perimeter", "failed_cap",
                        "interior_layers_with_failures"):
                assert case[key] == recorded["patches"][name][key]


def test_checker_requires_exact_input_before_launch(tmp_path, monkeypatch):
    monkeypatch.setattr(checker.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected launch"))
    example = record("wall-patches")["patches"]["graded_mid"]["export"]
    (tmp_path / example["file"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs"):
        checker.main([str(tmp_path), "--native"])


def test_checker_is_read_only_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr(checker, "controls", lambda root: {})
    monkeypatch.setattr(checker.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected launch"))
    assert checker.main([str(tmp_path)]) == 0
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("condition", ["success", "conversion", "truncated", "override", "unknown", "mismatch"])
def test_native_comparison_and_stop_conditions(tmp_path, monkeypatch, condition):
    from types import SimpleNamespace
    from whisper import execution
    calls = []
    case = tmp_path / "case"
    expected = record("wall-patches")["level_tail"]["patches"]["edge_control_mid"]

    def process(**kwargs):
        cmd = kwargs["command"]
        assert cmd[:5] == ["bash", "--noprofile", "--norc", "-c", patch.STAGE["FOAM_EXEC"]]
        assert 'set --; source ' in cmd[4] and "control.msh" not in cmd[4]
        assert cmd[4].endswith('exec -- "${_whisper_argv[@]:1}"')
        assert kwargs["timeout_seconds"] == (15 if not calls else 30)
        calls.append(cmd[cmd.index("whisper-wall-check") + 2:])
        text = "OPENFOAM=2606 www.openfoam.com\n"
        if len(calls) == 2:
            text += ("cells: 1260\nMin volume = 1e-16. Max volume = 1e-13. Total volume = 1e-11.\n"
                     "Mesh non-orthogonality Max: 1 average: 0.2\nMax skewness = 1.1 OK.\n")
            if condition != "unknown":
                value = 0.01 if condition == "mismatch" else expected["min_det"]
                text += f"Cell determinant (wellposedness) : minimum: {value} average: 1\n"
            text += "Mesh OK.\n"
        if condition != "truncated":
            text += "End\n"
        kwargs["stdout_path"].write_text(text)
        return SimpleNamespace(status=SimpleNamespace(value="completed"), return_code=int(condition == "conversion"))

    if condition == "override":
        (case / "0/polyMesh").mkdir(parents=True)
        (case / "0/polyMesh/points").write_text("changed")
    monkeypatch.setattr(execution, "run_process", process)
    result = checker.acquire(case, SimpleNamespace(root="test"), expected, b"mesh")
    assert calls[0] == ["gmshToFoam", "control.msh"]
    assert "functions {" not in (case / "system/controlDict").read_text()
    if condition in ("conversion", "truncated"):
        assert len(calls) == 1 and result["stopped_at"] == "convert"
    else:
        assert calls[1:] == [["checkMesh", "-allGeometry", "-allTopology"]]
        assert result["prediction_matches"] == (condition == "success")
        assert result["native_count"] == (None if condition == "unknown" else 0)


def test_first_timeout_preserves_logs_and_stops_remaining_controls(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    from whisper import execution

    calls = []

    def timeout(**kwargs):
        calls.append(kwargs["command"])
        kwargs["stderr_path"].write_text("x" * 6000 + "\ncontrol.msh: line 1209: 1197: command not found\n")
        return SimpleNamespace(status=SimpleNamespace(value="timed_out"), return_code=-9)

    monkeypatch.setattr(execution, "run_process", timeout)
    manifest = record("wall-patches")
    cases = {r["export"]["file"]: (r, b"mesh") for p in (manifest, manifest["level_tail"])
             for r in p["patches"].values()}
    results = checker._batch(tmp_path, SimpleNamespace(root="foam"), cases)
    first, *rest = results.values()
    assert len(calls) == 1 and len(rest) == 17
    assert first["stopped_at"] == "convert" and first["status"] == "timed_out"
    assert first["code"] == -9 and first["timeout_seconds"] == 15
    assert first["stderr_tail"][-1].endswith("1197: command not found")
    assert all(len(line) <= 300 for line in first["stderr_tail"])
    assert all(row["status"] == "not_run" for row in rest)
    output = capsys.readouterr().out
    assert "timed_out" in output and "command not found" in output and "None" not in output


def test_negative_quality_measurements_do_not_abort_comparison(tmp_path, monkeypatch):
    cases = {str(i): ({"export": {"sha256": str(i)}}, b"mesh") for i in range(3)}
    monkeypatch.setattr(checker, "acquire", lambda *args: dict(
        predicted_count=36, native_count=36, prediction_matches=True, extended_metrics={"complete": False}))
    result = checker._batch(tmp_path, None, cases)
    assert len(result) == 3 and all(row["native_count"] == 36 for row in result.values())


def test_predicted_failure_count_includes_the_exposed_cap(tmp_path):
    expected = record("wall-patches")["patches"]["edge_control_mid"]
    text = ("cells: 1044\nCell determinant (wellposedness) : minimum: "
            f"{expected['min_cap_det']} average: 1\n"
            "***Cells with small determinant (< 0.001) found, number of cells: 36\nFailed 1 mesh checks.\n")
    (tmp_path / "log.full").write_text(text)
    path = tmp_path / "constant/polyMesh/sets/cellDeterminant"
    path.parent.mkdir(parents=True)
    path.write_text("FoamFile { version 2.0; class cellSet; format ascii; object cellDeterminant; }\n"
                    "36(" + " ".join(map(str, range(36))) + ")")
    result = checker.compare(tmp_path, expected)
    assert result["prediction_matches"] and result["native_count"] == 36
    assert not result["extended_metrics"]["complete"]
    path.write_text(path.read_text().replace("34 35", "34 34"))
    with pytest.raises(ValueError, match="Cell set"):
        checker.compare(tmp_path, expected)


def test_joined_check_requires_pinned_mesh_before_dispatch(tmp_path, monkeypatch):
    monkeypatch.setattr(checker.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected launch"))
    (tmp_path / "joined.msh").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="differs"):
        checker.main([str(tmp_path), "--joined", "--native"])


def test_joined_preflight_and_wsl_flags(tmp_path, monkeypatch):
    from types import SimpleNamespace
    calls = []
    monkeypatch.setattr(checker, "joined_control", lambda path: {"joined.msh": ({}, b"raw")})
    monkeypatch.setattr(checker, "os", SimpleNamespace(name="nt"))
    monkeypatch.setitem(checker.LAUNCH, "_mapped", lambda prefix, path: path.name)
    monkeypatch.setattr(checker.subprocess, "run",
                        lambda args: calls.append(args) or SimpleNamespace(returncode=2))
    assert checker.main([str(tmp_path), "--joined"]) == 0 and not calls
    assert checker.main([str(tmp_path), "--joined", "--native"]) == 2
    assert len(calls) == 1 and calls[0][-3:] == [tmp_path.name, "--native", "--joined"]


def _joined_fixture(case):
    # Two side-by-side columns. The wall-to-tet paths are 3 -> 0 -> 1
    # and 4 -> 2 -> 5, deliberately unrelated to their label order.
    mesh = case / "constant/polyMesh"
    (mesh / "sets").mkdir(parents=True)
    for name, cls, data in (
        ("owner", "labelList", "21(0 2 3 0 0 2 1  0 0 2 2 3 3 4 4  3 4  1 1 5 5)"),
        ("neighbour", "labelList", "7(3 4 4 2 1 5 5)"),
        ("boundary", "polyBoundaryMesh",
         "3(symmetry {nFaces 8; startFace 7;} wing {nFaces 2; startFace 15;} "
         "farfield {nFaces 4; startFace 17;})"),
        ("sets/cellDeterminant", "cellSet", "4(4 2 0 1)"),
    ):
        (mesh / name).write_text(
            f"FoamFile {{version 2.0; format ascii; class {cls}; object {Path(name).name};}}\n" + data)
    (case / "log.full").write_text(
        "cells: 6\nCell determinant (wellposedness) : minimum: 0 average: 1\n"
        "***Cells with small determinant (< 0.001) found, number of cells: 4\nFailed 1 mesh checks.\n")
    return dict(total_cells=6, prisms=4, tetrahedra=2, prism_layers=2, wall={"faces": 2},
                boundary_faces=dict(wing=2, symmetry=8, farfield=4),
                determinant_estimate=dict(prisms_below=3, tets_below=1, threshold=0.001,
                                          prisms_below_by_layer=[1, 2]))


def test_joined_counts_require_all_rows_even_when_total_agrees(tmp_path):
    expected = _joined_fixture(tmp_path)
    result = checker.compare(tmp_path, expected)
    assert result["native_count"] == 4 and result["prediction_matches"]
    assert result["native_partition"]["prisms_below_by_layer"] == [1, 2]
    assert not result["extended_metrics"]["mesh_ok"]
    expected["determinant_estimate"]["prisms_below_by_layer"] = [2, 1]
    assert not checker.compare(tmp_path, expected)["prediction_matches"]
    expected["determinant_estimate"]["prisms_below_by_layer"] = [1, 2]
    (tmp_path / "0/polyMesh").mkdir(parents=True)
    (tmp_path / "0/polyMesh/points").write_text("shadow")
    result = checker.compare(tmp_path, expected)
    assert not result["prediction_matches"] and "native_partition" not in result


@pytest.mark.parametrize("file,before,after", [
    ("owner", "21(", "22("), ("neighbour", "7(3", "7(6"),
    ("boundary", "startFace 15", "startFace 16"), ("owner", "3 4  1", "3 3  1"),
    ("neighbour", "7(3 4", "7(4 4"), ("owner", "0 2 3 0 0 2 1", "0 2 3 0 3 2 1"),
])
def test_joined_mesh_rejects_inconsistent_topology(tmp_path, file, before, after):
    expected = _joined_fixture(tmp_path)
    path = tmp_path / "constant/polyMesh" / file
    assert before in path.read_text()
    path.write_text(path.read_text().replace(before, after))
    with pytest.raises(ValueError):
        checker.compare(tmp_path, expected)


def test_joined_import_uses_separate_budget_and_never_runs_flow(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from whisper import execution
    calls = []

    def process(**kwargs):
        calls.append((kwargs["command"][-2:], kwargs["timeout_seconds"]))
        kwargs["stdout_path"].write_text("OPENFOAM=2606 www.openfoam.com\nEnd\n")
        return SimpleNamespace(status=SimpleNamespace(value="completed"), return_code=0)

    monkeypatch.setattr(execution, "run_process", process)
    expected = record("joined-wing")
    result = checker._batch(tmp_path, SimpleNamespace(root="foam"), {"joined.msh": (expected, b"test")})
    assert calls == [(["gmshToFoam", "control.msh"], 180), (["-allGeometry", "-allTopology"], 300)]
    assert not result["joined.msh"]["prediction_matches"]
    assert result["joined.msh"]["predicted_count"] == 507138
    assert result["joined.msh"]["msh_sha256"] == expected["msh_sha256"]
