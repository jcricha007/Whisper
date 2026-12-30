"""Controlled stage comparisons, version checks and live native cell-set replay."""
import importlib.util
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from whisper.qualification.capture import digest, seal
from whisper.qualification.wing_case import case_files

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


study = _load("m6_stage_study")
launcher = _load("run_m6_recovery")


def test_inputs_change_only_declared_controls():
    original = {k: v.encode("ascii") for k, v in
                case_files(level=5, layer_shrinker="displacement_laplacian").items()}
    for name in study.CONTROLS:
        expected = original.copy()
        text = expected[study.DICT]
        if name == "castellated":
            text = text.replace(b"snap true;", b"snap false;")
        if name != "smooth10_layered":
            text = text.replace(b"addLayers true;", b"addLayers false;")
        if name.startswith("smooth10"):
            text = text.replace(b"nSmoothPatch 5;", b"nSmoothPatch 10;")
        expected[study.DICT] = text
        assert study.inputs(name) == expected
    assert all("Foam" not in args[0] for args in study.COMMANDS.values())


@pytest.mark.parametrize("bad", [["--setup"], ["--meshes", "1"], ["--profile", "auto"],
                                 ["--profile", "auto", "--operations", "1"]])
def test_cannot_combine_with_other_budgets(tmp_path, monkeypatch, bad):
    (tmp_path / "definition").mkdir()
    (tmp_path / "definition/receipt.json").write_text("{}")
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected launch"))
    with pytest.raises(SystemExit) as exc:
        launcher.main([str(tmp_path), "--stage-meshes", "1", *bad])
    assert exc.value.code == 2


@pytest.mark.parametrize("limit", [0, 1, 4])
def test_stage_option_reaches_isolated_interpreter(limit):
    args = SimpleNamespace(name="m6-level5", meshes=0, operations=0, profile=None, setup=False, stage_meshes=limit)
    assert launcher._options(args)[-2:] == ["--stage-meshes", str(limit)]


def test_stage_report_prints_actual_windows_file(tmp_path, monkeypatch, capsys):
    import runpy
    from whisper.qualification import m6_matrix

    folder = tmp_path / "windows"
    folder.mkdir()
    (tmp_path / "source.sha256").write_text("a" * 64)
    args = SimpleNamespace(meshes=0, operations=0, stage_meshes=0, profile=None, workspace=folder, name="test")
    report = dict(status="blocked", trials={}, selected=None, study=None)
    monkeypatch.setattr(m6_matrix, "stage", lambda *a: None)
    monkeypatch.setattr(m6_matrix, "run", lambda *a, **kw: report)
    monkeypatch.setattr(runpy, "run_path", lambda _: {"run": lambda *a: {
        "cases": {"baseline": {"status": "diagnostic"}}}})
    assert launcher.execute(args, tmp_path) == 2
    path, = folder.glob("test-*.json")
    assert capsys.readouterr().out.strip().endswith("Report: " + str(path))
    assert path.read_bytes() == (tmp_path / path.name).read_bytes()


def test_intersection_is_counted_once():
    assert study._partition({1, 2, 3, 4}, {1, 2, 5}, {2, 3, 6}) == {
        "total": 4, "added_only": 1, "transition_only": 1, "both": 1, "neither": 1}


def test_native_stage_recipes_and_disjoint_counts_still_match():
    record = json.loads((SCRIPTS.parent / "validation/m6_recovery/level5-stages.json").read_bytes())
    for name in study.CONTROLS:
        data = study.inputs(name)
        assert sha256(data[study.DICT]).hexdigest() == record["cases"][name]["recipe_sha256"]
        assert sha256(data[study.GRID]).hexdigest() == record["background_sha256"]
    for case in record["cases"].values():
        for row in case["cell_sets"]["failures"].values():
            assert row["total"] == sum(row[k] for k in ("added_only", "transition_only", "both", "neither"))
    assert record["cases"]["snapped"]["cell_sets"]["failures"]["concaveCells"]["transition_only"] == 7814


def test_transition_edits_are_independent():
    original = {k: v.encode("ascii") for k, v in
                case_files(level=5, layer_shrinker="displacement_laplacian").items()}
    layered = study.inputs("graded_layered")
    assert {k for k in original if original[k] != layered[k]} == {study.DICT, study.GRID}
    assert layered[study.DICT] == original[study.DICT].replace(
        b'file "wing.eMesh"; level 6;', b'file "wing.eMesh"; level 0;').replace(
        b"wing {level (5 6);", b"wing {level (0 0);")
    assert study.inputs("graded_snapped") == {
        **layered, study.DICT: layered[study.DICT].replace(b"addLayers true;", b"addLayers false;")}
    for grid, reference in (("adaptive", original), ("graded", layered)):
        changed = study.inputs(grid + "_abrupt")
        assert changed == {**reference, study.DICT: reference[study.DICT].replace(
            b"nBufferCellsNoExtrude 0;", b"nBufferCellsNoExtrude -1;")}
        assert b"nSurfaceLayers 28;" in changed[study.DICT]
    with pytest.raises(ValueError, match="Unexpected baseline"):
        study._replace("key key", "key", "value")


def test_graded_domain_extents_spacing_and_size():
    grid = study.inputs("graded_layered")[study.GRID].decode()
    assert "(98 81 40) simpleGrading" in grid and study._graded_block() in grid
    dims = []
    for axis, extent in zip(study.GRADING, (12, 5, 10), strict=True):
        assert sum(width for width, _, _ in axis) == pytest.approx(extent)
        dims.append(sum(n for _, n, _ in axis))
        previous = None
        for width, n, ratio in axis:
            step = ratio ** (1 / (n - 1))
            first = width / sum(step ** i for i in range(n))
            assert min(first, first * ratio) == pytest.approx(0.025)
            assert 1 / 1.3 <= step <= 1.3
            if previous is not None:
                assert first == pytest.approx(previous)
            previous = first * ratio
    assert dims == [98, 81, 40] and math.prod(dims) == 317520


@pytest.mark.parametrize("raw", [b"3{0}", b"3(0 0 0)"])
def test_uniform_level_list(raw):
    assert list(study._levels(study.Tokens(raw), 3)) == [0, 0, 0]


@pytest.mark.parametrize("raw", [b"4{0}", b"3{0 1}", b"3(0 0)", b"3{0}1", b"3{-1}"])
def test_no_inferred_refinement_levels(raw):
    with pytest.raises(ValueError):
        study._levels(study.Tokens(raw), 3)


@pytest.mark.parametrize("bad", [["--stage-meshes", "0"], ["--setup"], ["--profile", "auto"], ["--meshes", "1"]])
def test_transition_command_is_exclusive(tmp_path, monkeypatch, bad):
    (tmp_path / "definition").mkdir()
    (tmp_path / "definition/receipt.json").write_text("{}")
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected launch"))
    with pytest.raises(SystemExit) as exc:
        launcher.main([str(tmp_path), "--transition-meshes", "4", *bad])
    assert exc.value.code == 2


def test_transition_budget_and_separate_replay(simulated):
    path, report, calls = simulated
    args = SimpleNamespace(name="m6-level5", meshes=0, operations=0, profile=None, setup=False, transition_meshes=4)
    assert launcher._options(args)[-2:] == ["--transition-meshes", "4"]
    first = study.run(path, report, 1, transitions=True)
    assert first["cases"]["graded_snapped"]["layered"] is False
    assert first["cases"]["graded_layered"]["status"] == "pending"
    assert len(calls) == 5 and not (path / "stage-study").exists()
    complete = study.run(path, report, 4, transitions=True)
    assert complete == study.run(path, report, 0, transitions=True)
    assert len(calls) == 20
    assert all("rhoSimpleFoam" not in call for call in calls)
    cases = complete["cases"]
    assert cases["graded_abrupt"]["background_sha256"] == cases["graded_snapped"]["background_sha256"]
    assert cases["adaptive_abrupt"]["background_sha256"] != cases["graded_layered"]["background_sha256"]
    assert report["status"] == "blocked" and report["selected"] is report["study"] is None


def test_terminal_distinguishes_layer_and_transition_counts(capsys):
    record = json.loads((SCRIPTS.parent / "validation/m6_recovery/level5-stages.json").read_bytes())
    launcher._print_control("baseline", record["cases"]["baseline"])
    output = capsys.readouterr().out
    assert "2.30%, minimum span bin 0.00%" in output
    assert "7116 8092 27 0" in output and "7144 0 74 4" in output


@pytest.mark.parametrize("ids,count", [("1 1", 2), ("1 3", 2), ("1 2", 1)])
def test_reject_inconsistent_cell_sets(tmp_path, ids, count):
    path = tmp_path / "constant/polyMesh/sets/concaveCells"
    path.parent.mkdir(parents=True)
    path.write_text("FoamFile { version 2.0; class cellSet; format ascii; object concaveCells; }\n"
                    f"2({ids})\n")
    with pytest.raises(ValueError, match="Cell set"):
        study._cell_set(tmp_path, "concaveCells", 3, count)


@pytest.fixture
def simulated(tmp_path, monkeypatch):
    base = tmp_path / "meshes/baseline"
    surface = base / "case" / study.STL
    surface.parent.mkdir(parents=True)
    surface.write_bytes(b"surface")
    recipe = base / "case" / study.DICT
    recipe.parent.mkdir()
    recipe.write_bytes(b"baseline")
    (base / "case" / study.GRID).write_bytes(b"background")
    runtime = {"identities": {"openfoam": "c" * 64}}
    (base / "runtime.json").write_text(json.dumps(runtime))
    seal(base, study.recovery.KIND)
    report = dict(status="blocked", pending=[], selected=None, study=None,
                  trials={"baseline": {"receipt_sha256": digest(base / "receipt.json")}})
    calls = []

    def process(command, stdout_path, **kw):
        calls.append(command)
        stdout_path.write_bytes(b"OPENFOAM=2612 www.openfoam.com\nEnd\n")
        return SimpleNamespace(status=SimpleNamespace(value="completed"), return_code=0)

    monkeypatch.setattr(study, "probe", lambda _: runtime)
    monkeypatch.setattr(study.recovery, "native_only", lambda work: None)
    monkeypatch.setattr(study, "run_process", process)
    monkeypatch.setattr(study, "diagnose", lambda case, layered: dict(status="diagnostic", layered=layered))
    return tmp_path, report, calls


def test_stage_controls_resume_without_rerunning_or_selecting(simulated):
    path, report, calls = simulated
    first = study.run(path, report, 0)
    assert not calls and first["cases"]["castellated"]["status"] == "pending"
    assert not (path / "stage-study").exists()
    first = study.run(path, report, 1)
    assert len(calls) == 5 and not first["cases"]["castellated"]["layered"]
    complete = study.run(path, report, 4)
    assert study.run(path, report, 0) == complete
    assert study.run(path, report, 4) == complete
    assert len(calls) == 20
    assert all("rhoSimpleFoam" not in call for call in calls)
    assert [name for name, r in complete["cases"].items() if r["layered"]] == ["smooth10_layered", "baseline"]
    assert report["selected"] is report["study"] is None
    assert report["status"] == "blocked"


def test_failed_process_preserved(simulated, monkeypatch):
    path, report, calls = simulated
    def stop(**kw):
        calls.append(kw["command"])
        return SimpleNamespace(status=SimpleNamespace(value="failed"), return_code=1)
    monkeypatch.setattr(study, "run_process", stop)
    failed = study.run(path, report, 1)
    assert failed["cases"]["castellated"]["stopped_at"] == "blockMesh"
    assert study.run(path, report, 0) == failed and len(calls) == 1


def test_stage_refuses_changed_runtime_and_changed_recipe(simulated, monkeypatch):
    path, report, calls = simulated
    with monkeypatch.context() as context:
        context.setattr(study, "probe", lambda _: {"identities": {"other": "a" * 64}})
        with pytest.raises(ValueError, match="runtime"):
            study.run(path, report, 1)
    assert not calls
    study.run(path, report, 1)
    control = path / "stage-study/castellated"
    (control / "case" / study.DICT).write_bytes(b"substituted")
    (control / "receipt.json").unlink()
    seal(control, study.KIND)
    with pytest.raises(ValueError, match="recipe"):
        study.run(path, report, 0)


def test_missing_or_ineligible_capture_stops_before_dispatch(simulated):
    path, report, calls = simulated
    for change in (dict(pending=["compact20"]), dict(status="screened"), dict(selected="baseline")):
        with pytest.raises(ValueError, match="blocked recovery"):
            study.run(path, report | change, 4)
    (path / "stage-study/castellated").mkdir(parents=True)
    with pytest.raises((ValueError, OSError)):
        study.run(path, report, 4)
    assert not calls


def test_retained_displacement_cell_sets():
    if not os.environ.get("WHISPER_M6_MESH"):
        pytest.skip("Set WHISPER_M6_MESH to the retained level 4 displacement mesh.")
    result = study.diagnose(Path(os.environ["WHISPER_M6_MESH"]) / "case", True)
    assert result["status"] == "diagnostic"
    assert result["cell_sets"]["failures"]["concaveCells"] == {
        "total": 6044, "added_only": 2876, "transition_only": 3151, "both": 17, "neither": 0}
    assert result["cell_sets"]["failures"]["cellDeterminant"]["added_only"] == 4918
    assert result["unsupported_faces"] == 51
    assert result["regions"][0]["fraction"] == 0


def test_transition_evidence_and_original_grid_remain_reproducible():
    folder = SCRIPTS.parent / "validation/m6_recovery"
    original = json.loads((folder / "level5-transitions.json").read_bytes())
    stages = json.loads((folder / "level5-stages.json").read_bytes())
    assert original["baseline_receipt_sha256"] == stages["cases"]["baseline"]["receipt_sha256"]
    assert all(original[k] == stages[k] for k in ("surface_sha256", "runtime_sha256", "source_sha256"))
    for name, case in original["cases"].items():
        data = study.inputs(name)
        assert sha256(data[study.DICT]).hexdigest() == case["recipe_sha256"]
        assert sha256(data[study.GRID]).hexdigest() == case["background_sha256"]
        if name.endswith("_abrupt"):
            assert case["layer_passes"][-1]["added"] == 0
            assert "regions" not in case and case["overrides"] == ["0/polyMesh/points"]
    assert original["cases"]["graded_snapped"]["cell_sets"]["failures"]["cellDeterminant"]["total"] == 20610


def test_box_preflight_retains_farfield_and_core():
    folder = SCRIPTS.parent / "validation/m6_recovery"
    stored = json.loads((folder / "background-preflight.json").read_bytes())["cases"]
    assert study.inputs("original_box") == study.inputs("graded_snapped")
    assert study.inputs("bounded_box") == study.inputs("bounded_snapped")
    old, new = (study.inputs(name) for name in ("original_box", "bounded_box"))
    assert {k for k in new if new[k] != old[k]} == {study.GRID}
    for name, sections in (("original_box", study.GRADING), ("bounded_box", study.BOUNDED)):
        result = study.box_estimate(sections)
        assert result["minimum"] == pytest.approx(stored[name]["minimum"], rel=1e-10)
        assert result["below_threshold"] == stored[name]["below_threshold"]
        assert result["cells"] == stored[name]["cells"]
        assert sha256(study.inputs(name)[study.GRID]).hexdigest() == stored[name]["background_sha256"]
    assert study.box_estimate(study.GRADING)["failures_by_boundary_face_count"] == [1764, 18166, 676, 4]
    for axis, extent, start, length in zip(study.BOUNDED, (12, 5, 10), (4.9, 0, 4.9), (66, 66, 8)):
        widths = study._axis_widths(axis)
        assert math.fsum(widths) == pytest.approx(extent)
        assert all(1 / 1.3 <= x / y <= 1.3 for x, y in zip(widths, widths[1:]))
        first = next(i for i in range(len(widths)) if math.isclose(sum(widths[:i]), start, abs_tol=1e-10))
        assert widths[first:first + length] == pytest.approx([0.025] * length)
    assert study.box_estimate(study.BOUNDED)["below_threshold"] == 0
    assert study.box_estimate(study.BOUNDED)["minimum"] > 0.0018


@pytest.mark.parametrize("bad", [(1, 0, 1), (1, 12, -2), (math.inf, 3, 2), (1, 2, math.nan)])
def test_invalid_section_rejected(bad):
    with pytest.raises(ValueError):
        study._axis_widths([bad])


def test_boundary_and_intermediate_thin_cells_are_distinct():
    assert study._box_determinant((1, 1, 1), (2, 2, 2)) == pytest.approx(1)
    assert study._box_determinant((1, 1, 1), (1, 1, 1)) == pytest.approx(1 / 8)
    assert study._box_determinant((0.025, 0.025, 1e-6), (2, 2, 1)) < 1e-12
    assert study._box_determinant((25, 25, 0.001), (2, 2, 1)) == pytest.approx(
        study._box_determinant((0.025, 0.025, 1e-6), (2, 2, 1)), abs=1e-21)


def _empty_log(minimum="0.00184631347656"):
    return ("cells: 396060\nMin volume = 1.5625e-05. Max volume = 0.1. Total volume = 600.\n"
            "Mesh non-orthogonality Max: 0 average: 0\nMax skewness = 0 OK.\n"
            f"Cell determinant (wellposedness) : minimum: {minimum} average: 0.9\nMesh OK.\nEnd\n")


@pytest.mark.parametrize("minimum", ["0.00001", "0.002", "missing"])
def test_box_refuses_mismatch_even_if_mesh_ok(tmp_path, minimum):
    (tmp_path / "log.checkMesh.full").write_text(_empty_log(minimum))
    assert study._box_review(tmp_path, "bounded_box")["status"] == "check_prediction"


def test_successful_box_needs_both_count_and_minimum(tmp_path):
    (tmp_path / "log.checkMesh.full").write_text(_empty_log())
    result = study._box_review(tmp_path, "bounded_box")
    assert result["native_below_threshold"] == 0
    assert result["status"] == "diagnostic" and result["extended_metrics"]["complete"]
    (tmp_path / "log.checkMesh.full").write_text(_empty_log().replace("396060", "400000"))
    assert study._box_review(tmp_path, "bounded_box")["status"] == "check_prediction"


def test_original_box_checks_native_set(tmp_path):
    text = _empty_log("2.72238540721e-06").replace("396060", "317520").replace(
        "Mesh OK.", "***Cells with small determinant (< 0.001) found, number of cells: 20610\nFailed 1 mesh checks.")
    (tmp_path / "log.checkMesh.full").write_text(text)
    path = tmp_path / "constant/polyMesh/sets/cellDeterminant"
    path.parent.mkdir(parents=True)
    path.write_text("FoamFile { version 2.0; class cellSet; format ascii; object cellDeterminant; }\n"
                    "20610(" + " ".join(map(str, range(20610))) + ")")
    result = study._box_review(tmp_path, "original_box")
    assert result["native_below_threshold"] == 20610 and result["status"] == "diagnostic"
    assert not result["extended_metrics"]["complete"]


@pytest.mark.parametrize("error", [None, "prediction", "quality", "override"])
def test_box_study_never_snaps_after_failed_box(simulated, monkeypatch, error):
    path, report, calls = simulated
    def review(case, name):
        good = name == "bounded_box" and error != "quality"
        return dict(status="check_prediction" if error == "prediction" else "diagnostic",
                    extended_metrics={"complete": good}, native_below_threshold=0 if good else 20610,
                    overrides=["0/polyMesh/points"] if error == "override" else [])
    monkeypatch.setattr(study, "_box_review", review)
    result = study.run(path, report, 3, background=True)
    assert len(calls) == (6 if error else 11)
    assert result == study.run(path, report, 0, background=True)
    assert len(calls) == (6 if error else 11)
    assert all("snappyHexMesh" not in command for command in calls[:6])
    assert all("rhoSimpleFoam" not in command for command in calls)
    last = result["cases"]["bounded_snapped"]
    if error:
        assert last["status"] == "waiting_for_clean_box"
        assert not (path / "background-study/bounded_snapped").exists()
    else:
        assert last["layered"] is False
    assert report["status"] == "blocked" and report["study"] is None


@pytest.mark.parametrize("bad", [["--stage-meshes", "0"], ["--transition-meshes", "4"],
                                 ["--profile", "auto"], ["--meshes", "1"], ["--setup"]])
def test_box_budget_exclusive(tmp_path, monkeypatch, bad):
    (tmp_path / "definition").mkdir()
    (tmp_path / "definition/receipt.json").write_text("{}")
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected launch"))
    with pytest.raises(SystemExit) as exc:
        launcher.main([str(tmp_path), "--background-meshes", "3", *bad])
    assert exc.value.code == 2
    args = SimpleNamespace(name="m6-level5", meshes=0, operations=0, profile=None, setup=False, background_meshes=3)
    assert launcher._options(args)[-2:] == ["--background-meshes", "3"]
