"""Magnitude-aware coefficient precision, near-zero floors and exclusive UI modes."""
from dataclasses import asdict
import json
from pathlib import Path

import pytest

from whisper.workbench.cfd_study import (Observation, SignificantTolerance, StudyEngine, StudyOptions,
                              assess_history, grid_metric, rounded_significant)
from test_cfd_study import stable_history
from test_cfd_study_run import early_runner
from test_cfd_study_setup import root, ui


@pytest.mark.parametrize("reference,expected", [
    (1.23, .005), (.0123, .00005), (.00123, .000005), (-.0123, .00005),
    (0, 1e-8), (1e-20, 1e-8), (-1e-20, 1e-8),
    (.09999999999999999, .00005), (.1, .0005), (1e-3, .000005),
])
def test_significant_allowances_follow_magnitude_and_floor(reference, expected):
    original = StudyOptions(significant_figures={"cd": 3})
    resolved = original.resolved_precision()
    assert resolved.grid["cd"].limit(reference) == pytest.approx(expected)
    assert resolved.iteration["cd"].limit(reference) == pytest.approx(expected)
    assert original.grid["cd"] != resolved.grid["cd"]
    assert resolved.resolved_precision() == resolved
    assert resolved.grid["cl"] == original.grid["cl"]


@pytest.mark.parametrize("figures", [0, 9, 2.5, True])
def test_invalid_figure_counts_are_rejected(figures):
    with pytest.raises(ValueError, match="significant figures"):
        StudyOptions(significant_figures={"cd": figures}).resolved_precision()


@pytest.mark.parametrize("floor", [0, -1, float("nan"), float("inf"), True, "bad"])
def test_invalid_floors_are_rejected(floor):
    with pytest.raises(ValueError, match="minimum absolute tolerance"):
        StudyOptions(significant_figures={"cd": 3}, significant_floors={"cd": floor}).resolved_precision()


def test_unknown_and_conflicting_precision_outputs_are_rejected():
    with pytest.raises(ValueError, match="Unknown significant"):
        StudyOptions(significant_figures={"drag": 3}).validate()
    with pytest.raises(ValueError, match="Choose decimal"):
        StudyOptions(significant_figures={"cd": 3}, decimal_places={"cd": 4}).validate()


def test_grid_precision_and_zero_coefficients_use_significant_allowances():
    values = [.01236, .01233, .0123225]
    nodes = [100, 400, 1600]
    loose = StudyOptions(significant_figures={"cd": 3}).resolved_precision().grid["cd"]
    tight = StudyOptions(significant_figures={"cd": 5}).resolved_precision().grid["cd"]
    assert grid_metric(values, nodes, loose)["pass"]
    assert not grid_metric(values, nodes, tight)["pass"]
    zero = grid_metric([0, 0, 0], nodes, tight)
    assert zero["pass"] and zero["limit"] == 1e-8
    crossing = grid_metric([.09, .099, .101], nodes, loose)
    assert crossing["limit"] == pytest.approx(.0005)
    assert crossing["medium_limit"] == pytest.approx(.00005)
    assert not grid_metric([float("nan"), 0, 0], nodes, tight)["pass"]


def test_mesh_certification_refines_further_for_more_significant_figures():
    from whisper.workbench.cfd_study import MeshPoint, MeshStudyEngine
    from test_cfd_mesh_study import MeshBackend
    point = MeshPoint("Run", 0, .15, 6e6)
    loose = MeshStudyEngine(MeshBackend(), [point], StudyOptions(
        significant_figures={"cl": 3, "cd": 3}, max_levels=10)).run()
    tight = MeshStudyEngine(MeshBackend(), [point], StudyOptions(
        significant_figures={"cl": 4, "cd": 4}, max_levels=10)).run()
    assert loose["status"] == tight["status"] == "mesh_converged"
    assert loose["mesh_level"] < tight["mesh_level"]
    assert loose["grid_history"][-1]["confirmed"] and tight["grid_history"][-1]["confirmed"]


@pytest.mark.parametrize("value,figures,expected", [
    (.188428, 2, "0.19"), (.188607, 2, "0.19"), (.184999, 2, "0.18"),
    (.185, 2, "0.19"), (-.185, 2, "-0.19"), (.01235, 3, "0.0124"),
    (.0123, 2, "0.012"), (0, 2, "0"), (-0.0, 2, "0"),
    (1e-20, 2, "1.0E-20"), (.09999, 2, "0.10"), (.10001, 2, "0.10"),
    (9.95, 2, "10"), (12345, 2, "1.2E+4"),
])
def test_significant_rounding_uses_first_discarded_digit(value, figures, expected):
    assert str(rounded_significant(value, figures)) == expected


def test_sig_figs_check_rounded_changes_and_residuals():
    options = StudyOptions(stability_window=10, significant_figures={"cd": 3}).resolved_precision()
    history = stable_history()
    history["cd"][-20:-10] = [.01230] * 10
    history["cd"][-10:] = [.012304] * 10
    assert assess_history(history, ["cl", "cd"], options)[0]
    history["cd"][-10:] = [.01231] * 10
    assert assess_history(history, ["cl", "cd"], options)[0]
    history["cd"][-10:] = [.01229, .01231] * 5
    assert assess_history(history, ["cl", "cd"], options)[0]
    history["cd"][-10:] = [.01234, .01235] * 5
    assert not assess_history(history, ["cl", "cd"], options)[0]
    history["cd"][-20:] = [0] * 20
    assert assess_history(history, ["cl", "cd"], options)[0]
    history["rmsnu"][-1] = -2
    assert not assess_history(history, ["cl", "cd"], options)[0]


def test_pipeline_grid_fit_caps_do_not_tighten_rounded_iteration_precision():
    points = [Observation("train", 0, .15, 6e6, {"cd": .01}),
              Observation("validation", 2, .15, 6e6, {"cd": .02}, {"cd": 1e-5}, "validation")]
    options = StudyOptions(significant_figures={"cd": 3})
    resolved = options.resolved_precision(points)
    study = StudyEngine(None, points, [], options)
    for reference in (0, 1e-9, .00123, .0123, 1.23):
        for point in points:
            tolerance = study._grid_tolerance(point, "cd", reference)
            assert tolerance.limit(reference) <= .25 * study._scale(point, "cd")
        assert resolved.iteration["cd"].limit(reference) == resolved.grid["cd"].limit(reference)
    assert resolved.fit == options.fit
    assert resolved.iteration["cd"].limit(.0123) == pytest.approx(5e-5)


@pytest.mark.parametrize("previous,recent,passed", [
    ([.186] * 10, [.194] * 10, True),
    ([.188428] * 10, [.188444, .188461, .188479, .188498, .188518,
                     .188539, .188561, .188584, .188607, .188607], True),
    ([.184999] * 10, [.185] * 10, False),
    ([.184999, .185001] * 5, [.184999, .185001] * 5, False),
    ([.19] * 10, [.19] * 9 + [.20], False),
    ([.09999] * 10, [.10001] * 10, True),
    ([.995] * 10, [.995] * 10, True),
    ([.185] * 10, [.185] * 10, True),
    ([-.995] * 10, [-.995] * 10, True),
    ([-.186] * 10, [-.194] * 10, True),
    ([0] * 10, [1e-20] * 10, False),
])
def test_two_full_windows_must_round_to_one_value(previous, recent, passed):
    options = StudyOptions(stability_window=10, significant_figures={"cl": 2})
    data = stable_history()
    data["cl"][-20:] = previous + recent
    assert assess_history(data, ["cl", "cd"], options)[0] is passed
    if not passed:
        assert "2 significant figures is still changing" in assess_history(data, ["cl", "cd"], options)[2]
    else:
        assert rounded_significant(assess_history(data, ["cl", "cd"], options)[1]["cl"], 2) == rounded_significant(recent[-1], 2)


def test_matching_window_means_do_not_hide_changed_rounded_samples():
    options = StudyOptions(stability_window=10, significant_figures={"cl": 2})
    data = stable_history()
    data["cl"][-20:] = [.18, .20] * 10
    assert not assess_history(data, ["cl"], options)[0]
    data["cl"] = [.19] * 19
    assert not assess_history(data, ["cl"], options)[0]


@pytest.mark.parametrize("mesh_only", [False, True])
def test_all_accuracy_modes_are_exclusive_and_setup_round_trips(ui, tmp_path, monkeypatch, mesh_only, study_assets):
    frame = ui.mesh_study_frame if mesh_only else ui.study_frame
    if not mesh_only:
        frame.data.delete("1.0", "end")
        frame.data.insert("1.0", "alpha_deg,cl,cd\n0,.3,.01\n")
    modes = {"Tolerance values": frame.tolerance_panel, "Decimal places": frame.decimal_panel,
             "Significant figures": frame.significant_panel}
    assert tuple(frame.accuracy_selector["values"]) == tuple(modes)
    custom = {key: value.get() for key, value in frame.tolerances.items()}
    frame.decimal_places["cd"].set("5")
    frame.significant_figures["cd"].set("4")
    for mode, panel in modes.items():
        frame.accuracy_mode.set(mode)
        assert panel.winfo_manager() == "pack"
        assert all(other.winfo_manager() == "" for other in modes.values() if other is not panel)
    options = frame.collect_options()
    assert options.significant_figures == {"cl": 3, "cd": 4, "cm": 3}
    assert not options.decimal_places
    assert options.grid["cl"].limit(0) == StudyOptions().significant_floors["cl"]
    assert options.grid["cd"].limit(.0123) == pytest.approx(5e-6)
    assert frame.significant_previews["cl"].get() == "1.23 → 1.23"
    path = tmp_path / "setup.json"
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.filedialog.asksaveasfilename", lambda **kw: str(path))
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.filedialog.askopenfilename", lambda **kw: str(path))
    frame.save_setup()
    frame.significant_figures["cd"].set("2")
    frame.accuracy_mode.set("Tolerance values")
    frame.load_setup()
    assert frame.accuracy_mode.get() == "Significant figures"
    assert frame.collect_options() == options
    frame.accuracy_mode.set("Decimal places")
    assert frame.collect_options().decimal_places["cd"] == 5
    assert {key: value.get() for key, value in frame.tolerances.items()} == custom
    # Invalid inactive entries do not prevent a run in another mode.
    frame.significant_figures["cd"].set("invalid")
    frame.collect_options()
    frame.accuracy_mode.set("Significant figures")
    with pytest.raises(ValueError):
        frame.collect_options()
    frame.significant_figures["cd"].set("4")
    frame.collect_options().validate()


@pytest.mark.parametrize("mesh_only", [False, True])
def test_solver_records_and_applies_significant_precision(tmp_path, monkeypatch, mesh_only):
    runner, mesh, point = early_runner(tmp_path, monkeypatch, mesh_only=mesh_only)
    runner.options.significant_figures = {"cl": 2, "cd": 3}
    script = tmp_path / "early_solver.py"
    script.write_text(script.read_text().replace(
        "cl = .3 if restarted else (.3 + .01*i if DRIFT else .3)", "cl = .188 + .0002*i"))
    result = runner.evaluate(mesh, {}, [point])[0]
    convergence = json.loads((Path(result.directory) / "convergence.json").read_text())
    assert convergence["pass"] and convergence["solver_runs"] == 1
    assert convergence["significant_figures"] == {"cl": 2, "cd": 3}
    assert convergence["rounded_values"] == {"cl": "0.19", "cd": "0.0100"}
    assert convergence["run_tolerances"] == {}
    assert convergence["effective_run_tolerances"] == {}


@pytest.mark.parametrize("mesh_only", [False, True])
def test_study_record_without_full_setup_recovers_significant_mode(ui, tmp_path, monkeypatch, mesh_only):
    from whisper.workbench.cfd_study_setup import recover_study_setup
    frame = ui.mesh_study_frame if mesh_only else ui.study_frame
    if not mesh_only:
        frame.data.delete("1.0", "end")
        frame.data.insert("1.0", "alpha_deg,cl,cd\n0,.3,.01\n")
    frame.accuracy_mode.set("Significant figures")
    frame.significant_figures["cd"].set("5")
    # Build the recorded settings without calling the solver or creating an automatic setup.
    from whisper.workbench.cfd_mesh import MeshSettings
    from whisper.workbench.cfd_run import DEFAULT_CONFIG, update_config
    config = update_config(DEFAULT_CONFIG, {"SOLVER": "EULER" if mesh_only else "RANS",
                                           "KIND_TURB_MODEL": "SA", "REYNOLDS_NUMBER": "6000000"})
    (tmp_path / "base.cfg").write_text(config)
    (tmp_path / "airfoil.dat").write_text("Test\n0 0\n1 0\n.5 .1\n")
    study = {"mode": "mesh_only" if mesh_only else "full_pipeline", "options": asdict(frame.collect_options()),
             "mesh_settings": asdict(MeshSettings()), "metadata": {}, "parameters": [],
             "observations": [asdict(point) for point in frame.observations()],
             "executable": "SU2_CFD", "execution_mode": "serial", "processes": 1, "threads": 1, "mpi": "mpiexec"}
    # Preserve the numerical settings of older records without exposing a control.
    study["options"]["significant_floors"]["cd"] = 3e-8
    payload = recover_study_setup(ui, study, tmp_path / "study.json", frame._setup_payload(include_workspace=False))
    assert payload["accuracy_mode"] == "Significant figures"
    assert payload["significant_figures"]["cd"] == "5"
    assert float(payload["significant_floors"]["cd"]) == 3e-8
    path = tmp_path / "study.json"
    path.write_text(json.dumps(study), encoding="utf-8")
    frame.accuracy_mode.set("Decimal places")
    frame.significant_figures["cd"].set("2")
    errors = []
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.filedialog.askopenfilename", lambda **kw: str(path))
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.messagebox.showerror", lambda *args, **kw: errors.append(args))
    frame.load_setup()
    assert not errors
    assert frame.accuracy_mode.get() == "Significant figures"
    assert frame.collect_options().significant_figures["cd"] == 5
    assert frame.collect_options().significant_floors["cd"] == 3e-8
    frame.accuracy_mode.set("Tolerance values")
    frame.collect_options().validate()
