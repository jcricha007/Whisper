"""Mesh-only workflow: real operating conditions, no invented measurements."""
import json
from pathlib import Path
import sys

import pytest

from whisper.workbench.cfd_mesh import MeshSettings
from whisper.workbench.cfd_run import DEFAULT_CONFIG, parse_config, update_config
from whisper.workbench.cfd_study import (CaseResult, MeshPoint, MeshResult, MeshStudyEngine,
                              StudyOptions, StudyStopped, Tolerance, mesh_point_from_config)
from whisper.workbench.cfd_study_run import Su2StudyBackend, execute_study, validate_study


class MeshBackend:
    requires_wall_resolution = True

    def __init__(self, error=.02):
        self.error = error
        self.levels = {}

    def check(self):
        pass

    def mesh(self, level):
        if level not in self.levels:
            self.levels[level] = MeshResult(level, Path("unused.su2"), 2 ** (2 * level + 7),
                                            2 ** (2 * level + 6), MeshSettings())
        return self.levels[level]

    def evaluate(self, mesh, params, points):
        assert params == {}
        assert all(isinstance(point, MeshPoint) and not hasattr(point, "values") for point in points)
        return [CaseResult({"cl": .3 + self.error / 4 ** mesh.level,
                            "cd": .01 + self.error / 4 ** mesh.level, "cm": 0},
                           max_y_plus=.5 if self.requires_wall_resolution else None) for point in points]


def test_mesh_only_runs_without_experimental_values_or_calibration(monkeypatch):
    backend = MeshBackend()
    point = MeshPoint("Run", 3, .15, 6e6)
    engine = MeshStudyEngine(backend, [point], StudyOptions())
    monkeypatch.setattr(engine, "calibrate", lambda *a: pytest.fail("Mesh-only must never calibrate"))
    report = engine.run()
    assert report["status"] == "mesh_converged"
    assert report["fit_history"] == [] and report["parameters"] == {}
    assert report["mesh_level"] > 2
    assert [row["quantity"] for row in report["mesh_results"]] == ["cl", "cd"]
    assert report["grid_history"][-1]["confirmed"]


def test_grid_relative_tolerance_uses_cfd_value_not_placeholder_target():
    options = StudyOptions()
    options.grid["cl"] = Tolerance(.001, .1)
    options.fit["cl"] = Tolerance(1e-12)
    point = MeshPoint("Run", 3, .15, 6e6)
    engine = MeshStudyEngine(MeshBackend(), [point], options)
    assert engine._grid_tolerance(point, "cl", 2).limit(2) == pytest.approx(.201)


def test_decimal_precision_changes_grid_acceptance_without_skipping_refinement():
    point = MeshPoint("Run", 0, .15, 6e6)
    loose = MeshStudyEngine(MeshBackend(), [point], StudyOptions(decimal_places={"cl": 2, "cd": 2})).run()
    tight = MeshStudyEngine(MeshBackend(), [point], StudyOptions(decimal_places={"cl": 4, "cd": 4})).run()
    assert loose["status"] == tight["status"] == "mesh_converged"
    assert 2 <= loose["mesh_level"] < tight["mesh_level"]
    assert loose["grid_history"][-1]["levels"][-1] >= 3
    assert loose["grid_history"][-1]["confirmed"] and tight["grid_history"][-1]["confirmed"]


def test_optional_moment_and_euler_no_yplus():
    backend = MeshBackend(0)
    backend.requires_wall_resolution = False
    point = mesh_point_from_config(parse_config(DEFAULT_CONFIG), moment=True)
    assert point.reynolds is None and point.quantities == ("cl", "cd", "cm")
    result = MeshStudyEngine(backend, [point], StudyOptions()).run()
    assert result["status"] == "mesh_converged"
    assert all(row["max_y_plus"] is None for row in result["mesh_results"])


def test_mesh_limit_does_not_report_success():
    engine = MeshStudyEngine(MeshBackend(100), [MeshPoint("Run", 0, .15, 6e6)], StudyOptions(max_levels=4))
    with pytest.raises(StudyStopped, match="not demonstrated"):
        engine.run()


@pytest.mark.parametrize("key,value", [("AOA", "nan"), ("MACH_NUMBER", "0"), ("REYNOLDS_NUMBER", "nan")])
def test_operating_point_rejects_invalid_conditions(key, value):
    config = {"SOLVER": "RANS", "AOA": "3", "MACH_NUMBER": ".15", "REYNOLDS_NUMBER": "6000000"}
    config[key] = value
    with pytest.raises(ValueError):
        mesh_point_from_config(config)


def test_mesh_only_validation_supports_euler_and_requires_layers_for_viscous():
    point = mesh_point_from_config(parse_config(DEFAULT_CONFIG))
    validate_study(DEFAULT_CONFIG, MeshSettings(), [], [point], StudyOptions(), mesh_only=True)
    with pytest.raises(ValueError, match="RANS"):
        validate_study(DEFAULT_CONFIG, MeshSettings(), [], [point], StudyOptions())
    config = update_config(DEFAULT_CONFIG, {"SOLVER": "NAVIER_STOKES"})
    with pytest.raises(ValueError, match="boundary-layer"):
        validate_study(config, MeshSettings(), [], [point], StudyOptions(), mesh_only=True)


def test_mesh_only_export_has_no_comparison_or_fitted_parameters(tmp_path, monkeypatch):
    path = tmp_path / "mesh_study"
    backend = Su2StudyBackend(path, [(0, 0), (1, 0), (.5, .1)], MeshSettings(),
                              DEFAULT_CONFIG, StudyOptions(), sys.executable)
    fake = MeshBackend(0)
    fake.requires_wall_resolution = False
    def mesh(level):
        result = fake.mesh(level)
        output = path / f"level_{level}.su2"
        output.write_text("NDIME= 2\n")
        from dataclasses import replace
        return replace(result, path=output)
    monkeypatch.setattr(backend, "mesh", mesh)
    monkeypatch.setattr(backend, "evaluate", fake.evaluate)
    point = mesh_point_from_config(parse_config(DEFAULT_CONFIG))
    result = execute_study(path, backend, [point], [], backend.options, {}, mesh_only=True)
    assert result["status"] == "mesh_converged"
    assert (path / "mesh_results.csv").exists()
    assert not (path / "comparison.csv").exists()
    snapshot = json.loads((path / "study.json").read_text())
    assert snapshot["mode"] == "mesh_only"
    assert "values" not in snapshot["observations"][0]
    candidate = parse_config((path / "candidate" / "point_001.cfg").read_text())
    assert candidate["SOLVER"] == "EULER"
    assert candidate["MACH_NUMBER"] == "0.8"
    assert "FREESTREAM_NU_FACTOR" not in candidate
    assert (path / "candidate" / candidate["MESH_FILENAME"]).is_file()


@pytest.fixture
def ui():
    import tkinter as tk
    from whisper.workbench.cfd_ui import CfdUI
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("No Tk display")
    root.withdraw()
    app = CfdUI(root)
    yield app
    root.destroy()


def test_new_tab_uses_run_conditions_without_data_or_fit_controls(ui):
    frame = ui.mesh_study_frame
    names = [ui.notebook.tab(tab, "text") for tab in ui.notebook.tabs()]
    assert "Mesh optimization" in names and "Full pipeline optimization" in names
    assert not hasattr(frame, "data")
    assert not frame.parameters
    assert not any(key[0] == "fit" for key in frame.tolerances)
    assert "fd_step" not in frame.settings and "max_evaluations" not in frame.settings
    ui.run_values["AOA"].set("4.5")
    ui.run_values["MACH_NUMBER"].set(".2")
    point = frame.observations()[0]
    assert point.alpha == 4.5 and point.mach == .2 and point.reynolds is None
    frame.collect_options().validate()


def test_two_workflows_share_exclusion_and_cancel_on_destroy(ui, monkeypatch):
    errors = []
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.messagebox.showerror", lambda title, message, **kw: errors.append(message))
    ui.mesh_study_frame.running = True
    assert ui._optimization_running()
    ui.study_frame.start()
    assert "other optimization" in errors[-1]
    ui.mesh_study_frame.running = False
    ui.study_frame.running = True
    ui.mesh_study_frame.start()
    assert "other optimization" in errors[-1]
    from types import SimpleNamespace
    ui._on_destroy(SimpleNamespace(widget=ui.container))
    assert ui.study_frame.cancel.is_set() and ui.mesh_study_frame.cancel.is_set()


def test_mesh_only_setup_round_trip_and_report(ui, tmp_path, monkeypatch, study_assets):
    frame = ui.mesh_study_frame
    path = tmp_path / "setup.json"
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.filedialog.asksaveasfilename", lambda **kw: str(path))
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.filedialog.askopenfilename", lambda **kw: str(path))
    frame.monitor_moment.set(True)
    frame.save_setup()
    frame.monitor_moment.set(False)
    frame.load_setup()
    assert frame.monitor_moment.get()
    assert json.loads(path.read_text())["mode"] == "mesh_only"
    report = MeshStudyEngine(MeshBackend(0), [MeshPoint("Run", 0, .15, 6e6)], StudyOptions()).run()
    for row in report["mesh_results"]:
        row["case_directory"] = str(tmp_path)
    frame.show_report(report)
    assert len(frame.results.get_children()) == 2
    frame.plot_mode.set("Mesh coefficients")
    frame.plot()
    assert frame.figure_canvas is not None
    frame.results.selection_set(frame.results.get_children()[0])
    frame.show_case()
    assert ui.view_case_directory.get() == str(tmp_path)
