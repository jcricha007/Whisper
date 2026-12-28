"""Stopping controls survive portable saves and use the saved 3D snapshot."""
import os
import json
from pathlib import Path
import tkinter as tk
from unittest.mock import Mock

import pytest

from whisper.workbench.cfd_run_stop import STOP_DEFAULTS, stopping_from_config, AccuracyRun, RunStopResult
from whisper.workbench.cfd_study_setup import capture_workspace, prepare_workspace, restore_workspace
from whisper.workbench.cfd_ui import CfdUI
from test_cfd_run_stop import BOX_3D


@pytest.fixture(scope="module")
def ui():
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk unavailable")
    root.withdraw()
    # Validation errors should fail the assertion instead of opening a modal dialog.
    from unittest.mock import patch
    dialog = patch("tkinter.messagebox.showerror", side_effect=AssertionError)
    dialog.start()
    app = CfdUI(root)
    yield app
    app.run_process = None
    root.destroy()
    dialog.stop()


def reset(ui):
    ui.run_process = None
    if ui.dimension.get() != "2D":
        ui.dimension.set("2D")
        ui._refresh_tabs()
    ui._new_run_config()


def test_modes_only_expose_applicable_fields_and_transient_budget(ui):
    reset(ui)
    control = ui.run_stop_controls
    assert not control.accuracy_frame.grid_info()
    ui.run_stop_values["mode"].set("Accuracy targets")
    assert control.accuracy_frame.grid_info()
    ui.run_stop_values["accuracy"].set("Significant figures")
    assert control.precision_widgets["cd", "figures"].grid_info()
    assert not control.precision_widgets["cd", "absolute"].grid_info()
    assert control.precision_widgets["cm", "figures"].instate(["disabled"])
    ui.run_stop_values["cm_enabled"].set("YES")
    assert control.precision_widgets["cm", "figures"].instate(["!disabled"])
    ui.run_values["TIME_DOMAIN"].set("YES")
    assert control.widgets["mode"].instate(["disabled"])
    assert control.iteration_widget.instate(["disabled"])
    assert control.widgets["minutes"].instate(["!disabled"])
    assert control.snapshot()["mode"] == "SU2 criteria"
    assert not control.accuracy_frame.grid_info()
    ui.run_values["TIME_DOMAIN"].set("NO")
    assert control.snapshot()["mode"] == "Accuracy targets"


def test_2d_save_open_new_and_workspace_preserve_stopping(ui, tmp_path, monkeypatch):
    reset(ui)
    mesh = tmp_path / "mesh.su2"
    mesh.write_text("NDIME= 2\n")
    ui.run_mesh_path.set(str(mesh))
    ui.run_copy_mesh.set(False)
    ui.run_config_path.set(str(tmp_path / "case.cfg"))
    ui.run_stop_values["mode"].set("Accuracy targets")
    ui.run_stop_values["minutes"].set("90")
    ui.run_stop_values["accuracy"].set("Decimal places")
    ui.run_stop_values["cd_decimals"].set("5")
    path = ui._save_run_config()
    assert path is not None
    saved = stopping_from_config(path.read_text())
    ui._new_run_config()
    assert ui.run_stop_values["minutes"].get() == "120"
    monkeypatch.setattr("whisper.workbench.cfd_ui.filedialog.askopenfilename", lambda **kwargs: str(path))
    ui._open_run_config()
    assert ui.run_stop_values["minutes"].get() == "90"
    assert ui.run_stop_values["cd_decimals"].get() == "5"
    airfoil = tmp_path / "airfoil.dat"
    airfoil.write_text("Saved airfoil\n1 0\n.5 .1\n0 0\n.5 -.1\n1 0\n")
    ui.airfoil_file.set(str(airfoil))
    workspace = capture_workspace(ui)
    assert workspace["run"]["stopping"] == saved
    prepared = prepare_workspace(ui, workspace, tmp_path / "setup.json")
    ui.run_stop_values["minutes"].set("17")
    restore_workspace(ui, prepared)
    assert ui.run_stop_values["minutes"].get() == "90"


def test_dimension_rebuilds_remove_traces_and_keep_settings(ui):
    reset(ui)
    ui.run_stop_values["minutes"].set("73")
    before = len(ui.run_stop_values["mode"].trace_info())
    ui.dimension.set("3D")
    ui._refresh_tabs()
    ui.run3d_frame.stop_values["minutes"].set("64")
    ui.dimension.set("2D")
    ui._refresh_tabs()
    assert ui.run_stop_values["minutes"].get() == "73"
    assert len(ui.run_stop_values["mode"].trace_info()) == before
    ui.dimension.set("3D")
    ui._refresh_tabs()
    assert ui.run3d_frame.stop_values["minutes"].get() == "64"
    ui.dimension.set("2D")
    ui._refresh_tabs()


@pytest.mark.skipif(os.name == 'nt', reason='Legacy unowned positive route is POSIX-only; Windows replacement: test_legacy_owned_run UI/refusal tests.')
def test_3d_saved_accuracy_settings_override_later_form_edits(ui, tmp_path, monkeypatch):
    reset(ui)
    ui.dimension.set("3D")
    ui._refresh_tabs()
    frame = ui.run3d_frame
    mesh = tmp_path / "mesh.su2"
    mesh.write_text(BOX_3D)
    frame.mesh.set(str(mesh))
    frame.walls.set("wall")
    frame.farfield.set("outer")
    frame.output.set(str(tmp_path))
    frame.inputs["REF_AREA"].set("1")
    frame.inputs["REF_LENGTH"].set("1")
    frame.stop_values["mode"].set("Accuracy targets")
    frame.stop_values["minutes"].set("80")
    frame.save_case()
    path = frame.config_path
    assert path is not None
    assert json.loads((path.parent / "case.json").read_text())["run_stopping"]["minutes"] == "80"
    frame.stop_values["mode"].set("SU2 criteria")
    frame.stop_values["minutes"].set("12")
    worker = Mock()
    monkeypatch.setattr(ui, "_resolved_executable", lambda value: "SU2_CFD")
    monkeypatch.setattr("whisper.workbench.cfd_transfer_ui.threading.Thread", worker)
    frame.run_case()
    assert isinstance(frame.process, AccuracyRun)
    assert frame.process.options.seconds == 80 * 60
    assert frame.process.options.settings["mode"] == "Accuracy targets"
    frame.events.put(RunStopResult("Iteration limit reached", "Forces still changing", 1000))
    frame.poll()
    assert "Iteration limit reached" in frame.message.get()
    assert ui.run_process is None
    ui.dimension.set("2D")
    ui._refresh_tabs()


@pytest.mark.skipif(os.name == 'nt', reason='Legacy unowned positive route is POSIX-only; Windows replacement: test_legacy_owned_run UI/refusal tests.')
def test_2d_launch_uses_accuracy_controller_and_clear_final_reason(ui, tmp_path, monkeypatch):
    reset(ui)
    path = tmp_path / "case.cfg"
    path.write_text(ui.run_config_text)
    ui.run_stop_values["mode"].set("Accuracy targets")
    monkeypatch.setattr(ui, "_save_run_config", lambda: path)
    monkeypatch.setattr(ui, "_resolved_executable", lambda value: "SU2_CFD")
    monkeypatch.setattr("whisper.workbench.cfd_ui.threading.Thread", Mock())
    ui._start_su2_run()
    assert isinstance(ui.run_process, AccuracyRun)
    ui.run_output_queue.put(RunStopResult("Time limit reached", "Budget exhausted", 200))
    ui._poll_su2_output()
    assert "Time limit reached" in ui.status.get()
    assert ui.run_process is None
    assert ui.run_button.instate(["!disabled"])
