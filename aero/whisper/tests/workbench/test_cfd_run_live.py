"""Normal Run reuses the study's plots and pinned numerical console."""
import io
import os
from pathlib import Path
import subprocess
from unittest.mock import Mock

import pytest

from whisper.workbench.cfd_run_stop import RunProgress, RunStopResult
from whisper.workbench.cfd_study_live import LiveSolverFiles
from whisper.workbench.cfd_transfer_ui import _capture_solver_output
from test_cfd_run_stop_ui import ui, reset
from test_cfd_run_stop import BOX_3D
from test_cfd_models import native_mesh
from test_cfd_results_ui import wait_for


HEADER = "|  Inner_Iter|    rms[Rho]|          CL|          CD|"
RAW = ("SU2 startup banner and configuration dump\n" + HEADER + "\n"
       "|           0|        -2.0|        0.18|        0.01|\n"
       "|           1|        -3.0|        0.19|       0.011|\n"
       "Study metrics repeated at checkpoint\n"
       "Maximum number of iterations reached (ITER = 2) before convergence.\n")
HISTORY = "Inner_Iter,CL,CD,rms[Rho]\n0,.18,.01,-2\n1,.19,.011,-3\n"


def test_normal_live_view_plots_custom_history_and_filters_checkpoint_restarts(ui, tmp_path):
    reset(ui)
    history = tmp_path / "my_coefficients.csv"
    history.write_text("Inner_Iter,CL,CD\n0,.99,.99\n")
    log = tmp_path / "solver.log"
    log.write_text("Warning: old run diagnostic\n")
    viewer = ui.run_iterations
    viewer.start(tmp_path / "case.cfg", {"ITER": "10", "CONV_FILENAME": "my_coefficients"}, accuracy=True)
    assert not viewer.reader.rows and not viewer.console.get("1.0", "end").strip()
    history.write_text(HISTORY + "2,.20,.012,-4\n3,.21,.013,-5\n")
    log.write_text(RAW + "% WHISPER_ITERATION_OFFSET=2\n" + RAW + "Warning: current diagnostic\n")
    viewer.last_draw = 0
    viewer.refresh()
    assert [row["iteration"] for row in viewer.reader.rows] == [0, 1, 2, 3]
    assert viewer.axes[0].lines[0].get_ydata().tolist() == [.18, .19, .20, .21]
    assert viewer.axes[1].lines[0].get_ydata().tolist() == [-2, -3, -4, -5]
    clean = viewer.console.get("1.0", "end")
    assert "startup" not in clean and "Study metrics" not in clean and "Maximum number" not in clean
    assert "old run" not in clean and "Warning: current diagnostic" in clean
    assert clean.count("Inner_Iter") == 1
    assert viewer.console_header.get("1.0", "end").strip() == HEADER
    numbers = [int(line.split("|")[1]) for line in clean.splitlines()
               if line.startswith("|") and "Inner_Iter" not in line]
    assert numbers == [0, 1, 2, 3]
    viewer.refresh()
    assert viewer.console.get("1.0", "end") == clean
    assert "Study metrics repeated" in log.read_text()


def test_checkpoint_progress_updates_status_without_printing_metrics(ui, tmp_path):
    reset(ui)
    viewer = ui.run_iterations
    viewer.start(tmp_path / "case.cfg", {"ITER": "1000"}, accuracy=True)
    ui.run_process = Mock(returncode=None)
    before = viewer.console.get("1.0", "end")
    ui.run_output_queue.put(RunProgress("Continuing: CD still drifting", 100, 200,
                                        {"cl": .18, "cd": .011, "many_metrics": [1, 2, 3]}))
    ui._poll_su2_output()
    assert "next check at 200" in viewer.status.get()
    assert viewer.console.get("1.0", "end") == before
    ui.run_output_queue.put(RunStopResult("Iteration limit reached", "CD still changing", 1000))
    ui._poll_su2_output()
    assert "Iteration limit reached" in viewer.status.get()
    assert viewer.console.get("1.0", "end") == before
    assert ui.run_process is None


def test_2d_form_always_records_plot_fields_and_retains_other_history_outputs(ui):
    from whisper.workbench.cfd_run import update_config
    reset(ui)
    ui.run_config_text = update_config(ui.run_config_text, {"HISTORY_OUTPUT": "( ITER, RMS_RES, CFL_NUMBER )"})
    updated = ui._run_form_updates()
    assert "CFL_NUMBER" in updated["HISTORY_OUTPUT"]
    assert "AERO_COEFF" in updated["HISTORY_OUTPUT"]
    assert updated["HISTORY_WRT_FREQ_INNER"] == "1"
    ui.run_values["TIME_DOMAIN"].set("YES")
    updated = ui._run_form_updates()
    assert "TAVG_AERO_COEFF" in updated["HISTORY_OUTPUT"]
    assert "CFL_NUMBER" in updated["HISTORY_OUTPUT"]
    assert updated["HISTORY_WRT_FREQ_TIME"] == "1"


def test_normal_2d_native_capture_keeps_full_log_and_only_displays_numeric_rows(ui, tmp_path):
    reset(ui)
    viewer = ui.run_iterations
    viewer.start(tmp_path / "case.cfg", {"ITER": "2"})
    (tmp_path / "history.csv").write_text(HISTORY)
    ui.view_case_directory.set(str(tmp_path))
    ui.run_log_path = tmp_path / "solver.log"
    ui.run_process = Mock(stdout=io.StringIO(RAW), returncode=0)
    ui.run_process.wait.return_value = 0
    ui._read_su2_output()
    ui._poll_su2_output()
    assert ui.run_log_path.read_text() == RAW
    clean = viewer.console.get("1.0", "end")
    assert "0.18" in clean and "startup" not in clean and "Study metrics" not in clean
    assert "Iteration limit reached" in viewer.status.get()
    assert len(viewer.reader.rows) == 2
    wait_for(ui.toplevel, lambda: ui.view_table_frame.table is not None)
    assert ui.view_table_frame.table.path == tmp_path / "history.csv"
    assert "CL: 0.19" in ui.view_table_frame.metric_text.get()


@pytest.mark.skipif(os.name == 'nt', reason='Legacy unowned positive route is POSIX-only; Windows replacement: test_legacy_owned_run UI/refusal tests.')
def test_normal_3d_runs_open_live_view_and_leave_configuration_in_its_preview(ui, tmp_path, monkeypatch):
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
    frame.stop_values["mode"].set("SU2 criteria")
    frame.save_case()
    assert frame.config_path is not None
    assert frame.display_tabs.select() == str(frame.configuration_tab)
    monkeypatch.setattr(ui, "_resolved_executable", lambda value: "SU2_CFD")
    process = Mock(stdout=io.StringIO(RAW), returncode=0)
    process.wait.return_value = 0
    monkeypatch.setattr("whisper.workbench.cfd_transfer_ui.subprocess.Popen", lambda *args, **kwargs: process)
    with monkeypatch.context() as launch_patch:
        launch_patch.setattr("whisper.workbench.cfd_transfer_ui.threading.Thread", Mock())
        frame.run_case()
    assert frame.display_tabs.select() == str(frame.live_tab)
    (frame.config_path.parent / "history.csv").write_text(HISTORY)
    _capture_solver_output(process, frame.config_path.parent / "solver.log", frame.events, forward_output=False)
    frame.poll()
    clean = frame.run_iterations.console.get("1.0", "end")
    assert "0.18" in clean and "startup" not in clean and "Study metrics" not in clean
    assert "Iteration limit reached" in frame.run_iterations.status.get()
    assert "SOLVER=" in frame.console.get("1.0", "end")
    assert ui.run_process is None
    frame.view_results()
    wait_for(ui.toplevel, lambda: ui.view_table_frame.table is not None)
    assert ui.view_table_frame.table.path == frame.config_path.parent / "history.csv"
    assert "CL: 0.19" in ui.view_table_frame.metric_text.get()
    ui.dimension.set("2D")
    ui._refresh_tabs()


def test_live_reader_accepts_native_tecplot_history_and_partial_rows(tmp_path):
    file = tmp_path / "forces.dat"
    file.write_text('TITLE = "SU2 history"\nVARIABLES = "Inner_Iter", "CL", "CD", "rms[Rho]"\n0 .18 .01 -4\n1 .19')
    reader = LiveSolverFiles(tmp_path, history_filename="forces.dat")
    assert reader.poll()[1]
    assert reader.rows[-1]["cl"] == .18
    with file.open("a") as stream:
        stream.write(" .011 -5\n")
    reader.poll()
    assert [row["iteration"] for row in reader.rows] == [0, 1]
    assert reader.rows[-1]["cd"] == .011


def test_capture_can_suppress_raw_queue_output_without_losing_the_log(tmp_path):
    import queue
    events = queue.Queue()
    process = Mock(stdout=io.StringIO(RAW), returncode=0)
    process.wait.return_value = 0
    log = tmp_path / "solver.log"
    _capture_solver_output(process, log, events, forward_output=False)
    assert log.read_text() == RAW
    assert events.qsize() == 1
    assert events.get().status == "Iteration limit reached"


@pytest.mark.skipif(not os.environ.get("WHISPER_TEST_SU2"), reason="Native SU2 not configured")
def test_live_reader_plots_actual_su2_tecplot_history(tmp_path):
    from whisper.workbench.cfd_run import update_config, build_su2_command
    from whisper.workbench.cfd_run3d import build_run3d_case
    mesh = tmp_path / "mesh.su2"
    mesh.write_text(BOX_3D)
    text, _ = build_run3d_case(mesh, {"SOLVER": "EULER", "ITER": "4", "REF_AREA": "1", "REF_LENGTH": "1"},
                             walls=["wall"], farfield=["outer"], symmetry=[])
    path = tmp_path / "case.cfg"
    path.write_text(update_config(text, {"TABULAR_FORMAT": "TECPLOT", "CONV_STARTITER": "5"}))
    result = subprocess.run(build_su2_command(path, os.environ["WHISPER_TEST_SU2"]),
                            cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    (tmp_path / "solver.log").write_text(result.stdout)
    reader = LiveSolverFiles(tmp_path, history_filename="history.dat", numerical_console=True)
    clean, changed = reader.poll()
    assert changed and len(reader.rows) == 4, (tmp_path / "history.dat").read_text()
    assert reader.rows[-1]["iteration"] == 3
    assert "cl" in reader.rows[-1] and "rmsrhow" in reader.rows[-1]
    assert "Inner_Iter" in clean and "Maximum number" not in clean


@pytest.mark.skipif(not os.environ.get("WHISPER_TEST_SU2"), reason="Native SU2 not configured")
def test_normal_2d_form_produces_live_force_and_residual_plots_in_su2(ui, native_mesh):
    from whisper.workbench.cfd_run import update_config, build_su2_command, parse_config
    reset(ui)
    folder, _ = native_mesh
    for key, value in {"ITER": "8", "CONV_STARTITER": "20", "CFL_NUMBER": "1",
                       "MACH_NUMBER": ".3", "CONV_FILENAME": "normal_run_forces"}.items():
        ui.run_values[key].set(value)
    path = folder / "normal_run.cfg"
    text = update_config(ui.run_config_text, ui._run_form_updates())
    path.write_text(text)
    ui.run_iterations.start(path, parse_config(text))
    result = subprocess.run(build_su2_command(path, os.environ["WHISPER_TEST_SU2"]),
                            cwd=folder, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    (folder / "solver.log").write_text(result.stdout)
    ui.run_iterations.last_draw = 0
    ui.run_iterations.refresh()
    assert len(ui.run_iterations.reader.rows) == 8
    assert {"CL", "CD"} <= {line.get_label() for line in ui.run_iterations.axes[0].lines}
    assert ui.run_iterations.axes[1].lines
    assert "Inner_Iter" in ui.run_iterations.console_header.get("1.0", "end")
