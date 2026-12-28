"""OpenMP controls, execution paths and study settings captured at launch."""
import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from whisper.workbench.cfd_run import build_su2_command, openmp_thread_count


@pytest.mark.parametrize("mode,threads", [("serial", 1), ("serial", 4), ("MPI", 1), ("MPI", 3)])
def test_command_controls_threads_even_with_inherited_environment(monkeypatch, mode, threads):
    monkeypatch.setenv("OMP_NUM_THREADS", "12")
    command = build_su2_command(Path("case folder/case.cfg"), "solver folder/SU2_CFD.exe",
                               execution_mode=mode, mpi_executable="MPI folder/mpiexec.exe",
                               processes=2, threads=threads)
    solver = ["solver folder/SU2_CFD.exe", "--threads", str(threads), "case.cfg"]
    assert command == (["MPI folder/mpiexec.exe", "-n", "2", *solver] if mode == "MPI" else solver)


@pytest.mark.parametrize("value", ["", "0", "-2", "2.5", "nan", "abc"])
def test_enabled_threads_reject_invalid_values_but_disabled_ignores_them(value):
    with pytest.raises(ValueError, match="OpenMP threads"):
        openmp_thread_count(True, value)
    assert openmp_thread_count(False, value) == 1


@pytest.mark.parametrize("threads", [0, -1, 1.5, True, "4"])
def test_command_rejects_invalid_threads(threads):
    with pytest.raises(ValueError, match="OpenMP threads"):
        build_su2_command(Path("case.cfg"), "SU2_CFD", threads=threads)


@pytest.fixture
def ui():
    import tkinter as tk
    from whisper.workbench.cfd_ui import CfdUI
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk display unavailable")
    root.withdraw()
    app = CfdUI(root)
    yield app
    app.run_process = None
    root.destroy()


def test_controls_share_toggle_and_survive_dimension_changes(ui):
    controls = [ui.run_openmp_controls, ui.study_frame.openmp_controls,
                ui.mesh_study_frame.openmp_controls, ui.transfer_frame.openmp_controls]
    assert not ui.run_openmp_enabled.get()
    assert all(control.count.instate(["disabled"]) for control in controls)
    ui.study_frame.openmp_controls.toggle.invoke()
    ui.run_threads.set("3")
    assert all(control.count.instate(["!disabled"]) and control.count.get() == "3" for control in controls)
    traces = len(ui.run_openmp_enabled.trace_info())
    ui.dimension.set("3D")
    ui._refresh_tabs()
    assert ui.run3d_frame.openmp_controls.count.get() == "3"
    ui.run3d_frame.openmp_controls.toggle.invoke()
    assert not ui.run_openmp_enabled.get()
    assert ui.study_frame.openmp_controls.count.instate(["disabled"])
    ui.dimension.set("2D")
    ui._refresh_tabs()
    assert ui.run_threads.get() == "3"
    assert ui.run_openmp_controls.count.instate(["disabled"])
    assert len(ui.run_openmp_enabled.trace_info()) == traces


@pytest.mark.parametrize("enabled,expected", [(False, "1"), (True, "4")])
@pytest.mark.skipif(os.name == 'nt', reason='Legacy unowned positive route is POSIX-only; Windows replacement: test_legacy_owned_run UI/refusal tests.')
def test_manual_2d_launch_obeys_openmp_toggle(ui, tmp_path, monkeypatch, enabled, expected):
    (tmp_path / "case.cfg").write_text("SOLVER= EULER\nMESH_FILENAME= mesh.su2\n")
    ui.run_openmp_enabled.set(enabled)
    ui.run_threads.set("4")
    monkeypatch.setattr(ui, "_save_run_config", lambda: tmp_path / "case.cfg")
    monkeypatch.setattr(ui, "_resolved_executable", lambda value: value)
    ui.run_su2_executable.set("SU2_CFD")
    launch = Mock()
    monkeypatch.setattr("whisper.workbench.cfd_ui.subprocess.Popen", launch)
    monkeypatch.setattr("whisper.workbench.cfd_ui.threading.Thread", Mock())
    ui._start_su2_run()
    assert launch.call_args.args[0] == ["SU2_CFD", "--threads", expected, "case.cfg"]
    assert launch.call_args.kwargs["cwd"] == tmp_path


@pytest.mark.parametrize("mesh_only", [False, True])
def test_both_study_tabs_capture_threads_before_background_work(ui, tmp_path, monkeypatch, mesh_only):
    airfoil = tmp_path / "airfoil.dat"
    airfoil.write_text("Test\n1 0\n0.5 0.1\n0 0\n0.5 -0.1\n1 0\n")
    ui.airfoil_file.set(str(airfoil))
    ui.run_values["SOLVER"].set("RANS")
    ui.run_values["KIND_TURB_MODEL"].set("SA")
    ui.boundary_layer_enabled.set(True)
    ui.run_openmp_enabled.set(True)
    ui.run_threads.set("3")
    frame = ui.mesh_study_frame if mesh_only else ui.study_frame
    frame.output.set(str(tmp_path))
    if not mesh_only:
        frame.data.delete("1.0", "end")
        frame.data.insert("1.0", "alpha_deg,cd\n0,.01\n")
        frame.model_defaults()
    errors = Mock()
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.messagebox.showerror", errors)
    monkeypatch.setattr(ui, "_resolved_executable", lambda value: value or "SU2_CFD")
    from whisper.workbench.cfd_study_run import Su2StudyBackend
    captured = []
    def backend(*args, **kwargs):
        runner = Su2StudyBackend(*args, **kwargs)
        captured.append(runner)
        return runner
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.Su2StudyBackend", backend)
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.threading.Thread", Mock())
    frame.start()
    errors.assert_not_called()
    assert len(captured) == 1
    ui.run_threads.set("6")
    ui.run_openmp_enabled.set(False)
    assert captured[0].threads == 3
