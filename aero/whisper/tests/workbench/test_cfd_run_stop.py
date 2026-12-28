"""Accuracy stopping must preserve checkpoints and distinguish budget exits."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from unittest.mock import Mock

import pytest

from whisper.workbench.cfd_run import DEFAULT_CONFIG, parse_config, update_config, build_su2_command
from whisper.workbench.cfd_run_stop import (STOP_DEFAULTS, RunStopOptions, RunStopResult, AccuracyRun,
    config_with_stopping, stopping_from_config, watch_runtime)
from whisper.workbench.cfd_run_stop import native_iteration_limit
from whisper.workbench.cfd_study import assess_history


def settings(**updates):
    return {**STOP_DEFAULTS, "mode": "Accuracy targets", "window": "2", "interval": "4",
            "minimum": "4", "residual": "-6", "reduction": "0", **updates}


def options(**updates):
    return RunStopOptions.from_values(settings(**updates), {"ITER": "12"})


def test_stopping_comment_is_portable_and_not_a_su2_assignment():
    values = settings(accuracy="Significant figures", cd_figures="4")
    saved = config_with_stopping(DEFAULT_CONFIG, values)
    assert parse_config(saved) == parse_config(DEFAULT_CONFIG)
    assert stopping_from_config(saved) == values
    assert config_with_stopping(saved, values) == saved
    assert stopping_from_config(DEFAULT_CONFIG) == STOP_DEFAULTS
    with pytest.raises(ValueError, match="Cannot read"):
        stopping_from_config("% WHISPER_RUN_STOPPING={bad}")


@pytest.mark.parametrize("changes", [{"minutes": "nan"}, {"interval": "0"}, {"window": "1"},
    {"minimum": "13"}, {"cl_enabled": "NO", "cd_enabled": "NO"}, {"reduction": "-1"},
    {"residual": "0"}, {"cl_absolute": "0", "cl_relative": "0"}])
def test_invalid_active_controls_are_rejected(changes):
    with pytest.raises(ValueError):
        options(**changes)


def test_inactive_accuracy_fields_are_ignored_and_transient_requires_native_mode():
    native = RunStopOptions.from_values({"window": "junk", "cl_absolute": "junk"}, {})
    assert native.seconds == 7200 and native.acceptance is None
    assert options(accuracy="Decimal places", cl_absolute="junk").acceptance.iteration["cl"].absolute == .0005
    with pytest.raises(ValueError, match="steady runs"):
        RunStopOptions.from_values(settings(), {"TIME_DOMAIN": "YES", "ITER": "12"})


def test_force_and_residual_windows_both_control_acceptance():
    history = {"cl": [.18] * 4, "cd": [.011] * 4, "rmsrho": [-8] * 4}
    opts = options().acceptance
    assert assess_history(history, ("cl", "cd"), opts)[0]
    history["rmsrho"][-1] = -5
    assert not assess_history(history, ("cl", "cd"), opts)[0]
    history["rmsrho"][-1] = -8
    history["cd"][-1] = .012
    assert not assess_history(history, ("cl", "cd"), opts)[0]
    assert assess_history(history, ("cl",), opts)[0]
    figures = options(accuracy="Significant figures").acceptance
    assert not assess_history(history, ("cl", "cd"), figures)[0]
    decimal = options(accuracy="Decimal places", cd_decimals="2").acceptance
    assert assess_history(history, ("cl", "cd"), decimal)[0]


def prepare_case(tmp_path, **updates):
    path = tmp_path / "case.cfg"
    path.write_text(update_config(DEFAULT_CONFIG, {"ITER": "12", **updates}))
    (tmp_path / "mesh.su2").write_text("NDIME= 2\n")
    return path


def fake_solver(monkeypatch, *, drift=False, missing=False, stale=False):
    calls = []
    def launch(command, cwd, stdout, **kwargs):
        config = parse_config((Path(cwd) / command[-1]).read_text())
        calls.append(config)
        assert int(config["CONV_STARTITER"]) > int(config["ITER"])
        if len(calls) > 1:
            assert config["RESTART_SOL"] == "YES"
            assert (Path(cwd) / (config["SOLUTION_FILENAME"] + ".dat")).read_text() == str(len(calls) - 1)
        residuals = ["rms[Rho]", "rms[RhoU]", "rms[RhoV]", "rms[RhoE]"]
        if missing:
            residuals.pop()
        if config["SOLVER"] == "RANS":
            residuals += ["rms[k]", "rms[w]"]
            if config.get("KIND_TRANS_MODEL") == "LM" and not missing:
                residuals += ["rms[LM1]", "rms[LM2]"]
        with (Path(cwd) / (config["CONV_FILENAME"] + ".csv")).open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["Inner_Iter", "CL", "CD", "CMz", *residuals])
            for i in range(int(config["ITER"])):
                writer.writerow([i, .18, .01 + (.001 * (i % 2) if drift else 0), 0, *([-8] * len(residuals))])
        if not stale:
            checkpoint = Path(cwd) / (config["RESTART_FILENAME"] + ".dat")
            checkpoint.write_text(str(len(calls)))
            stamp = checkpoint.stat().st_mtime_ns + len(calls) * 1_000_000_000
            os.utime(checkpoint, ns=(stamp, stamp))
        stdout.write("solver checkpoint finished\n")
        stdout.flush()
        return Mock(poll=lambda: 0, returncode=0)
    monkeypatch.setattr("whisper.workbench.cfd_run_stop.subprocess.Popen", launch)
    return calls


@pytest.mark.parametrize("drift, expected", [(False, "Accuracy targets met"), (True, "Iteration limit reached")])
def test_clean_checkpoints_continue_and_never_edit_saved_config(tmp_path, monkeypatch, drift, expected):
    path = prepare_case(tmp_path)
    original = path.read_bytes()
    calls = fake_solver(monkeypatch, drift=drift)
    events = []
    run = AccuracyRun(path, options(), lambda segment: [segment.name], events.append)
    run.run()
    assert run.result.status == expected and run.result.converged == (not drift)
    assert path.read_bytes() == original
    assert len(calls) == (3 if drift else 1)
    report = json.loads((tmp_path / "run_stopping.json").read_text())
    assert report["iterations"] == (12 if drift else 4)
    assert Path(report["retained_restart"]).read_text() == str(len(calls))
    assert isinstance(events[-1], RunStopResult)
    from whisper.workbench.cfd_study import read_history
    assert read_history(tmp_path / "history.csv")["inneriter"] == list(range(report["iterations"]))


@pytest.mark.parametrize("problem", ["missing", "stale", "transition"])
def test_missing_equations_or_checkpoint_cannot_pass(tmp_path, monkeypatch, problem):
    updates = {"SOLVER": "RANS", "KIND_TURB_MODEL": "SST", "KIND_TRANS_MODEL": "LM"} if problem == "transition" else {}
    path = prepare_case(tmp_path, **updates)
    if problem == "stale":
        (tmp_path / "restart_flow.dat").write_text("old checkpoint")
    fake_solver(monkeypatch, missing=problem != "stale", stale=problem == "stale")
    run = AccuracyRun(path, options(), lambda segment: [segment.name], lambda event: None)
    run.run()
    assert run.result.status == "Run failed" and not run.result.converged


def test_cancel_and_timeout_before_launch_are_distinct(tmp_path, monkeypatch):
    path = prepare_case(tmp_path)
    launch = Mock()
    monkeypatch.setattr("whisper.workbench.cfd_run_stop.subprocess.Popen", launch)
    cancelled = AccuracyRun(path, options(), lambda path: [], lambda event: None)
    cancelled.terminate()
    cancelled.run()
    assert cancelled.result.status == "Cancelled"
    # Control elapsed time instead of depending on the platform's timer resolution.
    ticks = iter((0.0, 61.0))
    monkeypatch.setattr("whisper.workbench.cfd_run_stop.time.monotonic", lambda: next(ticks, 61.0))
    timed = AccuracyRun(path, options(minutes="1"), lambda path: [], lambda event: None)
    timed.run()
    assert timed.result.status == "Time limit reached"
    launch.assert_not_called()


def test_native_time_budget_stops_the_process_tree(monkeypatch):
    process = Mock(poll=lambda: None)
    stop = Mock()
    monkeypatch.setattr("whisper.workbench.cfd_study_run.stop_process_tree", stop)
    watch_runtime(process, .000001)
    stop.assert_called_once_with(process)
    assert process.whisper_stop_result.status == "Time limit reached"


def test_successful_native_exit_at_iteration_budget_is_not_convergence():
    lines = ["Maximum number of iterations reached (ITER = 500) before convergence.", "Exit Success (SU2_CFD)"]
    assert native_iteration_limit(0, lines).status == "Iteration limit reached"
    assert native_iteration_limit(1, lines) is None
    assert native_iteration_limit(0, ["Exit Success (SU2_CFD)"]) is None


@pytest.mark.parametrize("cancel", [False, True])
def test_real_process_interruption_preserves_completed_checkpoint(tmp_path, cancel):
    path = prepare_case(tmp_path)
    solver = tmp_path / "checkpoint_solver.py"
    solver.write_text('''import csv, pathlib, sys, time
folder = pathlib.Path.cwd()
cfg = dict(line.split("=", 1) for line in pathlib.Path(sys.argv[1]).read_text().splitlines()
           if "=" in line and not line.startswith("%"))
cfg = {k.strip(): v.strip() for k, v in cfg.items()}
if cfg["RESTART_SOL"] == "YES":
    (folder / "second_checkpoint_started").touch()
    time.sleep(60)
with (folder / (cfg["CONV_FILENAME"] + ".csv")).open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["Inner_Iter", "CL", "CD", "rms[Rho]", "rms[RhoU]", "rms[RhoV]", "rms[RhoE]"])
    for i in range(int(cfg["ITER"])):
        writer.writerow([i, .18, .01 + i * .001, -8, -8, -8, -8])
(folder / (cfg["RESTART_FILENAME"] + ".dat")).write_text("completed checkpoint")
''')
    run = AccuracyRun(path, options(minutes="0" if cancel else ".02"),
                      lambda cfg: [sys.executable, str(solver), cfg.name], lambda event: None)
    def request_cancel():
        for _ in range(200):
            if (tmp_path / "second_checkpoint_started").exists():
                break
            time.sleep(.02)
        run.terminate()
    observer = threading.Thread(target=request_cancel) if cancel else None
    if observer:
        observer.start()
    run.run()
    if observer:
        observer.join(timeout=3)
    assert (tmp_path / "second_checkpoint_started").is_file()
    assert run.result.status == ("Cancelled" if cancel else "Time limit reached")
    report = json.loads((tmp_path / "run_stopping.json").read_text())
    assert not report["converged"] and report["iterations"] == 4
    assert Path(report["retained_restart"]).read_text() == "completed checkpoint"


@pytest.mark.skipif(not os.environ.get("WHISPER_TEST_SU2"), reason="Native SU2 not configured")
def test_real_su2_checkpoint_restarts_and_history_are_finite(tmp_path):
    import numpy as np
    from whisper.workbench.cfd_mesh import MeshSettings, generate_mesh
    from whisper.workbench.cfd_study import read_history
    x = np.linspace(0, 1, 41)
    y = .6 * (.2969*np.sqrt(x) - .1260*x - .3516*x*x + .2843*x**3 - .1036*x**4)
    coordinates = list(zip(x[::-1], y[::-1])) + list(zip(x[1:-1], -y[1:-1]))
    generate_mesh(coordinates, tmp_path / "mesh.su2", settings=MeshSettings(
        airfoil_size_fraction=.05, farfield_radius_chords=4, farfield_size_fraction=.5,
        boundary_layer_enabled=False), show_gui=False)
    path = tmp_path / "case.cfg"
    path.write_text(update_config(DEFAULT_CONFIG, {"ITER": "8", "CFL_NUMBER": "1", "MACH_NUMBER": ".3", "AOA": "2"}))
    opts = RunStopOptions.from_values(settings(residual="-100"), parse_config(path.read_text()))
    events = []
    run = AccuracyRun(path, opts, lambda path: build_su2_command(path, os.environ["WHISPER_TEST_SU2"], threads=1), events.append)
    run.run()
    assert run.result.status == "Iteration limit reached", events
    report = json.loads((tmp_path / "run_stopping.json").read_text())
    assert report["solver_runs"] == 2 and report["iterations"] == 8
    recorded = read_history(tmp_path / "history.csv")
    assert recorded["inneriter"] == list(range(8))
    assert all(np.isfinite(recorded["cl"]))
    assert Path(report["retained_restart"]).stat().st_size > 0


BOX_3D = """NDIME= 3
NELEM= 1
12 0 1 2 3 4 5 6 7 0
NPOIN= 8
0 0 0 0
1 0 0 1
1 1 0 2
0 1 0 3
0 0 1 4
1 0 1 5
1 1 1 6
0 1 1 7
NMARK= 2
MARKER_TAG= wall
MARKER_ELEMS= 1
9 0 3 2 1
MARKER_TAG= outer
MARKER_ELEMS= 5
9 4 5 6 7
9 0 1 5 4
9 1 2 6 5
9 2 3 7 6
9 3 0 4 7
"""


@pytest.mark.skipif(not os.environ.get("WHISPER_TEST_SU2"), reason="Native SU2 not configured")
def test_real_3d_su2_uses_z_residuals_and_restarts(tmp_path):
    from whisper.workbench.cfd_run3d import build_run3d_case
    from whisper.workbench.cfd_study import read_history
    mesh = tmp_path / "mesh.su2"
    mesh.write_text(BOX_3D)
    text, _ = build_run3d_case(mesh, {"ITER": "8", "CFL_NUMBER": "1", "MACH_NUMBER": ".3", "SOLVER": "EULER",
                                  "REF_AREA": "1", "REF_LENGTH": "1"},
                             walls=["wall"], farfield=["outer"], symmetry=[])
    path = tmp_path / "case.cfg"
    path.write_text(text)
    opts = RunStopOptions.from_values(settings(residual="-100"), parse_config(text))
    events = []
    run = AccuracyRun(path, opts, lambda path: build_su2_command(path, os.environ["WHISPER_TEST_SU2"], threads=1), events.append)
    run.run()
    assert run.result.status == "Iteration limit reached", events
    assert run.result.iterations == 8
    assert "rmsrhow" in read_history(tmp_path / "history.csv")
    assert json.loads((tmp_path / "run_stopping.json").read_text())["solver_runs"] == 2
