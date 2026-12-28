"""Budget, trend and solver outcome are independent observations."""
from collections import deque
from types import SimpleNamespace

import pytest

from whisper.workbench.cfd_live_progress import budget_progress, live_metrics, capsule_outcome
from whisper.workbench.cfd_study_live import LiveSolverFiles


def test_budget_counts_zero_based_indices_without_guessing_at_missing_limits():
    assert budget_progress([], "1000")[0] is None
    assert budget_progress([{"iteration": 0}], "1000")[0] == pytest.approx(.1)
    assert budget_progress([{"iteration": 999}], "1000")[0] == 100
    assert budget_progress([{"iteration": 999}], "unknown")[0] is None
    assert "100.0%" not in budget_progress([{"iteration": 9998}], "10000")[1]
    rows = [{"timeiter": 4, "inneriter": i, "iteration": 4} for i in range(50)]
    value, caption = budget_progress(rows, "20", transient=True)
    assert value == 25 and "5 / 20 physical steps" in caption


@pytest.mark.parametrize("end,trend", [(-6, "Falling"), (-2, "Rising"), (-4.001, "Flat")])
def test_trend_compares_recent_medians_even_with_a_single_spike(end, trend):
    rows = deque({"rmsrho": v, "cl": .21, "cd": .019} for v in [-10]*50 + [-4]*10 + [end]*9 + [2])
    metrics = live_metrics(rows, {"CONV_FIELD": "RMS_DENSITY", "CONV_RESIDUAL_MINVAL": "-8"})
    assert trend + " over 20 samples" in metrics
    assert "target < -8" in metrics and "CL 0.21" in metrics and "CD 0.019" in metrics
    assert "converged" not in metrics.lower()
    assert trend not in live_metrics(rows, {}, transient=True)


def test_only_the_active_residual_gets_a_target():
    rows = [{"rmsp": -3.5, "cd": .01}]
    config = {"CONV_FIELD": "RMS_PRESSURE", "CONV_RESIDUAL_MINVAL": "-6"}
    assert "Pressure RMS" in live_metrics(rows, config)
    assert "target < -6" in live_metrics(rows, config)
    assert "target" not in live_metrics(rows, config, accuracy=True)
    config["CONV_FIELD"] = "DRAG"
    assert "CD stability" in live_metrics(rows, config)
    assert "target" not in live_metrics(rows, config)
    config.update(CONV_CAUCHY_ELEMS="2", CONV_CAUCHY_EPS="1e-5")
    metrics = live_metrics(rows + [{"cd": .013}, {"cd": .012}], config)
    assert "mean |Δ| 0.002" in metrics and "tolerance 1e-05" in metrics


def test_capsule_files_are_separate_from_the_saved_case_and_probe(tmp_path):
    native = tmp_path / "native_case"
    native.mkdir()
    (tmp_path / "probe-stdout.log").write_text("Warning: probe\n")
    (native / "solver.log").write_text("Warning: unrelated\n")
    (tmp_path / "stdout.log").write_text("Warning: solver\n")
    (tmp_path / "stderr.log").write_text("Error: sample\n")
    history = native / "history.csv"
    history.write_text('Inner_Iter,"rms[Rho]",CL,CD\n0,-4,.2,.03\n1,-5,.2')
    reader = LiveSolverFiles(native, capsule=True, numerical_console=True)
    log, changed = reader.poll()
    assert changed and log == "Warning: solver\nError: sample\n"
    assert len(reader.rows) == 1
    with history.open("a") as f:
        f.write(",.01\n2,nan,.1,.02\n")
    reader.poll()
    assert len(reader.rows) == 2 and reader.invalid_sample
    with history.open("a") as f:
        f.write("3,-6,.21,.02\n")
    reader.poll()
    assert reader.rows[-1]["iteration"] == 3 and not reader.invalid_sample


def test_native_messages_are_required_for_a_convergence_result(tmp_path):
    log = tmp_path / "stdout.log"
    assert "unconfirmed" in capsule_outcome(tmp_path, "completed")
    log.write_text("Exit Success (SU2_CFD)\n")
    assert "unconfirmed" in capsule_outcome(tmp_path, "completed")
    log.write_text("startup\n" * 10000 + "Maximum number of iterations reached (ITER = 1000) before convergence.\n")
    assert "did not converge" in capsule_outcome(tmp_path, "completed")
    log.write_text("All convergence criteria satisfied.\n")
    assert "reports convergence" in capsule_outcome(tmp_path, "completed")
    for state in ("cancelled", "failed", "timed_out", "blocked"):
        assert state.replace("_", " ") in capsule_outcome(tmp_path, state)


def test_short_capsule_completed_before_first_tk_poll_and_fresh_retry(tmp_path):
    import tkinter as tk
    from whisper.workbench.cfd_study_live_ui import RunIterationsFrame
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk unavailable")
    root.withdraw()
    try:
        view = RunIterationsFrame(root)
        updates = view.begin_owned()
        assert str(view.bar["mode"]) == "indeterminate"
        native = tmp_path / "native_case"
        native.mkdir()
        (native / "history.csv").write_text('Inner_Iter,"rms[Rho]",CL,CD\n0,-5,.2,.01\n1,-8.2,.3,.02\n')
        (tmp_path / "stdout.log").write_text("All convergence criteria satisfied.\n")
        updates.put((tmp_path, b"SOLVER= EULER\nITER= 10\nCONV_FIELD= RMS_DENSITY\nCONV_RESIDUAL_MINVAL= -8\n"))
        updates.put("finalizing")
        task = SimpleNamespace(result={"directory": str(tmp_path), "execution": "completed"}, error=None)
        view.finish_owned(task)
        assert view.bar["value"] == 20 and "2 / 10" in view.budget_text.get()
        assert "reports convergence" in view.status.get()
        assert view.reader.row_number == 2 and "0.3" in view.console.get("1.0", "end")
        assert "-8.2000" in view.metrics.get()
        view.begin_owned()
        assert view.reader is None and not view.metrics.get()
        view.finish_owned(SimpleNamespace(error="Choose a fresh capsule directory."))
        assert "fresh capsule" in view.status.get() and view.bar["value"] == 0
        assert "reports convergence" not in view.console.get("1.0", "end")
    finally:
        root.destroy()
