"""Selected run and replayed pressure bundle must name the same execution."""
import json
import os
from pathlib import Path
import time

import pytest

from whisper.workbench import attempt_review as review


def _attempt():
    return dict(kind="execution", execution="completed", continuous_iteration_history=True,
                restart_requested=False, receipt_sha256="r", history_sha256="h", config_sha256="c",
                mesh_sha256="m", run_id="selected")


@pytest.mark.parametrize("key", ["run_id", "receipt_sha256", "history_sha256", "config_sha256", "mesh_sha256"])
def test_each_pressure_identity_is_required(monkeypatch, key):
    from whisper import pressure_balance

    balance = dict(source_run_id="selected", history_evidence=dict(
        execution_sha256="r", history_sha256="h", config_sha256="c", mesh_sha256="m"))
    monkeypatch.setattr(pressure_balance, "pressure_balance", lambda *args, **kwargs: balance)
    report = dict(attempt=_attempt(), checks=[])
    report["attempt"][key] = "other"
    with pytest.raises(ValueError, match="different solver attempt"):
        review._link_pressure(report, "pressure")
    assert "pressure_balance" not in report and not report["checks"]


@pytest.mark.parametrize("options", [dict(kind="saved_configuration"), dict(execution="cancelled"),
                                     dict(continuous_iteration_history=False), dict(restart_requested=True)])
def test_unsupported_sources_are_refused_before_replay(options):
    with pytest.raises(ValueError, match="completed"):
        review._link_pressure(dict(attempt=_attempt() | options), "missing")


def test_pressure_selection_and_reset(tmp_path, monkeypatch):
    if os.environ.get("WHISPER_TEST_RESULTS_DESKTOP") != "1" or not os.environ.get("WHISPER_LINKED_PRESSURE"):
        pytest.skip("Opt into desktop review and supply the linked pressure pair.")
    import tkinter as tk
    from whisper.workbench.results_readiness_ui import ResultsReadinessWindow

    pair = Path(os.environ["WHISPER_LINKED_PRESSURE"])
    table = review.read_result_table(pair / "block-a/run/native_case/history.csv")
    root = tk.Tk()
    root.withdraw()

    def select(button, folder):
        monkeypatch.setattr("tkinter.filedialog.askdirectory", lambda **kw: str(folder))
        button.invoke()
        deadline = time.monotonic() + 60
        while win.attempt_poll_id is not None and time.monotonic() < deadline:
            root.update()
            time.sleep(.01)
        assert win.attempt_poll_id is None

    try:
        win = ResultsReadinessWindow(root, table)
        win.flux_toggle.invoke()
        mesh = Path(os.environ["WHISPER_NATIVE_WORKFLOW"]) / "mesh-evidence"
        select(win.mesh_button, mesh)
        bundle = pair / "block-a/pressure"
        select(win.pressure_button, bundle)
        assert "pressure_balance" in win.report, win.attempt_status.get()
        assert win.report["checks"][-1]["status"] == "partial"
        assert "boundary_mass_estimate" in win.report and "mesh_evidence" in win.report
        messages = []
        monkeypatch.setattr("tkinter.messagebox.showerror", lambda *args, **kw: messages.append(args))
        target = bundle / "review.json"
        monkeypatch.setattr("tkinter.filedialog.asksaveasfilename", lambda **kw: str(target))
        win.export()
        assert messages and not target.exists()
        target = tmp_path / "review.json"
        win.export()
        assert json.loads(target.read_bytes())["pressure_balance"] == win.report["pressure_balance"]
        select(win.pressure_button, pair / "block-b/pressure")
        assert "different solver attempt" in win.attempt_status.get()
        assert "pressure_balance" not in win.report and win.pressure_directory is None
        win.refresh()
        assert "attempt" not in win.report
    finally:
        root.destroy()
