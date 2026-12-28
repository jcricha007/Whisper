import json
import os
from pathlib import Path

import pytest

from whisper.workbench import attempt_review as ar
from whisper.workbench.results_readiness import TrendCriteria


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    native = tmp_path / "native_case"
    native.mkdir()
    history = native / "history.csv"
    history.write_text("Iteration,rms[Rho],CFx,CFy\n0,-8,1,1\n1,-8,1,1\n2,-8,1,1\n3,-8,1,1\n")
    (tmp_path / "execution.json").write_text("{}")
    log = tmp_path / "stdout.log"
    log.write_text("All convergence criteria satisfied.\n")
    (native / "case.cfg").write_text("SOLVER= EULER")
    (native / "mesh.su2").write_text("NDIME= 2")
    files = {prefix + "/" + name: key for prefix in ("inputs", "native_case")
             for name, key in (("case.cfg", ar.sha256_file(native / "case.cfg")),
                               ("mesh.su2", ar.sha256_file(native / "mesh.su2")))}
    files.update({"native_case/history.csv": ar.sha256_file(history), "stdout.log": ar.sha256_file(log)})
    run = dict(execution="completed", mesh_sha256=files["inputs/mesh.su2"],
               config_sha256=files["inputs/case.cfg"])
    monkeypatch.setattr(ar, "_canonical", lambda *_: (files, dict(run)))
    return ar.read_result_table(history), log, files, run


@pytest.mark.parametrize("execution,line,expected", [
    ("completed", "All convergence criteria satisfied.", "reports convergence"),
    ("completed", "Maximum number of iterations reached (ITER = 4) before convergence", "did not converge"),
    ("completed", "", "unconfirmed"),
    ("cancelled", "All convergence criteria satisfied.", "cancelled"),
])
def test_solver_reason_is_separate_from_readiness(bundle, execution, line, expected):
    table, log, files, run = bundle
    log.write_text(line)
    files["stdout.log"] = ar.sha256_file(log)
    run["execution"] = execution
    report = ar.review_attempt(table, TrendCriteria(samples=2))
    assert expected in report["attempt"]["stop_reason"]
    assert report["status"] == "incomplete"
    checks = {row["key"]: row["status"] for row in report["checks"]}
    assert checks["residuals"] == checks["forces"] == "criterion met"
    assert checks["conservation"] == checks["wall_resolution"] == "missing"
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("change", ["working_mesh", "history", "stdout", "snapshot", "ambiguous", "missing"])
def test_mixed_or_incomplete_attempt_is_rejected(bundle, change):
    table, log, files, run = bundle
    if change == "working_mesh":
        files["native_case/mesh.su2"] = "wrong"
    elif change in {"history", "snapshot"}:
        table.path.write_text("Iteration,CL\n0,2\n1,3\n")
        if change == "snapshot":
            files["native_case/history.csv"] = ar.sha256_file(table.path)
    elif change == "stdout":
        log.write_text("new run")
    elif change == "missing":
        del files["stdout.log"]
    else:
        (log.parent / "receipt.json").write_text("{}")
    with pytest.raises(ValueError):
        ar.review_attempt(table)


@pytest.fixture(scope="module")
def desktop():
    import gc
    import tkinter as tk
    root = tk.Tk()
    root.withdraw()
    yield root
    root.destroy()
    del root
    gc.collect()


@pytest.mark.parametrize("variable", ["WHISPER_CANONICAL_HISTORY", "WHISPER_CAPSULE_HISTORY"])
def test_retained_run_in_results_window(variable, tmp_path, monkeypatch, request):
    if not os.environ.get(variable):
        pytest.skip("Set " + variable + " to a retained native_case/history.csv")
    import time
    from whisper.workbench.results_readiness_ui import ResultsReadinessWindow
    root = request.getfixturevalue("desktop")
    try:
        table = ar.read_result_table(Path(os.environ[variable]))
        window = ResultsReadinessWindow(root, table)
        window.verify_attempt()
        deadline = time.monotonic() + 60
        while window.attempt_poll_id is not None and time.monotonic() < deadline:
            root.update()
            time.sleep(.01)
        assert "Receipt" in window.attempt_status.get(), window.attempt_status.get()
        output = tmp_path / "report.json"
        monkeypatch.setattr("tkinter.filedialog.asksaveasfilename", lambda **kw: str(output))
        window.export()
        report = json.loads(output.read_text())
        assert report["attempt"]["history_sha256"] == ar.sha256_file(table.path)
        assert report["attempt"]["stop_reason"] in window.attempt_status.get()
        window.refresh()
        assert "attempt" not in window.report
    finally:
        window.destroy()
