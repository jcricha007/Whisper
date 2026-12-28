from types import SimpleNamespace

from whisper.engineering_evidence import summarize


def test_empty_whisper_panel_is_explicitly_unknown():
    rows = summarize(None)
    assert rows[0][1] == "NOT RUN"
    assert rows[-1][1] == "UNKNOWN"


def test_completion_and_convergence_do_not_imply_validation():
    result = SimpleNamespace(
        run_id="run-1", status=SimpleNamespace(value="screening"), backend="su2",
        backend_version="8", quality_gates=[SimpleNamespace(passed=True)],
        coefficients=SimpleNamespace(lift=0.3, drag=0.02, pitching_moment=-0.01),
    )
    rows = summarize(result)
    assert rows[0][1] == "RECORDED"
    assert rows[1][1] == "PASS"
    assert rows[-1][1] == "UNKNOWN"
