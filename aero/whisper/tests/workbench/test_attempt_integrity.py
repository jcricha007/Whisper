import json
import os
from pathlib import Path

import pytest

from whisper.workbench import attempt_review as ar
from whisper.workbench.results_readiness import TrendCriteria, review_table


def test_constant_outer_iteration_does_not_hide_inner_progress(tmp_path):
    f = tmp_path / "history.csv"
    f.write_text("Time_Iter,Outer_Iter,Inner_Iter,rms[Rho],CL\n"
                 + "".join(f"0,0,{i},-8,.2\n" for i in range(6)))
    report = review_table(ar.read_result_table(f), TrendCriteria(samples=2))
    assert [row["status"] for row in report["checks"][:2]] == ["criterion met", "criterion met"]


def test_identical_history_cannot_follow_a_replaced_receipt(tmp_path):
    history = tmp_path / "native_case/history.csv"
    history.parent.mkdir()
    history.write_text("Iteration,CL\n0,.2\n1,.2\n")
    receipt = tmp_path / "execution.json"
    receipt.write_text('{"run_id":"first"}')
    selected = ar.read_result_table(history)
    receipt.write_text('{"run_id":"second"}')
    with pytest.raises(ValueError, match="attempt changed"):
        ar.review_attempt(selected)


@pytest.mark.parametrize("interruption", ["0,-6,1", "Iteration,rms[Rho],CL", "incomplete"])
def test_reset_before_the_tail_is_still_blocked(tmp_path, interruption):
    path = tmp_path / "history.csv"
    path.write_text("Iteration,rms[Rho],CL\n0,-7,1\n1,-7,1\n" + interruption + "\n"
                    + "".join(f"{i},-7,1\n" for i in range(2, 12)))
    cfg = tmp_path / "case.cfg"
    cfg.write_text("RESTART_SOL= YES\nSOLVER= EULER\n")
    table = ar.read_result_table(path)
    report = review_table(table, TrendCriteria(samples=2))
    attempt = {"config_sha256": ar.sha256_file(cfg)}
    ar._history_checks(report, table, attempt)
    assert attempt["restart_requested"] and not attempt["continuous_iteration_history"]
    assert report["metrics"] == {}
    assert [row["status"] for row in report["checks"][:2]] == ["blocked", "blocked"]


def test_wall_samples_are_partial_and_bound_to_the_attempt(tmp_path):
    out = tmp_path / "native_case"
    out.mkdir()
    path = out / "surface_flow.csv"
    path.write_text("PointID,yPlus\n0,.5\n1,2\n")
    files = {"native_case/surface_flow.csv": ar.sha256_file(path)}
    report = review_table(None)
    ar._surface_samples(report, tmp_path, files)
    assert report["wall_samples"]["maximum"] == 2
    assert next(r for r in report["checks"] if r["key"] == "wall_resolution")["status"] == "partial"
    path.write_text("PointID,yPlus\n0,0\n")
    with pytest.raises(ValueError, match="Surface evidence"):
        ar._surface_samples(report, tmp_path, files)


@pytest.mark.parametrize("change,status,reason", [
    ("steady", "criterion met", "largest range"),
    ("missing", "blocked", "pitching moment missing"),
    ("pitch", "needs review", "pitching moment range"),
    ("drag", "needs review", "drag range"),
    ("transient", "not assessed", "physical-time"),
])
def test_native_load_checks_reach_display(tmp_path, change, status, reason):
    path = tmp_path / "history.csv"
    cfg = tmp_path / "case.cfg"
    cfg.write_text("SOLVER= EULER\n" + ("TIME_DOMAIN= YES\n" if change == "transient" else ""))
    (tmp_path / "mesh.su2").write_text("NDIME= 3\n")
    names = "Inner_Iter,rms[Rho],rms[RhoU],rms[RhoV],rms[RhoW],rms[RhoE],RefForce,CL,CD,CSF,CMx,CMz"
    names += "" if change == "missing" else ",CMy"
    rows = [names]
    for i in range(200):
        drag = .02002 if change == "drag" and i % 2 else .02
        pitch = .1002 if change == "pitch" and i % 2 else .1
        rows.append(f"{i},-8,-8,-8,-8,-8,1,.3,{drag},0,0,0" + ("" if change == "missing" else f",{pitch}"))
    path.write_text("\n".join(rows))
    table = ar.read_result_table(path, config={"SOLVER": "EULER", "SYSTEM_MEASUREMENTS": "SI"})
    report = review_table(table)
    loads = next(row for row in report["checks"] if row["key"] == "forces")
    assert loads["status"] == "criterion met"
    ar._history_checks(report, table, {"config_sha256": ar.sha256_file(cfg)})
    assert loads["status"] == status and reason in loads["detail"]
    assert report["status"] == "incomplete"


def test_live_mesh_replay_and_mismatched_attempt():
    names = ["WHISPER_CANONICAL_HISTORY", "WHISPER_CAPSULE_HISTORY", "WHISPER_MATCHED_MESH"]
    if not all(os.environ.get(n) for n in names):
        pytest.skip("Requires two retained histories and the canonical mesh capture.")
    first, other, folder = (Path(os.environ[n]) for n in names)
    report = ar.review_attempt(ar.read_result_table(first), mesh_evidence=folder)
    assert report["attempt"]["continuous_iteration_history"]
    assert report["mesh_evidence"]["source_sha256"]
    assert "rms_momentum-z" in {g["name"] for g in report["native_3d_checks"]}
    assert next(r for r in report["checks"] if r["key"] == "mesh_quality")["status"] == "partial"
    json.dumps(report, allow_nan=False)
    with pytest.raises(ValueError, match="different solver mesh"):
        ar.review_attempt(ar.read_result_table(other), mesh_evidence=folder)


def test_terminal_execution_replay():
    folder = os.environ.get("WHISPER_TERMINAL_CASES")
    if not folder:
        pytest.skip("Set WHISPER_TERMINAL_CASES to the native run set.")
    expected = [("nativeA/run", "reports convergence"), ("h6/retry", "did not converge"),
                ("h6/cancel", "cancelled")]
    pins = set()
    for relative, reason in expected:
        report = ar.review_execution(Path(folder) / relative)
        pins.add(report["attempt"]["receipt_sha256"])
        assert reason in report["attempt"]["stop_reason"]
        if reason == "cancelled":
            assert not report["metrics"]
            assert all(c["status"] == "missing" for c in report["checks"])
    assert len(pins) == 3
