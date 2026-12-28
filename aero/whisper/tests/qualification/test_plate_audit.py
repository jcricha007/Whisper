import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from whisper.qualification.capture import digest, seal
from whisper.qualification.native_plate import PlatePlan
from whisper.qualification.plate_audit import (
    KIND,
    _iteration_check,
    _trend,
    drag_budget,
    export_plate_audit,
    inspect_plate_audit,
    integrate,
    reference_error,
)


def test_drag_budget_splits_faces_at_region_boundaries_and_keeps_full_wall():
    curve = [(0.0, 0.004), (0.5, 0.005), (2.0, 0.008)]  # Cf = .004 + .002*x
    reference = [(0.02, 0.003), (1.0, 0.003), (1.98, 0.003)]
    result = drag_budget(curve, reference, 0.006, 0.0059)
    assert result["surface_cd"] == pytest.approx(0.006)
    assert sum(r["native_cd"] for r in result["regions"]) == pytest.approx(0.006)
    assert result["regions"][0]["native_cd"] == pytest.approx(0.000205)
    assert result["regions"][0]["reference_coverage_fraction"] == pytest.approx(0.8)
    assert result["regions"][-1]["reference_coverage_fraction"] == pytest.approx(0.8)
    assert result["faces"][-1]["cumulative_cd"] == pytest.approx(0.006)
    assert result["surface_minus_tail_cd"] == pytest.approx(0.0001)
    assert result["reconciliation"]["status"] == "passed"
    assert drag_budget(curve, reference, 0.003, 0.003)["reconciliation"]["status"] == "failed"


def test_absolute_integral_splits_sign_changes_and_never_extrapolates():
    curve = [(0.0, -2.0), (2.0, 2.0)]
    assert integrate(curve, 0, 2) == 0
    assert integrate(curve, 0, 2, absolute=True) == pytest.approx(2)
    assert integrate(curve, 0.5, 1.5, absolute=True) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="extrapolate"):
        integrate(curve, -0.01, 1)
    with pytest.raises(ValueError, match="complete ordered"):
        drag_budget([(0.1, 0.004), (1.0, 0.004), (2.0, 0.004)], curve, 0.004, 0.004)


def test_reference_locator_preserves_sign_and_excludes_unsupported_endpoints():
    curve = [(0.1, 0.004), (1.0, 0.006), (1.9, 0.004)]
    reference = [(0.0, 100), (0.1, 0.003), (1.0, 0.003), (1.9, 0.003), (2.0, 100)]
    report = reference_error(curve, reference)
    assert report["worst_x_m"] == 1
    assert report["signed_error_at_worst"] == pytest.approx(0.003)
    assert report["samples"] == 3
    assert report["support_m"] == [0.1, 1.9]
    assert _trend([0.0031, 0.0030, 0.0032]) == "nonmonotonic"
    assert _trend([0.0031, 0.00305, 0.00301]) == "monotonic"
    assert _trend([0.0031, 0.0031, 0.0031]) == "unresolved_difference"


def iteration_inputs(tmp_path):
    roots = [tmp_path / name for name in ("short", "long")]
    for root, budget in zip(roots, (6000, 12000)):
        (root / "cases/coarse").mkdir(parents=True)
        (root / "plan.json").write_text(PlatePlan(iterations=budget).model_dump_json())
        (root / "solver.json").write_text(json.dumps({"sha256": "same-solver"}))
        for name in ("mesh.su2", "grid.p2dfmt", "source.p2dfmt", "geometry.txt"):
            (root / "cases/coarse" / name).write_text("manufactured identity")
        (root / "cases/coarse/plate.cfg").write_text(
            f"ITER= {budget}\nOUTPUT_WRT_FREQ= {budget}\nCFL_NUMBER= 20\n"
        )
    a = dict(
        cases=[
            dict(
                case="coarse",
                last_iteration=5999,
                run_checks="passed",
                drag=dict(tail_mean_cd=0.003, regions=[dict(name="leading_edge", native_cd=0.0002)]),
                station=dict(native_cf=0.0027),
            )
        ]
    )
    b = copy.deepcopy(a)
    b["cases"][0]["last_iteration"] = 11999
    b["cases"][0]["drag"]["tail_mean_cd"] = 0.00303
    return roots, a, b


def test_iteration_comparison_requires_only_larger_budget_and_reports_actual_progress(tmp_path):
    roots, a, b = iteration_inputs(tmp_path)
    result = _iteration_check(*roots, a, b)
    assert result["cases"][0]["relative_tail_cd_change"] == pytest.approx(0.01)
    assert result["cases"][0]["additional_iterations_completed"]
    b["cases"][0]["last_iteration"] = 5999
    assert not _iteration_check(*roots, a, b)["cases"][0]["additional_iterations_completed"]


@pytest.mark.parametrize("changed", ["solver", "mesh", "config", "budget", "family"])
def test_iteration_comparison_rejects_mixed_problem(tmp_path, changed):
    roots, a, b = iteration_inputs(tmp_path)
    root = roots[1]
    if changed == "solver":
        (root / "solver.json").write_text('{"sha256":"other"}')
    elif changed == "mesh":
        (root / "cases/coarse/mesh.su2").write_text("different")
    elif changed == "config":
        (root / "cases/coarse/plate.cfg").write_text(
            "ITER= 12000\nOUTPUT_WRT_FREQ= 12000\nCFL_NUMBER= 1\n"
        )
    else:
        plan = PlatePlan(
            iterations=6000 if changed == "budget" else 12000,
            family="wall-focused" if changed == "family" else "published",
        )
        (root / "plan.json").write_text(plan.model_dump_json())
    with pytest.raises(ValueError, match="comparison"):
        _iteration_check(*roots, a, b)


def native_suite():
    suite = os.environ.get("WHISPER_PLATE_REPLAY")
    if not suite:
        pytest.skip("Set WHISPER_PLATE_REPLAY to a completed native suite for audit acceptance.")
    return Path(suite)


def reseal(root):
    (root / "receipt.json").unlink()
    seal(root, KIND)


def test_native_audit_relocation_replay_and_resealed_report_tamper(tmp_path):
    suite = native_suite()
    before = digest(suite / "receipt.json")
    target = tmp_path / "audit"
    report = export_plate_audit(suite, target)
    assert digest(suite / "receipt.json") == before
    assert all(r["drag"]["reconciliation"]["status"] == "passed" for r in report["cases"])
    assert all(abs(r["drag"]["surface_minus_final_cd"]) < 1e-8 for r in report["cases"])
    moved = tmp_path / "relocated"
    target.rename(moved)
    assert inspect_plate_audit(moved) == report
    recorded = json.loads((moved / "report.json").read_text())
    recorded["cases"][0]["drag"]["surface_cd"] *= 2
    (moved / "report.json").write_text(json.dumps(recorded))
    reseal(moved)
    with pytest.raises(ValueError, match="report does not reproduce"):
        inspect_plate_audit(moved)
    assert digest(suite / "receipt.json") == before


def test_native_audit_rejects_resealed_contribution_table_and_inside_output(tmp_path):
    suite = native_suite()
    with pytest.raises(ValueError, match="outside"):
        export_plate_audit(suite, suite / "new-audit")
    target = tmp_path / "audit"
    export_plate_audit(suite, target)
    path = target / "coarse-drag.csv"
    path.write_bytes(path.read_bytes() + b"\n")
    reseal(target)
    with pytest.raises(ValueError, match="table does not reproduce"):
        inspect_plate_audit(target)


def test_native_longer_run_audit(tmp_path):
    suite = native_suite()
    longer = os.environ.get("WHISPER_PLATE_LONGER")
    if not longer:
        pytest.skip("Set WHISPER_PLATE_LONGER to the same-recipe larger-budget suite.")
    report = export_plate_audit(suite, tmp_path / "paired", longer=longer)
    assert inspect_plate_audit(tmp_path / "paired") == report
    assert all(r["additional_iterations_completed"] for r in report["iteration_comparison"]["cases"])
    assert report["longer_analysis"]["plan"]["iterations"] > report["plan"]["iterations"]


def test_native_audit_cli_replays_same_result(tmp_path):
    from typer.testing import CliRunner
    from whisper.cli import app

    suite = native_suite()
    runner = CliRunner()
    result = runner.invoke(
        app, ["qualification", "audit-plate-drag", str(suite), "--output", str(tmp_path / "cli-audit")]
    )
    assert result.exit_code == 0, result.output
    replay = runner.invoke(app, ["qualification", "inspect-plate-drag", str(tmp_path / "cli-audit")])
    assert replay.exit_code == 0, replay.output
    assert json.loads(replay.output) == json.loads(result.output)


def test_native_audit_cancellation_preserves_source(tmp_path):
    import threading

    suite = native_suite()
    before = digest(suite / "receipt.json")
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(ValueError, match="cancelled"):
        export_plate_audit(suite, tmp_path / "stopped", cancel=cancel)
    assert not (tmp_path / "stopped/receipt.json").exists()
    assert digest(suite / "receipt.json") == before


def test_desktop_drag_audit_and_iteration_budget(tmp_path):
    import tkinter as tk
    from tkinter import ttk
    from whisper.workbench.plate_ui import PlatePane

    suite = native_suite()
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Desktop display required.")
    jobs = []
    owner = SimpleNamespace(
        closed=False,
        running=False,
        cancel=None,
        events=None,
        task_id=0,
        message=tk.StringVar(root),
        output=lambda _: str(tmp_path / "new"),
        task=lambda work, done: jobs.append((work, done)),
    )
    try:
        pane = PlatePane(ttk.Notebook(root), owner)
        pane.path = suite
        pane.audit()
        assert len(jobs) == 1
        work, done = jobs.pop()
        done(work())
        root.update()
        assert any(isinstance(w, tk.Toplevel) for w in pane.winfo_children())
        solver = tmp_path / "SU2_CFD"
        solver.touch()
        pane.exe.set(str(solver))
        pane.iterations.set("12000")
        pane.run()
        assert jobs[-1][0].args[2].iterations == 12000
        assert jobs[-1][0].args[2].timeout_seconds == 1200
    finally:
        root.destroy()
