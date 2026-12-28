"""Lifecycle and UI fixtures simulate accepted captures; these are not CFD runs."""

import copy
import json
import os
import queue
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner
from whisper.execution_campaign import _campaign_lock
from whisper.qualification import wing_study as service
from whisper.qualification.capture import read_json, seal, verify
from whisper.qualification.cli import app
from whisper.qualification.native_wing import WingPlan
from whisper.service import write_json


@pytest.fixture
def plan():
    return service.WingStudyPlan(runtime={"root": "/opt/openfoam"})


@pytest.fixture
def backend(monkeypatch):
    calls = []
    report = {
        "execution": "completed",
        "numerical_qualification": "blocked",
        "gates": {"mesh_quality": True, "extended_mesh_quality": True},
        "stages": [
            {"name": name, "status": "completed", "return_code": 0, "seconds": 1.5}
            for name in (
                "geometry",
                "blockMesh",
                "surfaceFeatureExtract",
                "snappyHexMesh",
                "checkMesh",
                "checkMesh.full",
            )
        ],
        "wall": {
            "coverage_complete": True,
            "native_wall_faces": 100,
            "measured_wall_faces": 100,
            "geometry_issues": [],
            "rows": [{"y_plus": None}],
            "regions": [
                {
                    "span_bounds": bounds,
                    "area_m2": 1.0,
                    "faces": 50,
                    "layer_area_fraction": 1.0,
                }
                for bounds in ([0.0, 1.0], [0.0, 0.99], [0.99, 1.0])
            ],
        },
        "mesh": {
            "cells": 1000,
            "maximum_nonorthogonality_deg": 35.0,
            "maximum_skewness": 1.0,
        },
    }
    control = SimpleNamespace(
        calls=calls,
        report=report,
        runtime="native-digest",
        fail=False,
        cancel_after=False,
    )

    def acquire(root, plan, *, sources=None, cancel=None, progress=None):
        root = Path(root)
        calls.append(root)
        root.mkdir()
        (root / "native.log").write_text("retained native fixture log")
        if progress:
            progress("snappyHexMesh")
        if control.fail:
            raise RuntimeError("fixture mesh stage failed")
        write_json(root / "plan.json", plan.model_dump(mode="json"))
        write_json(root / "runtime.json", {"identities": {"mesh": control.runtime}})
        (root / "geometry.stp").write_text("fixture geometry")
        stl = root / "case/constant/triSurface/wing.stl"
        stl.parent.mkdir(parents=True)
        stl.write_text("fixture tessellation")
        write_json(root / "report.json", copy.deepcopy(report))
        seal(root, "native-onera-m6-v1")
        if control.cancel_after:
            cancel.set()
        return copy.deepcopy(report)

    def inspect(root):
        verify(Path(root), "native-onera-m6-v1")
        return read_json(Path(root) / "report.json")

    control.acquire = acquire
    monkeypatch.setattr(service, "acquire_wing", acquire)
    monkeypatch.setattr(service, "inspect_wing", inspect)
    return control


@pytest.mark.parametrize(
    "change",
    [
        {"surface_levels": []},
        {"surface_levels": [4, 4]},
        {"surface_levels": [3]},
        {"surface_levels": [4.0]},
        {"surface_levels": [True]},
        {"layer_shrinkers": ["automatic"]},
        {"layer_shrinkers": ["medial_axis"] * 2},
        {"runtime": {"mode": "wsl", "root": "/opt/openfoam"}},
        {"stage_timeout_seconds": 14401},
    ],
)
def test_bounded_plan_rejects_ambiguous_or_unsupported_cases(plan, change):
    with pytest.raises(ValueError):
        service.WingStudyPlan.model_validate(plan.model_dump() | change)


def test_prepare_freezes_six_case_matrix_without_native_work(tmp_path, plan, backend):
    plan.surface_levels = [4, 5, 6]
    result = service.prepare_wing_study(plan, tmp_path / "study")
    assert result["status"] == "pending" and result["total_cases"] == 6
    assert not backend.calls
    assert len({r["name"] for r in result["cases"]}) == 6
    assert all(p.mode == "mesh" for p in plan.cases().values())


def test_advance_resume_does_not_repeat_completed_case_and_retains_gates(
    tmp_path, plan, backend
):
    root = tmp_path / "study"
    service.prepare_wing_study(plan, root)
    first = service.advance_wing_study(root)
    assert first["captured_cases"] == 1 and first["status"] == "incomplete"
    backend.report["wall"]["regions"][-1]["layer_area_fraction"] = 0.8
    last = service.advance_wing_study(root)
    assert last["status"] == "complete" and last["mesh_screening"] == "blocked"
    assert last["cases"][1]["failed_gates"] == ["layers_in_every_span_bin"]
    assert (
        last["numerical_qualification"] == "blocked"
        and last["physical_validation"] == "not_assessed"
    )
    assert service.advance_wing_study(root) == last and len(backend.calls) == 2


def test_failed_attempt_is_retained_and_explicit_retry_uses_fresh_folder(
    tmp_path, plan, backend
):
    root = tmp_path / "study"
    service.prepare_wing_study(plan, root)
    backend.fail = True
    failed = service.advance_wing_study(root, max_cases=6)
    assert len(backend.calls) == 1 and failed["cases"][0]["status"] == "failed"
    old = backend.calls[0] / "native.log"
    assert old.is_file()
    backend.fail = False
    service.retry_wing_study_case(root, failed["cases"][0]["name"])
    result = service.advance_wing_study(root, max_cases=6)
    assert result["status"] == "complete" and result["cases"][0]["attempts"] == 2
    assert old.read_text() == "retained native fixture log"
    assert len(set(backend.calls)) == 3


def test_cancel_between_cases_and_during_acquisition_preserves_attempts(
    tmp_path, plan, backend
):
    root = tmp_path / "study"
    service.prepare_wing_study(plan, root)
    cancel = threading.Event()
    backend.cancel_after = True
    result = service.advance_wing_study(root, max_cases=6, cancel=cancel)
    assert result["captured_cases"] == 1 and result["cases"][1]["status"] == "pending"
    cancel.clear()
    backend.fail = True

    def stop(stage):
        cancel.set()

    result = service.advance_wing_study(root, cancel=cancel, progress=stop)
    assert result["cases"][1]["status"] == "cancelled"
    assert (backend.calls[-1] / "native.log").exists()


def test_interrupted_writer_recovers_without_reexecution(
    tmp_path, plan, backend, monkeypatch
):
    root = tmp_path / "study"
    service.prepare_wing_study(plan, root)

    def crash(*args, **kwargs):
        raise KeyboardInterrupt()

    monkeypatch.setattr(service, "acquire_wing", crash)
    with pytest.raises(KeyboardInterrupt):
        service.advance_wing_study(root)
    recovered = service.advance_wing_study(root)
    assert recovered["cases"][0]["status"] == "interrupted"
    assert not backend.calls
    with pytest.raises(ValueError, match="finished case"):
        service.retry_wing_study_case(root, "not-a-case")
    service.retry_wing_study_case(root, recovered["cases"][0]["name"])
    monkeypatch.setattr(service, "acquire_wing", backend.acquire)
    assert service.advance_wing_study(root)["captured_cases"] == 1


def test_import_matches_recipe_copies_evidence_and_preserves_identity(
    tmp_path, plan, backend
):
    root, source = tmp_path / "study", tmp_path / "source"
    service.prepare_wing_study(plan, root)
    name, case = next(iter(plan.cases().items()))
    backend.acquire(source, case)
    result = service.import_wing_study_case(root, name, source)
    shutil.rmtree(source)
    assert service.inspect_wing_study(root) == result
    assert result["cases"][0]["status"] == "captured"
    with pytest.raises(ValueError, match="overlap"):
        service.import_wing_study_case(root, name, root)


@pytest.mark.parametrize(
    "change", ["surface_level", "mode", "wall_treatment", "stage_timeout_seconds"]
)
def test_import_rejects_wrong_case_before_creating_attempt(
    tmp_path, plan, backend, change
):
    root, source = tmp_path / "study", tmp_path / "source"
    service.prepare_wing_study(plan, root)
    name, case = next(iter(plan.cases().items()))
    changed = case.model_dump() | {
        change: {
            "surface_level": 5,
            "mode": "solve",
            "wall_treatment": "wall_function",
            "stage_timeout_seconds": 70,
        }[change]
    }
    backend.acquire(source, WingPlan.model_validate(changed))
    with pytest.raises(ValueError, match="recipe"):
        service.import_wing_study_case(root, name, source)
    assert not (root / "attempts").exists()


def test_runtime_drift_is_retained_but_not_admitted(tmp_path, plan, backend):
    root = tmp_path / "study"
    service.prepare_wing_study(plan, root)
    service.advance_wing_study(root)
    backend.runtime = "different-runtime"
    result = service.advance_wing_study(root)
    assert (
        result["cases"][1]["status"] == "failed"
        and "identity" in result["cases"][1]["error"]
    )
    assert (backend.calls[-1] / "receipt.json").is_file()
    assert result["cases"][1]["mesh"] is None


def test_historical_receipt_damage_is_not_hidden_by_retry(tmp_path, plan, backend):
    root = tmp_path / "study"
    service.prepare_wing_study(plan, root)
    result = service.advance_wing_study(root)
    service.retry_wing_study_case(root, result["cases"][0]["name"])
    service.advance_wing_study(root)
    (backend.calls[0] / "native.log").write_text("corrupted old attempt")
    with pytest.raises(ValueError, match="hash mismatch"):
        service.inspect_wing_study(root)


@pytest.mark.parametrize("change", ["plan", "state", "recipe", "orphan"])
def test_definition_and_lifecycle_drift_fail_closed(tmp_path, plan, backend, change):
    root = tmp_path / "study"
    service.prepare_wing_study(plan, root)
    if change == "plan":
        p = root / "definition/plan.json"
        write_json(p, read_json(p) | {"surface_levels": [6]})
    elif change == "recipe":
        write_json(root / "definition/recipes.json", {})
        (root / "definition/receipt.json").unlink()
        seal(root / "definition", service.DEFINITION)
    elif change == "orphan":
        (root / "attempts/rogue").mkdir(parents=True)
    else:
        p = root / "state.json"
        state = read_json(p)
        state["cases"][0]["name"] = "../escape"
        write_json(p, state)
    with pytest.raises(ValueError):
        service.advance_wing_study(root)
    assert not backend.calls


def test_snapshot_is_portable_readonly_and_csv_recomputed(tmp_path, plan, backend):
    root, export = tmp_path / "study", tmp_path / "export"
    service.prepare_wing_study(plan, root)
    backend.report["wall"]["regions"][-1]["layer_area_fraction"] = 0.87
    expected = service.advance_wing_study(root, max_cases=6)
    assert service.export_wing_study(root, export) == expected
    assert "0.99,1.0,1.0,50,0.87,0.99" in (export / "span_layers.csv").read_text()
    assert "layers_in_every_span_bin" in (export / "cases.csv").read_text()
    shutil.rmtree(root)
    relocated = tmp_path / "relocated"
    shutil.move(export, relocated)
    assert service.inspect_wing_study(relocated) == expected
    for operation in [
        lambda: service.advance_wing_study(relocated),
        lambda: service.retry_wing_study_case(relocated, expected["cases"][0]["name"]),
    ]:
        with pytest.raises(ValueError, match="read-only"):
            operation()
    assert not (relocated / ".lifecycle.lock").exists()
    (relocated / "cases.csv").write_text("forged summary")
    (relocated / "receipt.json").unlink()
    seal(relocated, service.SNAPSHOT)
    with pytest.raises(ValueError, match="does not reproduce"):
        service.inspect_wing_study(relocated)


def test_pending_and_failed_snapshot_keeps_partial_logs_without_claiming_screening(
    tmp_path, plan, backend
):
    root = tmp_path / "study"
    service.prepare_wing_study(plan, root)
    backend.fail = True
    result = service.advance_wing_study(root)
    assert service.export_wing_study(root, tmp_path / "export") == result
    assert (
        tmp_path / "export" / backend.calls[0].relative_to(root) / "native.log"
    ).is_file()
    assert all(r["mesh_screening"] == "not_assessed" for r in result["cases"])


def test_concurrent_writer_and_reader_are_refused_without_stealing_lock(
    tmp_path, plan, backend
):
    root = tmp_path / "study"
    service.prepare_wing_study(plan, root)
    with _campaign_lock(root):
        for operation in [service.advance_wing_study, service.inspect_wing_study]:
            with pytest.raises(TimeoutError):
                operation(root)
    assert not backend.calls
    assert service.advance_wing_study(root)["captured_cases"] == 1


def test_cancelled_export_and_overlap_never_overwrite_source(tmp_path, plan, backend):
    root = tmp_path / "study"
    original = service.prepare_wing_study(plan, root)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(ValueError, match="cancelled"):
        service.export_wing_study(root, tmp_path / "export", cancel=cancel)
    with pytest.raises(ValueError, match="outside"):
        service.export_wing_study(root, root / "nested")
    assert (
        service.inspect_wing_study(root) == original
        and not (tmp_path / "export").exists()
    )


def test_symlink_attempt_is_rejected(tmp_path, plan, backend):
    root = tmp_path / "study"
    service.prepare_wing_study(plan, root)
    external = tmp_path / "external"
    external.mkdir()
    try:
        (root / "attempts").symlink_to(external, target_is_directory=True)
    except OSError:
        pytest.skip("Symlink creation unavailable.")
    with pytest.raises(ValueError, match="Symlink"):
        service.advance_wing_study(root)
    assert not list(external.iterdir())


def test_cli_prepare_advance_inspect_export_and_failure_exit(tmp_path, plan, backend):
    runner = CliRunner()
    p = tmp_path / "plan.json"
    write_json(p, plan.model_dump(mode="json"))
    root = tmp_path / "study"
    assert (
        runner.invoke(
            app, ["prepare-wing-study", str(p), "--output", str(root)]
        ).exit_code
        == 0
    )
    assert (
        runner.invoke(
            app, ["advance-wing-study", str(root), "--max-cases", "0"]
        ).exit_code
        != 0
    )
    backend.fail = True
    failed = runner.invoke(app, ["advance-wing-study", str(root)])
    assert failed.exit_code == 3 and "fixture mesh stage failed" in failed.stdout
    result = runner.invoke(app, ["inspect-wing-study", str(root)])
    assert result.exit_code == 0 and json.loads(
        result.stdout
    ) == service.inspect_wing_study(root)
    assert (
        runner.invoke(
            app, ["export-wing-study", str(root), "--output", str(tmp_path / "export")]
        ).exit_code
        == 0
    )


def test_desktop_prepare_import_selection_retry_and_export(
    tmp_path, plan, backend, monkeypatch
):
    import tkinter as tk

    from whisper.workbench import wing_study_ui as ui

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Desktop display required for wing study workspace.")
    try:
        outputs = iter([str(tmp_path / "study"), str(tmp_path / "export")])
        owner = SimpleNamespace(
            closed=False,
            running=False,
            cancel=threading.Event(),
            events=queue.Queue(),
            task_id=0,
            message=tk.StringVar(master=root),
            output=lambda _: next(outputs),
            task=lambda work, callback=None: callback(work()) if callback else work(),
        )
        pane = ui.WingStudyPane(root, owner)
        pane.pack(fill="both", expand=True)
        pane.runtime.set("/opt/openfoam")
        pane.prepare()
        assert len(pane.table.get_children()) == 2 and not backend.calls
        name, case = next(iter(plan.cases().items()))
        source = tmp_path / "source"
        backend.acquire(source, case)
        pane.table.selection_set(name)
        monkeypatch.setattr(ui.filedialog, "askdirectory", lambda **kw: str(source))
        pane.import_case()
        pane.table.selection_set(name)
        pane.selected()
        assert "[0.99, 1.0]" in pane.summary.get()
        pane.export()
        assert (tmp_path / "export/cases.csv").exists()
        pane.retry()
        assert pane.report["cases"][0]["status"] == "pending"
        pane.show(tmp_path / "export", service.inspect_wing_study(tmp_path / "export"))
        pane.advance()
        assert "read-only" in owner.message.get()
        owner.running = True
        pane.prepare()  # no dialog or background work while owner is busy
        root.update()
    finally:
        root.destroy()


def test_installed_wing_study_import_and_portable_replay(tmp_path):
    source = os.environ.get("WHISPER_WING_REPLAY")
    if not source:
        pytest.skip("Set WHISPER_WING_REPLAY to an actual native mesh capture.")
    case = WingPlan.model_validate(read_json(Path(source) / "plan.json"))
    if case.mode != "mesh" or case.iterations != 1000:
        pytest.skip(
            "Study import acceptance needs the mesh-only default iteration recipe."
        )
    plan = service.WingStudyPlan(
        runtime=case.runtime,
        surface_levels=[case.surface_level],
        layer_shrinkers=[case.layer_shrinker],
        wall_treatment=case.wall_treatment,
        stage_timeout_seconds=case.stage_timeout_seconds,
    )
    root = tmp_path / "study"
    service.prepare_wing_study(plan, root)
    imported = service.import_wing_study_case(root, next(iter(plan.cases())), source)
    assert imported["cases"][0]["status"] == "captured"
    service.export_wing_study(root, tmp_path / "export")
    shutil.rmtree(root)
    assert service.inspect_wing_study(tmp_path / "export") == imported


def test_captured_native_failure_stops_batch_and_returns_cli_failure(
    tmp_path, plan, backend
):
    root = tmp_path / "study"
    service.prepare_wing_study(plan, root)
    backend.report["execution"] = "incomplete"
    backend.report["stages"][-1]["status"] = "failed"
    backend.report["stages"][-1]["return_code"] = 1
    result = CliRunner().invoke(
        app, ["advance-wing-study", str(root), "--max-cases", "6"]
    )
    assert result.exit_code == 3
    report = service.inspect_wing_study(root)
    assert len(backend.calls) == 1
    assert report["cases"][0]["status"] == "captured"
    assert report["cases"][0]["execution"] == "incomplete"
    assert report["cases"][1]["status"] == "pending"


def test_recovery_is_backend_free_and_required_before_import(
    tmp_path, plan, backend, monkeypatch
):
    root, source = tmp_path / "study", tmp_path / "source"
    service.prepare_wing_study(plan, root)
    name, case = list(plan.cases().items())[1]
    backend.acquire(source, case)
    state = read_json(root / "state.json")
    state["cases"][0]["queued"] = False
    state["cases"][0]["attempts"] = [
        {"status": "running", "origin": "native", "receipt_sha256": None, "error": None}
    ]
    write_json(root / "state.json", state)
    with pytest.raises(ValueError, match="Recover"):
        service.import_wing_study_case(root, name, source)
    recovered = CliRunner().invoke(app, ["recover-wing-study", str(root)])
    assert recovered.exit_code == 0
    assert len(backend.calls) == 1
    assert (
        service.import_wing_study_case(root, name, source)["cases"][0]["status"]
        == "interrupted"
    )


def test_recipe_implementation_changes_block_old_study(
    tmp_path, plan, backend, monkeypatch
):
    root = tmp_path / "study"
    service.prepare_wing_study(plan, root)
    monkeypatch.setattr(
        service, "case_files", lambda *args: {"system/newRecipe": "changed"}
    )
    with pytest.raises(ValueError, match="implementation"):
        service.advance_wing_study(root)
    assert not backend.calls


def test_changed_surface_geometry_is_not_admitted_into_study(tmp_path, plan, backend):
    root, source = tmp_path / "study", tmp_path / "source"
    service.prepare_wing_study(plan, root)
    service.advance_wing_study(root)
    name, case = list(plan.cases().items())[1]
    backend.acquire(source, case)
    (source / "case/constant/triSurface/wing.stl").write_text("different surface")
    (source / "receipt.json").unlink()
    seal(source, "native-onera-m6-v1")
    report = service.import_wing_study_case(root, name, source)
    assert (
        report["cases"][1]["status"] == "failed"
        and "identity" in report["cases"][1]["error"]
    )


def test_pending_state_still_exposes_prior_attempt_history(tmp_path, plan, backend):
    root = tmp_path / "study"
    service.prepare_wing_study(plan, root)
    report = service.advance_wing_study(root)
    queued = service.retry_wing_study_case(root, report["cases"][0]["name"])
    row = queued["cases"][0]
    assert row["status"] == "pending" and row["latest_attempt_status"] == "captured"
    assert (
        row["history"][0]["receipt_sha256"] and row["history"][0]["origin"] == "native"
    )
    assert (root / row["latest_attempt"] / "capture").is_dir()


def test_busy_desktop_does_not_change_selected_study(tmp_path, monkeypatch):
    from whisper.workbench.wing_study_ui import WingStudyPane

    owner = SimpleNamespace(closed=False, running=True)
    pane = SimpleNamespace(owner=owner)
    pane.available = lambda **kw: WingStudyPane.available(pane, **kw)
    monkeypatch.setattr(
        "tkinter.filedialog.askdirectory", lambda **kw: pytest.fail("busy dialog")
    )
    for method in (
        WingStudyPane.prepare,
        WingStudyPane.open,
        WingStudyPane.refresh,
        WingStudyPane.import_case,
        WingStudyPane.retry,
        WingStudyPane.recover,
        WingStudyPane.export,
        WingStudyPane.advance,
    ):
        method(pane)
