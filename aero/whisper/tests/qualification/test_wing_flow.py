"""Manufactured native-format records test orchestration, never CFD accuracy."""

import copy
import hashlib
import json
import os
import queue
import shutil
import threading
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from whisper.execution import ProcessOutcome
from whisper.models import ExecutionStatus
from whisper.qualification import native_wing, wing_study
from whisper.qualification import wing_flow as flow
from whisper.qualification.capture import (
    capture_benchmark,
    digest,
    read_json,
    seal,
    verify,
)
from whisper.qualification.cli import app
from whisper.qualification.wing_case import case_files
from whisper.service import write_json


def reseal(root, kind):
    (root / "receipt.json").unlink()
    seal(root, kind)


@pytest.fixture
def native_fixture(tmp_path, monkeypatch, sources):
    """Use real native replay/history parsers, fake mesh field extraction/processes."""
    root = tmp_path / "mesh"
    root.mkdir()
    plan = native_wing.WingPlan(runtime={"root": "/opt/OpenFOAM/OpenFOAM-v2612"})
    write_json(root / "plan.json", plan.model_dump(mode="json"))
    runtime = {
        "runtime": plan.runtime.model_dump(mode="json"),
        "identities": {"solver": "fixture-sha"},
    }
    write_json(root / "runtime.json", runtime)
    capture_benchmark(native_wing.BENCHMARK, root / "benchmark", sources=sources)
    geometry = b"manufactured source geometry; NOT CFD evidence"
    monkeypatch.setattr(
        native_wing, "STEP_SHA256", hashlib.sha256(geometry).hexdigest()
    )
    (root / "geometry.stp").write_bytes(geometry)
    case = root / "case"
    for name, content in case_files().items():
        path = case / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode("ascii"))
    surface = case / "constant/triSurface"
    surface.mkdir()
    (surface / "wing.stl").write_text("manufactured tessellation")
    write_json(
        surface / "wing.json",
        {
            "source_sha256": native_wing.STEP_SHA256,
            "stl_sha256": digest(surface / "wing.stl"),
        },
    )
    mesh = case / "constant/polyMesh"
    mesh.mkdir()
    for name in native_wing.MESH_FILES:
        (mesh / name).write_text("manufactured mesh " + name)
    write_json(root / "mesh-identity.json", native_wing._mesh_identity(case))
    (case / "layer-coverage.txt").write_text("1.0")
    stages = []
    header = "OPENFOAM=2612 www.openfoam.com\n"
    for name, args in [
        ("geometry", []),
        ("blockMesh", ["blockMesh"]),
        ("surfaceFeatureExtract", ["surfaceFeatureExtract"]),
        ("snappyHexMesh", ["snappyHexMesh", "-overwrite"]),
        ("checkMesh", ["checkMesh"]),
        ("checkMesh.full", ["checkMesh", "-allGeometry", "-allTopology"]),
    ]:
        stages.append(
            {
                "name": name,
                "args": args,
                "status": "completed",
                "return_code": 0,
                "timed_out": False,
                "seconds": 2.0,
            }
        )
        (case / ("log." + name)).write_text(
            header
            + "cells: 1000\nTotal volume = 1\nMin volume = 0.0001\nMesh non-orthogonality Max: 30\nMax skewness = 1\nMesh OK.\nEnd\n"
        )
    write_json(root / "stages.json", stages)

    def wall(case, *, time, treatment):
        fraction = float((case / "layer-coverage.txt").read_text())
        return {
            "passed": time is not None and fraction >= 0.99,
            "coverage_complete": True,
            "native_wall_faces": 100,
            "measured_wall_faces": 100,
            "geometry_issues": [],
            "rows": [{"y_plus": 0.5 if time else None}],
            "regions": [
                {
                    "span_bounds": b,
                    "area_m2": 1.0,
                    "faces": 10,
                    "layer_area_fraction": fraction,
                    "wall_compliant_area_fraction": fraction if time else 0.0,
                }
                for b in ([0.0, 1.0], [0.0, 0.99], [0.99, 1.0])
            ],
        }

    monkeypatch.setattr(native_wing, "wall_evidence", wall)
    monkeypatch.setattr(native_wing, "boundary_flux", lambda *a: {"passed": True})
    monkeypatch.setattr(
        native_wing,
        "cp_sections",
        lambda *a: {
            "passed": True,
            "sections": [
                {
                    "eta": 0.2,
                    "side": "upper",
                    "native": [[0.0, 0.0], [1.0, 0.0]],
                    "reference": [[0.0, 0.0], [1.0, 0.0]],
                }
            ],
        },
    )
    write_json(root / "report.json", native_wing._assess(root, plan, stages))
    seal(root, native_wing.KIND)
    assert native_wing.inspect_wing(root)["execution"] == "completed"
    control = SimpleNamespace(
        root=root,
        calls=[],
        status=ExecutionStatus.COMPLETED,
        runtime=runtime,
        coefficients=(0.03, 0.3, -0.1),
        mutate=None,
    )
    monkeypatch.setattr(flow, "probe", lambda _: copy.deepcopy(control.runtime))
    monkeypatch.setattr(
        flow,
        "importlib",
        SimpleNamespace(util=SimpleNamespace(find_spec=lambda _: True)),
    )
    # Platform guard is tested separately. Do not replace global os.name on Windows.
    monkeypatch.setattr(flow, "os", SimpleNamespace(name="posix"))

    def process(**kw):
        control.calls.append(kw)
        case = kw["working_directory"]
        n = read_json(case.parent / "plan.json")["iterations"]
        lines = [header]
        for i in range(1, n + 1):
            lines.append(f"Time = {i}")
            for equation in ("Ux", "Uy", "Uz", "p", "h", "k", "omega"):
                lines.append(
                    f"Solving for {equation}, Initial residual = {1 if i == 1 else 1e-7}, Final residual = 1e-9"
                )
        lines.append("End")
        kw["stdout_path"].write_text("\n".join(lines))
        kw["stderr_path"].write_text("")
        for name, values in [
            ("forceCoeffs1", control.coefficients),
            ("netFlux", (0.0001,)),
            ("absoluteFlux", (20.0,)),
        ]:
            folder = case / "postProcessing" / name / "0"
            folder.mkdir(parents=True)
            name = (
                "coefficient.dat" if name == "forceCoeffs1" else "surfaceFieldValue.dat"
            )
            (folder / name).write_text(
                "# Time Cd Cl CmPitch\n"
                + "\n".join(
                    f"{i} " + " ".join(map(str, values)) for i in range(1, n + 1)
                )
            )
        if control.mutate:
            control.mutate(case)
        return ProcessOutcome(
            status=control.status,
            return_code=0 if control.status == ExecutionStatus.COMPLETED else 9,
            timed_out=control.status == ExecutionStatus.TIMED_OUT,
            elapsed_seconds=0.1,
        )

    monkeypatch.setattr(flow, "run_process", process)
    return control


def run_fixture(fixture, output, iterations=80, **kwargs):
    return flow.run_wing_flow(
        fixture.root, output, flow.WingFlowPlan(iterations=iterations, **kwargs)
    )


def test_saved_mesh_runs_only_solver_and_replays_after_relocation(
    native_fixture, tmp_path, monkeypatch
):
    source = verify(native_fixture.root)
    output = tmp_path / "flow"
    report = run_fixture(native_fixture, output)
    assert verify(native_fixture.root) == source
    assert len(native_fixture.calls) == 1
    assert native_fixture.calls[0]["command"][-1] == "rhoSimpleFoam"
    assert report["new_native_stages"] == ["rhoSimpleFoam"]
    assert (
        report["execution"] == "completed"
        and report["numerical_qualification"] == "blocked"
    )
    assert report["native"]["history"]["passed"]
    assert read_json(output / "run/mesh-identity.json") == read_json(
        native_fixture.root / "mesh-identity.json"
    )
    shutil.rmtree(native_fixture.root)
    moved = tmp_path / "moved"
    shutil.move(output, moved)
    monkeypatch.setattr(
        flow, "probe", lambda *_: pytest.fail("Offline replay probed runtime")
    )
    monkeypatch.setattr(
        flow,
        "run_process",
        lambda **_: pytest.fail("Offline replay executed native program"),
    )
    assert flow.inspect_wing_flow(moved) == report


@pytest.mark.parametrize(
    "status",
    [ExecutionStatus.FAILED, ExecutionStatus.CANCELLED, ExecutionStatus.TIMED_OUT],
)
def test_failed_solver_retains_sealed_failure_and_cli_nonzero(
    native_fixture, tmp_path, status
):
    native_fixture.status = status
    output = tmp_path / "failed"
    result = CliRunner().invoke(
        app, ["run-wing-flow", str(native_fixture.root), "--output", str(output)]
    )
    assert result.exit_code == 3, result.output
    report = flow.inspect_wing_flow(output)
    assert report["execution"] == "incomplete"
    assert report["native"]["stages"][-1]["status"] == status.value
    assert report["native"]["history"] is None
    assert (output / "run/case/log.rhoSimpleFoam").is_file()


def test_blocked_layers_require_explicit_diagnostic_and_remain_blocked(
    native_fixture, tmp_path
):
    source = native_fixture.root
    (source / "case/layer-coverage.txt").write_text("0.8")
    plan = native_wing.WingPlan.model_validate(read_json(source / "plan.json"))
    write_json(
        source / "report.json",
        native_wing._assess(source, plan, read_json(source / "stages.json")),
    )
    reseal(source, native_wing.KIND)
    with pytest.raises(ValueError, match="diagnostic"):
        run_fixture(native_fixture, tmp_path / "denied")
    assert not (tmp_path / "denied").exists() and not native_fixture.calls
    a, b = tmp_path / "a", tmp_path / "b"
    assert run_fixture(native_fixture, a, diagnostic=True)["mode"] == "diagnostic"
    run_fixture(native_fixture, b, 160, diagnostic=True)
    report = flow.compare_wing_flows(a, b, tmp_path / "comparison")
    assert report["gates"]["coefficient_change"]
    assert report["iteration_sensitivity"] == "blocked"


@pytest.mark.parametrize(
    "change", ["runtime", "basic_quality", "solution", "solved", "identity"]
)
def test_invalid_mesh_refused_before_launch(native_fixture, tmp_path, change):
    source = native_fixture.root
    if change == "runtime":
        native_fixture.runtime["identities"] = {"solver": "different"}
    elif change == "basic_quality":
        path = source / "case/log.checkMesh"
        path.write_text(path.read_text().replace("Mesh OK.", "Failed 1 mesh checks."))
    elif change == "solution":
        (source / "case/100").mkdir()
        (source / "case/100/p").write_text("old solution")
    elif change == "solved":
        data = read_json(source / "plan.json") | {"mode": "solve"}
        write_json(source / "plan.json", data)
    else:
        (source / "case/constant/polyMesh/points").write_text("changed")
    plan = native_wing.WingPlan.model_validate(read_json(source / "plan.json"))
    write_json(
        source / "report.json",
        native_wing._assess(source, plan, read_json(source / "stages.json")),
    )
    reseal(source, native_wing.KIND)
    with pytest.raises(ValueError):
        run_fixture(native_fixture, tmp_path / "denied", diagnostic=True)
    assert not native_fixture.calls and not (tmp_path / "denied").exists()


@pytest.mark.parametrize(
    "path",
    [
        "case/constant/polyMesh/points",
        "case/0/U",
        "case/system/fvSolution",
        "case/layer-coverage.txt",
    ],
)
def test_resealed_input_drift_is_not_admitted(native_fixture, tmp_path, path):
    output = tmp_path / "flow"
    run_fixture(native_fixture, output)
    (output / "run" / path).write_text("changed input")
    reseal(output / "run", native_wing.KIND)
    reseal(output, flow.KIND)
    with pytest.raises((ValueError, OSError)):
        flow.inspect_wing_flow(output)


def test_mesh_change_during_solve_is_retained_but_unadmitted(native_fixture, tmp_path):
    native_fixture.mutate = lambda case: (case / "constant/polyMesh/points").write_text(
        "changed mesh"
    )
    output = tmp_path / "changed"
    with pytest.raises(ValueError, match="mesh changed"):
        run_fixture(native_fixture, output)
    assert (output / "run/case/log.rhoSimpleFoam").exists()
    assert not (output / "receipt.json").exists()


def test_runtime_drift_during_solve_is_not_admitted(native_fixture, tmp_path):
    native_fixture.mutate = lambda _: native_fixture.runtime["identities"].update(
        solver="changed"
    )
    with pytest.raises(ValueError, match="runtime changed"):
        run_fixture(native_fixture, tmp_path / "changed")
    assert (tmp_path / "changed/runtime-after.json").exists()
    assert not (tmp_path / "changed/receipt.json").exists()


@pytest.mark.parametrize(
    "name", ["0/extra", "constant/fvOptions", "system/extra", "80/polyMesh/points"]
)
def test_added_inputs_and_mesh_overrides_are_rejected(native_fixture, tmp_path, name):
    output = tmp_path / "flow"
    run_fixture(native_fixture, output)
    path = output / "run/case" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("unexpected input")
    reseal(output / "run", native_wing.KIND)
    reseal(output, flow.KIND)
    with pytest.raises(ValueError, match="inventory|alternative mesh"):
        flow.inspect_wing_flow(output)


def test_comparison_known_changes_zero_baseline_and_relocated_csv(
    native_fixture, tmp_path
):
    a, b, output = tmp_path / "a", tmp_path / "b", tmp_path / "comparison"
    native_fixture.coefficients = (0.03, 0.3, 0.0)
    run_fixture(native_fixture, a)
    native_fixture.coefficients = (0.031, 0.301, 5e-7)
    run_fixture(native_fixture, b, 160)
    report = flow.compare_wing_flows(a, b, output)
    cd, cl, cm = report["coefficients"]
    assert cd["signed_change"] == pytest.approx(0.001) and not cd["within_limit"]
    assert cl["within_limit"]
    assert cm["relative_change"] is None and cm["within_limit"]
    assert report["iteration_sensitivity"] == "blocked"
    shutil.rmtree(a)
    shutil.rmtree(b)
    shutil.rmtree(native_fixture.root)
    assert flow.inspect_wing_flow_comparison(output) == report
    (output / "coefficients.csv").write_text("fabricated summary")
    reseal(output, flow.COMPARISON)
    with pytest.raises(ValueError, match="CSV"):
        flow.inspect_wing_flow_comparison(output)


def test_passing_iteration_check_does_not_qualify_wing(native_fixture, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    run_fixture(native_fixture, a)
    run_fixture(native_fixture, b, 160)
    report = flow.compare_wing_flows(a, b, tmp_path / "comparison")
    assert report["iteration_sensitivity"] == "passed"
    assert report["numerical_qualification"] == "blocked"
    assert report["physical_validation"] == "not_assessed"
    assert (
        len(json.dumps(report)) < 15000
    )  # Full native fields/history remain in the copied captures.


@pytest.mark.parametrize(
    "change", ["same_budget", "source", "diagnostic", "incomplete"]
)
def test_comparison_refuses_uncontrolled_or_incomplete_runs(
    native_fixture, tmp_path, change
):
    a, b, output = tmp_path / "a", tmp_path / "b", tmp_path / "comparison"
    run_fixture(native_fixture, a)
    if change == "source":
        (native_fixture.root / "extra-note.txt").write_text("another source receipt")
        reseal(native_fixture.root, native_wing.KIND)
    if change == "incomplete":
        native_fixture.status = ExecutionStatus.FAILED
    run_fixture(
        native_fixture,
        b,
        80 if change == "same_budget" else 160,
        diagnostic=change == "diagnostic",
    )
    if change == "incomplete":
        result = flow.compare_wing_flows(a, b, output)
        assert (
            result["coefficients"] == []
            and result["iteration_sensitivity"] == "blocked"
        )
    else:
        with pytest.raises(ValueError):
            flow.compare_wing_flows(a, b, output)
        assert not output.exists()


def test_cancel_overlap_source_corruption_and_snapshot_case_export(
    native_fixture, tmp_path
):
    stop = threading.Event()
    stop.set()
    with pytest.raises(ValueError, match="cancelled"):
        flow.run_wing_flow(native_fixture.root, tmp_path / "cancelled", {}, cancel=stop)
    with pytest.raises(ValueError, match="overlap"):
        run_fixture(native_fixture, native_fixture.root / "nested")
    assert not native_fixture.calls
    study = tmp_path / "study"
    plan = wing_study.WingStudyPlan(
        runtime={"root": "/opt/OpenFOAM/OpenFOAM-v2612"}, layer_shrinkers=["medial_axis"]
    )
    wing_study.prepare_wing_study(plan, study)
    name = next(iter(plan.cases()))
    wing_study.import_wing_study_case(study, name, native_fixture.root)
    snapshot = tmp_path / "snapshot"
    wing_study.export_wing_study(study, snapshot)
    exported = tmp_path / "exported"
    wing_study.export_wing_study_case(snapshot, name, exported)
    assert verify(exported) == verify(native_fixture.root)
    wing_study.retry_wing_study_case(study, name)
    with pytest.raises(ValueError, match="latest captured"):
        wing_study.export_wing_study_case(study, name, tmp_path / "stale")
    (native_fixture.root / "case/constant/polyMesh/points").write_text("damaged")
    with pytest.raises(ValueError, match="hash"):
        run_fixture(native_fixture, tmp_path / "damaged")


def test_flow_cli_parity(native_fixture, tmp_path):
    runner = CliRunner()
    a, b, comparison = tmp_path / "a", tmp_path / "b", tmp_path / "comparison"
    for output, budget in ((a, 80), (b, 160)):
        result = runner.invoke(
            app,
            [
                "run-wing-flow",
                str(native_fixture.root),
                "--output",
                str(output),
                "--iterations",
                str(budget),
            ],
        )
        assert result.exit_code == 0, result.output
        replay = runner.invoke(app, ["inspect-wing-flow", str(output)])
        assert replay.exit_code == 0 and result.stdout == replay.stdout
    result = runner.invoke(
        app, ["compare-wing-flows", str(a), str(b), "--output", str(comparison)]
    )
    assert result.exit_code == 0, result.output
    replay = runner.invoke(app, ["inspect-wing-flow-comparison", str(comparison)])
    assert replay.exit_code == 0 and result.stdout == replay.stdout


def test_desktop_flow_comparison_and_plots(native_fixture, tmp_path, monkeypatch):
    import tkinter as tk

    from whisper.workbench import wing_flow_ui as ui

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Desktop display required for flow workspace.")
    try:
        a, b, output = tmp_path / "a", tmp_path / "b", tmp_path / "comparison"
        ra = run_fixture(native_fixture, a)
        run_fixture(native_fixture, b, 160)
        owner = SimpleNamespace(
            closed=False,
            running=False,
            cancel=threading.Event(),
            events=queue.Queue(),
            task_id=0,
            message=tk.StringVar(master=root),
            output=lambda _: str(output),
            task=lambda work, callback=None: callback(work()) if callback else work(),
        )
        pane = ui.WingFlowPane(root, owner)
        pane.pack(fill="both", expand=True)
        assert not pane.diagnostic.get()
        pane.show(a, ra)
        assert len(pane.table.get_children()) == 3
        monkeypatch.setattr(ui.filedialog, "askdirectory", lambda **_: str(b))
        pane.compare()
        assert "iteration sensitivity passed" in pane.summary.get()
        assert "qualification blocked" in pane.summary.get()
        pane.plot()
        pane.plot_native()
        root.update()
        assert (
            len([w for w in pane.winfo_children() if isinstance(w, tk.Toplevel)]) == 2
        )
        owner.running = True
        pane.run()
        pane.open()
    finally:
        root.destroy()


def test_installed_flow_replay(tmp_path):
    source = os.environ.get("WHISPER_WING_FLOW_REPLAY")
    if not source:
        pytest.skip(
            "Set WHISPER_WING_FLOW_REPLAY to a real saved-mesh native flow capture."
        )
    expected = flow.inspect_wing_flow(source)
    moved = tmp_path / "flow"
    shutil.copytree(source, moved)
    assert flow.inspect_wing_flow(moved) == expected
