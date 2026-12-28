"""Owned flow runs on an exact saved M6 mesh, with matched-budget replay."""

import csv
import importlib.util
import io
import os
import shutil
from pathlib import Path
from typing import Literal

from pydantic import Field

from whisper.execution import run_process
from whisper.models import StrictModel
from whisper.service import write_json
from whisper.slipstream.runtime import FOAM_EXEC, probe

from .capture import (
    check_cancel,
    copy_file,
    digest,
    fresh,
    local,
    read_json,
    seal,
    verify,
)
from .native_wing import KIND as NATIVE_KIND
from .native_wing import WingPlan, _assess, _mesh_identity, inspect_wing
from .wing_case import case_files
from .wing_mesh_study import mesh_summary

KIND = "native-wing-saved-mesh-flow-v1"
COMPARISON = "native-wing-flow-comparison-v1"
RELATIVE_LIMIT = 0.005
ABSOLUTE_LIMIT = 1e-6


class WingFlowPlan(StrictModel):
    format: Literal["whisper-wing-saved-mesh-flow"] = "whisper-wing-saved-mesh-flow"
    schema_version: Literal["1.0"] = "1.0"
    iterations: int = Field(default=1000, strict=True, ge=40, le=10000)
    stage_timeout_seconds: int = Field(default=3600, strict=True, ge=1, le=14400)
    diagnostic: bool = Field(default=False, strict=True)


def _source(root, request):
    report = inspect_wing(root)
    plan = WingPlan.model_validate(read_json(root / "plan.json"))
    if plan.mode != "mesh":
        raise ValueError(
            "Select a mesh-only capture; solved fields are not fresh initial conditions."
        )
    screen = mesh_summary(report)
    if not screen["gates"]["mesh_execution"] or not screen["gates"]["mesh_quality"]:
        raise ValueError(
            "Saved mesh must complete every mesh stage and pass basic mesh quality."
        )
    if screen["mesh_screening"] != "passed" and not request.diagnostic:
        raise ValueError(
            "Mesh screening is blocked. Explicit diagnostic mode is required for investigation."
        )
    if read_json(root / "mesh-identity.json") != _mesh_identity(root / "case"):
        raise ValueError("Saved mesh identity changed.")
    # Refuse solution/restart contamination, even if someone reseals a mesh capture.
    for path in (root / "case").iterdir():
        try:
            float(path.name)
            numeric_time = path.name != "0"
        except ValueError:
            numeric_time = False
        if path.name == "postProcessing" or numeric_time:
            raise ValueError(
                "Mesh-only source contains solution output or a nonzero time directory."
            )
    return plan, screen


def _copy_capture(source, target, cancel):
    before = verify(source)
    check_cancel(cancel)
    shutil.copytree(
        source, target, copy_function=lambda a, b: copy_file(Path(a), Path(b), cancel)
    )
    if verify(source) != before or verify(target) != before:
        raise ValueError("Source evidence changed during copying.")


def _outside(target, sources):
    if any(
        target.resolve().is_relative_to(p.resolve())
        or p.resolve().is_relative_to(target.resolve())
        for p in sources
    ):
        raise ValueError("Output must not overlap any source evidence.")
    local(target.parent, target.name)


def _flow_plan(source_plan, request):
    return WingPlan.model_validate(
        source_plan.model_dump()
        | {
            "mode": "solve",
            "iterations": request.iterations,
            "stage_timeout_seconds": request.stage_timeout_seconds,
        }
    )


def run_wing_flow(source, output, request, *, cancel=None, progress=None):
    """Run only rhoSimpleFoam, from time zero, on a copied and verified mesh.

    Every invocation owns a fresh output. No meshing command or source mutation
    occurs. A process failure is sealed for replay; preflight/integrity errors
    raise and leave any partial output for diagnosis.
    """
    request = WingFlowPlan.model_validate(request)
    source, target = Path(source).absolute(), Path(output).absolute()
    _outside(target, [source])
    check_cancel(cancel)
    source_hash = digest(local(source, "receipt.json"))
    source_plan, _ = _source(source, request)
    if digest(source / "receipt.json") != source_hash:
        raise ValueError("Source changed during flow preflight.")
    if os.name == "nt" or source_plan.runtime.mode != "native":
        raise ValueError(
            "Run saved-mesh flow inside Linux/WSL; Windows can replay the evidence."
        )
    if any(c.isspace() for c in str(target)):
        raise ValueError("Choose a Linux flow path without whitespace.")
    if importlib.util.find_spec("pyvista") is None:
        raise ValueError("Install whisper-cfd[viewer] for native Cp field inspection.")
    identities = read_json(source / "runtime.json")["identities"]
    if probe(source_plan.runtime)["identities"] != identities:
        raise ValueError(
            "Installed OpenCFD runtime differs from the saved mesh runtime."
        )
    root = fresh(target)
    _copy_capture(source, root / "source", cancel)
    if digest(root / "source/receipt.json") != source_hash:
        raise ValueError("Source changed after flow preflight.")
    # The second copy is mutable solver work; both copies are independently owned.
    _copy_capture(root / "source", root / "run", cancel)
    run = root / "run"
    (run / "receipt.json").unlink()
    (run / "report.json").unlink()
    plan = _flow_plan(source_plan, request)
    write_json(root / "request.json", request.model_dump(mode="json"))
    write_json(
        root / "lineage.json",
        {"source_receipt_sha256": digest(root / "source/receipt.json")},
    )
    write_json(run / "plan.json", plan.model_dump(mode="json"))
    control = case_files(
        plan.iterations, plan.surface_level, plan.wall_treatment, plan.layer_shrinker
    )["system/controlDict"]
    (run / "case/system/controlDict").write_bytes(control.encode("ascii"))
    check_cancel(cancel)
    if progress:
        progress("rhoSimpleFoam on saved mesh")
    outcome = run_process(
        command=[
            "bash",
            "--noprofile",
            "--norc",
            "-c",
            FOAM_EXEC,
            "whisper-wing-flow",
            plan.runtime.root,
            "rhoSimpleFoam",
        ],
        working_directory=run / "case",
        stdout_path=run / "case/log.rhoSimpleFoam",
        stderr_path=run / "case/stderr.rhoSimpleFoam",
        timeout_seconds=plan.stage_timeout_seconds,
        cancel=cancel,
    )
    stages = read_json(root / "source/stages.json") + [
        {
            "name": "rhoSimpleFoam",
            "args": ["rhoSimpleFoam"],
            "status": outcome.status.value,
            "return_code": outcome.return_code,
            "timed_out": outcome.timed_out,
            "seconds": outcome.elapsed_seconds,
        }
    ]
    write_json(run / "stages.json", stages)
    after = probe(plan.runtime)
    write_json(root / "runtime-after.json", after)
    if after["identities"] != identities:
        raise ValueError(
            "OpenCFD runtime changed during saved-mesh flow; output is unadmitted."
        )
    if _mesh_identity(run / "case") != read_json(root / "source/mesh-identity.json"):
        raise ValueError("Saved mesh changed during flow; output is unadmitted.")
    write_json(run / "report.json", _assess(run, plan, stages))
    seal(run, NATIVE_KIND)
    report = _flow_report(root)
    write_json(root / "report.json", report)
    seal(root, KIND)
    return report


def _flow_report(root):
    request = WingFlowPlan.model_validate(read_json(root / "request.json"))
    source, run = root / "source", root / "run"
    plan, screen = _source(source, request)
    source_receipt = verify(source, NATIVE_KIND)
    if read_json(root / "lineage.json") != {
        "source_receipt_sha256": digest(source / "receipt.json")
    }:
        raise ValueError("Saved-mesh source lineage changed.")
    native = inspect_wing(run)
    input_prefixes = ("case/0/", "case/constant/", "case/system/")
    source_inputs = {
        p for p in source_receipt["artifacts"] if p.startswith(input_prefixes)
    }
    run_inputs = {
        p
        for p in read_json(run / "receipt.json")["artifacts"]
        if p.startswith(input_prefixes)
    }
    if source_inputs != run_inputs:
        raise ValueError("Flow changed the saved input inventory.")
    if any(
        p != run / "case/constant/polyMesh" for p in (run / "case").rglob("polyMesh")
    ):
        raise ValueError("Flow contains a time-dependent or alternative mesh.")
    if WingPlan.model_validate(read_json(run / "plan.json")) != _flow_plan(
        plan, request
    ):
        raise ValueError(
            "Flow plan changed beyond its declared iteration budget and timeout."
        )
    # All source bytes except these four records must survive unchanged, including
    # the entire mesh, initial fields, layer fields, reference data and mesh logs.
    changed = {"plan.json", "report.json", "stages.json", "case/system/controlDict"}
    for name, expected in source_receipt["artifacts"].items():
        if name not in changed and digest(local(run, name)) != expected:
            raise ValueError("Flow changed a saved-mesh input: " + name)
    stages = read_json(source / "stages.json")
    if len(native["stages"]) != len(stages) + 1 or native["stages"][:-1] != stages:
        raise ValueError(
            "Flow must reuse every original mesh stage and add exactly one solve."
        )
    after = read_json(root / "runtime-after.json")
    if (
        after["runtime"] != plan.runtime.model_dump(mode="json")
        or after["identities"] != read_json(source / "runtime.json")["identities"]
    ):
        raise ValueError("Flow runtime identity changed.")
    return {
        "kind": KIND,
        "execution": native["execution"],
        "mode": "diagnostic" if request.diagnostic else "screened_mesh",
        "source_receipt_sha256": digest(source / "receipt.json"),
        "mesh_identity": read_json(source / "mesh-identity.json"),
        "mesh_screening": screen,
        "iterations_requested": request.iterations,
        "new_native_stages": ["rhoSimpleFoam"],
        "solver_seconds": native["stages"][-1]["seconds"],
        "native": native,
        "numerical_qualification": "blocked",
        "physical_validation": "not_assessed",
        "scope": "Fresh time-zero solve on the exact saved mesh. No remeshing or restart. Grid and domain sensitivity remain unassessed.",
    }


def inspect_wing_flow(root):
    root = Path(root).absolute()
    verify(root, KIND)
    report = _flow_report(root)
    if report != read_json(root / "report.json"):
        raise ValueError("Saved-mesh flow report does not reproduce from evidence.")
    return report


def _flow_summary(report):
    """Keep the paired report bounded; full fields/histories live in its captures."""
    native = report["native"]
    history = native["history"]
    return {
        "execution": report["execution"],
        "mode": report["mode"],
        "iterations_requested": report["iterations_requested"],
        "solver_seconds": report["solver_seconds"],
        "mesh_screening": report["mesh_screening"]["mesh_screening"],
        "native_gates": native["gates"],
        "evidence_errors": native.get("evidence_errors", {}),
        "history": {k: v for k, v in history.items() if k != "rows"}
        if history
        else None,
    }


def _comparison(baseline, longer):
    reports = [inspect_wing_flow(p) for p in (baseline, longer)]
    if reports[0]["source_receipt_sha256"] != reports[1]["source_receipt_sha256"]:
        raise ValueError(
            "Iteration comparison requires the same exact saved-mesh capture."
        )
    plans = [
        WingFlowPlan.model_validate(read_json(p / "request.json"))
        for p in (baseline, longer)
    ]
    if plans[0].diagnostic != plans[1].diagnostic:
        raise ValueError("Iteration comparison requires the same diagnostic mode.")
    if plans[1].iterations <= plans[0].iterations:
        raise ValueError("The second run must have a strictly larger iteration budget.")
    histories = [r["native"]["history"] for r in reports]
    complete = all(r["execution"] == "completed" for r in reports) and all(histories)
    rows = []
    if complete:
        for quantity in ("cd", "cl", "cm"):
            a, b = (h["tail_mean"][quantity] for h in histories)
            limit = max(ABSOLUTE_LIMIT, RELATIVE_LIMIT * abs(a))
            rows.append(
                {
                    "coefficient": quantity,
                    "baseline_tail_mean": a,
                    "longer_tail_mean": b,
                    "signed_change": b - a,
                    "relative_change": abs(b - a) / abs(a) if a else None,
                    "absolute_limit": ABSOLUTE_LIMIT,
                    "relative_limit": RELATIVE_LIMIT,
                    "effective_limit": limit,
                    "within_limit": abs(b - a) <= limit,
                }
            )
    native_gates = (
        "mesh_quality",
        "extended_mesh_quality",
        "full_wall",
        "final_boundary_mass_balance",
        "flow_convergence",
        "reference_cp",
    )
    gates = {
        "both_runs_complete": bool(complete),
        "source_mesh_screening": all(
            r["mesh_screening"]["mesh_screening"] == "passed" for r in reports
        ),
        "both_native_run_gates": all(
            all(r["native"]["gates"].get(k, False) for k in native_gates)
            for r in reports
        ),
        "coefficient_change": bool(rows) and all(r["within_limit"] for r in rows),
        "screened_mode": not plans[0].diagnostic,
    }
    return {
        "kind": COMPARISON,
        "source_receipt_sha256": reports[0]["source_receipt_sha256"],
        "baseline_iterations": plans[0].iterations,
        "longer_iterations": plans[1].iterations,
        "baseline": _flow_summary(reports[0]),
        "longer": _flow_summary(reports[1]),
        "coefficients": rows,
        "gates": gates,
        "iteration_sensitivity": "passed" if all(gates.values()) else "blocked",
        "numerical_qualification": "blocked",
        "physical_validation": "not_assessed",
        "scope": "Matched time-zero runs; final 40-sample means. This comparison does not establish grid/domain independence or physical validation.",
    }


def _csv(report):
    stream = io.StringIO(newline="")
    names = [
        "coefficient",
        "baseline_tail_mean",
        "longer_tail_mean",
        "signed_change",
        "relative_change",
        "absolute_limit",
        "relative_limit",
        "effective_limit",
        "within_limit",
    ]
    writer = csv.DictWriter(stream, fieldnames=names, lineterminator="\n")
    writer.writeheader()
    writer.writerows(report["coefficients"])
    return stream.getvalue()


def compare_wing_flows(baseline, longer, output, *, cancel=None):
    sources = [Path(p).absolute() for p in (baseline, longer)]
    target = Path(output).absolute()
    _outside(target, sources)
    check_cancel(cancel)
    _comparison(*sources)
    root = fresh(target)
    for source, name in zip(sources, ("baseline", "longer")):
        _copy_capture(source, root / name, cancel)
    report = _comparison(root / "baseline", root / "longer")
    write_json(root / "report.json", report)
    (root / "coefficients.csv").write_bytes(_csv(report).encode("utf-8"))
    seal(root, COMPARISON)
    return report


def inspect_wing_flow_comparison(root):
    root = Path(root).absolute()
    verify(root, COMPARISON)
    report = _comparison(root / "baseline", root / "longer")
    if report != read_json(root / "report.json") or (
        root / "coefficients.csv"
    ).read_bytes() != _csv(report).encode("utf-8"):
        raise ValueError(
            "Flow comparison report or CSV does not reproduce from evidence."
        )
    return report
