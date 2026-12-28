"""Advance a screened recovery mesh through matched budgets, grids and domain."""
import argparse
import json
from pathlib import Path
import sys

from whisper.execution_campaign import _campaign_lock
from .capture import check_cancel, local, read_json
from . import m6_recovery_run as recovery
from . import wing_flow_study as flow
from . import wing_sensitivity as sensitivity


def _study_status(study, mesh_pin):
    if study["source_receipt_sha256"] != mesh_pin:
        raise ValueError("Study is detached from its selected mesh.")
    cases = study["cases"]
    if [row["iterations"] for row in cases] != [1000, 2000]:
        raise ValueError("Unexpected iteration budgets.")
    for case in cases:
        if case["status"] == "pending":
            continue
        if (case["status"] != "captured" or case["execution"] != "completed"
                or not case["flow"] or case["flow"]["mode"] != "screened_mesh"
                or case["flow"]["mesh_screening"] != "passed"):
            return "blocked"
    if any(c["status"] == "pending" for c in cases):
        return "pending"
    if study["status"] != "complete" or study["iteration_sensitivity"] != "passed":
        return "blocked"
    return "passed"


def _describe(study):
    return [dict(iterations=c["iterations"], status=c["status"], execution=c["execution"],
                 gates=c["flow"]["native_gates"] if c["flow"] else None, error=c["error"])
            for c in study["cases"]]


def _walk(root, profile, limit, cancel, progress):
    """Count only native acquisition calls against the user budget."""
    matrix = recovery.review(root)
    if profile not in matrix["selectable"]:
        raise ValueError("First complete the recovery matrix and select a screened profile.")
    base = recovery.definition(root)[profile]
    requests = sensitivity.requests(base)
    folder = local(root, "flow/" + profile)
    plan = flow.WingFlowStudyPlan(iterations=[1000, 2000], diagnostic=False)
    result = dict(status="pending", profile=profile, acquired=0, next_action=None, cases={},
                  sensitivity=None, numerical_qualification="blocked", physical_validation="not_assessed")

    for name in sensitivity.PROFILES:
        check_cancel(cancel)
        step = result["cases"][name] = {}
        if name == "baseline":
            source = local(root, "meshes/" + profile)
            mesh = matrix["meshes"][profile]
        else:
            source = local(folder, "meshes/" + name)
            if not source.exists():
                if result["acquired"] == limit:
                    result["next_action"] = "mesh " + name
                    return result
                recovery.acquire_wing(source, requests[name], sources=local(root, "definition/sources"),
                                      cancel=cancel, progress=progress)
                result["acquired"] += 1
            controls, mesh = recovery.inspect_mesh_capture(source, requests[name])
            recovery.match_controls(matrix["controls"], controls)
        step["mesh"] = mesh
        if mesh["status"] != "eligible":
            result.update(status="blocked", next_action="review mesh " + name)
            return result
        pin = mesh["receipt_sha256"]
        work = local(folder, "studies/" + name)
        snapshot = local(folder, "snapshots/" + name)
        if not work.exists():
            if snapshot.exists():
                raise ValueError("Missing working study for a saved snapshot.")
            if result["acquired"] == limit:
                result["next_action"] = "solve " + name + " 1000"
                return result
            flow.prepare_wing_flow_study(source, plan, work, cancel=cancel)
        if flow.WingFlowStudyPlan.model_validate(read_json(local(work, "definition/plan.json"))) != plan:
            raise ValueError("The flow study must use the fixed non-diagnostic plan.")
        study = flow.inspect_wing_flow_study(work)
        status = _study_status(study, pin)
        while status == "pending" and result["acquired"] < limit:
            check_cancel(cancel)
            if snapshot.exists():
                raise ValueError("Study changed after export. Preserve the sealed snapshot.")
            study = flow.advance_wing_flow_study(work, max_cases=1, cancel=cancel, progress=progress)
            result["acquired"] += 1
            status = _study_status(study, pin)
        step.update(status=status, budgets=_describe(study),
                    iteration_sensitivity=study["iteration_sensitivity"])
        if status == "pending":
            budget = next(c["iterations"] for c in study["cases"] if c["status"] == "pending")
            result["next_action"] = f"solve {name} {budget}"
            return result
        if status == "blocked":
            result.update(status="blocked", next_action="review flow " + name)
            return result
        if not snapshot.exists():
            if not limit:
                result["next_action"] = "export " + name
                return result
            flow.export_wing_flow_study(work, snapshot, cancel=cancel)
        if flow.inspect_wing_flow_study(snapshot) != study:
            raise ValueError("Working study differs from its sealed snapshot.")
    result.update(status="compared", sensitivity=sensitivity.compare(folder / "snapshots"))
    return result


def run(root, profile, *, limit=0, cancel=None, progress=None):
    if type(limit) is not int or not 0 <= limit <= 11:
        raise ValueError("Choose from zero to eleven native acquisitions.")
    root = Path(root).absolute()
    if not limit:
        return _walk(root, profile, 0, cancel, progress)
    recovery.native_only(root)
    recovery.definition(root)
    with _campaign_lock(root, cancel=cancel, timeout_seconds=0):
        return _walk(root, profile, limit, cancel, progress)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("profile", choices=tuple(recovery.plans(recovery.baseline())))
    parser.add_argument("--limit", type=int, default=0, help="Maximum new meshes and solves. Zero for review.")
    args = parser.parse_args()
    try:
        report = run(args.workspace, args.profile, limit=args.limit,
                     progress=lambda msg: print(msg, file=sys.stderr, flush=True))
        print(json.dumps(report, indent=2, allow_nan=False))
        return 2 if report["status"] == "blocked" else 0
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
