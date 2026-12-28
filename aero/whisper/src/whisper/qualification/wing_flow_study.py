"""Persistent exact-mesh iteration campaigns; no automatic retry or qualification."""
from __future__ import annotations

import csv
import io
import shutil
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator

from whisper.execution_campaign import _campaign_lock
from whisper.models import Sha256, StrictModel
from whisper.service import write_json
from .capture import check_cancel, copy_file, digest, fresh, local, read_json, seal, verify
from .wing_flow import (
    WingFlowPlan, _comparison, _copy_capture, _flow_summary, _outside, _source,
    inspect_wing_flow, run_wing_flow,
)

KIND = "native-wing-flow-study-v1"
SNAPSHOT = "native-wing-flow-study-snapshot-v1"
DEFINITION = "native-wing-flow-study-definition-v1"
Budget = Annotated[int, Field(strict=True, ge=40, le=10000)]


class WingFlowStudyPlan(StrictModel):
    format: Literal["whisper-wing-flow-study"] = "whisper-wing-flow-study"
    schema_version: Literal["1.0"] = "1.0"
    iterations: list[Budget] = Field(default_factory=lambda: [1000, 2000], min_length=2, max_length=8)
    stage_timeout_seconds: int = Field(default=3600, strict=True, ge=1, le=14400)
    diagnostic: bool = Field(default=False, strict=True)

    @model_validator(mode="after")
    def ordered_budgets(self):
        if self.iterations != sorted(set(self.iterations)):
            raise ValueError("Iteration budgets must be distinct and strictly increasing.")
        return self

    def cases(self):
        return {f"iterations-{n}": WingFlowPlan(iterations=n,
                stage_timeout_seconds=self.stage_timeout_seconds, diagnostic=self.diagnostic)
                for n in self.iterations}


class Attempt(StrictModel):
    status: Literal["running", "captured", "failed", "cancelled", "interrupted"]
    origin: Literal["native", "import", "cancel"]
    receipt_sha256: Sha256 | None = None
    error: str | None = Field(default=None, max_length=8192)


class CaseState(StrictModel):
    name: str
    queued: bool = Field(default=True, strict=True)
    attempts: list[Attempt] = Field(default_factory=list, max_length=32)


class StudyState(StrictModel):
    kind: Literal["native-wing-flow-study-v1"] = KIND
    definition_sha256: Sha256
    cases: list[CaseState] = Field(min_length=2, max_length=8)


def _path(root, name, index):
    return local(root, f"attempts/{name}/attempt-{index:03d}")


def _save(root, state):
    write_json(local(root, "state.json"), state.model_dump(mode="json"))


def prepare_wing_flow_study(source, plan, output, *, cancel=None):
    """Freeze one admitted mesh and explicit budgets without invoking any solver."""
    plan = WingFlowStudyPlan.model_validate(plan)
    source, target = Path(source).absolute(), Path(output).absolute()
    _outside(target, [source])
    _source(source, next(iter(plan.cases().values())))
    check_cancel(cancel)
    before = digest(source / "receipt.json")
    root = fresh(target)
    (root / "definition").mkdir()
    _copy_capture(source, root / "definition/source", cancel)
    if digest(root / "definition/source/receipt.json") != before:
        raise ValueError("Source changed during study preparation.")
    write_json(root / "definition/plan.json", plan.model_dump(mode="json"))
    seal(root / "definition", DEFINITION)
    _save(root, StudyState(definition_sha256=digest(root / "definition/receipt.json"),
                          cases=[CaseState(name=n) for n in plan.cases()]))
    return inspect_wing_flow_study(root)


def _admit(path, request, source_hash):
    report = inspect_wing_flow(path)
    if WingFlowPlan.model_validate(read_json(path / "request.json")) != request:
        raise ValueError("Flow request differs from the frozen study case.")
    if report["source_receipt_sha256"] != source_hash:
        raise ValueError("Flow source differs from the exact frozen mesh capture.")
    return report


def _read(root):
    verify(local(root, "definition"), DEFINITION)
    state = StudyState.model_validate(read_json(local(root, "state.json")))
    if digest(root / "definition/receipt.json") != state.definition_sha256:
        raise ValueError("Study definition changed after preparation.")
    plan = WingFlowStudyPlan.model_validate(read_json(root / "definition/plan.json"))
    expected = plan.cases()
    _source(root / "definition/source", next(iter(expected.values())))
    source_hash = digest(root / "definition/source/receipt.json")
    if [c.name for c in state.cases] != list(expected):
        raise ValueError("Study case identity or order changed.")
    reports, running = {}, 0
    for case in state.cases:
        if case.queued and case.attempts and case.attempts[-1].status == "running":
            raise ValueError("A running attempt cannot be queued.")
        if not case.queued and not case.attempts:
            raise ValueError("Unattempted case must remain queued.")
        folder = local(root, "attempts/" + case.name)
        allowed = {f"attempt-{i:03d}" for i in range(1, len(case.attempts) + 1)}
        if folder.exists() and {p.name for p in folder.iterdir()} - allowed:
            raise ValueError("Study attempt inventory differs from state.")
        for index, attempt in enumerate(case.attempts, 1):
            path = _path(root, case.name, index)
            if path.exists() and not path.is_dir():
                raise ValueError("Study attempt path is not a directory.")
            if attempt.status == "running":
                running += 1
                if index != len(case.attempts) or attempt.error is not None:
                    raise ValueError("Only the latest error-free attempt can be running.")
            if attempt.origin == "cancel" and attempt.status != "cancelled":
                raise ValueError("Invalid pending cancellation state.")
            if attempt.status == "captured":
                if not path.is_dir():
                    raise ValueError("Recorded captured attempt folder is missing.")
                if not attempt.receipt_sha256 or attempt.error is not None:
                    raise ValueError("Invalid captured attempt receipt/error.")
                report = _admit(path / "capture", expected[case.name], source_hash)
                if digest(path / "capture/receipt.json") != attempt.receipt_sha256:
                    raise ValueError("Historical flow receipt changed.")
                reports[(case.name, index)] = report
            elif attempt.receipt_sha256 is not None or (attempt.status != "running" and not attempt.error):
                raise ValueError("Invalid unfinished attempt state.")
    if running > 1:
        raise ValueError("Only one study attempt may run at a time.")
    attempts = local(root, "attempts")
    if attempts.exists() and {p.name for p in attempts.iterdir()} - set(expected):
        raise ValueError("Unknown case in study attempts.")
    return plan, state, reports


def _report(root):
    plan, state, reports = _read(root)
    rows = []
    for case in state.cases:
        index = len(case.attempts)
        latest = case.attempts[-1] if index else None
        # A queued retry must not participate using the previous captured result.
        flow = reports.get((case.name, index)) if not case.queued else None
        rows.append({
            "name": case.name, "iterations": plan.cases()[case.name].iterations,
            "status": "pending" if case.queued else latest.status,
            "attempts": index,
            "history": [dict(number=i, **a.model_dump(mode="json")) for i, a in enumerate(case.attempts, 1)],
            "capture": f"attempts/{case.name}/attempt-{index:03d}/capture" if flow else None,
            "execution": flow["execution"] if flow else "not_acquired",
            "error": latest.error if latest else None,
            "flow": _flow_summary(flow) if flow else None,
        })
    comparisons = []
    # Compare adjacent *planned* budgets only. Missing/failed attempts cannot be skipped.
    for a, b in zip(rows, rows[1:]):
        if a["capture"] and b["capture"]:
            comparisons.append(_comparison(local(root, a["capture"]), local(root, b["capture"])))
    captured = sum(r["status"] == "captured" for r in rows)
    complete = captured == len(rows)
    return {"kind": KIND, "status": "complete" if complete else "pending" if all(r["status"] == "pending" for r in rows) else "incomplete",
            "definition_sha256": state.definition_sha256,
            "source_receipt_sha256": digest(root / "definition/source/receipt.json"),
            "cases": rows, "captured_cases": captured, "total_cases": len(rows),
            "comparisons": comparisons,
            "iteration_sensitivity": "passed" if complete and len(comparisons) == len(rows)-1 and all(c["iteration_sensitivity"] == "passed" for c in comparisons) else "blocked",
            "numerical_qualification": "blocked", "physical_validation": "not_assessed",
            "scope": "Independent time-zero budgets on one exact mesh. No restart, grid/domain independence, GCI or physical qualification."}


def _writable(root):
    root = Path(root).absolute()
    local(root, "state.json")
    if (root / "receipt.json").exists():
        raise ValueError("Exported study snapshots are read-only. Resume the working study.")
    if not (root / "state.json").is_file():
        raise ValueError("Study state is missing.")
    return root


def _csv_files(report):
    tables = {}
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["case", "iterations", "status", "attempts", "execution", "solver_seconds", "cd", "cl", "cm"])
    for r in report["cases"]:
        flow = r["flow"] or {}
        means = (flow.get("history") or {}).get("tail_mean", {})
        writer.writerow([r["name"], r["iterations"], r["status"], r["attempts"], r["execution"], flow.get("solver_seconds"), *[means.get(k) for k in ("cd", "cl", "cm")]])
    tables["cases.csv"] = stream.getvalue()
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["baseline_iterations", "longer_iterations", "coefficient", "signed_change", "effective_limit", "within_limit", "iteration_sensitivity"])
    for c in report["comparisons"]:
        for r in c["coefficients"]:
            writer.writerow([c["baseline_iterations"], c["longer_iterations"], r["coefficient"], r["signed_change"], r["effective_limit"], r["within_limit"], c["iteration_sensitivity"]])
    tables["comparisons.csv"] = stream.getvalue()
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["case", "iterations", "attempt", "origin", "status", "receipt_sha256", "error"])
    for r in report["cases"]:
        for attempt in r["history"]:
            writer.writerow([r["name"], r["iterations"], attempt["number"], attempt["origin"], attempt["status"], attempt["receipt_sha256"], attempt["error"]])
    tables["history.csv"] = stream.getvalue()
    return tables


def inspect_wing_flow_study(root):
    root = Path(root).absolute()
    if local(root, "receipt.json").exists():
        verify(root, SNAPSHOT)
        report = _report(root)
        if report != read_json(root / "report.json") or any((root / n).read_bytes() != s.encode("utf-8") for n, s in _csv_files(report).items()):
            raise ValueError("Study report or CSV does not reproduce from evidence.")
        return report
    if not root.is_dir():
        raise ValueError("Study folder is missing.")
    with _campaign_lock(root, timeout_seconds=0):
        return _report(root)


def _no_running(state):
    if any(c.attempts and c.attempts[-1].status == "running" for c in state.cases):
        raise ValueError("Recover the interrupted writer before changing the study.")


def _reserve(root, state, case, origin):
    _no_running(state)
    if len(case.attempts) >= 32:
        raise ValueError("Study case attempt limit reached; prepare a new study.")
    path = _path(root, case.name, len(case.attempts)+1)
    case.queued = False
    case.attempts.append(Attempt(status="running", origin=origin))
    # Publish ownership before mkdir so a hard interruption can be recovered
    # even when no files were created. Captured attempts always require a receipt.
    _save(root, state)
    path.mkdir(parents=True)
    return path / "capture"


def _finish(root, state, case, work, cancel):
    attempt = case.attempts[-1]
    try:
        work()
        path = _path(root, case.name, len(case.attempts)) / "capture"
        attempt.receipt_sha256 = digest(path / "receipt.json")
        attempt.status = "captured"
        _save(root, state)
        _read(root)
    except Exception as exc:
        attempt.status = "cancelled" if cancel is not None and cancel.is_set() else "failed"
        attempt.receipt_sha256 = None
        attempt.error = (type(exc).__name__ + ": " + str(exc))[:8192]
    _save(root, state)
    return attempt.status == "captured"


def advance_wing_flow_study(root, *, max_cases=1, cancel=None, progress=None):
    if type(max_cases) is not int or not 1 <= max_cases <= 8:
        raise ValueError("Choose a case budget from one to eight.")
    root = _writable(root)
    with _campaign_lock(root, cancel=cancel, timeout_seconds=0):
        plan, state, _ = _read(root)
        _no_running(state)
        for _ in range(max_cases):
            if cancel is not None and cancel.is_set():
                break
            case = next((c for c in state.cases if c.queued), None)
            if case is None:
                break
            path = _reserve(root, state, case, "native")
            def run():
                run_wing_flow(root / "definition/source", path, plan.cases()[case.name], cancel=cancel,
                              progress=(lambda stage: progress(case.name + ": " + stage)) if progress else None)
            if not _finish(root, state, case, run, cancel) or inspect_wing_flow(path)["execution"] != "completed":
                break
        return _report(root)


def retry_wing_flow_study_case(root, name):
    root = _writable(root)
    with _campaign_lock(root, timeout_seconds=0):
        _, state, _ = _read(root)
        _no_running(state)
        case = next((c for c in state.cases if c.name == name), None)
        if case is None or case.queued or not case.attempts or len(case.attempts) >= 32:
            raise ValueError("Select a finished case with remaining attempt capacity.")
        case.queued = True
        _save(root, state)
        return _report(root)


def import_wing_flow_study_case(root, name, source, *, cancel=None):
    root, source = _writable(root), Path(source).absolute()
    _outside(source, [root])
    with _campaign_lock(root, cancel=cancel, timeout_seconds=0):
        plan, state, _ = _read(root)
        _no_running(state)
        case = next((c for c in state.cases if c.name == name), None)
        if case is None or not case.queued:
            raise ValueError("Select a pending case; explicitly retry a finished case first.")
        _admit(source, plan.cases()[name], digest(root / "definition/source/receipt.json"))
        check_cancel(cancel)
        path = _reserve(root, state, case, "import")
        _finish(root, state, case, lambda: _copy_capture(source, path, cancel), cancel)
        return _report(root)


def recover_wing_flow_study(root):
    """An acquired OS lock proves no live writer owns this study."""
    root = _writable(root)
    with _campaign_lock(root, timeout_seconds=0):
        _, state, _ = _read(root)
        for case in state.cases:
            if case.attempts and case.attempts[-1].status == "running":
                case.attempts[-1].status = "interrupted"
                case.attempts[-1].error = "Interrupted writer recovered; partial files retained. Explicitly retry."
        _save(root, state)
        return _report(root)


def cancel_wing_flow_study_pending(root):
    """Cancel queued budgets only; running work uses its owned cancellation event."""
    root = _writable(root)
    with _campaign_lock(root, timeout_seconds=0):
        _, state, _ = _read(root)
        _no_running(state)
        if any(c.queued and len(c.attempts) >= 32 for c in state.cases):
            raise ValueError("Study case attempt limit reached; prepare a new study.")
        for case in state.cases:
            if case.queued:
                case.queued = False
                case.attempts.append(Attempt(status="cancelled", origin="cancel",
                    error="Pending budget explicitly cancelled before execution."))
        # One atomic terminal checkpoint: no transient running cancellation exists,
        # and no directory is needed because this operation acquires no files.
        _save(root, state)
        return _report(root)


def export_wing_flow_study(root, output, *, cancel=None):
    root, target = _writable(root), Path(output).absolute()
    _outside(target, [root])
    with _campaign_lock(root, cancel=cancel, timeout_seconds=0):
        report = _report(root)
        if any(r["status"] == "running" for r in report["cases"]):
            raise ValueError("Recover the interrupted writer before exporting.")
        check_cancel(cancel)
        fresh(target)
        for name in ("definition", "attempts"):
            source = local(root, name)
            if source.exists():
                if any(p.is_symlink() for p in source.rglob("*")):
                    raise ValueError("Symlink in study export.")
                shutil.copytree(source, target / name, symlinks=True,
                                copy_function=lambda a, b: copy_file(Path(a), Path(b), cancel))
        copy_file(local(root, "state.json"), target / "state.json", cancel)
        if _report(target) != report:
            raise ValueError("Study changed while exporting.")
        write_json(target / "report.json", report)
        for name, content in _csv_files(report).items():
            (target / name).write_bytes(content.encode("utf-8"))
        check_cancel(cancel)
        seal(target, SNAPSHOT)
        return inspect_wing_flow_study(target)
