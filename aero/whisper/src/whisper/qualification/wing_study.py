"""Persistent, bounded M6 mesh investigations; acquisition is not qualification."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import shutil
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator

from whisper.execution_campaign import _campaign_lock
from whisper.models import Sha256, StrictModel
from whisper.service import write_json
from whisper.slipstream.models import FoamRuntime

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
from .native_wing import WingPlan, acquire_wing, inspect_wing
from .wing_case import STEP_SHA256, case_files
from .wing_mesh_study import mesh_summary

KIND = "native-wing-study-v1"
SNAPSHOT = "native-wing-study-snapshot-v1"
DEFINITION = "native-wing-study-definition-v1"
Level = Annotated[int, Field(strict=True, ge=4, le=6)]
Shrinker = Literal["medial_axis", "displacement_laplacian"]


class WingStudyPlan(StrictModel):
    format: Literal["whisper-wing-mesh-study"] = "whisper-wing-mesh-study"
    schema_version: Literal["1.0"] = "1.0"
    runtime: FoamRuntime
    surface_levels: list[Level] = Field(
        default_factory=lambda: [4], min_length=1, max_length=3
    )
    layer_shrinkers: list[Shrinker] = Field(
        default_factory=lambda: ["medial_axis", "displacement_laplacian"],
        min_length=1,
        max_length=2,
    )
    wall_treatment: Literal["wall_resolved", "wall_function"] = "wall_resolved"
    stage_timeout_seconds: int = Field(default=3600, strict=True, ge=1, le=14400)

    @model_validator(mode="after")
    def bounded_matrix(self):
        if self.runtime.mode != "native":
            raise ValueError(
                "Wing acquisition runs inside Linux/WSL with a native runtime."
            )
        if len(set(self.surface_levels)) != len(self.surface_levels) or len(
            set(self.layer_shrinkers)
        ) != len(self.layer_shrinkers):
            raise ValueError("Study levels and shrinkers must be unique.")
        return self

    def cases(self):
        return {
            f"level-{level}-{shrinker.replace('_', '-')}": WingPlan(
                runtime=self.runtime,
                mode="mesh",
                surface_level=level,
                layer_shrinker=shrinker,
                wall_treatment=self.wall_treatment,
                stage_timeout_seconds=self.stage_timeout_seconds,
            )
            for level in self.surface_levels
            for shrinker in self.layer_shrinkers
        }


class Attempt(StrictModel):
    status: Literal["running", "captured", "failed", "cancelled", "interrupted"]
    origin: Literal["native", "import"]
    receipt_sha256: Sha256 | None = None
    error: str | None = Field(default=None, max_length=8192)


class CaseState(StrictModel):
    name: str
    queued: bool = Field(default=True, strict=True)
    attempts: list[Attempt] = Field(default_factory=list, max_length=32)


class StudyState(StrictModel):
    kind: Literal["native-wing-study-v1"] = KIND
    definition_sha256: Sha256
    cases: list[CaseState] = Field(min_length=1, max_length=6)


def _attempt_path(root, name, index):
    return local(root, f"attempts/{name}/attempt-{index:03d}")


def _save(root, state):
    write_json(local(root, "state.json"), state.model_dump(mode="json"))


def _recipes(plan):
    return {
        name: hashlib.sha256(
            json.dumps(
                {
                    "geometry_sha256": STEP_SHA256,
                    "files": case_files(
                        case.iterations,
                        case.surface_level,
                        case.wall_treatment,
                        case.layer_shrinker,
                    ),
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        for name, case in plan.cases().items()
    }


def prepare_wing_study(plan, output):
    plan = WingStudyPlan.model_validate(plan)
    target = Path(output).absolute()
    root = fresh(local(target.parent, target.name))
    (root / "definition").mkdir()
    write_json(root / "definition/plan.json", plan.model_dump(mode="json"))
    write_json(root / "definition/recipes.json", _recipes(plan))
    seal(root / "definition", DEFINITION)
    state = StudyState(
        definition_sha256=digest(root / "definition/receipt.json"),
        cases=[CaseState(name=name) for name in plan.cases()],
    )
    _save(root, state)
    return inspect_wing_study(root)


def _capture(root, case, index, expected):
    path = _attempt_path(root, case.name, index) / "capture"
    report = inspect_wing(path)
    if WingPlan.model_validate(read_json(path / "plan.json")) != expected:
        raise ValueError(
            "Captured wing recipe differs from the frozen study case: " + case.name
        )
    if digest(path / "receipt.json") != case.attempts[index - 1].receipt_sha256:
        raise ValueError("Captured wing receipt changed: " + case.name)
    identity = {
        "runtime": read_json(path / "runtime.json")["identities"],
        "geometry": digest(path / "geometry.stp"),
    }
    stl = path / "case/constant/triSurface/wing.stl"
    if stl.is_file():
        identity["surface"] = digest(stl)
    return report, identity


def _read(root):
    verify(local(root, "definition"), DEFINITION)
    state = StudyState.model_validate(read_json(local(root, "state.json")))
    if digest(root / "definition/receipt.json") != state.definition_sha256:
        raise ValueError("Study definition changed after preparation.")
    plan = WingStudyPlan.model_validate(read_json(root / "definition/plan.json"))
    expected = plan.cases()
    if read_json(root / "definition/recipes.json") != _recipes(plan):
        raise ValueError("Native recipe implementation differs from the frozen study.")
    if [c.name for c in state.cases] != list(expected):
        raise ValueError("Study case identity or order changed.")
    # Every historical admitted attempt remains evidence, including after a retry.
    identities, reports, running = {}, {}, 0
    for case in state.cases:
        if case.queued and case.attempts and case.attempts[-1].status == "running":
            raise ValueError("A running attempt cannot be queued.")
        if not case.queued and not case.attempts:
            raise ValueError("Unattempted case must remain queued.")
        folder = local(root, "attempts/" + case.name)
        allowed = {f"attempt-{i:03d}" for i in range(1, len(case.attempts) + 1)}
        if folder.exists() and {p.name for p in folder.iterdir()} - allowed:
            raise ValueError(
                "Unrecorded attempt in study; preserve it for investigation."
            )
        for index, attempt in enumerate(case.attempts, 1):
            _attempt_path(
                root, case.name, index
            )  # validate even unadmitted attempt paths
            if attempt.status == "running":
                running += 1
                if index != len(case.attempts):
                    raise ValueError("Only the latest attempt can be running.")
            if attempt.status == "captured":
                if not attempt.receipt_sha256 or attempt.error is not None:
                    raise ValueError("Invalid captured attempt receipt/error.")
                report, identity = _capture(root, case, index, expected[case.name])
                for key, value in identity.items():
                    if key in identities and identities[key] != value:
                        raise ValueError(
                            "Study changed native runtime or geometry identity: " + key
                        )
                    identities[key] = value
                reports[(case.name, index)] = report
            elif attempt.receipt_sha256 is not None or (
                attempt.status != "running" and not attempt.error
            ):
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
        native = reports.get((case.name, index))
        mesh = mesh_summary(native) if native else None
        expected = plan.cases()[case.name]
        rows.append(
            {
                "name": case.name,
                "surface_level": expected.surface_level,
                "layer_shrinker": expected.layer_shrinker,
                "status": "pending" if case.queued else latest.status,
                "attempts": index,
                "latest_attempt": f"attempts/{case.name}/attempt-{index:03d}"
                if index
                else None,
                "history": [
                    dict(number=i, **a.model_dump(mode="json"))
                    for i, a in enumerate(case.attempts, 1)
                ],
                "latest_attempt_status": latest.status if latest else None,
                "capture": f"attempts/{case.name}/attempt-{index:03d}/capture"
                if native
                else None,
                "error": latest.error if latest else None,
                "execution": native["execution"] if native else "not_acquired",
                "mesh_screening": mesh["mesh_screening"] if mesh else "not_assessed",
                "failed_gates": [k for k, v in mesh["gates"].items() if not v]
                if mesh
                else [],
                "mesh": mesh,
                "stage_seconds": sum(s.get("seconds", 0) for s in native["stages"])
                if native
                else None,
            }
        )
    complete = all(row["status"] == "captured" for row in rows)
    return {
        "kind": KIND,
        "status": "complete"
        if complete
        else "pending"
        if all(row["status"] == "pending" for row in rows)
        else "incomplete",
        "cases": rows,
        "captured_cases": sum(r["status"] == "captured" for r in rows),
        "total_cases": len(rows),
        "definition_sha256": state.definition_sha256,
        "mesh_screening": "passed"
        if complete and all(r["mesh_screening"] == "passed" for r in rows)
        else "blocked",
        "numerical_qualification": "blocked",
        "physical_validation": "not_assessed",
        "grid_study": "not_assessed; local surface refinement is not a uniform grid family",
        "scope": "Mesh investigation only. No flow, y+, Cp, domain study, GCI or automatic winning case.",
    }


def _writable(root):
    root = Path(root).absolute()
    local(root, "state.json")
    if (root / "receipt.json").exists():
        raise ValueError(
            "Exported study snapshots are read-only. Resume the working study."
        )
    if not (root / "state.json").is_file():
        raise ValueError("Study state is missing.")
    return root


def inspect_wing_study(root):
    root = Path(root).absolute()
    if local(root, "receipt.json").exists():
        verify(root, SNAPSHOT)
        report = _report(root)
        if report != read_json(root / "report.json") or any(
            (root / name).read_bytes() != content.encode("utf-8")
            for name, content in _csv_files(report).items()
        ):
            raise ValueError(
                "Exported study report or CSV does not reproduce from evidence."
            )
        return report
    # Readers never inspect a half-published writer checkpoint.
    local(root, "state.json")
    if not root.is_dir():
        raise ValueError("Study folder is missing.")
    with _campaign_lock(root, timeout_seconds=0):
        return _report(root)


def export_wing_study_case(root, name, output, *, cancel=None):
    """Copy the latest captured case for flow work without mutating the study."""
    from contextlib import nullcontext
    from .wing_flow import _copy_capture, _outside

    root, target = Path(root).absolute(), Path(output).absolute()
    _outside(target, [root])
    local(root, "state.json")
    snapshot = (root / "receipt.json").exists()
    with nullcontext() if snapshot else _campaign_lock(root, timeout_seconds=0):
        report = inspect_wing_study(root) if snapshot else _report(root)
        row = next((r for r in report["cases"] if r["name"] == name), None)
        if row is None or row["status"] != "captured" or not row["capture"]:
            raise ValueError(
                "Select a latest captured case; pending retries cannot export stale evidence."
            )
        if target.exists():
            raise ValueError("Choose a fresh case export folder.")
        target.parent.mkdir(parents=True, exist_ok=True)
        _copy_capture(local(root, row["capture"]), target, cancel)
        return inspect_wing(target)


def _reserve(root, state, case, origin):
    if any(c.attempts and c.attempts[-1].status == "running" for c in state.cases):
        raise ValueError(
            "Recover the interrupted writer before starting another attempt."
        )
    if len(case.attempts) >= 32:
        raise ValueError("Study case attempt limit reached; prepare a new study.")
    case.queued = False
    case.attempts.append(Attempt(status="running", origin=origin))
    _save(root, state)
    path = _attempt_path(root, case.name, len(case.attempts))
    path.mkdir(parents=True)
    return path / "capture"


def _finish(root, state, case, work, cancel):
    attempt = case.attempts[-1]
    try:
        work()
        path = _attempt_path(root, case.name, len(case.attempts)) / "capture"
        attempt.receipt_sha256 = digest(path / "receipt.json")
        attempt.status = "captured"
        # Validate recipe, all old receipts, and shared runtime/geometry before admission.
        _save(root, state)
        _read(root)
    except Exception as exc:  # noqa: BLE001 - retain failures at the native/import boundary
        attempt.status = (
            "cancelled" if cancel is not None and cancel.is_set() else "failed"
        )
        attempt.receipt_sha256 = None
        attempt.error = (type(exc).__name__ + ": " + str(exc))[:8192]
    _save(root, state)
    return attempt.status == "captured"


def advance_wing_study(root, *, max_cases=1, sources=None, cancel=None, progress=None):
    if type(max_cases) is not int or not 1 <= max_cases <= 6:
        raise ValueError("Choose a case budget from one to six.")
    root = _writable(root)
    with _campaign_lock(root, cancel=cancel, timeout_seconds=0):
        plan, state, _ = _read(root)
        # A released OS lock plus a running checkpoint means a previous writer ended.
        interrupted = [
            c for c in state.cases if c.attempts and c.attempts[-1].status == "running"
        ]
        if interrupted:
            for case in interrupted:
                case.attempts[-1].status = "interrupted"
                case.attempts[
                    -1
                ].error = "Interrupted writer recovered. Partial files retained; explicitly retry this case."
            _save(root, state)
            return _report(root)
        for _ in range(max_cases):
            if cancel is not None and cancel.is_set():
                break
            case = next((c for c in state.cases if c.queued), None)
            if case is None:
                break
            capture = _reserve(root, state, case, "native")
            case_plan = plan.cases()[case.name]

            def run(capture=capture, case_plan=case_plan, case_name=case.name):
                acquire_wing(
                    capture,
                    case_plan,
                    sources=sources,
                    cancel=cancel,
                    progress=(lambda stage: progress(case_name + ": " + stage))
                    if progress
                    else None,
                )

            if not _finish(root, state, case, run, cancel):
                break
            if inspect_wing(capture)["execution"] != "completed":
                break
            if cancel is not None and cancel.is_set():
                break
        return _report(root)


def retry_wing_study_case(root, name):
    root = _writable(root)
    with _campaign_lock(root, timeout_seconds=0):
        _, state, _ = _read(root)
        case = next((c for c in state.cases if c.name == name), None)
        if (
            case is None
            or case.queued
            or not case.attempts
            or case.attempts[-1].status == "running"
        ):
            raise ValueError("Select a finished case for an explicit new attempt.")
        if len(case.attempts) >= 32:
            raise ValueError("Study case attempt limit reached.")
        case.queued = True
        _save(root, state)
        return _report(root)


def import_wing_study_case(root, name, source, *, cancel=None):
    root = _writable(root)
    source = Path(source).absolute()
    if source.resolve().is_relative_to(root.resolve()) or root.resolve().is_relative_to(
        source.resolve()
    ):
        raise ValueError("Study and source capture must not overlap.")
    with _campaign_lock(root, cancel=cancel, timeout_seconds=0):
        plan, state, _ = _read(root)
        case = next((c for c in state.cases if c.name == name), None)
        if case is None or not case.queued:
            raise ValueError(
                "Select a pending study case; explicitly retry a finished case first."
            )
        inspect_wing(source)
        if (
            WingPlan.model_validate(read_json(source / "plan.json"))
            != plan.cases()[name]
        ):
            raise ValueError("Imported wing recipe differs from the selected case.")
        before = verify(source)
        check_cancel(cancel)
        capture = _reserve(root, state, case, "import")

        def copy():
            shutil.copytree(
                source,
                capture,
                symlinks=True,
                copy_function=lambda a, b: copy_file(Path(a), Path(b), cancel),
            )
            if verify(source) != before or verify(capture) != before:
                raise ValueError("Wing evidence changed during import.")

        _finish(root, state, case, copy, cancel)
        return _report(root)


def _csv_files(report):
    tables = {}
    for name, headers in [
        (
            "cases.csv",
            [
                "name",
                "surface_level",
                "layer_shrinker",
                "status",
                "attempts",
                "execution",
                "mesh_screening",
                "cells",
                "maximum_nonorthogonality_deg",
                "maximum_skewness",
                "unsupported_wall_faces",
                "stage_seconds",
                "failed_gates",
            ],
        ),
        (
            "span_layers.csv",
            [
                "name",
                "surface_level",
                "layer_shrinker",
                "span_start",
                "span_end",
                "area_m2",
                "faces",
                "layer_area_fraction",
                "minimum_area_fraction",
            ],
        ),
    ]:
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=headers, lineterminator="\n")
        writer.writeheader()
        for row in report["cases"]:
            mesh = row["mesh"] or {}
            if name == "cases.csv":
                values = {k: row.get(k) for k in headers}
                values.update(
                    {
                        k: (mesh.get("mesh") or {}).get(k)
                        for k in [
                            "cells",
                            "maximum_nonorthogonality_deg",
                            "maximum_skewness",
                        ]
                    }
                )
                values["unsupported_wall_faces"] = mesh.get("unsupported_wall_faces")
                values["failed_gates"] = ";".join(row["failed_gates"])
                writer.writerow(values)
            else:
                for region in mesh.get("regions", []):
                    writer.writerow(
                        {
                            "name": row["name"],
                            "surface_level": row["surface_level"],
                            "layer_shrinker": row["layer_shrinker"],
                            "span_start": region["span_bounds"][0],
                            "span_end": region["span_bounds"][1],
                            "area_m2": region["area_m2"],
                            "faces": region["faces"],
                            "layer_area_fraction": region["layer_area_fraction"],
                            "minimum_area_fraction": mesh["minimum_area_fraction"],
                        }
                    )
        tables[name] = stream.getvalue()
    return tables


def export_wing_study(root, output, *, cancel=None):
    root = _writable(root)
    target = Path(output).absolute()
    if target.resolve().is_relative_to(root.resolve()) or root.resolve().is_relative_to(
        target.resolve()
    ):
        raise ValueError("Export output must be outside the working study.")
    with _campaign_lock(root, cancel=cancel, timeout_seconds=0):
        report = _report(root)
        if any(r["status"] == "running" for r in report["cases"]):
            raise ValueError("Recover the interrupted writer before exporting.")
        check_cancel(cancel)
        fresh(local(target.parent, target.name))
        # Preserve failed attempts too, including unsealed native logs. The outer
        # receipt protects exported bytes; it does not admit failed native evidence.
        for name in ("definition", "attempts"):
            source = local(root, name)
            if source.exists():
                for p in source.rglob("*"):
                    if p.is_symlink():
                        raise ValueError("Symlink in study export.")
                shutil.copytree(
                    source,
                    target / name,
                    symlinks=True,
                    copy_function=lambda a, b: copy_file(Path(a), Path(b), cancel),
                )
        copy_file(local(root, "state.json"), target / "state.json", cancel)
        if _report(target) != report:
            raise ValueError("Study changed while exporting.")
        for name, content in _csv_files(report).items():
            (target / name).write_text(content, encoding="utf-8", newline="")
        write_json(target / "report.json", report)
        check_cancel(cancel)
        seal(target, SNAPSHOT)
        return inspect_wing_study(target)


def recover_wing_study(root):
    """Recover only abandoned checkpoints; never launch a backend on any platform."""
    root = _writable(root)
    with _campaign_lock(root, timeout_seconds=0):
        _, state, _ = _read(root)
        for case in state.cases:
            if case.attempts and case.attempts[-1].status == "running":
                case.attempts[-1].status = "interrupted"
                case.attempts[
                    -1
                ].error = "Interrupted writer recovered. Partial files retained; explicitly retry this case."
        _save(root, state)
        return _report(root)
