"""Tamper-aware extraction and preliminary convergence assessment for SU2."""

from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from whisper.models import (
    AerodynamicCoefficients,
    ConvergenceCriteria,
    ExecutionRecord,
    ExecutionStatus,
    QualityGate,
    ResultPackage,
    ResultStatus,
    RunManifest,
)
from whisper.validation import sha256_file


def _key(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


ALIASES = {
    "iteration": ("inneriter", "iter", "iteration", "outeriter", "timeiter"),
    "density_residual": ("rmsrho", "rmsdensity", "densityresidual"),
    "lift": ("cl", "liftcoefficient"),
    "drag": ("cd", "dragcoefficient"),
    "pitching_moment": ("cmz", "cm", "pitchingmomentcoefficient"),
    "side_force": ("csf", "cy", "sideforcecoefficient"),
    "rolling_moment": ("cmx",),
    "yawing_moment": ("cmz",),
}


@dataclass(frozen=True)
class SU2History:
    iterations: list[float]
    density_residuals: list[float]
    lifts: list[float]
    drags: list[float]
    pitching_moments: list[float] | None
    side_forces: list[float] | None = None
    rolling_moments: list[float] | None = None
    yawing_moments: list[float] | None = None


def parse_su2_history(path: str | Path, *, dimension: int = 2) -> SU2History:
    """Parse the required solver-native columns without inferring missing values."""
    if dimension not in (2, 3):
        raise ValueError("History dimension must be 2 or 3.")
    aliases = dict(ALIASES)
    if dimension == 3:
        aliases["pitching_moment"] = ("cmy",)
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, skipinitialspace=True)
        if not reader.fieldnames:
            raise ValueError("SU2 history has no header row.")
        keys = [_key(name) for name in reader.fieldnames]
        if len(keys) != len(set(keys)):
            raise ValueError("Ambiguous duplicate SU2 history columns.")
        by_key = dict(zip(keys, reader.fieldnames))

        def resolve(logical: str, *, required: bool = True) -> str | None:
            match = next((by_key[name] for name in aliases[logical] if name in by_key), None)
            if match is None and required:
                raise ValueError(f"SU2 history is missing the required {logical} column.")
            return match

        columns = {name: resolve(name, required=name in {"iteration", "density_residual", "lift", "drag"}) for name in ALIASES}
        values: dict[str, list[float]] = {name: [] for name in ALIASES}
        for line_number, row in enumerate(reader, start=2):
            if not row or all(not str(value or "").strip() for value in row.values()):
                continue
            for logical, column in columns.items():
                if column is None:
                    continue
                try:
                    value = float(str(row[column]).strip())
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"SU2 history line {line_number} has invalid {logical}."
                    ) from exc
                if not math.isfinite(value):
                    raise ValueError(
                        f"SU2 history line {line_number} has non-finite {logical}."
                    )
                values[logical].append(value)
    if not values["iteration"]:
        raise ValueError("SU2 history contains no data rows.")
    return SU2History(
        iterations=values["iteration"],
        density_residuals=values["density_residual"],
        lifts=values["lift"],
        drags=values["drag"],
        pitching_moments=values["pitching_moment"] or None,
        side_forces=values["side_force"] or None,
        rolling_moments=values["rolling_moment"] if dimension == 3 else None,
        yawing_moments=values["yawing_moment"] if dimension == 3 else None,
    )


def _gate(name: str, passed: bool, measured: float | str | bool | None,
    criterion: str, message: str | None = None) -> QualityGate:
    return QualityGate(name=name, passed=passed, measured=measured,
        criterion=criterion, message=message)


def lift_drag_gates(history, criteria):
    """Common absolute tail checks for result packages and retained attempts."""
    tail = min(criteria.tail_window, len(history.iterations))
    gates = []
    for name, label, series, limit in (
        ("lift", "CL", history.lifts, criteria.max_lift_tail_span),
        ("drag", "CD", history.drags, criteria.max_drag_tail_span),
    ):
        span = max(series[-tail:]) - min(series[-tail:])
        gates.append(_gate(name + "_tail_stability", span <= limit,
                           span if math.isfinite(span) else None, f"last {tail} row {label} span <= {limit}"))
    return gates


def assess_su2_run(run_directory: str | Path,
    criteria: ConvergenceCriteria | None = None) -> ResultPackage:
    """Create a ResultPackage from a Whisper 004 evidence bundle."""
    root = Path(run_directory)
    criteria = criteria or ConvergenceCriteria()
    execution = ExecutionRecord.model_validate_json(
        (root / "execution.json").read_text(encoding="utf-8")
    )
    manifest = RunManifest.model_validate_json(
        (root / "manifest.json").read_text(encoding="utf-8")
    )
    from .evidence import verify_execution
    integrity = verify_execution(root)
    gates = [_gate("bundle_integrity", integrity["passed"],
        "verified" if integrity["passed"] else "; ".join(integrity["errors"]),
        "captured case, manifest, immutable inputs and recorded output hashes must agree"), _gate("execution_completed", execution.status == ExecutionStatus.COMPLETED,
        execution.status.value, "execution status must be completed")]
    warnings = [
        "Passing these gates verifies one numerical run only; it does not establish mesh independence or experimental validity."
    ]
    history_relative = "native_case/history.csv"
    expected = next((item for item in execution.output_artifacts
        if item.path == history_relative), None)
    history_path = root / history_relative
    actual_hash = sha256_file(history_path) if history_path.is_file() else None
    integrity_passed = expected is not None and actual_hash == expected.sha256
    gates.append(_gate("history_integrity", integrity_passed, actual_hash or "missing",
        "history.csv must exist and match execution artifact SHA-256"))

    history = None
    parse_error = None
    if integrity_passed:
        try:
            history = parse_su2_history(history_path, dimension=integrity["dimension"])
        except (OSError, ValueError) as exc:
            parse_error = str(exc)
    gates.append(_gate("history_parse", history is not None,
        "parsed" if history is not None else (parse_error or "unavailable"),
        "required finite SU2 iteration, density residual, CL, and CD columns"))

    coefficients = AerodynamicCoefficients()
    if history is not None:
        rows = len(history.iterations)
        residual_drop = history.density_residuals[0] - history.density_residuals[-1]
        gates.extend([
            _gate("minimum_history_rows", rows >= criteria.min_rows, float(rows),
                f"rows >= {criteria.min_rows}"),
            _gate("final_density_residual",
                history.density_residuals[-1] <= criteria.max_final_density_residual,
                history.density_residuals[-1],
                f"final log10 density residual <= {criteria.max_final_density_residual}"),
            _gate("density_residual_drop",
                residual_drop >= criteria.min_density_residual_drop, residual_drop,
                f"density residual drop >= {criteria.min_density_residual_drop} decades"),
            *lift_drag_gates(history, criteria),
        ])
        coefficients = AerodynamicCoefficients(
            lift=history.lifts[-1], drag=history.drags[-1],
            side_force=history.side_forces[-1] if history.side_forces else None,
            rolling_moment=history.rolling_moments[-1] if history.rolling_moments else None,
            yawing_moment=history.yawing_moments[-1] if history.yawing_moments else None,
            pitching_moment=(history.pitching_moments[-1]
                if history.pitching_moments else None),
        )
        if integrity["dimension"] == 3:
            gates.extend(_spatial_gates(root, execution, history_path, history, criteria))

    fatal = execution.status != ExecutionStatus.COMPLETED or not integrity_passed or history is None or not integrity["passed"]
    return ResultPackage(
        run_id=execution.run_id,
        case_id=manifest.case.case_id,
        input_sha256=execution.case_sha256 or manifest.case_sha256,
        backend=execution.backend,
        backend_version=execution.backend_version,
        adapter_version=execution.adapter_version,
        status=ResultStatus.FAILED if fatal else ResultStatus.INCOMPLETE,
        coefficients=coefficients,
        quality_gates=gates,
        artifacts={history_relative: actual_hash} if actual_hash else {},
        warnings=warnings,
        provenance={
            "manifest_id": manifest.manifest_id,
            "execution_schema_version": execution.schema_version,
            "criteria": criteria.model_dump(mode="json"),
            "assessment": "solver_integration_verification",
            "dimension": integrity["dimension"],
            "moment_convention": "CMy pitch, CMx roll, CMz yaw" if integrity["dimension"] == 3 else "CMz planar pitch",
            "bundle_integrity": integrity,
            "unassessed": ["mesh and domain independence", "mass conservation", "near-wall resolution and y+", "experimental/reference agreement"],
        },
    )


def _spatial_gates(root, execution, history_path, history, criteria):
    """Require the active steady 3D equations and every force/moment history."""
    from .adapters.su2 import read_su2_config
    config_path = root / (execution.input_snapshot_directory or execution.working_directory) / (execution.config_path or "case.cfg")
    config = read_su2_config(config_path)
    return spatial_history_gates(config, history_path, history, criteria)


def spatial_history_gates(config, history_path, history, criteria):
    """The same active-equation and coefficient gates for either evidence format."""
    from .workbench.cfd_models import residual_fields
    supported = config.get("SOLVER") in {"EULER", "RANS"} and config.get("TIME_DOMAIN", "NO") == "NO"
    gates = [_gate("assessment_scope", supported, config.get("SOLVER", "missing"),
        "native 3D assessment supports steady compressible Euler/RANS; use workbench transient assessment for unsteady runs")]
    columns = {"RMS_DENSITY": "rmsrho", "RMS_MOMENTUM-X": "rmsrhou", "RMS_MOMENTUM-Y": "rmsrhov",
        "RMS_MOMENTUM-Z": "rmsrhow", "RMS_ENERGY": "rmsrhoe", "RMS_NU_TILDE": "rmsnu",
        "RMS_TKE": "rmsk", "RMS_DISSIPATION": "rmsw", "RMS_INTERMITTENCY": "rmslm1", "RMS_RE_THETA_T": "rmslm2"}
    with history_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, skipinitialspace=True)
        rows = [{_key(k): v for k, v in row.items() if k is not None} for row in reader if any(str(v or "").strip() for v in row.values())]
    for field in residual_fields(config, ndim=3):
        value = None
        try:
            numbers = [float(row[columns[field]]) for row in rows]
            finite = bool(numbers) and all(math.isfinite(v) for v in numbers)
            if finite:
                value = numbers[-1]
        except (KeyError, TypeError, ValueError):
            finite = False
        gates.append(_gate(field.lower(), finite and value <= criteria.max_final_density_residual,
            value, f"finite active equation history; final log10 residual <= {criteria.max_final_density_residual}"))
    for name, values, limit in [("side_force", history.side_forces, criteria.max_side_force_tail_span),
        ("rolling_moment", history.rolling_moments, criteria.max_moment_tail_span),
        ("pitching_moment", history.pitching_moments, criteria.max_moment_tail_span),
        ("yawing_moment", history.yawing_moments, criteria.max_moment_tail_span)]:
        tail = values[-criteria.tail_window:] if values else []
        span = max(tail) - min(tail) if tail else None
        if span is not None and not math.isfinite(span):
            span = None
        gates.append(_gate(name + "_tail_stability", span is not None and span <= limit,
            span, f"finite native coefficient; last {criteria.tail_window} row span <= {limit}"))
    return gates


def write_su2_result(run_directory: str | Path, output: str | Path,
    criteria: ConvergenceCriteria | None = None) -> ResultPackage:
    result = assess_su2_run(run_directory, criteria)
    Path(output).write_text(json.dumps(result.model_dump(mode="json"), indent=2,
        sort_keys=True) + "\n", encoding="utf-8")
    return result

