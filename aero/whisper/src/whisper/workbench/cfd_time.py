"""Single-zone SU2 physical-time controls shared by 2D, 3D and studies."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping

TIME_DEFAULTS = {
    "TIME_DOMAIN": "NO", "TIME_MARCHING": "DUAL_TIME_STEPPING-2ND_ORDER",
    "TIME_STEP": "0.001", "MAX_TIME": "1", "TIME_ITER": "1000", "INNER_ITER": "200",
    "RESTART_ITER": "0", "WINDOW_START_ITER": "500", "WINDOW_FUNCTION": "HANN_SQUARE",
    "WINDOW_CAUCHY_CRIT": "NO", "CONV_WINDOW_FIELD": "( TAVG_LIFT, TAVG_DRAG, TAVG_MOMENT_Z )",
    "CONV_WINDOW_STARTITER": "100", "CONV_WINDOW_CAUCHY_ELEMS": "100",
    "CONV_WINDOW_CAUCHY_EPS": "1e-5",
}
TIME_CHOICES = {
    "TIME_MARCHING": ("DUAL_TIME_STEPPING-2ND_ORDER", "DUAL_TIME_STEPPING-1ST_ORDER", "TIME_STEPPING"),
    "WINDOW_FUNCTION": ("SQUARE", "HANN", "HANN_SQUARE", "BUMP"),
    "WINDOW_CAUCHY_CRIT": ("NO", "YES"),
}
TIME_LABELS = {
    "TIME_MARCHING": "Physical time method", "TIME_STEP": "Time step (s)",
    "MAX_TIME": "Maximum physical time (s)", "TIME_ITER": "Maximum physical steps",
    "INNER_ITER": "Maximum iterations within each step", "RESTART_ITER": "Resume at physical step",
    "WINDOW_START_ITER": "Start averaging at physical step", "WINDOW_FUNCTION": "Averaging window",
    "WINDOW_CAUCHY_CRIT": "Stop when averaged forces converge",
    "CONV_WINDOW_FIELD": "Averaged forces to monitor",
    "CONV_WINDOW_STARTITER": "Steps before checking averages",
    "CONV_WINDOW_CAUCHY_ELEMS": "Average convergence sample count",
    "CONV_WINDOW_CAUCHY_EPS": "Average convergence tolerance",
}


def integer(values: Mapping[str, str], key: str, minimum: int = 0) -> int:
    try:
        value = float(values[key])
        if not math.isfinite(value) or value != int(value) or value < minimum:
            raise ValueError
        return int(value)
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"{key} must be a whole number >= {minimum}.") from exc


def physical_steps(values: Mapping[str, str]) -> int:
    """SU2 stops at the earlier of TIME_ITER and the MAX_TIME boundary."""
    return min(integer(values, "TIME_ITER", 1), math.ceil(float(values["MAX_TIME"]) / float(values["TIME_STEP"]) - 1e-10))


def time_updates(inputs: Mapping[str, str]) -> dict[str, str | None]:
    values = {**TIME_DEFAULTS, **inputs}
    if values["TIME_DOMAIN"] not in {"NO", "YES"}:
        raise ValueError("Choose Steady or Transient simulation.")
    if values["TIME_DOMAIN"] == "NO":
        # INNER_ITER takes precedence over ITER even in a steady run. SU2 also
        # rejects a transient TIME_MARCHING method with TIME_DOMAIN=NO.
        return {**{key: None for key in TIME_DEFAULTS}, "TIME_DOMAIN": "NO",
                "UNST_CFL_NUMBER": None}
    for key in ("TIME_STEP", "MAX_TIME"):
        try:
            value = float(values[key])
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{key} must be finite and positive.") from exc
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive.")
    explicit = values["TIME_MARCHING"] == "TIME_STEPPING"
    for key, minimum in (("TIME_ITER", 1), ("WINDOW_START_ITER", 0)):
        integer(values, key, minimum)
    if not explicit:
        integer(values, "INNER_ITER", 1)
    for key, choices in TIME_CHOICES.items():
        if values[key] not in choices:
            raise ValueError(f"{key} must be one of {', '.join(choices)}.")
    start = integer(values, "WINDOW_START_ITER")
    restart = integer(values, "RESTART_ITER") if values.get("RESTART_SOL", "NO") == "YES" else 0
    if values.get("RESTART_SOL", "NO") == "YES" and restart < (2 if values["TIME_MARCHING"] == "DUAL_TIME_STEPPING-2ND_ORDER" else 1):
        raise ValueError("A transient restart needs earlier physical steps; second-order stepping needs two earlier snapshots.")
    end = physical_steps(values)
    if restart >= end or start < restart or start >= end - 1:
        raise ValueError("Averaging must start at or after the restart step and leave at least two steps before the physical-time limit.")
    if values["WINDOW_CAUCHY_CRIT"] == "YES":
        delay = max(integer(values, "CONV_WINDOW_STARTITER"), integer(values, "CONV_WINDOW_CAUCHY_ELEMS", 1))
        if start + delay >= end:
            raise ValueError("The physical-time limit must leave enough steps for average convergence monitoring.")
        epsilon = float(values["CONV_WINDOW_CAUCHY_EPS"])
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("Average convergence tolerance must be finite and positive.")
        fields = values["CONV_WINDOW_FIELD"].strip("() ").replace(" ", "").split(",")
        if not fields or any(field not in {"TAVG_LIFT", "TAVG_DRAG", "TAVG_MOMENT_X", "TAVG_MOMENT_Y", "TAVG_MOMENT_Z"} for field in fields):
            raise ValueError("Average convergence fields must be time-averaged lift, drag or moment coefficients.")
    if explicit and (values.get("SOLVER") == "INC_RANS" or values.get("TIME_DISCRE_FLOW") not in {"RUNGE-KUTTA_EXPLICIT", "EULER_EXPLICIT"}):
        raise ValueError("TIME_STEPPING requires an explicit compressible solver. Use dual time stepping for incompressible flow.")
    if explicit and values.get("CFL_ADAPT", "NO") == "YES":
        raise ValueError("SU2 does not support adaptive CFL with TIME_STEPPING.")
    updates = {key: values[key] for key in TIME_DEFAULTS}
    if values["WINDOW_CAUCHY_CRIT"] == "NO":
        for key in values:
            if key.startswith("CONV_WINDOW"):
                updates[key] = None
    updates.update(ITER=None, INNER_ITER="1" if explicit else values["INNER_ITER"], RESTART_ITER=str(restart),
                   UNST_CFL_NUMBER="0", WRT_RESTART_OVERWRITE="YES",
                   WRT_VOLUME_OVERWRITE="YES", WRT_SURFACE_OVERWRITE="YES")
    return updates


def validate_restart_files(config_path: Path, values: Mapping[str, str]) -> None:
    if values.get("TIME_DOMAIN", "NO") != "YES" or values.get("RESTART_SOL", "NO") != "YES":
        return
    time_updates(values)
    step = integer(values, "RESTART_ITER")
    count = 2 if values.get("TIME_MARCHING") == "DUAL_TIME_STEPPING-2ND_ORDER" else 1
    basename = Path(values.get("SOLUTION_FILENAME", "solution_flow").strip('"'))
    if basename.suffix in {".dat", ".csv"}:
        basename = basename.with_suffix("")
    if not basename.is_absolute():
        basename = config_path.parent / basename
    extension = "csv" if values.get("READ_BINARY_RESTART", "YES") == "NO" else "dat"
    for earlier in range(step - count, step):
        snapshot = basename.with_name(f"{basename.name}_{earlier:05d}.{extension}")
        if not snapshot.is_file() or snapshot.stat().st_size == 0:
            raise ValueError(f"Missing transient restart snapshot: {snapshot}. Use the matching SU2 restart basename and physical step.")
