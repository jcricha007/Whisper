"""Observations from SU2 output. These never change stopping rules or evidence."""
from itertools import islice, pairwise
import math
from statistics import median

from .cfd_run_stop import native_iteration_limit


def budget_progress(rows, budget, transient=False):
    """Native SU2 indices start at zero. The fraction describes budget use only."""
    try:
        limit = int(budget)
    except (TypeError, ValueError):
        limit = 0
    unit = "physical steps" if transient else "iterations"
    if not rows:
        return None, f"Limit {limit:,} {unit}" if limit > 0 else "Waiting for history"
    count = max(0, int(rows[-1]["iteration"]) + 1)
    if limit <= 0:
        return None, f"{count:,} {unit}"
    percent = min(100, 100 * (count / limit))
    shown = ">99.9" if count < limit and percent >= 99.95 else f"{percent:.1f}"
    return percent, f"{count:,} / {limit:,} {unit}   ·   {shown}% of limit"


def residual_target(config):
    field = config.get("CONV_FIELD", "").strip("() ").upper()
    if field not in ("RMS_DENSITY", "RMS_PRESSURE"):
        return None
    try:
        target = float(config["CONV_RESIDUAL_MINVAL"])
    except (KeyError, ValueError, TypeError):
        return None
    return target if math.isfinite(target) else None


def _coefficient_stability(rows, config, key):
    """Show observed step-to-step motion without reimplementing SU2's stop decision."""
    label = f"{key.upper()} stability"
    try:
        window = int(config["CONV_CAUCHY_ELEMS"])
        tolerance = float(config["CONV_CAUCHY_EPS"])
    except (KeyError, ValueError, TypeError):
        return label
    if window < 1 or not math.isfinite(tolerance) or tolerance <= 0:
        return label
    count = min(len(rows) - 1, window)
    values = list(islice(reversed(rows), count + 1))
    if count and all(key in row for row in values):
        motion = sum(abs(a[key] - b[key]) for a, b in pairwise(values)) / count
        label += f"   mean |Δ| {motion:.3g} over {count:,} changes"
    return f"{label}   tolerance {tolerance:g}"


def live_metrics(rows, config, *, transient=False, accuracy=False):
    """Compare adjacent windows to avoid reacting to one noisy iteration."""
    if not rows:
        return ""
    latest = rows[-1]
    field = config.get("CONV_FIELD", "").strip("() ").upper()
    metrics = []
    pressure = field == "RMS_PRESSURE" or (field != "RMS_DENSITY" and "rmsrho" not in latest)
    key, label = ("rmsp", "Pressure") if pressure else ("rmsrho", "Density")
    if pressure and "rmsp" not in latest:
        key = "rmspressure"
    if key in latest:
        value = f"{label} RMS (log10) {latest[key]:.4f}"
        target = None if accuracy else residual_target(config)
        if target is not None:
            value += f"   target < {target:g}"
        metrics.append(value)
        # A change of less than 0.02 log10 (~5%) is shown as roughly flat.
        # Across physical steps the inner residual restarts, so omit this comparison.
        if not transient:
            recent = [r[key] for r in islice(reversed(rows), 20) if key in r]
            n = len(recent) // 2
            if n >= 3:
                change = median(recent[:n]) - median(recent[n:2*n])
                trend = "Falling" if change < -.02 else "Rising" if change > .02 else "Flat"
                metrics.append(f"{trend} over {2*n} samples ({change:+.3f})")
            else:
                metrics.append("Collecting trend")
    for key in ("cl", "cd"):
        if key in latest:
            metrics.append(f"{key.upper()} {latest[key]:.6g}")
    if not accuracy and not transient and field in ("LIFT", "DRAG"):
        metrics.append(_coefficient_stability(rows, config, "cl" if field == "LIFT" else "cd"))
    return "    ·    ".join(metrics)


def capsule_outcome(directory, execution):
    """Use SU2's explicit terminal message, independent of the preview read position."""
    if execution != "completed":
        return "SU2 run " + execution.replace("_", " ") + "."
    try:
        with (directory / "stdout.log").open("rb") as stream:
            stream.seek(max(0, stream.seek(0, 2) - 65536))
            tail = stream.read(65536).decode(errors="replace").splitlines()
    except OSError:
        tail = []
    if native_iteration_limit(0, tail):
        return "Iteration limit reached. SU2 did not converge."
    if any(line.strip() == "All convergence criteria satisfied." for line in tail):
        return "SU2 reports convergence."
    return "SU2 finished. Convergence unconfirmed."
