"""Acceptance of transient averages and independent temporal refinement."""
from __future__ import annotations

import math
import numpy as np

from .cfd_time import integer, physical_steps
from .cfd_models import residual_fields
from .cfd_study import rounded_significant

RESIDUAL_COLUMNS = {
    "RMS_DENSITY": "rmsrho", "RMS_MOMENTUM-X": "rmsrhou", "RMS_MOMENTUM-Y": "rmsrhov",
    "RMS_MOMENTUM-Z": "rmsrhow", "RMS_ENERGY": "rmsrhoe", "RMS_PRESSURE": "rmsp",
    "RMS_VELOCITY-X": "rmsu", "RMS_VELOCITY-Y": "rmsv", "RMS_VELOCITY-Z": "rmsw",
    "RMS_NU_TILDE": "rmsnu", "RMS_TKE": "rmsk", "RMS_DISSIPATION": "rmsw",
    "RMS_INTERMITTENCY": "rmslm1", "RMS_RE_THETA_T": "rmslm2",
}


def missing_residuals(history, config):
    return {RESIDUAL_COLUMNS[field] for field in residual_fields(config)} - history.keys()


def assess_transient(history, required, options, config):
    """Group inner rows by physical step; instantaneous oscillation is expected."""
    residuals = [key for key in history if key.startswith("rms")]
    needed = ["timeiter", "inneriter", *residuals, *required, *("tavg" + q for q in required)]
    count = len(history.get("timeiter", []))
    if not residuals or not count or any(len(history.get(key, [])) != count for key in needed):
        return False, {}, "Missing physical-time, force-average or residual history.", {}
    groups = []
    for index, step in enumerate(history["timeiter"]):
        if not math.isfinite(step) or step != int(step) or step < 0:
            return False, {}, "Invalid physical step in history.", {}
        if not groups or step != groups[-1][0]:
            if int(step) != len(groups):
                return False, {}, "Physical steps are missing or out of order.", {}
            groups.append([int(step), index, index])
        else:
            if history["inneriter"][index] <= history["inneriter"][index - 1]:
                return False, {}, "Inner iterations are out of order.", {}
            groups[-1][2] = index
    if len(groups) != physical_steps(config):
        return False, {}, "The configured physical duration was not completed.", {}
    for step, first, last in groups:
        for key in residuals:
            initial, final = history[key][first], history[key][last]
            if not math.isfinite(initial) or not math.isfinite(final) or final > options.residual_log10:
                return False, {}, f"{key} did not converge within physical step {step}.", {}
            if initial > options.residual_log10 and initial - final < options.residual_reduction:
                return False, {}, f"{key} did not reach the required reduction within physical step {step}.", {}
    start = integer(config, "WINDOW_START_ITER")
    indices = [last for step, first, last in groups if step >= start]
    window = options.stability_window
    if len(indices) < 2 * window:
        return False, {}, "Not enough physical steps after startup for average convergence.", {}
    averages = {q: history["tavg" + q][indices[-1]] for q in required}
    statistics = {}
    for q in required:
        values = [history[q][i] for i in indices]
        prefix = [history["tavg" + q][i] for i in indices]
        if not all(math.isfinite(v) for v in [*values, *prefix]):
            return False, {}, "Nonfinite transient force history.", {}
        # Check substantial averaging durations as well as the recent tails.
        # A small change between consecutive running averages alone can hide drift.
        checkpoints = [prefix[len(prefix)//2 - 1], prefix[3*len(prefix)//4 - 1], prefix[-1]]
        recent, previous = prefix[-window:], prefix[-2*window:-window]
        if q in options.significant_figures:
            figures = options.significant_figures[q]
            rounded = rounded_significant(averages[q], figures)
            changing = any(rounded_significant(value, figures) != rounded
                           for value in [*checkpoints, *previous, *recent])
        else:
            limit = options.iteration[q].limit(averages[q])
            changing = (max(checkpoints) - min(checkpoints) > limit
                        or abs(float(np.mean(recent)) - float(np.mean(previous))) > limit)
        if changing:
            return False, averages, f"Time-averaged {q.upper()} still depends on averaging duration.", {}
        statistics[q] = {"mean": averages[q], "minimum": min(values), "maximum": max(values),
                         "standard_deviation": float(np.std(values)), "samples": len(values)}
    return True, averages, "Every physical step converged and post-start force averages stabilized.", statistics


def temporal_metric(values, ratio, limit):
    coarse, medium, fine = values
    spread = max(values) - min(values)
    result = {"values": list(values), "limit": limit, "pass": False, "order": None, "uncertainty": None}
    if not all(math.isfinite(value) for value in values):
        return {**result, "reason": "Nonfinite time-step result."}
    if spread <= .05 * limit:
        return {**result, "pass": True, "uncertainty": 2 * spread,
                "reason": "Near-flat three-time-step range; temporal order unresolved."}
    d1, d2 = coarse - medium, medium - fine
    if d1 * d2 <= 0 or abs(d2) >= abs(d1):
        return {**result, "reason": "Oscillatory or non-contracting time-step sequence."}
    order = math.log(abs(d1 / d2)) / math.log(ratio)
    uncertainty = 1.25 * abs(d2) / (ratio ** order - 1)
    return {**result, "order": order, "uncertainty": uncertainty, "pass": uncertainty <= limit,
            "reason": "Richardson estimate of time-step uncertainty."}
