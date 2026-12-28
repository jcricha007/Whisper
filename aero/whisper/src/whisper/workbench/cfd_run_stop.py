"""Manual-run accuracy checks and budgets, independent of mesh optimization."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
import shutil
from pathlib import Path
import subprocess
import threading
import time
import uuid

from .cfd_run import parse_config, update_config

STOP_DEFAULTS = {
    "mode": "SU2 criteria", "accuracy": "Tolerance values", "minutes": "120",
    "window": "50", "interval": "100", "minimum": "100",
    "residual": "-6", "reduction": "3",
    "cl_enabled": "YES", "cd_enabled": "YES", "cm_enabled": "NO",
    "cl_absolute": "0.00005", "cd_absolute": "0.000005", "cm_absolute": "0.00002",
    "cl_relative": "0", "cd_relative": "0", "cm_relative": "0",
    "cl_decimals": "3", "cd_decimals": "4", "cm_decimals": "3",
    "cl_figures": "3", "cd_figures": "3", "cm_figures": "3",
}
STOP_MODES = ("SU2 criteria", "Accuracy targets")
ACCURACY_MODES = ("Tolerance values", "Decimal places", "Significant figures")
COMMENT = "% WHISPER_RUN_STOPPING="


def stopping_from_config(text):
    records = [line[len(COMMENT):].strip() for line in text.splitlines() if line.startswith(COMMENT)]
    if not records:
        return dict(STOP_DEFAULTS)
    try:
        values = json.loads(records[-1])
        if not isinstance(values, dict) or set(values) - STOP_DEFAULTS.keys() or any(
                not isinstance(value, str) for value in values.values()):
            raise ValueError("Invalid run stopping settings.")
        return {**STOP_DEFAULTS, **values}
    except (ValueError, TypeError) as exc:
        raise ValueError("Cannot read the saved run stopping settings.") from exc


def config_with_stopping(text, values):
    if set(values) != STOP_DEFAULTS.keys() or any(not isinstance(value, str) for value in values.values()):
        raise ValueError("Incomplete run stopping settings.")
    base = "\n".join(line for line in text.splitlines() if not line.startswith(COMMENT))
    return base.rstrip() + "\n" + COMMENT + json.dumps(values, sort_keys=True, allow_nan=False) + "\n"


def _number(values, key, *, lower=None, integer=False):
    try:
        value = float(values[key])
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"Run stopping: {key} must be a number.") from exc
    if not math.isfinite(value) or (lower is not None and value < lower) or (integer and value != int(value)):
        raise ValueError(f"Run stopping: invalid {key}.")
    return int(value) if integer else value


@dataclass(frozen=True)
class RunStopOptions:
    settings: dict[str, str]
    seconds: float
    maximum: int
    required: tuple[str, ...]
    acceptance: object | None
    minimum: int = 0
    interval: int = 0

    @classmethod
    def from_values(cls, values, config):
        values = {**STOP_DEFAULTS, **values}
        if values["mode"] not in STOP_MODES:
            raise ValueError("Choose a run stopping mode.")
        minutes = _number(values, "minutes", lower=0)
        if values["mode"] == "SU2 criteria":
            return cls(values, minutes * 60, 0, (), None)
        if config.get("TIME_DOMAIN", "NO") == "YES":
            raise ValueError("Accuracy targets apply to steady runs. For physical-time runs choose SU2 criteria; use the physical-time and averaging controls plus the elapsed-time limit.")
        from .cfd_study import StudyOptions, Tolerance
        required = tuple(q for q in ("cl", "cd", "cm") if values[q + "_enabled"] == "YES")
        if not required:
            raise ValueError("Monitor at least one of CL, CD or CM.")
        if any(values[q + "_enabled"] not in {"YES", "NO"} for q in ("cl", "cd", "cm")):
            raise ValueError("Invalid monitored coefficient selection.")
        mode = values["accuracy"]
        if mode not in ACCURACY_MODES:
            raise ValueError("Choose an accuracy format.")
        window = _number(values, "window", lower=2, integer=True)
        interval = _number(values, "interval", lower=1, integer=True)
        minimum = _number(values, "minimum", lower=0, integer=True)
        maximum = _number({"maximum": config.get("ITER", "")}, "maximum", lower=1, integer=True)
        if maximum < max(minimum, 2 * window):
            raise ValueError("Maximum steady iterations must cover the minimum iterations and two stability windows.")
        residual = _number(values, "residual")
        if residual >= 0:
            raise ValueError("Residual log10 level must be negative.")
        options = StudyOptions(stability_window=window, residual_log10=residual,
                               residual_reduction=_number(values, "reduction", lower=0))
        for q in required:
            if mode == "Significant figures":
                figures = _number(values, q + "_figures", lower=1, integer=True)
                if figures > 12:
                    raise ValueError("Use 1–12 significant figures.")
                options.significant_figures[q] = figures
            elif mode == "Decimal places":
                places = _number(values, q + "_decimals", lower=0, integer=True)
                if places > 12:
                    raise ValueError("Use 0–12 decimal places.")
                options.iteration[q] = Tolerance(.5 * 10 ** -places)
            else:
                absolute = _number(values, q + "_absolute", lower=0)
                relative = _number(values, q + "_relative", lower=0)
                if absolute == relative == 0:
                    raise ValueError(f"Give {q.upper()} a positive absolute or relative tolerance.")
                options.iteration[q] = Tolerance(absolute, relative)
        return cls(values, minutes * 60, maximum, required, options, minimum, interval)


@dataclass(frozen=True)
class RunStopResult:
    status: str
    reason: str
    iterations: int = 0
    converged: bool = False

    @property
    def message(self):
        return f"{self.status}: {self.reason}"


@dataclass(frozen=True)
class RunProgress:
    message: str
    iteration: int
    target: int = 0
    values: dict = field(default_factory=dict)


def native_iteration_limit(return_code, lines):
    """A successful executable exit can still be an unconverged iteration cap."""
    if return_code == 0 and any("Maximum number of iterations reached (ITER =" in line
                                and "before convergence" in line for line in lines):
        return RunStopResult("Iteration limit reached", "Native SU2 convergence criteria were not met.")
    return None


def watch_runtime(process, seconds):
    """Limit a native run without changing its physical-time or SU2 stopping rules."""
    if seconds <= 0:
        return
    from .cfd_study_run import stop_process_tree
    started = time.monotonic()
    while process.poll() is None:
        if time.monotonic() - started >= seconds:
            process.whisper_stop_result = RunStopResult("Time limit reached", "Elapsed-time budget exhausted; convergence was not established.")
            stop_process_tree(process)
            return
        time.sleep(.2)


class AccuracyRun:
    """Run steady SU2 in cleanly exiting checkpoint segments; retain native files."""
    def __init__(self, path, options, command_builder, emit):
        self.path, self.options, self.command_builder, self.emit = Path(path), options, command_builder, emit
        self.cancel = threading.Event()
        self.returncode = None
        self.process = None
        self.result = None

    def poll(self):
        return self.returncode

    def terminate(self):
        self.cancel.set()

    def run(self):
        from .cfd_study_run import _CaseHistory, save_json, stop_process_tree
        from .cfd_study import assess_history, read_history
        from .cfd_models import residual_fields
        from .cfd_transient import RESIDUAL_COLUMNS
        started = time.monotonic()
        directory = self.path.parent
        history = _CaseHistory(directory)
        segment = directory / ("whisper_checkpoint_" + uuid.uuid4().hex[:8] + ".cfg")
        history.source = segment.with_suffix(".csv")
        values = {}
        solver_runs = 0
        try:
            original = self.path.read_text(encoding="utf-8-sig")
            config = parse_config(original)
            # Validate the saved snapshot again; GUI edits must not change an active run.
            self.options = RunStopOptions.from_values(self.options.settings, config)
            prefix = Path(config.get("CONV_FILENAME", "history").strip().strip('"'))
            history.path = directory / prefix.parent / (prefix.name + ".csv")
            history.path.write_text("", encoding="utf-8")
            restart = config.get("RESTART_FILENAME", "restart_flow").strip().strip('"')
            restart_path = directory / (restart + ".dat")
            retained_prefix = segment.stem + "_restart"
            retained_restart = directory / (retained_prefix + ".dat")
            products = [p.strip() for p in config.get("OUTPUT_FILES", "( RESTART, PARAVIEW, SURFACE_CSV )").strip("() ").split(",") if p.strip()]
            if "RESTART" not in products:
                products.append("RESTART")
            mesh = Path(config.get("MESH_FILENAME", "mesh.su2").strip().strip('"'))
            with (directory / mesh).open(encoding="utf-8") as stream:
                ndim = next((int(line.split("=", 1)[1].split()[0]) for line in stream
                             if "=" in line and line.split("=", 1)[0].strip() == "NDIME"), 2)
            expected = {RESIDUAL_COLUMNS[field] for field in residual_fields(config, ndim=ndim)}
            reason = "More iterations required."
            while history.rows < self.options.maximum:
                if self.cancel.is_set():
                    self.result = RunStopResult("Cancelled", "Run stopped by the user.", history.rows)
                    break
                if self.options.seconds and time.monotonic() - started >= self.options.seconds:
                    self.result = RunStopResult("Time limit reached", "Elapsed-time budget exhausted; accuracy targets were not met.", history.rows)
                    break
                completed = history.rows
                target = min(self.options.maximum, max(self.options.minimum,
                    2 * self.options.acceptance.stability_window, completed + self.options.interval))
                count = target - completed
                updates = {"ITER": str(count), "INNER_ITER": None, "CONV_STARTITER": str(count + 1),
                    "CONV_FILENAME": history.source.stem, "HISTORY_OUTPUT": "( ITER, RMS_RES, AERO_COEFF )",
                    "HISTORY_WRT_FREQ_INNER": "1", "TABULAR_FORMAT": "CSV",
                    "OUTPUT_FILES": "( " + ", ".join(products) + " )"}
                if completed:
                    updates.update(RESTART_SOL="YES", SOLUTION_FILENAME=retained_prefix, READ_BINARY_RESTART="YES")
                segment.write_text(update_config(original, updates), encoding="utf-8")
                history.begin()
                before = (restart_path.stat().st_mtime_ns, restart_path.stat().st_size) if restart_path.exists() else None
                command = self.command_builder(segment)
                self.emit(RunProgress("Running", completed, target))
                solver_runs += 1
                with (directory / "solver.log").open("w" if solver_runs == 1 else "a", encoding="utf-8") as log:
                    log.write(f"\n% WHISPER_ITERATION_OFFSET={completed}\n")
                    if completed and config.get("CFL_ADAPT") == "YES" and solver_runs == 2:
                        log.write("Warning: checkpoint restarts reset SU2's adaptive CFL controller.\n")
                    log.flush()
                    process = subprocess.Popen(command, cwd=directory, stdout=log, stderr=subprocess.STDOUT,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), start_new_session=os.name != "nt")
                    self.process = process
                    last_progress = 0
                    try:
                        while process.poll() is None:
                            if self.cancel.is_set() or (self.options.seconds and time.monotonic() - started >= self.options.seconds):
                                stop_process_tree(process)
                                break
                            history.poll()
                            now = time.monotonic()
                            if now - last_progress >= .5:
                                last_progress = now
                                self.emit(RunProgress("Running", history.rows, target, dict(history.latest)))
                            self.cancel.wait(.2)
                    finally:
                        stop_process_tree(process)
                    self.process = None
                if self.cancel.is_set():
                    self.result = RunStopResult("Cancelled", "Last completed checkpoint retained; current output may be partial.", history.rows)
                    break
                if self.options.seconds and time.monotonic() - started >= self.options.seconds:
                    self.result = RunStopResult("Time limit reached", "Accuracy targets were not met; last completed checkpoint retained.", history.rows)
                    break
                if process.returncode != 0:
                    raise ValueError(f"SU2 exit code {process.returncode}; see solver.log.")
                history.poll(final=True)
                if history.rows != target:
                    raise ValueError("SU2 did not complete the requested checkpoint iterations.")
                if not restart_path.is_file() or not restart_path.stat().st_size or before == (restart_path.stat().st_mtime_ns, restart_path.stat().st_size):
                    raise ValueError("SU2 did not save a fresh restart checkpoint.")
                shutil.copy2(restart_path, retained_restart)
                recorded = read_history(history.path)
                if expected - recorded.keys():
                    raise ValueError("Missing model residuals: " + ", ".join(sorted(expected - recorded.keys())))
                passed, values, reason = assess_history(recorded, self.options.required, self.options.acceptance)
                self.emit(RunProgress("Targets met" if passed else "Continuing: " + reason,
                                      history.rows, 0, values))
                save_json(directory / "run_stopping.json", {"status": "running", "converged": passed,
                    "reason": reason, "iterations": history.rows, "settings": self.options.settings,
                    "values": values, "command": command, "checkpoint_config": str(segment)})
                if passed:
                    self.result = RunStopResult("Accuracy targets met", reason, history.rows, True)
                    break
            if self.result is None:
                self.result = RunStopResult("Iteration limit reached", reason, history.rows)
        except Exception as exc:
            self.result = RunStopResult("Run failed", str(exc), history.rows)
        finally:
            if self.process is not None:
                stop_process_tree(self.process)
            self.returncode = 0 if self.result.converged else 1
            try:
                save_json(directory / "run_stopping.json", {"status": self.result.status,
                    "converged": self.result.converged, "reason": self.result.reason,
                    "iterations": self.result.iterations, "seconds": time.monotonic() - started,
                    "solver_runs": solver_runs, "settings": self.options.settings, "values": values,
                    "history": str(history.path), "checkpoint_config": str(segment),
                    "retained_restart": str(retained_restart) if "retained_restart" in locals() and retained_restart.exists() else None})
            except OSError as exc:
                self.emit(f"Unable to save stopping report: {exc}\n")
            self.emit(self.result)
