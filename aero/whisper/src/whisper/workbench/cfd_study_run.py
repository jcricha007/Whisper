"""Isolated mesh/SU2 execution and reproducible artifacts for calibration studies."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import threading
import time
from typing import Callable

from .cfd_mesh import MeshSettings, generate_mesh
from .cfd_run import build_su2_command, parse_config, update_config
from .cfd_models import SOLVERS, flow_velocity, positive, residual_fields
from .cfd_time import TIME_DEFAULTS, time_updates, integer, physical_steps
from .cfd_transient import assess_transient, missing_residuals, temporal_metric
from .cfd_study_live import LiveSolverFiles, force_config_for_monitor
from .cfd_study import (CaseFailed, CaseResult, MeshPoint, MeshResult, Observation, Parameter,
                        MeshStudyEngine, StudyEngine, StudyOptions, StudyStopped, assess_history,
                        mesh_at_level, read_history, rounded_significant)


def save_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def mesh_counts(path: Path) -> tuple[int, int]:
    cells = nodes = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("NELEM="):
                cells = int(line.split("=", 1)[1].split()[0])
            elif line.startswith("NPOIN="):
                nodes = int(line.split("=", 1)[1].split()[0])
                break
    if not cells or not nodes:
        raise CaseFailed("Generated mesh has no elements or points.")
    return cells, nodes


def surface_y_plus(path: Path) -> float:
    """Read the largest wall y+; missing/nonfinite data cannot pass certification."""
    try:
        values = []
        count = 0
        with path.open(encoding="utf-8") as stream:
            next(stream)
            next(stream)
            if next(stream).strip() != "ASCII":
                raise ValueError("Expected legacy ASCII surface VTK output.")
            for line in stream:
                fields = line.split()
                if fields and fields[0] == "POINT_DATA":
                    count = int(fields[1])
                if len(fields) >= 3 and fields[0] == "SCALARS" and fields[1].lower() == "y_plus":
                    if not next(stream).startswith("LOOKUP_TABLE") or count <= 0:
                        raise ValueError("Invalid VTK scalar array.")
                    while len(values) < count:
                        values.extend(float(v) for v in next(stream).split())
                    if len(values) != count:
                        raise ValueError("VTK point/scalar counts differ.")
                    break
        if not values or any(not math.isfinite(v) or v < 0 for v in values):
            raise ValueError("Empty or invalid wall y+ output.")
        return max(values)
    except (OSError, ValueError, TypeError, StopIteration) as exc:
        raise CaseFailed(f"Cannot assess near-wall resolution: {path}: {exc}") from exc


def stop_process_tree(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       creationflags=subprocess.CREATE_NO_WINDOW, timeout=15, check=False)
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        if os.name != "nt":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        process.wait(timeout=5)


class _CaseHistory:
    """Join native solver continuations into one history for checks and live views."""

    def __init__(self, directory: Path):
        self.path = directory / "history.csv"
        self.source = directory / "history_segment.csv"
        self.header: list[str] | None = None
        self.rows = 0
        self.latest = {}
        self.solver_runs = 0
        self.reason = "Additional iterations required."

    def begin(self) -> None:
        self.source.unlink(missing_ok=True)
        self.offset = 0
        self.pending = b""
        self.segment_header = False
        self.segment_offset = self.rows

    def poll(self, *, final: bool = False) -> None:
        try:
            with self.source.open("rb") as stream:
                stream.seek(self.offset)
                chunk = stream.read() if final else stream.read(65536)
                self.offset = stream.tell()
        except FileNotFoundError:
            if final:
                raise CaseFailed(f"Missing SU2 history: {self.source}")
            return
        except PermissionError:
            if final:
                raise
            return
        data = self.pending + chunk
        if final:
            complete, self.pending = data, b""
        else:
            end = data.rfind(b"\n") + 1
            complete, self.pending = data[:end], data[end:]
        if not complete:
            return
        with self.path.open("a", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            for line in complete.decode("utf-8-sig").splitlines():
                if not line.strip():
                    continue
                fields = next(csv.reader([line], skipinitialspace=True))
                if not self.segment_header:
                    fields = [field.strip() for field in fields]
                    if self.header is None:
                        self.header = fields
                        writer.writerow(fields)
                    elif fields != self.header:
                        raise CaseFailed("SU2 history columns changed during a case continuation.")
                    self.segment_header = True
                    continue
                if len(fields) != len(self.header):
                    raise CaseFailed(f"Incomplete SU2 history record: {self.source}")
                for index, column in enumerate(self.header):
                    name = "".join(c for c in column.lower() if c.isalnum())
                    if name in {"inneriter", "iteration", "iter"}:
                        fields[index] = str(float(fields[index]) + self.segment_offset)
                writer.writerow(fields)
                self.rows += 1
                aliases = {"lift": "cl", "drag": "cd", "cmz": "cm", "momentz": "cm"}
                try:
                    latest = {}
                    for column, field in zip(self.header, fields):
                        name = "".join(c for c in column.lower() if c.isalnum())
                        name = aliases.get(name, name)
                        if name in {"inneriter", "iteration", "iter", "cl", "cd", "cm"} or name.startswith("rms"):
                            latest[name] = float(field)
                    self.latest = latest if all(math.isfinite(v) for v in latest.values()) else {}
                except ValueError:
                    self.latest = {}


CASE_OUTPUTS = ("restart_flow.dat", "flow.vtu", "surface_flow.vtk", "surface_flow.csv")


def _require_case_outputs(directory: Path, *, restart_only: bool = False,
                          previous: dict[str, tuple[int, int]] | None = None) -> None:
    names = ("restart_flow.dat",) if restart_only else CASE_OUTPUTS
    missing = [name for name in names if not (directory / name).is_file()
               or (directory / name).stat().st_size == 0]
    if missing:
        raise CaseFailed(f"SU2 did not save required solution files: {', '.join(missing)}; {directory}")
    stale = [name for name in names if previous and name in previous
             and ((directory / name).stat().st_mtime_ns, (directory / name).stat().st_size) == previous[name]]
    if stale:
        raise CaseFailed(f"SU2 did not refresh final solution files: {', '.join(stale)}; {directory}")


class Su2StudyBackend:
    def __init__(self, directory: Path, coordinates: list[tuple[float, float]],
                 mesh_settings: MeshSettings, config: str, options: StudyOptions,
                 executable: str, *, execution_mode: str = "serial", mpi: str = "",
                 processes: int = 1, threads: int = 1, cancel: threading.Event | None = None,
                 emit: Callable[[dict], None] = lambda event: None):
        self.directory, self.coordinates, self.base_mesh = directory, coordinates, mesh_settings
        self.config, self.options, self.executable = config, options, executable
        self.requires_wall_resolution = parse_config(config).get("SOLVER") != "EULER"
        self.execution_mode, self.mpi, self.processes = execution_mode, mpi, processes
        self.transient = parse_config(config).get("TIME_DOMAIN", "NO") == "YES"
        if self.transient and options.initialize_from_previous_mesh:
            raise ValueError("Transient studies start each mesh and time step from the same freestream state; disable initialization from previous mesh.")
        if options.initialize_from_previous_mesh and execution_mode == "MPI" and processes % 2:
            raise ValueError("Initialize from previous mesh solution requires an even number of MPI processes.")
        self.threads = threads
        self.cancel, self.emit = cancel or threading.Event(), emit
        self.started = time.monotonic()
        self.meshes: dict[int, MeshResult] = {}
        self.cache: dict[str, CaseResult] = {}
        self.converged_solutions: dict[str, dict[int, tuple[MeshResult, CaseResult]]] = {}
        self.lock = threading.Lock()
        self.case_number = 0

    def check(self) -> None:
        if self.cancel.is_set():
            raise StudyStopped("Study cancelled; completed cases and diagnostics are retained.")
        if time.monotonic() - self.started > self.options.total_timeout_s:
            raise StudyStopped("Total study runtime limit reached; convergence is not declared.")

    def mesh(self, level: int) -> MeshResult:
        self.check()
        if level in self.meshes:
            return self.meshes[level]
        settings = mesh_at_level(self.base_mesh, level, self.options.refinement_ratio)
        path = self.directory / "meshes" / f"level_{level:02d}.su2"
        path.parent.mkdir(exist_ok=True)
        self.emit({"stage": "mesh", "message": f"Generating mesh level {level}. Cancellation takes effect after meshing."})
        generate_mesh(self.coordinates, path, settings=settings, show_gui=False)
        self.check()
        cells, nodes = mesh_counts(path)
        save_json(path.with_suffix(".json"), {"level": level, "cells": cells, "nodes": nodes,
                                            "settings": asdict(settings)})
        if cells > self.options.max_cells:
            raise StudyStopped(f"Mesh level {level} has {cells:,} cells, above the {self.options.max_cells:,} cell limit.")
        result = MeshResult(level, path, cells, nodes, settings)
        self.meshes[level] = result
        return result

    def evaluate(self, mesh: MeshResult, params: dict[str, float], observations: list[Observation | MeshPoint]) -> list[CaseResult]:
        self.check()
        # Mesh creation is serial: Gmsh has global state. Only SU2 cases run concurrently.
        with ThreadPoolExecutor(max_workers=self.options.workers) as pool:
            return list(pool.map(lambda o: self._case(mesh, params, o), observations))

    def case_config(self, mesh_name: str, params: dict[str, float], obs: Observation | MeshPoint,
                    iterations: int) -> str:
        values = parse_config(self.config)
        residuals = residual_fields(values)
        # Native residual convergence is a candidate stop, not case acceptance.
        # SU2's Cauchy check differs from our coefficient window means/range check;
        # using it as an additional gate could keep an otherwise accepted case running.
        # Validate the original study criteria after saving and resume if necessary.
        history_window = 2 * self.options.stability_window
        updates = {key: f"{value:.16g}" for key, value in params.items()}
        updates.update({"MESH_FILENAME": mesh_name, "MESH_FORMAT": "SU2", "MATH_PROBLEM": "DIRECT",
            "AOA": f"{obs.alpha:.16g}", "MACH_NUMBER": f"{obs.mach:.16g}" if obs.mach is not None else None,
            "RESTART_SOL": "NO", "FIXED_CL_MODE": "NO", "TIME_DOMAIN": "NO", "ITER": str(iterations),
            "CONV_FIELD": "( " + ", ".join(residuals) + " )",
            "CONV_RESIDUAL_MINVAL": f"{self.options.residual_log10:.16g}",
            "CONV_STARTITER": str(history_window), "CONV_FILENAME": "history",
            "TABULAR_FORMAT": "CSV", "HISTORY_OUTPUT": "( ITER, RMS_RES, AERO_COEFF )",
            "HISTORY_WRT_FREQ_INNER": "1", "OUTPUT_PRECISION": "14",
            "SCREEN_WRT_FREQ_INNER": "1",
            "RESTART_FILENAME": "restart_flow", "SOLUTION_FILENAME": "solution_flow",
            "VOLUME_FILENAME": "flow", "SURFACE_FILENAME": "surface_flow",
            "VOLUME_OUTPUT": "( COORDINATES, SOLUTION, PRIMITIVE )",
            "MARKER_PLOTTING": f"( {self.base_mesh.airfoil_marker} )",
            "MARKER_MONITORING": f"( {self.base_mesh.airfoil_marker} )",
            "OUTPUT_FILES": "( RESTART, PARAVIEW, SURFACE_PARAVIEW_ASCII, SURFACE_CSV )",
            "OUTPUT_WRT_FREQ": str(iterations), "WRT_RESTART_OVERWRITE": "YES",
            "WRT_VOLUME_OVERWRITE": "YES", "WRT_SURFACE_OVERWRITE": "YES",
            "READ_BINARY_RESTART": "YES"})
        if values.get("SOLVER") == "INC_RANS":
            if obs.reynolds is None:
                raise ValueError("Incompressible study points require a Reynolds number derived from the Run inputs.")
            speed = obs.reynolds * positive(values, "MU_CONSTANT") / (positive(values, "INC_DENSITY_INIT") * positive(values, "REF_LENGTH"))
            updates.update(INC_VELOCITY_INIT=flow_velocity(speed, obs.alpha), AOA=None,
                           MACH_NUMBER=None, REYNOLDS_NUMBER=None, INIT_OPTION=None)
        elif obs.reynolds is not None:
            updates["REYNOLDS_NUMBER"] = f"{obs.reynolds:.16g}"
            if isinstance(obs, Observation):
                updates["INIT_OPTION"] = "REYNOLDS"
        if self.transient:
            updates.update(time_updates({**values, "RESTART_SOL": "NO"}))
            updates.update(ITER=None, CONV_STARTITER="0", WINDOW_CAUCHY_CRIT="NO",
                HISTORY_OUTPUT="( ITER, CUR_TIME, TIME_STEP, RMS_RES, AERO_COEFF, TAVG_AERO_COEFF )",
                HISTORY_WRT_FREQ_TIME="1", SCREEN_WRT_FREQ_TIME="1")
            # Surface snapshots at every physical step bound wall resolution over
            # the complete transient, rather than sampling only its final phase.
            steps = physical_steps(values)
            updates["OUTPUT_WRT_FREQ"] = f"{steps}, {steps}, 1, {steps}"
        else:
            updates.update(time_updates({"TIME_DOMAIN": "NO"}))
        return update_config(self.config, updates)

    def transient_config(self, mesh_name, params, obs, time_level):
        config = self.case_config(mesh_name, params, obs, self.options.max_iterations)
        values = parse_config(config)
        factor = self.options.time_refinement_ratio ** time_level
        base_steps = physical_steps(values)
        dt = float(values["TIME_STEP"]) / factor
        steps = base_steps * factor
        updates = {"TIME_STEP": f"{dt:.16g}", "TIME_ITER": str(steps),
                   "MAX_TIME": f"{base_steps * float(values['TIME_STEP']):.16g}",
                   "WINDOW_START_ITER": str(integer(values, "WINDOW_START_ITER") * factor),
                   "OUTPUT_WRT_FREQ": f"{steps}, {steps}, 1, {steps}"}
        return update_config(config, updates)

    def _transient_solve(self, attempt, config, mesh, obs, number, started, time_level):
        """One uninterrupted cold start preserves SU2's physical-time history."""
        path = attempt / "case.cfg"
        path.write_text(config, encoding="utf-8")
        command = build_su2_command(path, self.executable, execution_mode=self.execution_mode,
            mpi_executable=self.mpi, processes=self.processes, threads=self.threads)
        save_json(attempt / "command.json", {"command": command, "cwd": str(attempt)})
        values = parse_config(config)
        monitor = {"directory": str(attempt), "number": number, "point": obs.name,
                   "level": mesh.level, "nodes": mesh.nodes, "cells": mesh.cells,
                   "budget": physical_steps(values), "command": command, "transient": True,
                   "time_level": time_level, "time_step": float(values["TIME_STEP"]),
                   "force_config": force_config_for_monitor(config)}
        preview = LiveSolverFiles(attempt, max_points=1, transient=True)
        last_preview = 0.0
        with (attempt / "solver.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=attempt, stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                start_new_session=os.name != "nt")
            try:
                self.emit({"solver_started": monitor})
                while process.poll() is None:
                    self.check()
                    if time.monotonic() - started > self.options.case_timeout_s:
                        raise CaseFailed(f"Transient case runtime limit: {obs.name}; {attempt}")
                    if time.monotonic() - last_preview >= .5:
                        preview.poll()
                        last_preview = time.monotonic()
                        if preview.rows:
                            row = preview.rows[-1]
                            coefficients = {q: row.get("tavg" + ("cmz" if q == "cm" else q), row.get(q))
                                            for q in dict.fromkeys(["cl", "cd", *obs.quantities])}
                            self.emit({"case_progress": {**monitor, "iteration": row["iteration"],
                                       "values": {q: value for q, value in coefficients.items() if value is not None}}})
                    self.cancel.wait(.2)
            finally:
                stop_process_tree(process)
                log.flush()
                self.emit({"solver_finished": {**monitor, "return_code": process.returncode,
                                               "cancelled": self.cancel.is_set()}})
        self.check()
        if time.monotonic() - started > self.options.case_timeout_s:
            raise CaseFailed(f"Transient case runtime limit: {obs.name}; {attempt}")
        if process.returncode != 0:
            raise CaseFailed(f"SU2 exit {process.returncode} for {obs.name}; see {attempt / 'solver.log'}")
        # Retain first/final inner rows per physical step for acceptance. Validate
        # all rows while streaming; the complete inner history remains on disk.
        return read_history(attempt / "history.csv", physical_endpoints=True)

    def _transient_case(self, case, mesh, params, obs, number, started, required):
        base = {**TIME_DEFAULTS, **parse_config(self.config)}
        acceptance = self.options.resolved_precision([obs])
        records = []
        previous_pass = False
        max_wall = None
        for level in range(self.options.max_time_levels):
            self.check()
            attempt = case / f"time_{level:02d}"
            attempt.mkdir()
            shutil.copy2(mesh.path, attempt / "mesh.su2")
            config = self.transient_config("mesh.su2", params, obs, level)
            current = parse_config(config)
            self.emit({"stage": "solve", "message": f"{obs.name}, mesh {mesh.level}: transient time-step level {level}, "
                       f"dt={current['TIME_STEP']} s, {current['TIME_ITER']} physical steps."})
            history = self._transient_solve(attempt, config, mesh, obs, number, started, level)
            missing = missing_residuals(history, current)
            if missing:
                raise CaseFailed(f"Missing model residuals in transient history: {', '.join(sorted(missing))}; {attempt}")
            # The stability duration remains fixed when the time step shrinks.
            check_options = replace(acceptance, stability_window=acceptance.stability_window * self.options.time_refinement_ratio ** level)
            passed, averages, reason, statistics = assess_transient(history, required, check_options, current)
            save_json(attempt / "convergence.json", {"pass": passed, "values": averages, "reason": reason,
                "significant_figures": check_options.significant_figures,
                "rounded_values": {q: str(rounded_significant(value, check_options.significant_figures[q]))
                                   for q, value in averages.items() if q in check_options.significant_figures},
                "statistics": statistics, "time_step": float(current["TIME_STEP"]),
                "physical_steps": physical_steps(current), "averaging_start_step": integer(current, "WINDOW_START_ITER"),
                "averaging_window": current["WINDOW_FUNCTION"], "initialization": "freestream"})
            if not passed:
                raise CaseFailed(f"{obs.name}, mesh {mesh.level}: {reason} Increase inner iterations, startup exclusion or physical duration; {attempt}")
            steps = physical_steps(current)
            # SU2 always numbers transient files, even with overwrite enabled.
            for prefix, extension in (("restart_flow", "dat"), ("flow", "vtu"), ("surface_flow", "vtk"), ("surface_flow", "csv")):
                product = attempt / f"{prefix}_{steps-1:05d}.{extension}"
                if not product.is_file() or product.stat().st_size == 0:
                    raise CaseFailed(f"Missing final transient output: {product}")
            if self.requires_wall_resolution:
                wall = max(surface_y_plus(attempt / f"surface_flow_{step:05d}.vtk") for step in range(steps))
                max_wall = wall if max_wall is None else max(max_wall, wall)
            records.append({"level": level, "time_step": float(current["TIME_STEP"]), "values": averages,
                            "directory": str(attempt), "statistics": statistics})
            metrics = {}
            if len(records) >= 3:
                for q in required:
                    limit = .25 * acceptance.grid[q].limit(averages[q])
                    if isinstance(obs, Observation) and q in obs.values:
                        limit = min(limit, .0625 * obs.uncertainty.get(q, acceptance.fit[q].limit(obs.values[q])))
                    metrics[q] = temporal_metric([record["values"][q] for record in records[-3:]], self.options.time_refinement_ratio, limit)
            time_pass = bool(metrics) and all(metric["pass"] for metric in metrics.values())
            save_json(case / "time_convergence.json", {"pass": time_pass and previous_pass,
                "records": records, "latest_metrics": metrics, "two_successive_triplets": time_pass and previous_pass,
                "physical_duration": float(current["MAX_TIME"]), "startup_duration": integer(base, "WINDOW_START_ITER") * float(base["TIME_STEP"])})
            if time_pass and previous_pass:
                return CaseResult(averages, str(attempt), time.monotonic() - started, max_wall, float(current["TIME_STEP"]))
            previous_pass = time_pass
        raise CaseFailed(f"{obs.name}, mesh {mesh.level}: time-step independence not established within {self.options.max_time_levels} levels; {case}")

    def _solution_signature(self, params: dict[str, float], obs: Observation | MeshPoint) -> str:
        # Numerical targets and observation names do not alter the flow field.
        # Keep physical inputs and all captured solver settings identical.
        return json.dumps([parse_config(self.config), {k: float(v) for k, v in params.items()},
                           obs.alpha, obs.mach, obs.reynolds], sort_keys=True)

    def _initialize_case(self, attempt: Path, mesh: MeshResult, signature: str) -> dict:
        initialization = {"mode": "freestream", "requested": self.options.initialize_from_previous_mesh}
        if not self.options.initialize_from_previous_mesh:
            return initialization
        with self.lock:
            sources = list(self.converged_solutions.get(signature, {}).values())
        # SU2 detects a different mesh by point count. Equal counts would load
        # by point ID without interpolation, even for different connectivity.
        sources = sorted((source for source in sources
                          if source[0].level < mesh.level and source[0].nodes < mesh.nodes),
                         key=lambda source: source[0].level, reverse=True)
        for donor_mesh, donor_case in sources:
            restart = Path(donor_case.directory) / "restart_flow.dat"
            if not restart.is_file() or restart.stat().st_size == 0:
                continue
            # Copy to a separate input; never overwrite or link the donor output.
            shutil.copy2(restart, attempt / "solution_flow.dat")
            return {**initialization, "mode": "previous_mesh", "source_level": donor_mesh.level,
                    "source_nodes": donor_mesh.nodes, "source_directory": donor_case.directory,
                    "source_restart": str(restart)}
        return initialization

    def _solve_attempt(self, history_files: _CaseHistory, mesh: MeshResult, params: dict[str, float],
                       obs: Observation | MeshPoint, iterations: int, required: list[str],
                       number: int, started: float, *, initial_solution: bool = False
                       ) -> tuple[bool, dict[str, float], str, int]:
        attempt = history_files.path.parent
        acceptance_options = self.options.resolved_precision([obs])
        last_progress = 0.0

        def progress(*, final=False):
            nonlocal last_progress
            now = time.monotonic()
            if history_files.latest and (final or now - last_progress >= .5):
                last_progress = now
                self.emit({"case_progress": {"number": number, "directory": str(attempt),
                    "point": obs.name, "level": mesh.level, "budget": iterations,
                    "iteration": history_files.rows - 1, "nodes": mesh.nodes, "cells": mesh.cells,
                    "values": {q: history_files.latest[q] for q in required if q in history_files.latest}}})

        while history_files.rows < iterations:
            self.check()
            completed = history_files.rows
            interval = self.options.convergence_check_interval
            first_check = ((2 * self.options.stability_window + interval - 1) // interval) * interval
            check_at = min(iterations, max(first_check, (completed // interval + 1) * interval))
            segment_iterations = check_at - completed
            config = self.case_config("mesh.su2", params, obs, segment_iterations)
            # A natural ITER exit writes the solution before the complete study
            # checks run. Native residual-only exits must not shorten this interval.
            updates = {"CONV_FILENAME": "history_segment", "CONV_STARTITER": str(segment_iterations + 1)}
            if initial_solution and not completed:
                updates["RESTART_SOL"] = "YES"
            if completed:
                _require_case_outputs(attempt, restart_only=True)
                updates.update({"RESTART_SOL": "YES", "SOLUTION_FILENAME": "restart_flow"})
                if history_files.solver_runs == 1 and parse_config(self.config).get("CFL_ADAPT") == "YES":
                    self.emit({"stage": "solve", "message":
                        "Adaptive CFL is enabled: a convergence-check restart can change the residual "
                        "trajectory even though the solution is retained. Use fixed CFL in Run to "
                        "avoid resetting the adaptive controller, or increase the check interval "
                        "to reduce restarts."})
                self.emit({"stage": "solve", "quiet": True,
                           "message": f"{obs.name}, mesh {mesh.level}: {history_files.reason} "
                           f"Continuing from saved solution at iteration {completed}, up to {iterations}."})
            config_path = attempt / "case.cfg"
            emitted_config = update_config(config, updates)
            config_path.write_text(emitted_config, encoding="utf-8")
            command = build_su2_command(config_path, self.executable,
                execution_mode=self.execution_mode, mpi_executable=self.mpi, processes=self.processes,
                threads=self.threads)
            history_files.begin()
            history_files.solver_runs += 1
            save_json(attempt / "command.json", {"command": command, "cwd": str(attempt)})
            monitor = {"directory": str(attempt), "number": number, "point": obs.name,
                       "level": mesh.level, "nodes": mesh.nodes, "cells": mesh.cells,
                       "budget": iterations, "command": command,
                       "continuation": history_files.solver_runs - 1, "completed_iterations": completed,
                       "check_at_iteration": check_at, "check_interval": interval,
                       "force_config": force_config_for_monitor(emitted_config)}
            previous_outputs = {name: ((attempt / name).stat().st_mtime_ns, (attempt / name).stat().st_size)
                                for name in CASE_OUTPUTS if (attempt / name).is_file()}
            with (attempt / "solver.log").open("a", encoding="utf-8") as log:
                log.write(f"\n% WHISPER_ITERATION_OFFSET={completed}\n")
                log.flush()
                process = subprocess.Popen(command, cwd=attempt, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                    start_new_session=os.name != "nt")
                try:
                    self.emit({"solver_started": monitor})
                    while process.poll() is None:
                        self.check()
                        if time.monotonic() - started > self.options.case_timeout_s:
                            raise CaseFailed(f"Case runtime limit: {obs.name}. See {attempt / 'solver.log'}")
                        history_files.poll()
                        progress()
                        self.cancel.wait(.2)
                finally:
                    stop_process_tree(process)
                    log.flush()
                    self.emit({"solver_finished": {**monitor, "return_code": process.returncode,
                               "cancelled": self.cancel.is_set()}})
            self.check()
            if time.monotonic() - started > self.options.case_timeout_s:
                raise CaseFailed(f"Case runtime limit: {obs.name}. See {attempt / 'solver.log'}")
            if process.returncode != 0:
                raise CaseFailed(f"SU2 exit {process.returncode} for {obs.name}; see {attempt / 'solver.log'}")
            history_files.poll(final=True)
            progress(final=True)
            if history_files.rows <= completed or history_files.rows > check_at:
                raise CaseFailed(f"Invalid SU2 iteration count in {attempt / 'history.csv'}")
            history = read_history(attempt / "history.csv")
            model = parse_config(config)
            required_model_history = []
            if model.get("SOLVER") == "INC_RANS":
                required_model_history.extend(("rmsp", "rmsu", "rmsv"))
            if model.get("KIND_TRANS_MODEL") == "LM":
                required_model_history.extend(("rmslm1", "rmslm2"))
            missing = set(required_model_history) - history.keys()
            if missing:
                raise CaseFailed(f"Missing model residuals in SU2 history: {', '.join(sorted(missing))}.")
            passed, values, reason = assess_history(history, required, acceptance_options)
            history_files.reason = reason
            if passed:
                _require_case_outputs(attempt, previous=previous_outputs)
            else:
                _require_case_outputs(attempt, restart_only=True, previous=previous_outputs)
            save_json(attempt / "convergence.json", {"pass": passed, "values": values, "reason": reason,
                "iterations": history_files.rows, "iteration_budget": iterations, "solver_runs": history_files.solver_runs,
                "check_interval": interval,
                "decimal_places": acceptance_options.decimal_places,
                "significant_figures": acceptance_options.significant_figures,
                "significant_floors": acceptance_options.significant_floors,
                "stability_window": acceptance_options.stability_window,
                "rounded_values": {q: str(rounded_significant(value, acceptance_options.significant_figures[q]))
                                   for q, value in values.items() if q in acceptance_options.significant_figures},
                "effective_run_tolerances": {q: acceptance_options.iteration[q].limit(value)
                                             for q, value in values.items() if q not in acceptance_options.significant_figures},
                "run_tolerances": {q: asdict(acceptance_options.iteration[q]) for q in required
                                   if q not in acceptance_options.significant_figures},
                "early_stop": passed and history_files.rows < iterations})
            if passed:
                return passed, values, reason, history_files.rows
        return passed, values, reason, history_files.rows

    def _case(self, mesh: MeshResult, params: dict[str, float], obs: Observation | MeshPoint) -> CaseResult:
        self.check()
        signature = json.dumps([mesh.level, sorted(params.items()), asdict(obs)], sort_keys=True)
        key = hashlib.sha256(signature.encode()).hexdigest()[:20]
        with self.lock:
            if key in self.cache:
                return self.cache[key]
            self.case_number += 1
            number = self.case_number
        case = self.directory / "cases" / f"case_{number:05d}_{key}"
        case.mkdir(parents=True)
        save_json(case / "inputs.json", {"point": asdict(obs), "parameters": params, "mesh_level": mesh.level})
        started = time.monotonic()
        iterations = self.options.max_iterations
        required = list(obs.quantities)
        # Extra CL/CD checks prevent optimizing a stable drag with drifting lift.
        required = list(dict.fromkeys(["cl", "cd", *required]))
        if self.transient:
            result = self._transient_case(case, mesh, params, obs, number, started, required)
            save_json(case / "result.json", asdict(result))
            with self.lock:
                self.cache[key] = result
            self.emit({"stage": "solve", "message": f"{obs.name}, mesh {mesh.level}: transient averages and time-step checks passed.",
                       "case": {"point": obs.name, "level": mesh.level, "cells": mesh.cells, "nodes": mesh.nodes, **asdict(result)}})
            return result
        attempt = case / "run"
        attempt.mkdir()
        local_mesh = attempt / "mesh.su2"
        try:
            os.link(mesh.path, local_mesh)
        except OSError:
            shutil.copy2(mesh.path, local_mesh)
        history_files = _CaseHistory(attempt)
        solution_signature = self._solution_signature(params, obs)
        initialization = self._initialize_case(attempt, mesh, solution_signature)
        save_json(attempt / "initialization.json", initialization)
        if initialization["mode"] == "previous_mesh":
            self.emit({"stage": "solve", "message": f"{obs.name}: initializing mesh {mesh.level} "
                       f"from converged mesh {initialization['source_level']} solution."})
        self.emit({"stage": "solve", "message": f"{obs.name}: mesh {mesh.level}, up to {iterations} iterations."})
        passed, values, reason, completed = self._solve_attempt(
            history_files, mesh, params, obs, iterations, required, number, started,
            initial_solution=initialization["mode"] == "previous_mesh")
        if not passed:
            raise CaseFailed(f"{obs.name}, mesh {mesh.level}: {reason} Iteration budget exhausted; {attempt}")
        wall_y_plus = surface_y_plus(attempt / "surface_flow.vtk") if self.requires_wall_resolution else None
        result = CaseResult(values, str(attempt), time.monotonic() - started, wall_y_plus)
        save_json(case / "result.json", asdict(result))
        with self.lock:
            self.cache[key] = result
            if self.options.initialize_from_previous_mesh:
                self.converged_solutions.setdefault(solution_signature, {})[mesh.level] = (mesh, result)
        self.emit({"stage": "solve", "message": f"{obs.name}, mesh {mesh.level}: converged "
                   f"after {completed} of {iterations} allowed iterations.",
                   "case": {"point": obs.name, "level": mesh.level, "cells": mesh.cells,
                            "nodes": mesh.nodes, **asdict(result)}})
        return result


def validate_study(config: str, mesh: MeshSettings, parameters: list[Parameter],
                   observations: list[Observation | MeshPoint], options: StudyOptions, *, mesh_only: bool = False) -> None:
    options.resolved_precision(observations).validate()
    values = parse_config(config)
    solver = values.get("SOLVER")
    if solver not in SOLVERS:
        raise ValueError("Mesh optimization supports Euler, Navier-Stokes, RANS or incompressible RANS.")
    if (not mesh_only and solver not in {"RANS", "INC_RANS"}) or (solver in {"RANS", "INC_RANS"} and values.get("KIND_TURB_MODEL") not in {"SA", "SA_NEG", "SST"}):
        raise ValueError("Calibration requires a user-selected RANS model: SA, SA_NEG or SST.")
    time_updates(values)
    if values.get("TIME_DOMAIN", "NO") == "YES":
        if values.get("TIME_MARCHING") not in {"DUAL_TIME_STEPPING-1ST_ORDER", "DUAL_TIME_STEPPING-2ND_ORDER"}:
            raise ValueError("Transient studies require dual time stepping with convergence within each step.")
        if options.initialize_from_previous_mesh:
            raise ValueError("Disable initialization from previous mesh for transient studies; all cases use the same cold start.")
        if values.get("RESTART_SOL", "NO") == "YES":
            raise ValueError("Transient studies start from freestream; disable restart in Run.")
        if float(values.get("UNST_CFL_NUMBER", "0")) != 0:
            raise ValueError("Transient studies require a fixed physical time step (UNST_CFL_NUMBER=0).")
        if physical_steps(values) - integer(values, "WINDOW_START_ITER") < 2 * options.stability_window:
            raise ValueError("Leave at least two study averaging windows after the startup exclusion.")
    transition = values.get("KIND_TRANS_MODEL", "NONE")
    if transition != "NONE" and (transition != "LM" or solver not in {"RANS", "INC_RANS"} or values.get("KIND_TURB_MODEL") != "SST"):
        raise ValueError("Studies support Langtry–Menter transition with SST RANS only.")
    if transition == "LM" and (values.get("LM_OPTIONS", "MENTER_LANGTRY") != "MENTER_LANGTRY" or values.get("SST_OPTIONS") != "V2003m"):
        raise ValueError("SST + LM studies require SST-2003 and MENTER_LANGTRY correlations.")
    if solver == "INC_RANS":
        if values.get("INC_ENERGY_EQUATION", "NO") != "NO" or values.get("INC_DENSITY_MODEL", "CONSTANT") != "CONSTANT" or values.get("VISCOSITY_MODEL") != "CONSTANT_VISCOSITY":
            raise ValueError("Incompressible studies require constant density/viscosity with the energy equation disabled.")
        for key in ("INC_DENSITY_INIT", "MU_CONSTANT", "REF_LENGTH"):
            positive(values, key)
        if any(o.mach is not None for o in observations):
            raise ValueError("Incompressible study points use Reynolds number, not Mach.")
    if (solver != "EULER" and not mesh.boundary_layer_enabled) or mesh.element_order != 1:
        raise ValueError("Enable boundary-layer meshing and use linear elements in the Mesh tab.")
    if len({p.key for p in parameters}) != len(parameters):
        raise ValueError("Select each calibration parameter only once.")
    for parameter in parameters:
        parameter.validate(values["KIND_TURB_MODEL"])
    if not mesh_only and (not parameters or len(parameters) > sum(len(o.values) for o in observations if o.split == "train")):
        raise ValueError("Use at least one parameter and no more parameters than training measurements.")
    if mesh_only:
        if parameters or not observations or not all(isinstance(o, MeshPoint) for o in observations):
            raise ValueError("Mesh-only studies require operating points and no fitted parameters or measurements.")
        if values.get("FIXED_CL_MODE", "NO") == "YES":
            raise ValueError("Mesh optimization uses a fixed angle of attack; disable FIXED_CL_MODE in the Run configuration.")
    # Reject external input assets that cannot safely be reproduced in isolated cases.
    supported = {"MESH_FILENAME", "SOLUTION_FILENAME", "RESTART_FILENAME", "CONV_FILENAME",
                 "VOLUME_FILENAME", "SURFACE_FILENAME"}
    for key in values:
        if "FILENAME" in key and key not in supported:
            raise ValueError(f"Study cases do not support the external/output asset setting {key}; use a self-contained aerodynamic CFG.")
    for key in ("MARKER_INLET_TURBULENT",):
        if key in values:
            raise ValueError(f"Remove {key}; this study calibrates external-flow freestream turbulence.")
    for key in ("TURB_FIXED_VALUES", "WALL_FUNCTIONS"):
        if values.get(key, "NO") == "YES":
            raise ValueError(f"{key}=YES is not supported by this wall-resolved study.")
    if "MARKER_WALL_FUNCTIONS" in values and values["MARKER_WALL_FUNCTIONS"].strip("() ") != "NONE":
        raise ValueError("Remove wall functions for this wall-resolved study.")


def execute_study(directory: Path, backend: Su2StudyBackend, observations: list[Observation | MeshPoint],
                  parameters: list[Parameter], options: StudyOptions, metadata: dict, *, mesh_only: bool = False,
                  setup: dict | None = None) -> dict:
    """Persist inputs, events and failures, including best trials from incomplete work."""
    options = options.resolved_precision(observations)
    validate_study(backend.config, backend.base_mesh, parameters, observations, options, mesh_only=mesh_only)
    directory.mkdir(parents=True, exist_ok=False)
    if setup is not None:
        save_json(directory / "study_setup.json", setup)
    software = {}
    for package in ("whisper-cfd", "gmsh", "numpy"):
        try:
            software[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            software[package] = "unavailable"
    executable_path = Path(backend.executable)
    if executable_path.is_file():
        with executable_path.open("rb") as binary:
            software["solver_executable_sha256"] = hashlib.file_digest(binary, "sha256").hexdigest()
    (directory / "base.cfg").write_text(backend.config, encoding="utf-8")
    with (directory / "airfoil.dat").open("w", encoding="utf-8") as stream:
        stream.write("Study airfoil coordinates in metres\n")
        stream.writelines(f"{x:.16g} {y:.16g}\n" for x, y in backend.coordinates)
    save_json(directory / "study.json", {"schema_version": 1,
        "mode": "mesh_only" if mesh_only else "full_pipeline",
        "created_utc": datetime.now(timezone.utc).isoformat(), "metadata": metadata,
        "observations": [asdict(o) for o in observations], "parameters": [asdict(p) for p in parameters],
        "options": asdict(options), "mesh_settings": asdict(backend.base_mesh),
        "software": software,
        "executable": backend.executable, "execution_mode": backend.execution_mode,
        "mpi": backend.mpi, "processes": backend.processes, "threads": backend.threads})
    original_emit = backend.emit
    event_lock = threading.Lock()
    completed_cases = []
    def emit(event):
        with event_lock:
            with (directory / "events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, allow_nan=False) + "\n")
            if mesh_only and "case" in event:
                completed_cases.append(event["case"])
        original_emit(event)
    backend.emit = emit
    engine = MeshStudyEngine(backend, observations, options, emit) if mesh_only else StudyEngine(backend, observations, parameters, options, emit)
    try:
        result = engine.run()
        # Candidate CFGs for every condition are directly loadable in Run/View.
        export = directory / "candidate"
        export.mkdir()
        mesh = backend.mesh(result["mesh_level"])
        shutil.copy2(mesh.path, export / "mesh.su2")
        save_json(export / "mesh_settings.json", asdict(mesh.settings))
        for index, obs in enumerate(observations):
            if getattr(backend, "transient", False):
                certified = backend.evaluate(mesh, result["parameters"], [obs])[0]
                config = update_config((Path(certified.directory) / "case.cfg").read_text(encoding="utf-8"), {"MESH_FILENAME": "mesh.su2"})
            else:
                config = backend.case_config("mesh.su2", result["parameters"], obs, options.max_iterations)
            (export / f"point_{index + 1:03d}.cfg").write_text(config, encoding="utf-8")
        rows = result["mesh_results"] if mesh_only else result["comparisons"]
        with (directory / ("mesh_results.csv" if mesh_only else "comparison.csv")).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    except Exception as exc:
        result = {"status": "cancelled" if backend.cancel.is_set() else
                  ("limit_reached" if isinstance(exc, StudyStopped) else "failed"),
                  "reason": str(exc), "grid_history": engine.grid_records,
                  "fit_history": engine.fit_records, "warnings": engine.warnings}
    result["seconds"] = time.monotonic() - backend.started
    if mesh_only:
        result["completed_cases"] = completed_cases
    result["mode"] = "mesh_only" if mesh_only else "full_pipeline"
    result["simulation_type"] = "transient" if getattr(backend, "transient", False) else "steady"
    result["coefficient_basis"] = "post-start windowed time averages" if getattr(backend, "transient", False) else "steady coefficients"
    result["directory"] = str(directory)
    save_json(directory / "report.json", result)
    return result
