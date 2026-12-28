"""SU2 configuration-file editing and process-launch helpers."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
from typing import Mapping


CFG_ASSIGNMENT = re.compile(r"^(?P<indent>\s*)(?P<key>[A-Za-z][A-Za-z0-9_]*)\s*=.*$")
UNSAFE_SU2_FILENAME = re.compile(r"[^A-Za-z0-9._-]+")
GENERATED_SETTINGS_HEADER = "% -------- WHISPER GUI SETTINGS --------%"


DEFAULT_CONFIG = """%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Whisper SU2 case
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% -------------------------- PHYSICAL PROBLEM --------------------------------%
SOLVER= EULER
MATH_PROBLEM= DIRECT
RESTART_SOL= NO
SOLUTION_FILENAME= solution_flow

% -------------------------- FREESTREAM --------------------------------------%
MACH_NUMBER= 0.8
AOA= 0.0
FREESTREAM_PRESSURE= 101325.0
FREESTREAM_TEMPERATURE= 288.15
GAMMA_VALUE= 1.4
GAS_CONSTANT= 287.058

% -------------------------- REFERENCE VALUES --------------------------------%
REF_ORIGIN_MOMENT_X= 0.25
REF_ORIGIN_MOMENT_Y= 0.0
REF_ORIGIN_MOMENT_Z= 0.0
REF_LENGTH= 1.0
REF_AREA= 1.0
REF_DIMENSIONALIZATION= DIMENSIONAL

% -------------------------- BOUNDARIES --------------------------------------%
MARKER_EULER= ( airfoil )
MARKER_HEATFLUX= ( NONE )
MARKER_ISOTHERMAL= ( NONE )
MARKER_FAR= ( farfield )
MARKER_PLOTTING= ( airfoil )
MARKER_MONITORING= ( airfoil )

% -------------------------- NUMERICAL METHOD --------------------------------%
NUM_METHOD_GRAD= WEIGHTED_LEAST_SQUARES
CONV_NUM_METHOD_FLOW= JST
JST_SENSOR_COEFF= ( 0.5, 0.02 )
MUSCL_FLOW= NO
SLOPE_LIMITER_FLOW= VENKATAKRISHNAN
TIME_DISCRE_FLOW= EULER_IMPLICIT
CFL_NUMBER= 15.0
CFL_ADAPT= NO
CFL_ADAPT_PARAM= ( 0.1, 2.0, 1.0, 100.0 )
ITER= 500
LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_PREC= ILU
LINEAR_SOLVER_ERROR= 1E-6
LINEAR_SOLVER_ITER= 10
MGLEVEL= 0
MGCYCLE= V_CYCLE

% -------------------------- CONVERGENCE -------------------------------------%
CONV_FIELD= RMS_DENSITY
CONV_RESIDUAL_MINVAL= -8
CONV_STARTITER= 10
CONV_CAUCHY_ELEMS= 100
CONV_CAUCHY_EPS= 1E-6

% -------------------------- INPUT / OUTPUT ----------------------------------%
MESH_FILENAME= mesh.su2
MESH_FORMAT= SU2
TABULAR_FORMAT= CSV
CONV_FILENAME= history
RESTART_FILENAME= restart_flow
VOLUME_FILENAME= flow
SURFACE_FILENAME= surface_flow
OUTPUT_WRT_FREQ= 100
OUTPUT_FILES= ( RESTART, PARAVIEW, SURFACE_CSV )
SCREEN_OUTPUT= ( INNER_ITER, WALL_TIME, RMS_RES, LIFT, DRAG )
"""


def wall_visualization_updates(config: Mapping[str, str]) -> dict[str, str]:
    """Retain chosen products/fields while making viscous wall y+ viewable."""
    if config.get("SOLVER", "EULER") == "EULER":
        return {}
    def items(key, default):
        return [item.strip() for item in config.get(key, default).strip("() ").split(",")
                if item.strip() and item.strip() != "NONE"]
    products = items("OUTPUT_FILES", "( RESTART, PARAVIEW, SURFACE_CSV )")
    fields = items("VOLUME_OUTPUT", "( COORDINATES, SOLUTION, PRIMITIVE )")
    updates = {}
    if "SURFACE_PARAVIEW_ASCII" not in products:
        frequencies = items("OUTPUT_WRT_FREQ", "100")
        if len(frequencies) > 2 and len(frequencies) == len(products):
            updates["OUTPUT_WRT_FREQ"] = "( " + ", ".join([*frequencies, frequencies[-1]]) + " )"
        products.append("SURFACE_PARAVIEW_ASCII")
    if "PRIMITIVE" not in fields and "Y_PLUS" not in fields:
        fields.append("Y_PLUS")
    updates.update(OUTPUT_FILES="( " + ", ".join(products) + " )",
                   VOLUME_OUTPUT="( " + ", ".join(fields) + " )")
    return updates


def parse_config(text: str) -> dict[str, str]:
    """Return active SU2 assignments while ignoring comments and preserving text elsewhere."""
    values: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("%"):
            continue
        active = line.split("%", 1)[0]
        match = CFG_ASSIGNMENT.match(active)
        if not match:
            continue
        key = match.group("key").upper()
        values[key] = active.split("=", 1)[1].strip()
    return values


def strip_generated_settings(text: str) -> str:
    """Remove the legacy block appended by early versions of the CFD GUI."""
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.strip() == GENERATED_SETTINGS_HEADER:
            return "\n".join(lines[:index]).rstrip() + "\n"
    return text


def update_config(text: str, values: Mapping[str, str | None]) -> str:
    """Update keys in place, append missing keys, and remove keys assigned None."""
    text = strip_generated_settings(text)
    removed = {key.upper() for key, value in values.items() if value is None}
    normalized = {key.upper(): str(value).strip() for key, value in values.items() if value is not None}
    found: set[str] = set()
    output: list[str] = []
    for line in text.splitlines():
        active = line.split("%", 1)[0]
        match = CFG_ASSIGNMENT.match(active)
        if match:
            key = match.group("key").upper()
            if key in removed:
                continue
            if key in normalized:
                suffix = ""
                if "%" in line:
                    suffix = "  %" + line.split("%", 1)[1]
                output.append(f"{match.group('indent')}{key}= {normalized[key]}{suffix}")
                found.add(key)
                continue
        output.append(line)
    missing = [key for key in normalized if key not in found]
    if missing:
        output.append("")
        output.extend(f"{key}= {normalized[key]}" for key in missing)
    return "\n".join(output).rstrip() + "\n"


def find_executable(name: str) -> str:
    """Return an executable on PATH, accepting Windows' implicit .exe suffix."""
    discovered = shutil.which(name) or shutil.which(f"{name}.exe")
    if discovered:
        return discovered
    su2_run = os.environ.get("SU2_RUN", "").strip()
    if su2_run:
        for filename in (name, f"{name}.exe"):
            candidate = Path(su2_run) / filename
            if candidate.is_file():
                return str(candidate)
    return ""


def relative_mesh_value(mesh_path: Path, config_path: Path) -> str:
    """Return a portable mesh path relative to the configuration directory."""
    relative = os.path.relpath(mesh_path.resolve(), config_path.resolve().parent)
    return Path(relative).as_posix()


def safe_su2_filename(filename: str) -> str:
    """Return a whitespace-free filename that SU2 can parse as one string value."""
    path = Path(filename)
    safe_stem = UNSAFE_SU2_FILENAME.sub("_", path.stem).strip("._-") or "mesh"
    safe_suffix = UNSAFE_SU2_FILENAME.sub("_", path.suffix)
    return f"{safe_stem}{safe_suffix}"


def openmp_thread_count(enabled: bool, value: str) -> int:
    """Ignore the stored count when disabled; reject invalid enabled counts."""
    if not enabled:
        return 1
    try:
        threads = int(value)
    except (ValueError, TypeError):
        raise ValueError("OpenMP threads must be a positive whole number.") from None
    if threads < 1:
        raise ValueError("OpenMP threads must be a positive whole number.")
    return threads


def build_su2_command(
    config_path: Path,
    su2_executable: str,
    *,
    execution_mode: str = "serial",
    mpi_executable: str = "",
    processes: int = 1,
    threads: int = 1,
) -> list[str]:
    """Build a serial or MPI invocation with an explicit OpenMP thread count."""
    if not su2_executable.strip():
        raise ValueError("Choose the SU2_CFD executable or add it to PATH.")
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError("OpenMP threads must be a positive whole number.")
    solver = [su2_executable, "--threads", str(threads), config_path.name]
    if execution_mode == "serial":
        return solver
    if execution_mode != "MPI":
        raise ValueError("Execution mode must be serial or MPI.")
    if processes < 2:
        raise ValueError("MPI execution requires at least two processes.")
    if not mpi_executable.strip():
        raise ValueError("Choose mpiexec/mpirun or add it to PATH.")
    return [mpi_executable, "-n", str(processes), *solver]
