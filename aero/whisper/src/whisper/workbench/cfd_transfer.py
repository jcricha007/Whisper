"""Portable 2D calibration provenance and explicit external 3D SU2 case preparation.

This module intentionally uses only the standard library: preparing a case does
not import Gmsh, Tk, or a solver, and never runs CFD.
"""
from __future__ import annotations

from datetime import datetime, timezone
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
from typing import Mapping

from .cfd_run import DEFAULT_CONFIG, parse_config, update_config

PARAMETERS = {
    "SA": ("FREESTREAM_NU_FACTOR",),
    "SA_NEG": ("FREESTREAM_NU_FACTOR",),
    "SST": ("FREESTREAM_TURBULENCEINTENSITY", "FREESTREAM_TURB2LAMVISCRATIO"),
}
TURBULENCE_DEFAULTS = {"FREESTREAM_NU_FACTOR": 3.0,
                      "FREESTREAM_TURBULENCEINTENSITY": 0.05,
                      "FREESTREAM_TURB2LAMVISCRATIO": 10.0}
MODEL_KEYS = ("SOLVER", "KIND_TURB_MODEL", "SA_OPTIONS", "SST_OPTIONS",
              "KIND_TRANS_MODEL", "FLUID_MODEL", "GAMMA_VALUE", "GAS_CONSTANT",
              "VISCOSITY_MODEL", "MU_CONSTANT", "MU_REF", "MU_T_REF", "SUTHERLAND_CONSTANT",
              "CONDUCTIVITY_MODEL", "THERMAL_CONDUCTIVITY_CONSTANT", "PRANDTL_LAM",
              "TURBULENT_CONDUCTIVITY_MODEL", "PRANDTL_TURB")
NUMERICAL_KEYS = ("NUM_METHOD_GRAD", "CONV_NUM_METHOD_FLOW", "JST_SENSOR_COEFF",
                  "ENTROPY_FIX_COEFF", "CENTRAL_JACOBIAN_FIX_FACTOR",
                  "MUSCL_FLOW", "SLOPE_LIMITER_FLOW", "TIME_DISCRE_FLOW",
                  "CONV_NUM_METHOD_TURB", "MUSCL_TURB", "SLOPE_LIMITER_TURB", "MUSCL_KAPPA_TURB",
                  "TIME_DISCRE_TURB", "CFL_REDUCTION_TURB", "CFL_NUMBER", "CFL_ADAPT", "CFL_ADAPT_PARAM",
                  "LINEAR_SOLVER", "LINEAR_SOLVER_PREC", "LINEAR_SOLVER_ERROR",
                  "LINEAR_SOLVER_ITER", "MGLEVEL", "MGCYCLE")
TARGET_KEYS = ("MACH_NUMBER", "AOA", "SIDESLIP_ANGLE", "FREESTREAM_TEMPERATURE",
               "REYNOLDS_NUMBER", "REYNOLDS_LENGTH", "REF_AREA", "REF_LENGTH",
               "REF_ORIGIN_MOMENT_X", "REF_ORIGIN_MOMENT_Y", "REF_ORIGIN_MOMENT_Z")
DISCLAIMER = "2D calibration does not validate this 3D case. Check 3D grid/domain independence, wall y+, force stability and relevant experimental data."


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _finite(value, key: str, *, positive: bool = False) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a finite number.") from exc
    if not math.isfinite(number) or (positive and number <= 0):
        raise ValueError(f"{key} must be {'positive and ' if positive else ''}finite.")
    return number


def validate_profile(profile: dict) -> None:
    if not isinstance(profile, dict):
        raise ValueError("Calibration profile must be a JSON object.")
    if profile.get("schema_version") != 1 or profile.get("kind") != "whisper_2d_calibration":
        raise ValueError("Choose a Whisper 2D calibration profile.")
    model = profile.get("model", {})
    if any(not isinstance(profile.get(key, {}), dict) for key in ("model", "numerics", "source", "turbulence")):
        raise ValueError("Profile model, numerics, source and turbulence must be objects.")
    family = model.get("KIND_TURB_MODEL")
    if model.get("SOLVER") != "RANS" or family not in PARAMETERS:
        raise ValueError("Only SA, SA_NEG and SST RANS calibration profiles are supported.")
    if set(model) - set(MODEL_KEYS) or set(profile.get("numerics", {})) - set(NUMERICAL_KEYS):
        raise ValueError("Profile contains unsupported model or numerical settings.")
    if model.get("KIND_TRANS_MODEL", "NONE") != "NONE":
        raise ValueError("Transition-model transfer is not supported.")
    if model.get("FLUID_MODEL", "STANDARD_AIR") not in {"STANDARD_AIR", "IDEAL_GAS"}:
        raise ValueError("Transfer supports standard air or ideal gas, not real-gas/property-table models.")
    if model.get("VISCOSITY_MODEL", "SUTHERLAND") not in {"SUTHERLAND", "CONSTANT_VISCOSITY"}:
        raise ValueError("Transfer supports Sutherland or constant viscosity only.")
    if model.get("CONDUCTIVITY_MODEL", "CONSTANT_PRANDTL") not in {"CONSTANT_PRANDTL", "CONSTANT_CONDUCTIVITY"}:
        raise ValueError("Unsupported source conductivity model.")
    for group in (model, profile.get("numerics", {})):
        for key, value in group.items():
            if not isinstance(value, str) or any(c in value for c in "\r\n%="):
                raise ValueError(f"Invalid profile setting {key}.")
    if profile.get("source", {}).get("status") not in {"validated", "calibrated_no_holdout"} or profile["source"].get("fit_met") is not True:
        raise ValueError("A successful, final-mesh-verified 2D fit is required for transfer.")
    if profile["source"]["status"] == "validated" and profile["source"].get("validation_met") is not True:
        raise ValueError("A validated source must report successful held-out validation.")
    observations = profile["source"].get("observations", [])
    if not isinstance(observations, list) or any(not isinstance(row, dict) for row in observations):
        raise ValueError("Source observations must be a list of objects.")
    for row in observations:
        for key in ("mach", "reynolds", "alpha"):
            if row.get(key) is not None:
                _finite(row[key], f"Source {key}", positive=key != "alpha")
    values = profile.get("turbulence", {})
    if set(values) != set(PARAMETERS[family]):
        raise ValueError("Profile must contain all and only the model's turbulence inputs.")
    for key, value in values.items():
        number = _finite(value, key, positive=True)
        if key == "FREESTREAM_TURBULENCEINTENSITY" and number > 1:
            raise ValueError("Turbulence intensity is a fraction and must be <= 1.")


def profile_from_study(report_path: Path) -> dict:
    """Build from retained study files, not untrusted absolute paths in a report."""
    report_path = report_path.resolve()
    directory = report_path.parent
    report = json.loads(report_path.read_text(encoding="utf-8"))
    study = json.loads((directory / "study.json").read_text(encoding="utf-8"))
    if not isinstance(report, dict) or not isinstance(study, dict):
        raise ValueError("Study and report must be JSON objects.")
    config_path = directory / "base.cfg"
    config = parse_config(config_path.read_text(encoding="utf-8"))
    if report.get("mode", "full_pipeline") != "full_pipeline" or study.get("mode", "full_pipeline") != "full_pipeline":
        raise ValueError("Mesh-only studies do not contain experimental calibration.")
    family = config.get("KIND_TURB_MODEL")
    if family not in PARAMETERS:
        raise ValueError("Unsupported source turbulence model.")
    fitted = report.get("parameters", {})
    if not isinstance(fitted, dict):
        raise ValueError("Report parameters must be an object.")
    defaults = {key: TURBULENCE_DEFAULTS[key] for key in PARAMETERS[family]
                if key not in config and key not in fitted}
    turbulence = {key: float(config.get(key, TURBULENCE_DEFAULTS[key])) for key in PARAMETERS[family]}
    turbulence.update(fitted)
    observations = study.get("observations", [])
    profile = {
        "schema_version": 1, "kind": "whisper_2d_calibration",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": {key: config[key] for key in MODEL_KEYS if key in config},
        "numerics": {key: config[key] for key in NUMERICAL_KEYS if key in config},
        "turbulence": turbulence,
        "source": {"directory": str(directory), "status": report.get("status"),
                   "fit_met": report.get("fit_met"), "validation_met": report.get("validation_met"),
                   "mesh_level": report.get("mesh_level"), "metadata": study.get("metadata", {}),
                   "software": study.get("software", {}), "observations": observations,
                   "implicit_turbulence_defaults": defaults,
                   "conditions_and_references": {key: config[key] for key in TARGET_KEYS if key in config},
                   "wall_assumptions": {key: value for key, value in config.items()
                                        if key in {"MARKER_HEATFLUX", "MARKER_ISOTHERMAL", "WALL_FUNCTIONS", "MARKER_WALL_FUNCTIONS", "TURB_FIXED_VALUES"}},
                   "parameter_bounds": study.get("parameters", []),
                   "warnings": report.get("warnings", []),
                   "files": {name: digest(directory / name) for name in
                             ("report.json", "study.json", "base.cfg", "airfoil.dat")}},
        "limitations": [DISCLAIMER, "Fitted turbulence inputs represent source inflow assumptions; review facility, trip/transition and target flow conditions."],
    }
    validate_profile(profile)
    return profile


def read_profile(path: Path) -> dict:
    profile = json.loads(path.read_text(encoding="utf-8"))
    validate_profile(profile)
    return profile


def inspect_3d_mesh(path: Path, *, stream=None, checkpoint=lambda: None, with_cell_types=False,
                    geometry=None) -> dict:
    """Stream ASCII SU2 topology; reject 2D, multizone and malformed sections."""
    dimension = None
    nodes = cells = 0
    markers = {}
    volumes = {10: 0, 12: 0, 13: 0, 14: 0}
    seen = set()
    max_node = -1
    with (path.open(encoding="utf-8-sig") if stream is None else nullcontext(stream)) as stream:
        def line():
            for raw in stream:
                value = raw.split("%", 1)[0].strip()
                if value:
                    return value
            raise ValueError("Truncated SU2 mesh.")
        def count_rows(count, types=None, marker=None):
            nonlocal max_node
            if count <= 0:
                raise ValueError("Mesh sections must be nonempty.")
            for index in range(count):
                if index % 1024 == 0: checkpoint()
                row = line().split()
                if "=" in " ".join(row):
                    raise ValueError("Truncated mesh section.")
                if types:
                    kind = int(row[0])
                    if kind not in types:
                        raise ValueError("Mesh contains unsupported element dimensionality/type.")
                    if with_cell_types and kind in volumes:
                        volumes[kind] += 1
                    size = {5: 3, 9: 4, 10: 4, 12: 8, 13: 6, 14: 5}[kind]
                    if len(row) not in {size + 1, size + 2}:
                        raise ValueError("Mesh element has incomplete connectivity.")
                    indices = [int(value) for value in row[1:size + 1]]
                    if min(indices) < 0:
                        raise ValueError("Mesh node indices cannot be negative.")
                    max_node = max(max_node, max(indices))
                    if geometry is not None:
                        geometry.element(kind, indices, marker)
                else:
                    if len(row) not in {3, 4}:
                        raise ValueError("3D mesh points require three coordinates.")
                    xyz = [_finite(coordinate, "Mesh coordinate") for coordinate in row[:3]]
                    if geometry is not None:
                        if len(row) == 4 and int(row[3]) != index:
                            raise ValueError("Layer review requires ordered, zero-based point IDs.")
                        geometry.point(xyz)
        for raw in stream:
            value = raw.split("%", 1)[0].strip()
            if not value or "=" not in value:
                continue
            key, item = [part.strip() for part in value.split("=", 1)]
            if key in {"NDIME", "NELEM", "NPOIN", "NMARK"}:
                if key in seen:
                    raise ValueError(f"Duplicate mesh section {key}.")
                seen.add(key)
            if key in {"NZONE", "IZONE"}:
                raise ValueError("Only single-zone ASCII SU2 meshes are supported.")
            if key == "NDIME":
                if dimension is not None or int(item) != 3:
                    raise ValueError("Choose a separate 3D mesh with NDIME=3.")
                dimension = 3
            elif key == "NELEM":
                cells = int(item)
                count_rows(cells, {10, 12, 13, 14})
            elif key == "NPOIN":
                nodes = int(item.split()[0])
                count_rows(nodes)
            elif key == "NMARK":
                for _ in range(int(item)):
                    tag = line().split("=", 1)
                    if len(tag) != 2 or tag[0].strip() != "MARKER_TAG":
                        raise ValueError("Expected MARKER_TAG in SU2 mesh.")
                    name = tag[1].strip()
                    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in markers:
                        raise ValueError("Mesh marker names must be unique SU2-safe tokens.")
                    section = line().split("=", 1)
                    if len(section) != 2 or section[0].strip() != "MARKER_ELEMS":
                        raise ValueError("Expected MARKER_ELEMS in SU2 mesh.")
                    count = int(section[1])
                    count_rows(count, {5, 9}, name)
                    markers[name] = count
    if dimension != 3 or not nodes or not cells or not markers:
        raise ValueError("Mesh must contain 3D cells, points and boundary markers.")
    if max_node >= nodes:
        raise ValueError("Mesh connectivity references a nonexistent point.")
    topology = {"dimension": 3, "nodes": nodes, "cells": cells, "markers": markers}
    if with_cell_types:
        topology["cell_types"] = dict(tetrahedra=volumes[10], hexahedra=volumes[12],
                                      prisms=volumes[13], pyramids=volumes[14])
    return topology


def build_3d_case(profile: dict, mesh_path: Path, target: Mapping[str, str], *,
                  walls: list[str], farfield: list[str], symmetry: list[str],
                  turbulence: Mapping[str, float] | None, reuse_reason: str,
                  carry_numerics: bool = False, numerical_overrides: Mapping[str, str] | None = None,
                  wall_temperature: float | None = None, iterations: int = 1000,
                  time_inputs: Mapping[str, str] | None = None) -> tuple[str, dict]:
    validate_profile(profile)
    topology = inspect_3d_mesh(mesh_path, with_cell_types=True)
    all_names = walls + farfield + symmetry
    if not walls or not farfield or len(all_names) != len(set(all_names)) or set(all_names) != set(topology["markers"]):
        raise ValueError("Assign every mesh marker exactly once to wall, farfield or symmetry; wall and farfield are required.")
    if set(target) != set(TARGET_KEYS):
        raise ValueError("Explicit target conditions and all 3D reference quantities are required.")
    conditions = {key: f"{_finite(value, key, positive=key not in {'AOA', 'SIDESLIP_ANGLE', 'REF_ORIGIN_MOMENT_X', 'REF_ORIGIN_MOMENT_Y', 'REF_ORIGIN_MOMENT_Z'}):.16g}"
                  for key, value in target.items()}
    if not reuse_reason.strip():
        raise ValueError("Document target geometry, inflow/transition assumptions and the reason to reuse or replace turbulence inputs.")
    selected = dict(profile["turbulence"] if turbulence is None else turbulence)
    checked = dict(profile, turbulence=selected)
    validate_profile(checked)
    if isinstance(iterations, bool) or int(iterations) != iterations or iterations <= 0:
        raise ValueError("Iterations must be a positive integer.")
    overrides = dict(numerical_overrides or {})
    if set(overrides) - set(NUMERICAL_KEYS):
        raise ValueError("Numerical overrides cannot change physics, geometry or reference values.")
    for key, value in overrides.items():
        if not isinstance(value, str) or not value.strip() or any(c in value for c in "\r\n%="):
            raise ValueError(f"Invalid numerical override {key}.")
    numeric = dict(profile["numerics"] if carry_numerics else {})
    numeric.update(overrides)
    for key in ("CFL_NUMBER", "LINEAR_SOLVER_ERROR"):
        if key in numeric:
            _finite(numeric[key], key, positive=True)
    for key in ("LINEAR_SOLVER_ITER", "MGLEVEL"):
        if key in numeric:
            number = _finite(numeric[key], key)
            if number < (1 if key == "LINEAR_SOLVER_ITER" else 0) or number != int(number):
                raise ValueError(f"{key} must be an integer in its valid range.")
    updates = dict(profile["model"], **numeric, **conditions)
    updates.update({key: f"{float(value):.16g}" for key, value in selected.items()})
    marker_list = lambda names: "( " + ", ".join(names or ["NONE"]) + " )"
    updates.update({"MESH_FILENAME": "mesh.su2", "MESH_FORMAT": "SU2", "SYSTEM_MEASUREMENTS": "SI",
                    "INIT_OPTION": "REYNOLDS", "FREESTREAM_OPTION": "TEMPERATURE_FS",
                    "MATH_PROBLEM": "DIRECT", "RESTART_SOL": "NO", "TIME_DOMAIN": "NO",
                    "MARKER_EULER": "( NONE )", "MARKER_FAR": marker_list(farfield),
                    "MARKER_SYM": marker_list(symmetry), "MARKER_MONITORING": marker_list(walls),
                    "MARKER_PLOTTING": marker_list(walls), "ITER": str(iterations),
                    "HISTORY_OUTPUT": "( ITER, RMS_RES, AERO_COEFF )",
                    "VOLUME_OUTPUT": "( COORDINATES, SOLUTION, PRIMITIVE )",
                    "OUTPUT_FILES": "( RESTART, PARAVIEW, SURFACE_PARAVIEW_ASCII, SURFACE_CSV )"})
    if wall_temperature is None:
        updates["MARKER_HEATFLUX"] = "( " + ", ".join(f"{name}, 0.0" for name in walls) + " )"
        updates["MARKER_ISOTHERMAL"] = "( NONE )"
    else:
        temperature = _finite(wall_temperature, "Wall temperature", positive=True)
        updates["MARKER_ISOTHERMAL"] = "( " + ", ".join(f"{name}, {temperature:.16g}" for name in walls) + " )"
        updates["MARKER_HEATFLUX"] = "( NONE )"
    from .cfd_time import TIME_DEFAULTS, time_updates
    if set(time_inputs or {}) - TIME_DEFAULTS.keys():
        raise ValueError("Unknown target physical-time input.")
    times = time_updates({**updates, **(time_inputs or {}), "RESTART_SOL": "NO"})
    updates.update(times)
    if times["TIME_DOMAIN"] == "YES":
        updates.update(ITER=None, HISTORY_OUTPUT="( ITER, CUR_TIME, TIME_STEP, RMS_RES, AERO_COEFF, TAVG_AERO_COEFF )",
                       HISTORY_WRT_FREQ_INNER="1", HISTORY_WRT_FREQ_TIME="1")
    # Never inherit the source CFG wholesale: no 2D markers/references/restart paths.
    config = "% " + DISCLAIMER + "\n" + update_config(DEFAULT_CONFIG, updates)
    warnings = [DISCLAIMER, "Reynolds initialization sets density/pressure from Reynolds number, length, Mach and temperature; source tunnel pressure is not copied."]
    if profile["source"].get("implicit_turbulence_defaults"):
        warnings.append("Source CFG omitted fixed turbulence inputs; documented SU2 defaults were made explicit. Confirm them for the source solver version: " + str(profile["source"]["implicit_turbulence_defaults"]))
    if profile["source"]["status"] == "calibrated_no_holdout":
        warnings.append("Source fit has no independent held-out validation.")
    if turbulence is None:
        warnings.append("Source experiment's fitted turbulence boundary inputs reused as an explicit target assumption.")
    observations = profile["source"].get("observations", [])
    for key, source_key in (("MACH_NUMBER", "mach"), ("REYNOLDS_NUMBER", "reynolds"), ("AOA", "alpha")):
        values = [float(row[source_key]) for row in observations if row.get(source_key) is not None]
        if values and not min(values) <= float(conditions[key]) <= max(values):
            warnings.append(f"Target {key} is outside source observed range [{min(values):g}, {max(values):g}].")
    audit = {"schema_version": 1, "kind": "whisper_3d_transfer", "validation_status": "unvalidated_3d",
             "source_profile": profile, "mesh": dict(topology, path=str(mesh_path.resolve()), sha256=digest(mesh_path)),
             "target": conditions, "boundaries": {"wall": walls, "farfield": farfield, "symmetry": symmetry},
             "wall_temperature_k": wall_temperature, "turbulence": selected,
             "turbulence_policy": "reuse_source" if turbulence is None else "target_override",
             "rationale": reuse_reason.strip(), "carry_source_numerics": carry_numerics,
             "numerical_overrides": overrides, "warnings": warnings,
             "physical_time": {key: value for key, value in times.items() if value is not None},
             "config_sha256": hashlib.sha256(config.encode("utf-8")).hexdigest()}
    # The isolated STEP worker imports only the topology reader from this
    # module. Desktop planning belongs to the case builder and its runtime.
    from .cfd_resources import add_mesh_guidance
    add_mesh_guidance(audit, config)
    return config, audit


def write_3d_case(directory: Path, mesh_path: Path, config: str, audit: dict) -> Path:
    """Create a new portable folder; never overwrite a source or existing case."""
    if digest(mesh_path) != audit["mesh"]["sha256"]:
        raise ValueError("Mesh changed after review; prepare the case again.")
    directory.mkdir(parents=True, exist_ok=False)
    shutil.copy2(mesh_path, directory / "mesh.su2")
    if digest(directory / "mesh.su2") != audit["mesh"]["sha256"]:
        raise ValueError("Mesh changed while copying; case is incomplete.")
    manifest_name = "case.json" if audit.get("kind") == "whisper_3d_case" else "transfer.json"
    (directory / manifest_name).write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    path = directory / "case.cfg"
    path.write_text(config, encoding="utf-8", newline="\n")
    return path
