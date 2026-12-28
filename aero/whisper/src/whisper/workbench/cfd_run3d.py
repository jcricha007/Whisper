"""Standalone 3D external-flow SU2 configuration generation from UI inputs."""
from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Mapping

from .cfd_run import DEFAULT_CONFIG, update_config
from .cfd_resources import add_mesh_guidance
from .cfd_models import MODEL_DEFAULTS, SOLVERS, model_updates
from .cfd_numerics import (FLOW_SCHEMES, NUMERICS_DEFAULTS, flow_numerics_fields, flow_numerics_updates,
                          TURB_NUMERICS_DEFAULTS, TURB_NUMERICS_CHOICES,
                          turbulence_numerics_fields, turbulence_numerics_updates)
from .cfd_time import TIME_DEFAULTS, TIME_CHOICES, time_updates
from .cfd_transfer import PARAMETERS, _finite, digest, inspect_3d_mesh


def read_design_references(path: Path) -> dict[str, str]:
    """Read saved workflow wing references without rebuilding or changing the design."""
    if path.suffix.lower() == '.json':
        from .cfd_helix_references import read_geometry_references
        return read_geometry_references(path)
    import yaml

    try:
        design = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid design YAML: {exc}") from exc
    if not isinstance(design, dict) or not isinstance(design.get("wing"), dict):
        raise ValueError("Choose an aircraft workflow design YAML containing a wing section.")
    wing = design["wing"]
    references = {}
    for source, target in (("reference_area_m2", "REF_AREA"), ("mean_aerodynamic_chord_m", "REF_LENGTH")):
        value = wing.get(source)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"wing.{source} must be a positive finite number. Open and save the design in the aircraft workflow to update its wing references.")
        references[target] = str(value)
    return references


class ReferenceInputError(ValueError):
    def __init__(self, key, message):
        self.key = key
        super().__init__(message)


def validate_reference_inputs(values):
    labels = {'REF_AREA': 'Force reference area (m²)', 'REF_LENGTH': 'Moment reference length (m)',
              **{f'REF_ORIGIN_MOMENT_{axis}': f'Moment origin {axis} (m)' for axis in 'XYZ'}}
    for key, label in labels.items():
        value = values.get(key, '')
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = float('nan')
        positive = key in ('REF_AREA', 'REF_LENGTH')
        if not math.isfinite(number) or (positive and number <= 0):
            requirement = 'a positive finite number' if positive else 'a finite number'
            raise ReferenceInputError(key, f'{label} ({key}) is missing or invalid. Enter {requirement} in '
                'Run → Physics & references → Force & moment references. '
                'Use Import HELIX / design references with the matching HELIX JSON + CSV geometry export, '
                'or link a new HELIX CFD STEP with its .validation.json file. Older STEP exports may not contain these values.')


def suggest_boundary_assignments(markers):
    """Suggest recognizable names, leaving unknown or ambiguous roles unassigned."""
    aliases = {
        "wall": {"wall", "walls", "aircraft", "airfoil", "body", "wing", "fuselage", "tail"},
        "farfield": {"farfield", "far", "outer", "freestream", "infinity"},
        "symmetry": {"symmetry", "sym", "symplane"},
    }
    assignments = {role: [] for role in aliases}
    unknown = []
    for name in markers:
        tokens = set(re.split(r"[_.-]+", name.lower()))
        roles = [role for role, words in aliases.items() if tokens & words]
        if len(roles) == 1:
            assignments[roles[0]].append(name)
        else:
            unknown.append(name)
    return assignments, unknown


DEFAULT_VALUES = {
    "SOLVER": "EULER", "KIND_TURB_MODEL": "SA", "INIT_OPTION": "REYNOLDS",
    "MACH_NUMBER": "0.3", "AOA": "0", "SIDESLIP_ANGLE": "0",
    "FREESTREAM_TEMPERATURE": "288.15", "FREESTREAM_PRESSURE": "101325",
    "REYNOLDS_NUMBER": "1000000", "REYNOLDS_LENGTH": "",
    "REF_AREA": "", "REF_LENGTH": "", "REF_ORIGIN_MOMENT_X": "0",
    "REF_ORIGIN_MOMENT_Y": "0", "REF_ORIGIN_MOMENT_Z": "0",
    "FLUID_MODEL": "STANDARD_AIR", "GAMMA_VALUE": "1.4", "GAS_CONSTANT": "287.058",
    "FREESTREAM_NU_FACTOR": "3", "FREESTREAM_TURBULENCEINTENSITY": "0.05",
    "FREESTREAM_TURB2LAMVISCRATIO": "10", "SA_OPTIONS": "NONE", "SST_OPTIONS": "NONE",
    "NUM_METHOD_GRAD": "WEIGHTED_LEAST_SQUARES", "CONV_NUM_METHOD_FLOW": "ROE",
    "MUSCL_FLOW": "YES", "SLOPE_LIMITER_FLOW": "VENKATAKRISHNAN",
    "CFL_NUMBER": "3", "TIME_DISCRE_FLOW": "EULER_IMPLICIT",
    "LINEAR_SOLVER": "FGMRES", "LINEAR_SOLVER_PREC": "ILU", "LINEAR_SOLVER_ERROR": "1e-6",
    "LINEAR_SOLVER_ITER": "10", "MGLEVEL": "0", "ITER": "1000",
    "CONV_FIELD": "RMS_DENSITY", "CONV_RESIDUAL_MINVAL": "-8", "CONV_STARTITER": "100",
    "CONV_CAUCHY_ELEMS": "100", "CONV_CAUCHY_EPS": "1e-6", "OUTPUT_WRT_FREQ": "100",
}
CHOICES = {
    "SOLVER": SOLVERS,
    "KIND_TURB_MODEL": ("SA", "SA_NEG", "SST"),
    "INIT_OPTION": ("REYNOLDS", "TD_CONDITIONS"),
    "FLUID_MODEL": ("STANDARD_AIR", "IDEAL_GAS"),
    "NUM_METHOD_GRAD": ("GREEN_GAUSS", "WEIGHTED_LEAST_SQUARES"),
    "CONV_NUM_METHOD_FLOW": FLOW_SCHEMES,
    "MUSCL_FLOW": ("YES", "NO"),
    "SLOPE_LIMITER_FLOW": ("VENKATAKRISHNAN", "BARTH_JESPERSEN", "NONE"),
    "TIME_DISCRE_FLOW": ("EULER_IMPLICIT", "RUNGE-KUTTA_EXPLICIT"),
    "LINEAR_SOLVER": ("FGMRES", "BCGSTAB", "CONJUGATE_GRADIENT"),
    "LINEAR_SOLVER_PREC": ("ILU", "LU_SGS", "JACOBI"),
    "CONV_FIELD": ("RMS_DENSITY", "LIFT", "DRAG"),
}
DEFAULT_VALUES.update(MODEL_DEFAULTS)
DEFAULT_VALUES.update(NUMERICS_DEFAULTS)
DEFAULT_VALUES.update(TURB_NUMERICS_DEFAULTS)
DEFAULT_VALUES.update(TIME_DEFAULTS)
CHOICES.update(TIME_CHOICES)
CHOICES.update(TURB_NUMERICS_CHOICES)
CHOICES["TIME_DOMAIN"] = ("NO", "YES")
CHOICES["KIND_TRANS_MODEL"] = ("NONE", "LM")


def build_run3d_case(mesh_path: Path, inputs: Mapping[str, str], *, walls: list[str],
                     farfield: list[str], symmetry: list[str], wall_mode: str = "adiabatic",
                     wall_temperature: str = "", output_fields: bool = True,
                     output_surface: bool = True, output_restart: bool = True) -> tuple[str, dict]:
    """Create a fresh CFG; no source configuration or calibration is accepted."""
    if set(inputs) - set(DEFAULT_VALUES):
        raise ValueError("Unknown standalone 3D input keys.")
    values = dict(DEFAULT_VALUES, **inputs)
    validate_reference_inputs(values)
    for key, value in values.items():
        if not isinstance(value, str) or any(character in value for character in "\r\n%="):
            raise ValueError(f"Invalid input {key}.")
    solver = values["SOLVER"]
    inc = solver == "INC_RANS"
    rans = solver in {"RANS", "INC_RANS"}
    numerical_fields = flow_numerics_fields(values)
    numerical_fields.update(turbulence_numerics_fields(values))
    for key, options in CHOICES.items():
        if key in TIME_DEFAULTS and key != "TIME_DOMAIN":
            continue  # Inactive physical-time fields do not constrain steady runs.
        if key in {"KIND_TURB_MODEL", "KIND_TRANS_MODEL"} and not rans:
            continue
        if key in numerical_fields and not numerical_fields[key]:
            continue
        if inc and key in {"FLUID_MODEL", "INIT_OPTION", "CONV_NUM_METHOD_FLOW", "CONV_FIELD", "TIME_DISCRE_FLOW"}:
            continue
        if values[key] not in options:
            raise ValueError(f"{key} must be one of {', '.join(options)}.")
    topology = inspect_3d_mesh(mesh_path, with_cell_types=True)
    names = walls + farfield + symmetry
    if not walls or not farfield or len(names) != len(set(names)) or set(names) != set(topology["markers"]):
        raise ValueError("Assign every 3D mesh marker exactly once to wall, farfield or symmetry; wall and farfield are required.")
    init = "TD_CONDITIONS" if solver == "EULER" else values["INIT_OPTION"]
    active = ("MACH_NUMBER", "AOA", "SIDESLIP_ANGLE", "FREESTREAM_TEMPERATURE",
              "REF_AREA", "REF_LENGTH", "REF_ORIGIN_MOMENT_X", "REF_ORIGIN_MOMENT_Y", "REF_ORIGIN_MOMENT_Z")
    active += ("REYNOLDS_NUMBER", "REYNOLDS_LENGTH") if init == "REYNOLDS" else ("FREESTREAM_PRESSURE",)
    if inc:
        active = tuple(key for key in active if key not in {"MACH_NUMBER", "FREESTREAM_TEMPERATURE", "FREESTREAM_PRESSURE", "REYNOLDS_NUMBER", "REYNOLDS_LENGTH"})
    signed = {"AOA", "SIDESLIP_ANGLE", "REF_ORIGIN_MOMENT_X", "REF_ORIGIN_MOMENT_Y", "REF_ORIGIN_MOMENT_Z"}
    updates = {key: f"{_finite(values[key], key, positive=key not in signed):.16g}" for key in active}
    # Reynolds initialization derives pressure; do not leave a misleading input
    # pressure in the internally generated template.
    template = DEFAULT_CONFIG
    if init == "REYNOLDS":
        template = "\n".join(line for line in template.splitlines()
                              if not line.strip().startswith("FREESTREAM_PRESSURE=")) + "\n"
    updates.update({"SOLVER": solver, "MATH_PROBLEM": "DIRECT", "TIME_DOMAIN": "NO",
                    "INIT_OPTION": init, "FREESTREAM_OPTION": "TEMPERATURE_FS",
                    "SYSTEM_MEASUREMENTS": "SI", "FLUID_MODEL": values["FLUID_MODEL"],
                    "KIND_TURB_MODEL": values["KIND_TURB_MODEL"] if rans else "NONE",
                    "KIND_TRANS_MODEL": "NONE", "RESTART_SOL": "NO", "MESH_FILENAME": "mesh.su2",
                    "MESH_FORMAT": "SU2", "REF_DIMENSIONALIZATION": "DIMENSIONAL"})
    if not inc and values["FLUID_MODEL"] == "IDEAL_GAS":
        gamma = _finite(values["GAMMA_VALUE"], "GAMMA_VALUE", positive=True)
        if gamma <= 1:
            raise ValueError("Ideal-gas gamma must be greater than one.")
        updates["GAMMA_VALUE"] = f"{gamma:.16g}"
        updates["GAS_CONSTANT"] = f"{_finite(values['GAS_CONSTANT'], 'GAS_CONSTANT', positive=True):.16g}"
    if rans:
        family = values["KIND_TURB_MODEL"]
        for key in PARAMETERS[family]:
            value = _finite(values[key], key, positive=True)
            if key == "FREESTREAM_TURBULENCEINTENSITY" and value > 1:
                raise ValueError("Turbulence intensity is a fraction and must be <= 1.")
            updates[key] = f"{value:.16g}"
        options_key = "SST_OPTIONS" if family == "SST" else "SA_OPTIONS"
        updates[options_key] = values[options_key].strip() or "NONE"
    for key in ("NUM_METHOD_GRAD", "CONV_NUM_METHOD_FLOW", "MUSCL_FLOW", "SLOPE_LIMITER_FLOW",
                "TIME_DISCRE_FLOW", "LINEAR_SOLVER", "LINEAR_SOLVER_PREC", "CONV_FIELD"):
        updates[key] = values[key]
    updates.update(flow_numerics_updates(values))
    updates.update(turbulence_numerics_updates(values))
    for key in ("CFL_NUMBER", "LINEAR_SOLVER_ERROR", "CONV_CAUCHY_EPS"):
        updates[key] = f"{_finite(values[key], key, positive=True):.16g}"
    for key in ("ITER", "LINEAR_SOLVER_ITER", "MGLEVEL", "CONV_STARTITER", "CONV_CAUCHY_ELEMS", "OUTPUT_WRT_FREQ"):
        if key == "ITER" and values["TIME_DOMAIN"] == "YES":
            continue
        number = _finite(values[key], key)
        if number != int(number) or number < (0 if key in {"MGLEVEL", "CONV_STARTITER"} else 1):
            raise ValueError(f"{key} must be an integer in its valid range.")
        updates[key] = str(int(number))
    residual = _finite(values["CONV_RESIDUAL_MINVAL"], "CONV_RESIDUAL_MINVAL")
    if residual >= 0:
        raise ValueError("Log10 residual threshold must be negative.")
    updates["CONV_RESIDUAL_MINVAL"] = f"{residual:.16g}"
    group = lambda items: "( " + ", ".join(items or ["NONE"]) + " )"
    updates.update({"MARKER_FAR": group(farfield), "MARKER_SYM": group(symmetry),
                    "MARKER_MONITORING": group(walls), "MARKER_PLOTTING": group(walls),
                    "MARKER_EULER": "( NONE )", "MARKER_HEATFLUX": "( NONE )",
                    "MARKER_ISOTHERMAL": "( NONE )"})
    if solver == "EULER":
        updates["MARKER_EULER"] = group(walls)
    elif inc or wall_mode == "adiabatic":
        updates["MARKER_HEATFLUX"] = group([f"{name}, 0.0" for name in walls])
    elif wall_mode == "isothermal":
        temperature = _finite(wall_temperature, "Wall temperature", positive=True)
        updates["MARKER_ISOTHERMAL"] = group([f"{name}, {temperature:.16g}" for name in walls])
    else:
        raise ValueError("Wall condition must be adiabatic or isothermal.")
    products = []
    if output_restart:
        products.append("RESTART")
    if output_fields:
        products.append("PARAVIEW")
    if output_surface:
        products.extend(("SURFACE_PARAVIEW_ASCII", "SURFACE_CSV"))
    if not products:
        raise ValueError("Choose at least one output product.")
    updates.update({"HISTORY_OUTPUT": "( ITER, RMS_RES, AERO_COEFF )", "HISTORY_WRT_FREQ_INNER": "1",
                    "VOLUME_OUTPUT": "( COORDINATES, SOLUTION, PRIMITIVE )", "TABULAR_FORMAT": "CSV",
                    "OUTPUT_FILES": group(products), "CONV_FILENAME": "history", "VOLUME_FILENAME": "flow",
                    "SURFACE_FILENAME": "surface_flow", "RESTART_FILENAME": "restart_flow"})
    warnings = ["Solver completion does not establish numerical convergence or 3D validation.",
                "Mesh coordinates must be metres; check coordinate axes, reference-area convention and domain/mesh independence."]
    if init == "REYNOLDS" and not inc:
        warnings.append("Density/pressure are derived from Reynolds number, length, Mach and temperature; pressure input is inactive.")
    if rans:
        warnings.append("Wall-resolved no-slip RANS; check wall y+ and inflow/model applicability.")
    if inc:
        warnings.append("Constant-density incompressible flow: speed, density and viscosity define the state; no thermal equation.")
    if values["KIND_TRANS_MODEL"] == "LM" and rans:
        warnings.append("SST-2003 with Langtry–Menter transition; specify representative freestream turbulence conditions.")
    updates.update(model_updates(values, ndim=3))
    updates.update(time_updates({**values, "RESTART_SOL": "NO"}))
    if values["TIME_DOMAIN"] == "YES":
        updates.update(ITER=None, HISTORY_OUTPUT="( ITER, CUR_TIME, TIME_STEP, RMS_RES, AERO_COEFF, TAVG_AERO_COEFF )",
                       HISTORY_WRT_FREQ_TIME="1")
        warnings.append("Check convergence within every physical step, startup exclusion, averaging duration and time-step independence.")
    config = "% Whisper standalone 3D case\n" + update_config(template, updates)
    audit = {"schema_version": 1, "kind": "whisper_3d_case", "validation_status": "unvalidated_3d",
             "mesh": dict(topology, path=str(mesh_path.resolve()), sha256=digest(mesh_path)),
             "settings": {key: value for key, value in updates.items() if value is not None}, "boundaries": {"wall": walls, "farfield": farfield, "symmetry": symmetry},
             "warnings": warnings, "config_sha256": hashlib.sha256(config.encode("utf-8")).hexdigest()}
    add_mesh_guidance(audit, config)
    return config, audit
