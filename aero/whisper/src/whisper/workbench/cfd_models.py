"""SU2 8.5 external-flow model inputs shared by Run and study execution.

See SU2's Physical-Definition documentation and versioned config_template.cfg.
Incompressible cases use constant density, constant dynamic viscosity and no
energy equation; Reynolds number and flow angles are derived from velocity.
"""
import math

SOLVERS = ("EULER", "NAVIER_STOKES", "RANS", "INC_RANS")
MODEL_DEFAULTS = {
    "KIND_TRANS_MODEL": "NONE", "SST_OPTIONS": "NONE", "LM_OPTIONS": "MENTER_LANGTRY",
    "FREESTREAM_NU_FACTOR": "3", "FREESTREAM_TURBULENCEINTENSITY": "0.0015",
    "FREESTREAM_TURB2LAMVISCRATIO": "10", "INC_SPEED": "30",
    "INC_DENSITY_INIT": "1.225", "MU_CONSTANT": "1.7894e-5",
}
COMPRESSIBLE_INPUTS = {"MACH_NUMBER", "INIT_OPTION", "FREESTREAM_OPTION",
    "FREESTREAM_PRESSURE", "FREESTREAM_DENSITY", "FREESTREAM_TEMPERATURE",
    "GAMMA_VALUE", "GAS_CONSTANT", "REYNOLDS_NUMBER", "REYNOLDS_LENGTH",
    "REF_DIMENSIONALIZATION", "AOA", "SIDESLIP_ANGLE"}
INC_INPUTS = {"INC_SPEED", "INC_DENSITY_INIT", "INC_VELOCITY_INIT", "INC_DENSITY_MODEL",
    "INC_ENERGY_EQUATION", "INC_NONDIM", "INC_DENSITY_REF", "INC_VELOCITY_REF",
    "INC_TEMPERATURE_REF", "INC_TEMPERATURE_INIT"}


def positive(values, key):
    try:
        value = float(values[key])
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"{key} must be a finite positive number.") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{key} must be a finite positive number.")
    return value


def velocity_vector(speed, alpha, sideslip=0):
    if not all(math.isfinite(v) for v in (speed, alpha, sideslip)) or speed <= 0:
        raise ValueError("Speed must be positive and flow angles must be finite.")
    a, b = math.radians(alpha), math.radians(sideslip)
    return f"( {speed*math.cos(a)*math.cos(b):.16g}, {speed*math.sin(b):.16g}, {speed*math.sin(a)*math.cos(b):.16g} )"


def flow_velocity(speed, alpha, sideslip=0, *, ndim=2):
    # SU2's 2D angle is in x-y; the 3D AoA is in x-z, sideslip in x-y.
    if ndim == 3:
        return velocity_vector(speed, alpha, sideslip)
    a = math.radians(alpha)
    if not math.isfinite(alpha) or not math.isfinite(speed) or speed <= 0:
        raise ValueError("Speed must be positive and angle of attack must be finite.")
    return f"( {speed*math.cos(a):.16g}, {speed*math.sin(a):.16g}, 0 )"


def velocity_state(values, *, ndim=2):
    parts = [float(v) for v in values["INC_VELOCITY_INIT"].strip("() ").split(",")]
    if len(parts) != 3 or not all(math.isfinite(v) for v in parts):
        raise ValueError("INC_VELOCITY_INIT must contain three finite components.")
    speed = math.sqrt(sum(v*v for v in parts))
    if speed <= 0 or (ndim == 2 and parts[2] != 0):
        raise ValueError("Provide a nonzero in-plane incompressible velocity.")
    alpha = math.degrees(math.atan2(parts[1 if ndim == 2 else 2], parts[0]))
    return speed, alpha


def model_updates(values, *, ndim=2):
    """Validate active inputs and remove incompatible/cached fields from a CFG."""
    solver = values["SOLVER"]
    if solver not in SOLVERS:
        raise ValueError(f"Choose a supported solver: {', '.join(SOLVERS)}.")
    rans = solver in {"RANS", "INC_RANS"}
    family = values.get("KIND_TURB_MODEL", "SA") if rans else "NONE"
    if rans and family not in {"SA", "SA_NEG", "SST"}:
        raise ValueError("Choose SA, SA_NEG or SST turbulence.")
    transition = values.get("KIND_TRANS_MODEL", "NONE") if rans else "NONE"
    if transition not in {"NONE", "LM"} or (transition == "LM" and family != "SST"):
        raise ValueError("Langtry–Menter transition requires SST in this tool.")
    updates = {"KIND_TURB_MODEL": family, "KIND_TRANS_MODEL": transition,
               "LM_OPTIONS": None, "HROUGHNESS": None, "INC_SPEED": None}
    for key in ("FREESTREAM_NU_FACTOR", "FREESTREAM_TURBULENCEINTENSITY", "FREESTREAM_TURB2LAMVISCRATIO", "SST_OPTIONS", "SA_OPTIONS"):
        updates[key] = None
    if rans:
        keys = ("FREESTREAM_TURBULENCEINTENSITY", "FREESTREAM_TURB2LAMVISCRATIO") if family == "SST" else ("FREESTREAM_NU_FACTOR",)
        for key in keys:
            value = positive(values, key)
            if key == "FREESTREAM_TURBULENCEINTENSITY" and value > 1:
                raise ValueError("Turbulence intensity is a fraction greater than zero and at most 1.")
            updates[key] = f"{value:.16g}"
        option = "SST_OPTIONS" if family == "SST" else "SA_OPTIONS"
        updates[option] = values.get(option, "NONE") or "NONE"
    if transition == "LM":
        updates.update(SST_OPTIONS="V2003m", LM_OPTIONS="MENTER_LANGTRY")
    if solver == "INC_RANS":
        updates.update(dict.fromkeys(COMPRESSIBLE_INPUTS))
        speed = positive(values, "INC_SPEED")
        updates.update(INC_DENSITY_INIT=f"{positive(values, 'INC_DENSITY_INIT'):.16g}",
            MU_CONSTANT=f"{positive(values, 'MU_CONSTANT'):.16g}",
            INC_VELOCITY_INIT=flow_velocity(speed, float(values["AOA"]), float(values.get("SIDESLIP_ANGLE", "0")), ndim=ndim),
            INC_DENSITY_MODEL="CONSTANT", INC_ENERGY_EQUATION="NO", INC_NONDIM="INITIAL_VALUES",
            FLUID_MODEL="CONSTANT_DENSITY", VISCOSITY_MODEL="CONSTANT_VISCOSITY", SYSTEM_MEASUREMENTS="SI")
        for key in ("INC_DENSITY_REF", "INC_VELOCITY_REF", "INC_TEMPERATURE_REF", "INC_TEMPERATURE_INIT"):
            updates[key] = None
        if values.get("CONV_NUM_METHOD_FLOW") not in {"FDS", "JST"}:
            raise ValueError("Incompressible flow requires FDS or JST convection.")
        if values.get("TIME_DISCRE_FLOW") != "EULER_IMPLICIT":
            raise ValueError("Incompressible RANS requires implicit flow integration in this tool.")
        fields = values.get("CONV_FIELD", "RMS_PRESSURE")
        if any(token in fields for token in ("RMS_DENSITY", "RMS_MOMENTUM", "RMS_ENERGY")):
            updates["CONV_FIELD"] = "RMS_PRESSURE"
    else:
        updates.update(dict.fromkeys(INC_INPUTS))
    selected = [field.strip() for field in values.get("CONV_FIELD", "").strip("() ").split(",")]
    available = residual_fields(values, ndim=ndim)
    if any(field.startswith("RMS_") and field not in {*available, "RMS_RES"} for field in selected):
        updates["CONV_FIELD"] = "RMS_PRESSURE" if solver == "INC_RANS" else "RMS_DENSITY"
    if transition == "LM":
        # Manual runs must not terminate on the flow residual while either
        # transition equation is still unconverged. Preserve force criteria too.
        coefficients = [field.strip() for field in selected if field.strip() in {"LIFT", "DRAG", "MOMENT_Z"}]
        fields = residual_fields(values, ndim=ndim) + coefficients
        updates["CONV_FIELD"] = "( " + ", ".join(fields) + " )"
    return updates


def residual_fields(values, *, ndim=2):
    inc = values.get("SOLVER") == "INC_RANS"
    fields = ["RMS_PRESSURE", "RMS_VELOCITY-X", "RMS_VELOCITY-Y"] if inc else ["RMS_DENSITY", "RMS_MOMENTUM-X", "RMS_MOMENTUM-Y", "RMS_ENERGY"]
    if ndim == 3:
        fields.append("RMS_VELOCITY-Z" if inc else "RMS_MOMENTUM-Z")
    if values.get("SOLVER") in {"RANS", "INC_RANS"}:
        fields.extend(["RMS_TKE", "RMS_DISSIPATION"] if values.get("KIND_TURB_MODEL") == "SST" else ["RMS_NU_TILDE"])
    if values.get("KIND_TRANS_MODEL", "NONE") == "LM":
        fields.extend(["RMS_INTERMITTENCY", "RMS_RE_THETA_T"])
    return fields
