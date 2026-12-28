"""SU2 8.5 flow and transport controls shared by the 2D and 3D forms."""
import math

FLOW_SCHEMES = ("JST", "JST_MAT", "ROE", "HLLC", "AUSMPLUSUP")
INC_FLOW_SCHEMES = ("FDS", "JST")
JST_SCHEMES = {"JST", "JST_MAT"}
# Match SU2's parser defaults, preserving the behavior of existing cases.
NEW_NUMERICS_DEFAULTS = {"ENTROPY_FIX_COEFF": "0.001", "CENTRAL_JACOBIAN_FIX_FACTOR": "4"}
NUMERICS_DEFAULTS = {"JST_SENSOR_COEFF": "( 0.5, 0.02 )", **NEW_NUMERICS_DEFAULTS}
TURB_NUMERICS_DEFAULTS = {
    "CONV_NUM_METHOD_TURB": "SCALAR_UPWIND", "MUSCL_TURB": "NO",
    "SLOPE_LIMITER_TURB": "VENKATAKRISHNAN", "MUSCL_KAPPA_TURB": "0",
    "TIME_DISCRE_TURB": "EULER_IMPLICIT", "CFL_REDUCTION_TURB": "1",
}
TURB_NUMERICS_CHOICES = {
    "CONV_NUM_METHOD_TURB": ("SCALAR_UPWIND", "BOUNDED_SCALAR"),
    "MUSCL_TURB": ("YES", "NO"),
    "SLOPE_LIMITER_TURB": ("VENKATAKRISHNAN", "VENKATAKRISHNAN_WANG", "BARTH_JESPERSEN",
                           "NISHIKAWA_R3", "NISHIKAWA_R4", "NISHIKAWA_R5", "NONE"),
    "TIME_DISCRE_TURB": ("EULER_IMPLICIT", "EULER_EXPLICIT"),
}
TURB_NUMERICS_LABELS = {
    "CONV_NUM_METHOD_TURB": "Turbulence convective method",
    "MUSCL_TURB": "Turbulence second-order MUSCL",
    "SLOPE_LIMITER_TURB": "Turbulence slope limiter",
    "MUSCL_KAPPA_TURB": "Turbulence reconstruction blend",
    "TIME_DISCRE_TURB": "Turbulence pseudo-time scheme",
    "CFL_REDUCTION_TURB": "Turbulence CFL factor",
}
NUMERICS_HELP = {
    "ENTROPY_FIX_COEFF": "Used by JST_MAT and ROE. For JST_MAT it limits the minimum dissipation eigenvalue; larger values add dissipation. SU2 suggests 0.05–0.2 for JST_MAT. The form starts at SU2's parser default, 0.001, and preserves loaded values.",
    "CENTRAL_JACOBIAN_FIX_FACTOR": "Used by compressible JST and JST_MAT with implicit stepping. It changes the implicit Jacobian to allow higher stable CFL values. SU2's default is 4; JST_MAT can benefit from values around 8. It is inactive for explicit and incompressible runs.",
    "CONV_NUM_METHOD_TURB": "Convective scheme for the turbulence equations, separate from the flow scheme. Compressible runs use SCALAR_UPWIND. Incompressible runs without LM also offer BOUNDED_SCALAR, which adds a divergence correction to improve boundedness before flow convergence. SST+LM shares these transport settings and uses SCALAR_UPWIND in this tool: the installed SU2 8.5 produced startup NaNs with BOUNDED_SCALAR in the SST+LM smoke case, while the same bounded case ran with SST alone.",
    "MUSCL_TURB": "Enables second-order reconstruction for turbulence transport, independently of MUSCL_FLOW. YES also enables second-order reconstruction for the LM transition equations in SST+LM, including when the flow scheme is JST or JST_MAT. This is a useful accuracy check for low-Re transition studies; it does not guarantee agreement with experiments. SU2 defaults to NO (first order).",
    "SLOPE_LIMITER_TURB": "Limits reconstructed turbulence gradients when MUSCL_TURB is YES. VENKATAKRISHNAN is SU2's default and a reasonable starting point. NONE removes limiting and can be less robust. The LM transition equations share this setting. VAN_ALBADA_EDGE is a flow-only limiter and is not offered here.",
    "MUSCL_KAPPA_TURB": "Reconstruction blend used when MUSCL_TURB is YES, including LM transition transport. Valid range: -1 to 1. -1 uses a fully one-sided slope; 1 uses the central slope. SU2 defaults to 0. Leave it at 0 for an initial MUSCL comparison.",
    "TIME_DISCRE_TURB": "Pseudo-time integration for the turbulence equations and, with SST+LM, the transition equations. EULER_IMPLICIT is SU2's default; EULER_EXPLICIT is also available. This is separate from the physical-time settings for transient runs.",
    "CFL_REDUCTION_TURB": "Positive multiplier on the CFL number for turbulence and LM transition transport. SU2 defaults to 1. Smaller values reduce the transport step and can help stability, at the cost of slower convergence.",
}


def flow_numerics_fields(values):
    """Return which exposed controls affect the current scheme and time method."""
    scheme = values["CONV_NUM_METHOD_FLOW"]
    central = scheme in JST_SCHEMES
    inc = values["SOLVER"] == "INC_RANS"
    return {
        "JST_SENSOR_COEFF": central,
        "ENTROPY_FIX_COEFF": not inc and scheme in {"JST_MAT", "ROE"},
        "CENTRAL_JACOBIAN_FIX_FACTOR": central and not inc and values["TIME_DISCRE_FLOW"] == "EULER_IMPLICIT",
        "MUSCL_FLOW": not central,
        "SLOPE_LIMITER_FLOW": not central and values.get("MUSCL_FLOW") == "YES",
    }


def flow_numerics_updates(values):
    """Validate active coefficients and discard inactive, cached assignments."""
    active = flow_numerics_fields(values)
    updates = dict.fromkeys(active)
    updates["MUSCL_FLOW"] = values.get("MUSCL_FLOW", "YES") if active["MUSCL_FLOW"] else "NO"
    if active["SLOPE_LIMITER_FLOW"]:
        updates["SLOPE_LIMITER_FLOW"] = values["SLOPE_LIMITER_FLOW"]
    for key in NUMERICS_DEFAULTS:
        if not active[key]:
            continue
        raw = values.get(key, NUMERICS_DEFAULTS[key])
        try:
            numbers = [float(part.strip()) for part in raw.strip().strip("()").split(",")]
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError(f"{key} must contain finite nonnegative coefficients.") from exc
        count = 2 if key == "JST_SENSOR_COEFF" else 1
        if len(numbers) != count or any(not math.isfinite(number) or number < 0 for number in numbers):
            raise ValueError(f"{key} requires {count} finite nonnegative coefficient(s).")
        if key == "CENTRAL_JACOBIAN_FIX_FACTOR" and numbers[0] == 0:
            raise ValueError("CENTRAL_JACOBIAN_FIX_FACTOR must be positive.")
        updates[key] = ("( " + ", ".join(f"{number:.16g}" for number in numbers) + " )"
                        if count == 2 else f"{numbers[0]:.16g}")
    return updates


def turbulence_convective_choices(values):
    # Tested with SU2 8.5: bounded transport runs with SST alone but produces
    # startup NaNs with LM, including at a reduced CFL and with MUSCL off.
    bounded = values["SOLVER"] == "INC_RANS" and values.get("KIND_TRANS_MODEL", "NONE") != "LM"
    return TURB_NUMERICS_CHOICES["CONV_NUM_METHOD_TURB"] if bounded else ("SCALAR_UPWIND",)


def turbulence_numerics_fields(values):
    rans = values["SOLVER"] in {"RANS", "INC_RANS"}
    active = dict.fromkeys(TURB_NUMERICS_DEFAULTS, rans)
    for key in ("SLOPE_LIMITER_TURB", "MUSCL_KAPPA_TURB"):
        active[key] = rans and values.get("MUSCL_TURB", "NO") == "YES"
    return active


def turbulence_numerics_updates(values):
    """Validate transport controls and remove settings unused by this solver."""
    active = turbulence_numerics_fields(values)
    updates = dict.fromkeys(active)
    for key, enabled in active.items():
        if not enabled:
            continue
        raw = values.get(key, TURB_NUMERICS_DEFAULTS[key])
        choices = turbulence_convective_choices(values) if key == "CONV_NUM_METHOD_TURB" else TURB_NUMERICS_CHOICES.get(key)
        if choices:
            if raw not in choices:
                raise ValueError(f"{key} must be one of {', '.join(choices)}.")
            updates[key] = raw
            continue
        try:
            number = float(raw)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{key} must be a finite number.") from exc
        if not math.isfinite(number):
            raise ValueError(f"{key} must be a finite number.")
        if key == "MUSCL_KAPPA_TURB" and not -1 <= number <= 1:
            raise ValueError("MUSCL_KAPPA_TURB must be between -1 and 1.")
        if key == "CFL_REDUCTION_TURB" and number <= 0:
            raise ValueError("CFL_REDUCTION_TURB must be positive.")
        updates[key] = f"{number:.16g}"
    return updates
