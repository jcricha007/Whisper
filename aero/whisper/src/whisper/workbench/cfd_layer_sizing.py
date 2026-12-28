"""External mesh planning. Distances are metres except where explicitly marked.

Local smooth turbulent flat-plate estimates (Cimbala, ME 320, Table 10-4,
one-seventh-power column). These do not predict peak wall shear on a wing.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math

from .cfd_models import positive

RUN = "3D Run"
MANUAL = "Enter Reynolds number"
NODE = "SU2  ·  wall-resolved node"
CENTRE = "OpenCFD  ·  resolved cell centre"
LOG = "OpenCFD  ·  log-layer wall function"
METHODS = (NODE, CENTRE, LOG)
DEFAULT_PLAN = dict(source=RUN, method=NODE, target="1", length="", reynolds="", count="", growth="1.2")
MAX_LAYERS = 200


@dataclass(frozen=True)
class LayerPlan:
    basis: str
    method: str
    length_m: float
    reynolds: float
    target: float
    friction: float
    distance_mm: float
    first_mm: float
    count: int
    growth: float
    last_mm: float
    total_mm: float
    delta_mm: float
    warnings: tuple[str, ...]
    correction: dict | None = None

    def mesh_fields(self):
        return dict(first_layer_height_mm=f"{self.first_mm:.12g}", layer_count=str(self.count),
                    layer_growth=f"{self.growth:.12g}", layer_total_thickness_mm=f"{self.total_mm:.12g}")

    def export(self, path):
        """Save a reusable, unit-labelled request without claiming achieved spacing."""
        from .cfd_layers3d import layer_heights
        heights = layer_heights(self.first_mm, self.count, self.growth, self.total_mm, unit="mm")
        layers = [dict(layer=i+1, thickness_m=self.first_mm * self.growth**i / 1000,
                       outer_distance_m=h / 1000) for i, h in enumerate(heights)]
        fields = asdict(self)
        if self.correction is None:
            fields.pop("correction")
        payload = dict(format="whisper.layer-plan.v1", status="estimate",
                       model=("Solved y+ scaling at fixed shear, flat-plate thickness estimate"
                              if self.correction else "Turbulent smooth flat plate, local one-seventh power law"),
                       plan=fields, layers=layers)
        data = json.dumps(payload, indent=2, allow_nan=False, ensure_ascii=False)
        with path.open("x", encoding="utf-8") as stream:
            stream.write(data + "\n")

    def open_cfd_fields(self):
        if self.method == NODE:
            raise ValueError("Select a cell-centred method to transfer OpenCFD settings.")
        from .cfd_layer_generate import LayerMeshSettings
        settings = LayerMeshSettings(count=self.count, expansion=self.growth, first_layer_m=self.first_mm / 1000)
        settings.validate()
        return dict(count=str(settings.count), expansion=f"{settings.expansion:.12g}",
                    first_layer_m=f"{settings.first_layer_m:.12g}")


def _finite(value):
    if not math.isfinite(value) or value <= 0:
        raise ValueError("The flow or layer dimensions are outside the numerical range.")
    return value


def flow_basis(run, settings):
    """Use only live, active flow fields. Never assume a moment length is a chord."""
    if settings["source"] == MANUAL:
        return "Manual Re at x", positive(settings, "length"), positive(settings, "reynolds")
    if settings["source"] != RUN or run.get("SOLVER") not in ("RANS", "INC_RANS"):
        raise ValueError("Choose RANS or INC_RANS in 3D Run, or enter a separate Reynolds number here. "
                         "Euler has no viscous wall. This estimate assumes turbulent flow.")
    if run["SOLVER"] == "INC_RANS":
        x = positive(settings, "length")
        re = positive(run, "INC_SPEED") * x * positive(run, "INC_DENSITY_INIT") / positive(run, "MU_CONSTANT")
        return "3D Run, constant density and viscosity", x, _finite(re)
    if run.get("INIT_OPTION") == "REYNOLDS":
        reference = positive(run, "REYNOLDS_LENGTH")
        x = positive(settings, "length") if settings["length"].strip() else reference
        return "3D Run, Reynolds initialization", x, _finite(positive(run, "REYNOLDS_NUMBER") * (x / reference))
    if run.get("INIT_OPTION") != "TD_CONDITIONS" or run.get("FLUID_MODEL") != "STANDARD_AIR":
        raise ValueError("For other gas properties enter the Reynolds number at the sizing length.")
    x = positive(settings, "length")
    t = positive(run, "FREESTREAM_TEMPERATURE")
    # SI air, Sutherland constants from the SU2 8.5 configuration template.
    mu = _finite(1.716e-5 * (t / 273.15)**1.5 * (273.15 + 110.4) / (t + 110.4))
    rt = _finite(287.058 * t)
    speed = positive(run, "MACH_NUMBER") * math.sqrt(1.4 * rt)
    density = positive(run, "FREESTREAM_PRESSURE") / rt
    return "3D Run, standard air and Sutherland viscosity", x, _finite(speed * density * x / mu)


def size_layers(run, settings):
    try:
        return _size(run, settings)
    except (OverflowError, ZeroDivisionError) as exc:
        raise ValueError("The flow or layer dimensions are outside the numerical range.") from exc


def _size(run, settings):
    basis, x, re = flow_basis(run, settings)
    method = settings["method"]
    if method not in METHODS:
        raise ValueError("Select a wall treatment.")
    target = positive(settings, "target")
    if method == LOG:
        if not 30 <= target <= 300:
            raise ValueError("Use y+ 30 to 300 only for a compatible log-layer wall function.")
    elif target > 1:
        raise ValueError("For a resolved wall choose a positive y+ at or below 1.")
    growth = positive(settings, "growth")
    if not 1 <= growth <= 2:
        raise ValueError("Choose a growth ratio from 1 to 2.")
    count = settings["count"].strip()
    if count and (len(count) > 3 or not count.isdecimal() or not 1 <= int(count) <= MAX_LAYERS):
        raise ValueError(f"Use 1 to {MAX_LAYERS} layers or leave the count blank for automatic sizing.")

    power = re**(-1/7)
    cf = .027 * power
    delta = _finite(1000 * x * .16 * power)
    distance = _finite(1000 * x * target / re / math.sqrt(cf / 2))
    first = _finite(distance * (1 if method == NODE else 2))
    warnings = []
    if re < 5e5:
        warnings.append("Low Reynolds number. Check whether turbulent flow is appropriate.")
    if settings["source"] == RUN and run.get("KIND_TRANS_MODEL") == "LM":
        warnings.append("The estimate ignores transition and uses fully turbulent friction.")
    if growth > 1.3:
        warnings.append("Rapid growth. Check layer quality and the transition to the core.")
    return _stack(basis, method, x, re, target, cf, first, count, growth, delta, warnings)


def _stack(basis, method, x, re, target, cf, first, count, growth, delta, warnings, correction=None):
    distance = _finite(first if method == NODE else first / 2)
    total = 0.
    for n in range(1, MAX_LAYERS + 1):
        last = _finite(first * growth**(n-1))
        total = _finite(total + last)
        if (count and n == int(count)) or (not count and total >= delta):
            break
    else:
        raise ValueError("Automatic sizing needs over 200 layers. Increase growth or specify the count.")
    if total < delta:
        warnings.append("The stack is thinner than the estimated boundary layer.")
    if total >= 1000 * x:
        warnings.append("The stack reaches the sizing length. Review the inputs and clearances.")
    if method != NODE and (n > 20 or not 1e-5 <= first <= 1000):
        warnings.append("The experimental generator requires 1–20 layers and a first layer of 0.00001–1000 mm.")
    return LayerPlan(basis, method, x, re, target, cf, distance, first, n, growth, last, total, delta,
                     tuple(warnings), correction)


def wall_stats(table):
    """Exclude incomplete exports from correction and area checks."""
    from .cfd_results import y_plus_summary
    if table is None or not table.spatial:
        raise ValueError("Load a wall surface with coordinates and solved y+ in Results first.")
    values = table.numeric[table.y_plus]
    if (not values or len(values) != len(table.rows)
            or any(w.startswith("Skipped") for w in table.warnings)):
        raise ValueError("Missing wall samples.")
    for k in "xyz":
        name = table.column(k, "Coordinate"+k, "Coord"+k)
        if name and (len(table.numeric[name]) != len(values) or not all(map(math.isfinite, table.numeric[name]))):
            raise ValueError("Missing wall coordinates.")
    stats, p95, invalid = y_plus_summary(table, range(len(values)))
    if invalid or not stats.count:
        raise ValueError("Incomplete or invalid y+ samples. Check the full wall output.")
    return stats, p95


def compare_wall(table, plan):
    """Explicit comparison only. A manually loaded table may be from another case."""
    stats, p95 = wall_stats(table)
    values = table.numeric[table.y_plus]
    if plan.method == LOG:
        outside = sum(not 30 <= v <= 300 for v in values)
        detail = f"{outside} outside the 30–300 band"
    else:
        detail = f"{sum(v > plan.target for v in values)} above target {plan.target:g}"
    return (f"{table.path.name}   ·   {stats.count} samples, {detail}. "
            f"Range {stats.minimum:.4g}–{stats.maximum:.4g}, 95th percentile {p95:.4g}. "
            "Confirm the case and wall selection. Sample counts do not measure wall area or convergence.")


def correction_factor(plan, low, peak):
    """Scale a uniform first layer assuming unchanged shear and wall properties."""
    if not (0 <= low <= peak and math.isfinite(peak)) or peak == 0:
        raise ValueError("No usable positive wall shear. Check the solution before resizing.")
    if plan.method == LOG:
        if low >= 30 and peak <= 300:
            return None
        if low == 0 or 30 / low > 300 / peak:
            raise ValueError("No uniform spacing can put every sample in 30–300. "
                             "Inspect low-shear zones and use local sizing or a resolved wall treatment.")
        # Aim at the requested peak, constrained by both ends of the band.
        return _finite(max(30 / low, plan.target / peak))
    return _finite(.9 * plan.target / peak) if peak > plan.target else None


def corrective_plan(table, plan, measured_mm):
    stats, _ = wall_stats(table)
    factor = correction_factor(plan, stats.minimum, stats.maximum)
    if factor is None:
        raise ValueError("Samples meet the selected limit. Keep the spacing and check wall area and convergence.")
    actual = positive({"actual first layer (mm)": measured_mm}, "actual first layer (mm)")
    first = _finite(actual * factor)
    correction = dict(table=table.path.name, samples=stats.count, minimum=stats.minimum, peak=stats.maximum,
                      actual_first_mm=actual, factor=factor, estimated_peak=factor*stats.maximum)
    warnings = ["Assumes uniform achieved first height and unchanged wall shear. "
                "Recheck clearances, regenerate, solve and measure again."]
    if plan.growth > 1.3:
        warnings.append("Rapid growth. Check layer quality and the transition to the core.")
    return _stack("Solved wall samples", plan.method, plan.length_m, plan.reynolds, plan.target,
                  plan.friction, first, None, plan.growth, plan.delta_mm, warnings, correction)
