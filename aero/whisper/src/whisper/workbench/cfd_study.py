"""Black-box CFD calibration and adaptive grid studies.

No SU2 internals are used. The numerical engine is independent of Tk and the
executable runner so that refinement, fitting, and failure paths can be tested.
"""
from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass, field, replace
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from .cfd_mesh import MeshSettings, validate_settings

QUANTITIES = ("cl", "cd", "cm")


def rounded_significant(value: float, figures: int) -> Decimal:
    """Round the first discarded digit, including ties, away from zero."""
    number = Decimal(str(value))
    if not number:
        return Decimal(0)
    digit = Decimal(1).scaleb(number.adjusted() - figures + 1)
    rounded = number.quantize(digit, rounding=ROUND_HALF_UP)
    if rounded.adjusted() > number.adjusted():
        digit = Decimal(1).scaleb(rounded.adjusted() - figures + 1)
        rounded = rounded.quantize(digit, rounding=ROUND_HALF_UP)
    return rounded


class StudyStopped(RuntimeError):
    """Cancellation or a resource limit; never a successful convergence result."""


class CaseFailed(RuntimeError):
    """A failed or individually unconverged forward evaluation."""


@dataclass(frozen=True)
class Tolerance:
    absolute: float
    relative: float = 0.0

    def limit(self, reference: float) -> float:
        return self.absolute + self.relative * abs(reference)

    def validate(self) -> None:
        if not all(math.isfinite(v) and v >= 0 for v in (self.absolute, self.relative)):
            raise ValueError("Tolerances must be finite and nonnegative.")
        if self.absolute <= 0:
            raise ValueError("Use a positive absolute tolerance to handle zero coefficients.")


@dataclass(frozen=True)
class SignificantTolerance(Tolerance):
    """Half the last significant digit, with an absolute floor and optional fit cap."""
    figures: int = 3
    scale: float = 1.0
    cap: float | None = None

    def limit(self, reference: float) -> float:
        if not math.isfinite(reference):
            return math.nan
        allowance = self.absolute
        if reference:
            exponent = Decimal(str(abs(reference))).adjusted() - self.figures + 1
            allowance = max(allowance, .5 * 10.0 ** exponent)
        if self.cap is not None:
            allowance = min(allowance, self.cap)
        return self.scale * allowance

    def validate(self) -> None:
        super().validate()
        if type(self.figures) is not int or not 1 <= self.figures <= 8:
            raise ValueError("Significant figures must be a whole number from 1 to 8.")
        if self.relative != 0 or not math.isfinite(self.scale) or not 0 < self.scale <= 1:
            raise ValueError("Invalid significant-figure tolerance scale.")
        if self.cap is not None and (not math.isfinite(self.cap) or self.cap <= 0):
            raise ValueError("Significant-figure fit cap must be finite and positive.")


@dataclass(frozen=True)
class Observation:
    name: str
    alpha: float
    mach: float | None
    reynolds: float
    values: dict[str, float]
    uncertainty: dict[str, float] = field(default_factory=dict)
    split: str = "train"

    @property
    def quantities(self) -> tuple[str, ...]:
        return tuple(self.values)


@dataclass(frozen=True)
class MeshPoint:
    """Operating conditions and monitored outputs, with no experimental targets."""
    name: str
    alpha: float
    mach: float | None
    reynolds: float | None
    quantities: tuple[str, ...] = ("cl", "cd")


def mesh_point_from_config(config: Mapping[str, str], *, moment: bool = False) -> MeshPoint:
    if config.get("SOLVER") == "INC_RANS":
        from .cfd_models import positive, velocity_state
        speed, alpha = velocity_state(config)
        reynolds = positive(config, "INC_DENSITY_INIT") * speed * positive(config, "REF_LENGTH") / positive(config, "MU_CONSTANT")
        return MeshPoint("Run operating point", alpha, None, reynolds, QUANTITIES if moment else ("cl", "cd"))
    alpha = float(config["AOA"])
    mach = float(config["MACH_NUMBER"])
    uses_reynolds = (config.get("SOLVER") != "EULER"
                     and config.get("INIT_OPTION", "REYNOLDS") == "REYNOLDS")
    reynolds = float(config["REYNOLDS_NUMBER"]) if uses_reynolds else None
    if not math.isfinite(alpha) or not math.isfinite(mach) or mach <= 0:
        raise ValueError("Run angle of attack must be finite and Mach must be finite and positive.")
    if reynolds is not None and (not math.isfinite(reynolds) or reynolds <= 0):
        raise ValueError("Run Reynolds number must be finite and positive.")
    return MeshPoint("Run operating point", alpha, mach, reynolds, QUANTITIES if moment else ("cl", "cd"))


def read_observations(text: str, *, mach: float | None, reynolds: float) -> list[Observation]:
    """CSV: alpha_deg and cl and/or cd; blank measurements are omitted, not zero.

    Optional: mach, re, cm, cl_tol/cd_tol/cm_tol (absolute acceptance scales),
    split=train|validation, name. Run-tab Mach and Re fill omitted conditions.
    """
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    if reader.fieldnames is None:
        raise ValueError("Experimental CSV is empty.")
    names = [x.strip().lower() for x in reader.fieldnames]
    if len(names) != len(set(names)):
        raise ValueError("CSV column names must be unique.")
    if "alpha_deg" not in names or not ({"cl", "cd"} & set(names)):
        raise ValueError("CSV needs alpha_deg and at least one of cl or cd; cm is optional.")
    allowed = {"alpha_deg", "mach", "re", "cl", "cd", "cm", "split", "name",
               "cl_tol", "cd_tol", "cm_tol"}
    if set(names) - allowed:
        raise ValueError(f"Unknown CSV columns: {', '.join(sorted(set(names) - allowed))}.")
    rows: list[Observation] = []
    seen: dict[tuple[float, float | None, float], str] = {}
    for number, raw in enumerate(reader, 2):
        if None in raw:
            raise ValueError(f"CSV row {number} has extra cells.")
        row = {k.strip().lower(): (v or "").strip() for k, v in raw.items()}
        if not any(row.values()):
            continue
        def value(key: str, default: float | None = None) -> float:
            try:
                result = float(row.get(key) or default)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"CSV row {number}: {key} must be numeric.") from exc
            if not math.isfinite(result):
                raise ValueError(f"CSV row {number}: {key} must be finite.")
            return result
        measured = {q: value(q) for q in QUANTITIES if row.get(q)}
        if not ({"cl", "cd"} & measured.keys()):
            raise ValueError(f"CSV row {number}: provide cl or cd (or both).")
        tolerances = {q: value(q + "_tol") for q in measured if row.get(q + "_tol")}
        if any(v <= 0 for v in tolerances.values()):
            raise ValueError(f"CSV row {number}: measurement tolerances must be positive.")
        split = row.get("split") or "train"
        if split not in {"train", "validation"}:
            raise ValueError(f"CSV row {number}: split must be train or validation.")
        if mach is None and row.get("mach"):
            raise ValueError(f"CSV row {number}: omit Mach for incompressible flow; use Reynolds number to set the speed.")
        alpha, m, re = value("alpha_deg"), (value("mach", mach) if mach is not None else None), value("re", reynolds)
        if (m is not None and m <= 0) or re <= 0:
            raise ValueError(f"CSV row {number}: Mach and Reynolds number must be positive.")
        condition = (alpha, m, re)
        if condition in seen:
            raise ValueError(f"CSV row {number}: duplicate operating condition; combine measurements into one row.")
        seen[condition] = split
        rows.append(Observation(row.get("name") or f"point_{number - 1}", alpha, m, re,
                                measured, tolerances, split))
    if not rows or not any(row.split == "train" for row in rows):
        raise ValueError("Provide at least one training observation.")
    return rows


# Deliberately excludes freestream test conditions, reference-area scaling,
# numerical dissipation, CFL, iteration caps, and the user's chosen model.
PARAMETER_MODELS = {
    "FREESTREAM_NU_FACTOR": {"SA", "SA_NEG"},
    "FREESTREAM_TURBULENCEINTENSITY": {"SST"},
    "FREESTREAM_TURB2LAMVISCRATIO": {"SST"},
}


@dataclass(frozen=True)
class Parameter:
    key: str
    initial: float
    lower: float
    upper: float
    logarithmic: bool = True

    def validate(self, model: str) -> None:
        if model not in PARAMETER_MODELS.get(self.key, set()):
            raise ValueError(f"{self.key} is not an allowed calibration input for {model}.")
        if not all(math.isfinite(v) for v in (self.initial, self.lower, self.upper)):
            raise ValueError(f"{self.key}: bounds and initial value must be finite.")
        if not 0 < self.lower <= self.initial <= self.upper or self.lower >= self.upper:
            raise ValueError(f"{self.key}: require 0 < lower <= initial <= upper and lower < upper.")
        if self.key == "FREESTREAM_TURBULENCEINTENSITY" and self.upper > 1:
            raise ValueError("Turbulence intensity is a fraction; its upper bound cannot exceed 1.")

    def normalized(self, value: float) -> float:
        f = math.log if self.logarithmic else float
        return (f(value) - f(self.lower)) / (f(self.upper) - f(self.lower))

    def physical(self, value: float) -> float:
        if self.logarithmic:
            return math.exp(math.log(self.lower) + value * math.log(self.upper / self.lower))
        return self.lower + value * (self.upper - self.lower)


@dataclass
class StudyOptions:
    fit: dict[str, Tolerance] = field(default_factory=lambda: {
        "cl": Tolerance(.01, .01), "cd": Tolerance(.0005, .02), "cm": Tolerance(.005, .01)})
    grid: dict[str, Tolerance] = field(default_factory=lambda: {
        "cl": Tolerance(.001, .002), "cd": Tolerance(.0001, .002), "cm": Tolerance(.0005, .002)})
    iteration: dict[str, Tolerance] = field(default_factory=lambda: {
        "cl": Tolerance(.00005), "cd": Tolerance(.000005), "cm": Tolerance(.00002)})
    decimal_places: dict[str, int] = field(default_factory=dict)
    significant_figures: dict[str, int] = field(default_factory=dict)
    significant_floors: dict[str, float] = field(default_factory=lambda: {"cl": 1e-6, "cd": 1e-8, "cm": 1e-6})
    residual_log10: float = -7.0
    residual_reduction: float = 4.0
    stability_window: int = 50
    convergence_check_interval: int = 100
    initialize_from_previous_mesh: bool = False
    max_time_levels: int = 4
    time_refinement_ratio: int = 2
    refinement_ratio: float = 1.5
    max_levels: int = 8
    max_cells: int = 250_000_000
    max_mesh_cycles: int = 3
    max_evaluations: int = 50
    max_iterations: int = 10000
    case_timeout_s: float = 3600
    total_timeout_s: float = 24 * 3600
    workers: int = 1
    fd_step: float = .05
    max_y_plus: float = 1.0

    def validate(self) -> None:
        if type(self.initialize_from_previous_mesh) is not bool:
            raise ValueError("Initialize from previous mesh solution must be enabled or disabled.")
        for q, places in self.decimal_places.items():
            if q not in QUANTITIES:
                raise ValueError(f"Unknown decimal-place output: {q}.")
            if type(places) is not int or not 0 <= places <= 8:
                raise ValueError(f"{q.upper()}: decimal places must be a whole number from 0 to 8.")
        if self.decimal_places.keys() & self.significant_figures.keys():
            raise ValueError("Choose decimal places or significant figures for each output.")
        for q, figures in self.significant_figures.items():
            if q not in QUANTITIES:
                raise ValueError(f"Unknown significant-figure output: {q}.")
            if type(figures) is not int or not 1 <= figures <= 8:
                raise ValueError(f"{q.upper()}: significant figures must be a whole number from 1 to 8.")
            floor = self.significant_floors.get(q)
            if type(floor) not in (float, int) or not math.isfinite(floor) or floor <= 0:
                raise ValueError(f"{q.upper()}: minimum absolute tolerance must be finite and positive.")
        for group in (self.fit, self.grid, self.iteration):
            for q in QUANTITIES:
                group[q].validate()
        for name, minimum in (("stability_window", 5), ("max_levels", 4), ("max_cells", 10),
                              ("max_time_levels", 4), ("time_refinement_ratio", 2),
                              ("max_mesh_cycles", 1), ("max_evaluations", 3), ("workers", 1),
                              ("max_iterations", 10), ("convergence_check_interval", 1)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}.")
        if self.max_iterations < 2 * self.stability_window:
            raise ValueError("Maximum iterations must be at least 2 × stability window.")
        if self.time_refinement_ratio > 4:
            raise ValueError("Time-step refinement ratio must be a whole number from 2 to 4.")
        if not math.isfinite(self.refinement_ratio) or not 1.2 <= self.refinement_ratio <= 2.5:
            raise ValueError("Refinement ratio must be between 1.2 and 2.5.")
        for name in ("case_timeout_s", "total_timeout_s", "residual_reduction", "fd_step", "max_y_plus"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if not math.isfinite(self.residual_log10) or self.residual_log10 >= 0:
            raise ValueError("Residual log10 threshold must be finite and negative.")
        if self.fd_step > .25:
            raise ValueError("Finite-difference step cannot exceed 0.25 of the normalized parameter range.")

    def resolved_precision(self, observations: Sequence[Observation | MeshPoint] = ()) -> StudyOptions:
        """Translate requested precision without altering custom tolerances or fit targets."""
        self.validate()
        grid, iteration = dict(self.grid), dict(self.iteration)
        for q, places in self.decimal_places.items():
            grid[q] = Tolerance(.5 * 10 ** -places)
            effective = grid[q].absolute
            for point in observations:
                if isinstance(point, Observation) and q in point.values:
                    fit_limit = point.uncertainty.get(q, self.fit[q].limit(point.values[q]))
                    effective = min(effective, .25 * fit_limit)
            iteration[q] = Tolerance(.1 * effective)
        for q, figures in self.significant_figures.items():
            floor = self.significant_floors[q]
            grid[q] = SignificantTolerance(floor, figures=figures)
            # Significant-figure runs compare rounded coefficients directly.
            # Keep a serializable numeric allowance for existing setup records.
            iteration[q] = grid[q]
        return replace(self, grid=grid, iteration=iteration)


def mesh_at_level(base: MeshSettings, level: int, ratio: float) -> MeshSettings:
    """Refine all spacing scales while preserving geometry and layer thickness."""
    scale = ratio ** level
    thickness = base.boundary_layer_thickness_fraction
    if base.boundary_layer_extent_mode == "layer count":
        growth = base.boundary_layer_growth_ratio
        thickness = base.boundary_layer_first_height_fraction * (
            base.boundary_layer_layers if math.isclose(growth, 1) else
            (growth ** base.boundary_layer_layers - 1) / (growth - 1))
    result = replace(base,
        airfoil_size_fraction=base.airfoil_size_fraction / scale,
        farfield_size_fraction=base.farfield_size_fraction / scale,
        curvature_points=math.ceil(base.curvature_points * scale),
        distance_sampling=math.ceil(base.distance_sampling * scale),
        boundary_layer_first_height_fraction=base.boundary_layer_first_height_fraction / scale,
        boundary_layer_growth_ratio=base.boundary_layer_growth_ratio ** (1 / scale),
        boundary_layer_extent_mode="total thickness",
        boundary_layer_thickness_fraction=thickness)
    validate_settings(result)
    return result


def _header(value: str) -> str:
    return "".join(c for c in value.lower() if c.isalnum())


def read_history(path: Path, *, physical_endpoints: bool = False) -> dict[str, list[float]]:
    """SU2 CSV uses quoted CL/CD/CMz and rms[Rho], rms[nu], etc."""
    aliases = {"cl": "cl", "lift": "cl", "cd": "cd", "drag": "cd",
               "cmz": "cm", "momentz": "cm", "cm": "cm",
               "tavgcl": "tavgcl", "tavglift": "tavgcl", "tavgcd": "tavgcd", "tavgdrag": "tavgcd",
               "tavgcmz": "tavgcm", "tavgmomentz": "tavgcm", "tavgcm": "tavgcm"}
    result: dict[str, list[float]] = {}
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, skipinitialspace=True)
            if not reader.fieldnames:
                raise CaseFailed("SU2 history is empty.")
            columns = {}
            for key in reader.fieldnames:
                name = _header(key)
                if name in aliases:
                    columns[key] = aliases[name]
                elif name.startswith("rms") or name in {"timeiter", "inneriter", "curtime", "timestep"}:
                    columns[key] = name
            result = {name: [] for name in columns.values()}
            current_step = None
            previous_inner = None
            have_endpoint = False
            for row in reader:
                numbers = {}
                for key, name in columns.items():
                    number = float(row[key])
                    if not math.isfinite(number):
                        raise ValueError("non-finite history value")
                    numbers[name] = number
                replace_last = False
                if physical_endpoints:
                    step, inner = numbers["timeiter"], numbers["inneriter"]
                    if step != int(step) or inner != int(inner) or inner < 0:
                        raise ValueError("invalid physical or inner iteration")
                    if step != current_step:
                        if step != (0 if current_step is None else current_step + 1):
                            raise ValueError("missing or out-of-order physical step")
                        current_step, have_endpoint, previous_inner = step, False, None
                    else:
                        replace_last = have_endpoint
                        have_endpoint = True
                    if previous_inner is not None and inner <= previous_inner:
                        raise ValueError("out-of-order inner iteration")
                    previous_inner = inner
                for name, number in numbers.items():
                    if replace_last:
                        result[name][-1] = number
                    else:
                        result[name].append(number)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise CaseFailed(f"Invalid SU2 history {path}: {exc}") from exc
    return result


def assess_history(history: Mapping[str, Sequence[float]], required: Sequence[str],
                   options: StudyOptions) -> tuple[bool, dict[str, float], str]:
    window = options.stability_window
    residuals = [key for key in history if key.startswith("rms")]
    if not residuals:
        return False, {}, "Missing RMS residual columns in history."
    for key in [*required, *residuals]:
        values = history.get(key, [])
        if len(values) < 2 * window or not all(math.isfinite(v) for v in values):
            return False, {}, f"Insufficient or nonfinite history for {key}."
    outputs = {q: float(np.mean(history[q][-window:])) for q in required}
    for q in required:
        if q in options.significant_figures:
            # Keep the reported mean in the same rounding bucket at exact ties.
            outputs[q] = float(sum((Decimal(str(value)) for value in history[q][-window:]),
                                   Decimal(0)) / window)
    for key in residuals:
        values = history[key]
        # Already logarithmic in SU2 history; never take log10 a second time.
        peak = max(values[:window])
        tail = max(values[-window:])
        if tail > options.residual_log10:
            return False, outputs, f"{key} log10 residual {tail:.3g} exceeds threshold."
        # A residual initially below the absolute threshold need not fall again.
        if peak > options.residual_log10 and peak - tail < options.residual_reduction:
            return False, outputs, f"{key} has not reached the requested residual reduction."
    for q in required:
        values = history[q]
        recent, previous = values[-window:], values[-2 * window:-window]
        if q in options.significant_figures:
            figures = options.significant_figures[q]
            rounded = rounded_significant(recent[-1], figures)
            if any(rounded_significant(value, figures) != rounded
                   for value in values[-2 * window:]):
                return False, outputs, f"{q.upper()} rounded to {figures} significant figures is still changing."
            continue
        limit = options.iteration[q].limit(outputs[q])
        if abs(outputs[q] - float(np.mean(previous))) > limit or max(recent) - min(recent) > 2 * limit:
            return False, outputs, f"{q.upper()} still drifting or oscillating."
    return True, outputs, "Residuals and monitored forces stable."


@dataclass(frozen=True)
class MeshResult:
    level: int
    path: Path
    cells: int
    nodes: int
    settings: MeshSettings


@dataclass
class CaseResult:
    values: dict[str, float]
    directory: str = ""
    seconds: float = 0.0
    max_y_plus: float | None = None
    time_step: float | None = None


def grid_metric(values: Sequence[float], nodes: Sequence[int], tolerance: Tolerance) -> dict:
    """Unequal-ratio Richardson estimate using effective 2D mesh spacing.

    GCI is only reported for monotonic, resolvable trends. Near-flat data gets
    a separately labelled range test, never a fabricated convergence order.
    The caller requires two successive acceptable triplets.
    """
    coarse, medium, fine = values
    limit = tolerance.limit(fine)
    result = {"values": list(values), "limit": limit, "medium_limit": tolerance.limit(medium), "pass": False,
              "fine_uncertainty": None, "medium_uncertainty": None, "order": None}
    if not all(math.isfinite(x) for x in values) or not (0 < nodes[0] < nodes[1] < nodes[2]):
        return {**result, "reason": "Nonfinite output or non-increasing mesh node counts."}
    r32, r21 = math.sqrt(nodes[1] / nodes[0]), math.sqrt(nodes[2] / nodes[1])
    if min(r32, r21) < 1.1:
        return {**result, "reason": "Effective grid refinement ratio is below 1.1."}
    d32, d21 = coarse - medium, medium - fine
    spread = max(values) - min(values)
    if spread <= .05 * limit:
        return {**result, "pass": True, "reason": "Near-flat three-grid range (GCI unresolved).",
                "fine_uncertainty": 2 * spread, "medium_uncertainty": 2 * spread}
    if d32 * d21 <= 0 or abs(d21) >= abs(d32):
        return {**result, "reason": "Oscillatory or non-contracting refinement sequence."}
    target = d32 / d21
    def ratio(p: float) -> float:
        return r21 ** p * math.expm1(p * math.log(r32)) / math.expm1(p * math.log(r21))
    lo, hi = .1, 8.0
    if not ratio(lo) <= target <= ratio(hi):
        return {**result, "reason": "Observed order outside credible range [0.1, 8]."}
    for _ in range(60):
        mid = (lo + hi) / 2
        if ratio(mid) < target:
            lo = mid
        else:
            hi = mid
    observed = (lo + hi) / 2
    # Do not claim superconvergence to reduce the estimated error.
    p = min(observed, 2.0)
    uncertainty = 1.25 * abs(d21) / math.expm1(p * math.log(r21))
    return {**result, "pass": uncertainty <= limit and abs(d21) <= limit,
            "fine_uncertainty": uncertainty, "medium_uncertainty": uncertainty * r21 ** p,
            "order": observed, "reason": "Richardson/GCI estimate; order capped at 2 for error bounds."}


class StudyEngine:
    """Sequential study stages; backend may parallelize independent SU2 cases."""

    def __init__(self, backend, observations: list[Observation], parameters: list[Parameter],
                 options: StudyOptions, emit: Callable[[dict], None] = lambda event: None):
        self.backend, self.observations = backend, observations
        self.parameters, self.options, self.emit = parameters, options, emit
        self.options = options.resolved_precision(observations)
        self.train = [o for o in observations if o.split == "train"]
        self.validation = [o for o in observations if o.split == "validation"]
        self.evaluations = 0
        self.grid_records: list[dict] = []
        self.fit_records: list[dict] = []
        self.warnings: list[str] = []

    def _physical(self, x) -> dict[str, float]:
        return {p.key: p.physical(float(v)) for p, v in zip(self.parameters, x)}

    def _scale(self, o: Observation, q: str) -> float:
        return o.uncertainty.get(q, self.options.fit[q].limit(o.values[q]))

    def _grid_tolerance(self, o: Observation, q: str, reference: float | None = None) -> Tolerance:
        # Per-observation fit tolerance can tighten but never loosen grid accuracy.
        if q in self.options.significant_figures:
            tolerance = replace(self.options.grid[q], cap=.25 * self._scale(o, q))
            return tolerance
        target = min(self.options.grid[q].limit(o.values[q]), .25 * self._scale(o, q))
        if self.options.iteration[q].limit(o.values[q]) > .1 * target:
            raise ValueError(f"{o.name} {q}: iteration tolerance must be <= 10% of effective grid tolerance ({target:g}).")
        return Tolerance(target)

    def certify(self, params: dict[str, float], start: int, stage: str) -> int:
        recent: list[tuple[MeshResult, list[CaseResult]]] = []
        previous_pass = False
        for level in range(start, self.options.max_levels):
            self.backend.check()
            self.emit({"stage": stage, "message": f"Evaluating mesh level {level}."})
            mesh = self.backend.mesh(level)
            # Held-out outputs remain excluded from the objective. Their operating
            # conditions and requested numerical observables can constrain the grid.
            cases = self.backend.evaluate(mesh, params, self.observations)
            recent.append((mesh, cases))
            recent = recent[-3:]
            if len(recent) < 3:
                continue
            records = []
            for index, obs in enumerate(self.observations):
                for q in obs.quantities:
                    metric = grid_metric([row[1][index].values[q] for row in recent],
                                         [row[0].nodes for row in recent],
                                         self._grid_tolerance(obs, q, recent[-1][1][index].values[q]))
                    records.append({"point": obs.name, "quantity": q, **metric})
            fine_wall_ok = self._wall_pass(recent[-1][1])
            passed = all(r["pass"] for r in records) and fine_wall_ok
            record = {"stage": stage, "levels": [m.level for m, _ in recent],
                      "metrics": records, "max_y_plus": [c.max_y_plus for c in recent[-1][1]],
                      "wall_resolution_pass": fine_wall_ok,
                      "pass": passed, "confirmed": passed and previous_pass}
            self.grid_records.append(record)
            self.emit({"stage": stage, "message": f"Levels {record['levels']}: " +
                       ("tolerances pass" if passed else "refinement required"), "grid": record})
            if passed and previous_pass:
                medium_ok = all(r["medium_uncertainty"] is not None and
                                r["medium_uncertainty"] <= min(r["limit"], r["medium_limit"]) for r in records)
                medium_ok = medium_ok and self._wall_pass(recent[-2][1])
                selected = recent[-2 if medium_ok else -1][0].level
                self.emit({"stage": stage, "message": f"Selected production mesh level {selected}."})
                return selected
            previous_pass = passed
        raise StudyStopped(f"{stage}: grid convergence not demonstrated within {self.options.max_levels} mesh levels.")

    def _wall_pass(self, cases: list[CaseResult]) -> bool:
        if not getattr(self.backend, "requires_wall_resolution", True):
            return True
        return all(c.max_y_plus is not None and c.max_y_plus <= self.options.max_y_plus for c in cases)

    def _evaluate_fit(self, level: int, x) -> tuple[np.ndarray, list[CaseResult], float]:
        self.backend.check()
        if self.evaluations >= self.options.max_evaluations:
            raise StudyStopped("Calibration evaluation budget reached before requested agreement.")
        self.evaluations += 1
        params = self._physical(x)
        cases = self.backend.evaluate(self.backend.mesh(level), params, self.train)
        counts = {q: sum(q in o.values for o in self.train) for q in QUANTITIES}
        errors, normalized = [], []
        for obs, case in zip(self.train, cases):
            for q, target in obs.values.items():
                residual = (case.values[q] - target) / self._scale(obs, q)
                normalized.append(residual)
                errors.append(residual / math.sqrt(counts[q]))
        vector = np.asarray(errors)
        record = {"evaluation": self.evaluations, "level": level, "parameters": params,
                  "loss": float(vector @ vector), "max_normalized_error": max(map(abs, normalized))}
        self.fit_records.append(record)
        self.emit({"stage": "calibration", "message":
                   f"Evaluation {self.evaluations}: maximum error / tolerance = {record['max_normalized_error']:.4g}",
                   "fit": record})
        return vector, cases, record["max_normalized_error"]

    def calibrate(self, level: int, x) -> tuple[np.ndarray, bool, str]:
        """Bounded central finite differences and damped least-squares steps.

        Coordinates are normalized (optionally log-scaled). Line search accepts
        only lower-loss, individually converged forward solutions. Stagnation is
        explicitly distinct from matching the experimental tolerance.
        """
        residual, _, maximum = self._evaluate_fit(level, x)
        damping, radius = 1e-3, .25
        while maximum > 1:
            if self.evaluations + 2 * len(x) + 1 > self.options.max_evaluations:
                return x, False, "Calibration evaluation budget exhausted."
            columns = []
            for j in range(len(x)):
                plus, minus = x.copy(), x.copy()
                plus[j] = min(1., x[j] + self.options.fd_step)
                minus[j] = max(0., x[j] - self.options.fd_step)
                try:
                    a = residual if plus[j] == x[j] else self._evaluate_fit(level, plus)[0]
                    b = residual if minus[j] == x[j] else self._evaluate_fit(level, minus)[0]
                except CaseFailed as exc:
                    return x, False, f"Finite-difference probe did not converge: {exc}"
                columns.append((a - b) / (plus[j] - minus[j]))
            jacobian = np.column_stack(columns)
            singular = np.linalg.svd(jacobian, compute_uv=False)
            if singular[0] < 1e-5:
                return x, False, "Selected inputs have negligible resolved sensitivity; cannot identify a fit."
            if singular[-1] / singular[0] < 1e-4:
                warning = "Calibration inputs are correlated or weakly identifiable; fitted values are not unique."
                if warning not in self.warnings:
                    self.warnings.append(warning)
                    self.emit({"stage": "calibration", "message": warning})
            step = np.linalg.solve(jacobian.T @ jacobian + damping * np.eye(len(x)),
                                   -jacobian.T @ residual)
            step *= min(1., radius / max(float(np.linalg.norm(step)), 1e-30))
            improved = False
            for shrink in (1., .5, .25, .125):
                candidate = np.clip(x + shrink * step, 0., 1.)
                if np.linalg.norm(candidate - x) < 1e-6:
                    continue
                if self.evaluations >= self.options.max_evaluations:
                    break
                try:
                    trial, _, trial_max = self._evaluate_fit(level, candidate)
                except CaseFailed as exc:
                    self.emit({"stage": "calibration", "message": f"Rejected failed trial: {exc}"})
                    continue
                if trial @ trial < residual @ residual:
                    x, residual, maximum = candidate, trial, trial_max
                    damping = max(1e-8, damping / 3)
                    improved = True
                    break
            if not improved:
                radius /= 2
                damping *= 10
                if radius < .005:
                    return x, False, "Optimizer stalled without meeting experimental tolerances."
        return x, True, "Every training measurement is within its requested tolerance."

    def run(self) -> dict:
        self.options.validate()
        count = sum(len(o.values) for o in self.train)
        if not self.parameters or len(self.parameters) > count:
            raise ValueError("Select at least one parameter and no more parameters than training measurements.")
        for obs in self.observations:
            for q in obs.values:
                self._grid_tolerance(obs, q)
        x = np.array([p.normalized(p.initial) for p in self.parameters])
        level = self.certify(self._physical(x), 0, "initial mesh convergence")
        fit_ok, fit_reason = False, "Calibration not run."
        for cycle in range(self.options.max_mesh_cycles):
            self.emit({"stage": "calibration", "message": f"Calibration cycle {cycle + 1}, mesh level {level}."})
            x, fit_ok, fit_reason = self.calibrate(level, x)
            final_level = self.certify(self._physical(x), max(0, level - 2), "final mesh verification")
            if final_level > level:
                level = final_level
                if cycle + 1 == self.options.max_mesh_cycles:
                    raise StudyStopped("Final verification required a finer mesh; recalibration cycle budget exhausted.")
                continue
            # Keep the calibration mesh if a coarser one would also pass.
            results = self.backend.evaluate(self.backend.mesh(level), self._physical(x), self.observations)
            comparisons = []
            for obs, result in zip(self.observations, results):
                for q, expected in obs.values.items():
                    error = result.values[q] - expected
                    limit = self._scale(obs, q)
                    comparisons.append({"point": obs.name, "split": obs.split, "alpha_deg": obs.alpha,
                        "mach": obs.mach, "re": obs.reynolds, "quantity": q, "experimental": expected,
                        "cfd": result.values[q], "error": error, "tolerance": limit,
                        "pass": abs(error) <= limit, "case_directory": result.directory})
            fit_ok = all(c["pass"] for c in comparisons if c["split"] == "train")
            validation_ok = all(c["pass"] for c in comparisons if c["split"] == "validation") if self.validation else None
            status = ("validated" if validation_ok else "validation_failed") if fit_ok and self.validation else (
                "calibrated_no_holdout" if fit_ok else "fit_not_met")
            if not self.validation:
                self.warnings.append("No held-out rows supplied; this is calibration, not independent validation.")
            return {"status": status, "mesh_level": level, "parameters": self._physical(x),
                    "fit_met": fit_ok, "fit_reason": fit_reason, "validation_met": validation_ok,
                    "comparisons": comparisons, "warnings": self.warnings,
                    "grid_history": self.grid_records, "fit_history": self.fit_records}
        raise StudyStopped("Study ended without final verification.")


class MeshStudyEngine(StudyEngine):
    """Reuse the refinement loop without fitting or any experimental targets."""

    def __init__(self, backend, points: list[MeshPoint], options: StudyOptions,
                 emit: Callable[[dict], None] = lambda event: None):
        super().__init__(backend, [], [], options, emit)
        self.observations = points

    def _grid_tolerance(self, o: MeshPoint, q: str, reference: float | None = None) -> Tolerance:
        tolerance = self.options.grid[q]
        reference = 0.0 if reference is None else reference
        if (q not in self.options.significant_figures
                and self.options.iteration[q].limit(reference) > .1 * tolerance.limit(reference)):
            raise ValueError(f"{q.upper()}: run stability tolerance must be <= 10% of grid tolerance.")
        return tolerance

    def run(self) -> dict:
        self.options.validate()
        if not self.observations:
            raise ValueError("Mesh optimization requires operating conditions from Run.")
        for point in self.observations:
            for q in point.quantities:
                self._grid_tolerance(point, q)
        level = self.certify({}, 0, "mesh optimization")
        mesh = self.backend.mesh(level)
        cases = self.backend.evaluate(mesh, {}, self.observations)
        rows = [{"point": point.name, "alpha_deg": point.alpha, "mach": point.mach,
                 "re": point.reynolds, "quantity": q, "cfd": case.values[q],
                 "mesh_level": level, "max_y_plus": case.max_y_plus,
                 "case_directory": case.directory}
                for point, case in zip(self.observations, cases) for q in point.quantities]
        return {"status": "mesh_converged", "reason": "Mesh convergence demonstrated at the Run operating point.",
                "mesh_level": level, "parameters": {}, "mesh_results": rows,
                "grid_history": self.grid_records, "fit_history": [], "warnings": [],
                "cells": mesh.cells, "nodes": mesh.nodes}
