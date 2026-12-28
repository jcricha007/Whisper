"""Versioned, solver-neutral contracts owned by Whisper."""

from __future__ import annotations

from enum import IntEnum, StrEnum
from pathlib import Path
from typing import Any, Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


PositiveFloat = Annotated[float, Field(gt=0)]
NonNegativeFloat = Annotated[float, Field(ge=0)]
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class StrictModel(BaseModel):
    """Base contract that rejects unknown fields.

    Enum strings and JSON arrays are normalized by Pydantic so the same
    canonical document behaves consistently through JSON and Python APIs.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class FidelityTier(IntEnum):
    GEOMETRY = 0
    SCREENING = 1
    ENGINEERING_CFD = 2
    ADVANCED = 3


class ResultStatus(StrEnum):
    FAILED = "failed"
    INCOMPLETE = "incomplete"
    SCREENING = "screening"
    VALIDATED = "validated_within_documented_envelope"


class CheckStatus(StrEnum):
    PASS = "pass"
    FAIL = "fail"


class ExecutionStatus(StrEnum):
    COMPLETED = "completed"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"


class AxisDirection(StrEnum):
    POSITIVE_X = "+x"
    NEGATIVE_X = "-x"
    POSITIVE_Y = "+y"
    NEGATIVE_Y = "-y"
    POSITIVE_Z = "+z"
    NEGATIVE_Z = "-z"

    @property
    def base_axis(self) -> str:
        return self.value[-1]


class CoordinateSystem(StrictModel):
    forward: AxisDirection
    up: AxisDirection

    @model_validator(mode="after")
    def require_distinct_axes(self) -> "CoordinateSystem":
        if self.forward.base_axis == self.up.base_axis:
            raise ValueError("forward and up must use different physical axes")
        return self


class GeometryAsset(StrictModel):
    uri: str = Field(min_length=1)
    sha256: Sha256
    length_unit: Literal["m", "cm", "mm", "in", "ft"]
    coordinates: CoordinateSystem
    watertight_required: bool = True
    boundary_names: list[str] = Field(min_length=1)


class ReferenceQuantities(StrictModel):
    area_m2: PositiveFloat
    length_m: PositiveFloat
    span_m: PositiveFloat | None = None
    chord_m: PositiveFloat | None = None
    moment_center_m: tuple[float, float, float]


class Atmosphere(StrictModel):
    altitude_m: float
    pressure_pa: PositiveFloat
    temperature_k: PositiveFloat
    density_kg_m3: PositiveFloat
    dynamic_viscosity_pa_s: PositiveFloat


class FlowCondition(StrictModel):
    mach: NonNegativeFloat
    angle_of_attack_deg: float = Field(ge=-90, le=90)
    sideslip_deg: float = Field(ge=-90, le=90, default=0.0)
    reynolds_number: PositiveFloat | None = None


class AnalysisCase(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    case_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
    geometry: GeometryAsset
    reference: ReferenceQuantities
    atmosphere: Atmosphere
    flow: FlowCondition
    fidelity: FidelityTier
    backend: str = Field(min_length=1)
    physics_recipe: str = Field(min_length=1)
    source: str = Field(default="standalone", min_length=1)
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)

    @model_validator(mode="after")
    def enforce_tier_zero_backend(self) -> "AnalysisCase":
        if self.fidelity == FidelityTier.GEOMETRY and self.backend != "geometry":
            raise ValueError("Tier 0 cases must use the built-in 'geometry' backend")
        if self.fidelity != FidelityTier.GEOMETRY and self.backend == "geometry":
            raise ValueError("The 'geometry' backend is valid only for Tier 0")
        return self

    @classmethod
    def from_json_file(cls, path: str | Path) -> "AnalysisCase":
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


class QualityGate(StrictModel):
    name: str = Field(min_length=1)
    passed: bool
    measured: float | str | bool | None = None
    criterion: str = Field(min_length=1)
    message: str | None = None


class AerodynamicCoefficients(StrictModel):
    lift: float | None = None
    drag: float | None = None
    side_force: float | None = None
    rolling_moment: float | None = None
    pitching_moment: float | None = None
    yawing_moment: float | None = None


class ResultPackage(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    run_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
    case_id: str
    input_sha256: Sha256
    backend: str
    backend_version: str
    adapter_version: str
    status: ResultStatus
    coefficients: AerodynamicCoefficients = Field(default_factory=AerodynamicCoefficients)
    quality_gates: list[QualityGate] = Field(default_factory=list)
    artifacts: dict[str, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)


class GeometryCheck(StrictModel):
    name: str = Field(min_length=1)
    status: CheckStatus
    detail: str = Field(min_length=1)


class GeometryQualification(StrictModel):
    uri: str
    resolved_path: str | None
    extension: str | None
    size_bytes: int | None = Field(default=None, ge=0)
    declared_sha256: Sha256
    actual_sha256: Sha256 | None = None
    passed: bool
    checks: list[GeometryCheck]


class BackendSnapshot(StrictModel):
    name: str
    role: str
    source_url: str
    license_id: str
    integration_mode: Literal["builtin", "python", "executable", "service"]
    numerical_authority: bool
    tiers: list[FidelityTier]
    available: bool
    version: str | None
    execution_enabled: bool
    detail: str


class RuntimeEnvironment(StrictModel):
    python_version: str
    operating_system: str
    operating_system_release: str
    machine: str


class RunManifest(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    manifest_id: str = Field(pattern=r"^wm_[0-9a-f]{16}$")
    case_sha256: Sha256
    case: AnalysisCase
    geometry_qualification: GeometryQualification
    backend: BackendSnapshot
    whisper_version: str
    environment: RuntimeEnvironment
    ready: bool
    blockers: list[str] = Field(default_factory=list)


class ArtifactRecord(StrictModel):
    path: str
    size_bytes: int = Field(ge=0)
    sha256: Sha256


class ExecutionRecord(StrictModel):
    schema_version: Literal["1.0", "1.1", "1.2"] = "1.2"
    run_id: str = Field(pattern=r"^wr_[0-9a-f]{16}$")
    manifest_id: str = Field(pattern=r"^wm_[0-9a-f]{16}$")
    case_sha256: Sha256 | None = None
    geometry_sha256: Sha256 | None = None
    config_path: str | None = None
    input_snapshot_directory: Literal["inputs"] | None = None
    executable_sha256: Sha256 | None = None
    backend: Literal["su2"]
    backend_version: str
    adapter_version: str
    command: list[str]
    environment: dict[str, str]
    working_directory: str
    started_at_utc: str
    finished_at_utc: str
    elapsed_seconds: NonNegativeFloat
    status: ExecutionStatus
    return_code: int | None
    timed_out: bool
    stdout_path: str
    stderr_path: str
    input_artifacts: list[ArtifactRecord]
    output_artifacts: list[ArtifactRecord]
    warning: str


class ConvergenceCriteria(StrictModel):
    """Controlled preliminary gates for one SU2 history file."""

    min_rows: int = Field(default=20, ge=2)
    tail_window: int = Field(default=10, ge=2)
    max_final_density_residual: float = -6.0
    min_density_residual_drop: NonNegativeFloat = 3.0
    max_lift_tail_span: NonNegativeFloat = 1e-4
    max_drag_tail_span: NonNegativeFloat = 1e-5
    max_side_force_tail_span: NonNegativeFloat = 1e-4
    max_moment_tail_span: NonNegativeFloat = 1e-4

    @model_validator(mode="after")
    def require_tail_within_history(self) -> "ConvergenceCriteria":
        if self.tail_window > self.min_rows:
            raise ValueError("tail_window cannot exceed min_rows")
        return self

