"""Portable contracts for explicitly exported benchmark observations."""
import re
from typing import Literal

from pydantic import Field, field_validator, model_validator
from whisper.models import StrictModel

Benchmark = Literal['tmr-flatplate-sa', 'tmr-onera-m6-2308']


class WallPolicy(StrictModel):
    treatment: Literal['wall_resolved', 'wall_function'] = 'wall_resolved'
    mesh_family: Literal['unstructured_prismatic', 'single_block_structured'] = 'unstructured_prismatic'
    required_patches: list[str] = Field(min_length=1)
    tip_patches: list[str] = Field(default_factory=list, description='Optional native tip-only patches; span bins are required on other patches.')
    minimum_layers: int = Field(default=10, ge=1, strict=True)
    minimum_wall_normal_cells: int = Field(default=20, ge=1, strict=True)
    minimum_area_fraction: float = Field(default=.99, gt=0, le=1)

    @model_validator(mode='after')
    def unique_patches(self):
        if any(not p.strip() for p in self.required_patches) or len(set(self.required_patches)) != len(self.required_patches):
            raise ValueError('Wall patches must be nonempty and unique.')
        if (len(set(self.tip_patches)) != len(self.tip_patches)
                or not set(self.tip_patches) < set(self.required_patches)):
            raise ValueError('Tip-only patches must be a unique proper subset of required patches.')
        return self


class IterationPolicy(StrictModel):
    tail_samples: int = Field(default=20, ge=5, strict=True)
    maximum_residual_norm: float = Field(default=1e-5, gt=0)
    minimum_residual_decades: float = Field(default=3, gt=0)
    maximum_relative_qoi_range: float = Field(default=.001, gt=0)
    maximum_mass_imbalance_fraction: float = Field(default=.001, gt=0)


class SolverIdentity(StrictModel):
    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    turbulence_model: str = Field(min_length=1)
    spatial_scheme: str = Field(min_length=1)
    formal_order: float = Field(default=2, gt=0, le=20)


class RunFiles(StrictModel):
    geometry: str
    mesh: str
    native_config: str
    mesh_metrics: str
    execution: str
    history: str
    wall_inventory: str
    wall_samples: str


class ComparisonTable(StrictModel):
    path: str = Field(min_length=1)
    quantity: Literal['cf', 'cp', 'u_plus']
    coordinate: Literal['x_grid_m', 'x_over_l', 'y_plus']
    station_eta: float | None = Field(default=None, ge=0, le=1)
    station_x_over_l: float | None = Field(default=None, ge=0)
    station_x_grid_m: float | None = Field(default=None, ge=0)
    station_reference_length_m: float | None = Field(default=None, gt=0)
    surface_side: Literal['upper', 'lower'] | None = None
    extraction_identity: str = Field(min_length=1)

    @model_validator(mode='after')
    def coherent_semantics(self):
        if self.quantity != 'u_plus' and (self.station_x_grid_m is not None
                or self.station_reference_length_m is not None):
            raise ValueError('Only u+ tables admit a streamwise station definition.')
        if self.quantity == 'cf' and (self.coordinate not in {'x_grid_m', 'x_over_l'}
                or self.station_eta is not None or self.station_x_over_l is not None
                or self.surface_side is not None):
            raise ValueError('Cf table requires a streamwise coordinate and no station.')
        if self.quantity == 'cp' and (self.coordinate != 'x_over_l'
                or self.station_eta is None or self.station_x_over_l is not None
                or self.surface_side is None):
            raise ValueError('Cp table requires x/L and one span station eta.')
        if self.quantity == 'u_plus':
            dimensional = self.station_x_grid_m is not None
            normalized = self.station_x_over_l is not None
            if (self.coordinate != 'y_plus' or self.station_eta is not None
                    or self.surface_side is not None or dimensional == normalized
                    or (normalized and self.station_reference_length_m is None)
                    or (dimensional and self.station_reference_length_m is not None)):
                raise ValueError('u+ table requires y+ and one station: grid x in metres, '
                                 'or x/L with an explicit reference length in metres.')
        return self


class RunRequest(StrictModel):
    format: Literal['whisper-benchmark-run'] = 'whisper-benchmark-run'
    schema_version: Literal['1.0'] = '1.0'
    benchmark: Benchmark
    purpose: Literal['solver_evidence', 'software_fixture']
    producer: str = Field(min_length=1)
    export_method: str = Field(min_length=1)
    solver: SolverIdentity
    # Include all additional native state/reference values here. Exact equality
    # across grids is intentional: a model/domain study is not a grid study.
    conditions: dict[str, float | str]
    references: dict[str, float | str] = Field(min_length=1)
    frame: str = Field(min_length=1)
    geometry_variant: str = Field(min_length=1)
    domain_bounds_m: tuple[float, float, float, float, float, float]
    refinement_family: str = Field(min_length=1)
    refinement_description: str = Field(min_length=1)
    refined_axes: list[Literal['x', 'y', 'z']] = Field(min_length=2, max_length=3)
    qoi: str = Field(min_length=1, description='Dimensionless coefficient and sign/reference convention.')
    walls: WallPolicy
    iterations: IterationPolicy = Field(default_factory=IterationPolicy)
    files: RunFiles
    comparison_tables: dict[str, ComparisonTable] = Field(default_factory=dict, max_length=32)

    @field_validator('comparison_tables')
    @classmethod
    def valid_comparison_names(cls, value):
        if any(not re.fullmatch(r'[a-z][a-z0-9-]{0,47}', name) for name in value):
            raise ValueError('Comparison table names must be lowercase slugs.')
        return value

    @model_validator(mode='after')
    def valid_bounds(self):
        b = self.domain_bounds_m
        if any(b[i+1] <= b[i] for i in (0, 2, 4)):
            raise ValueError('Domain bounds require xmin<xmax, ymin<ymax, zmin<zmax in metres.')
        if len(set(self.refined_axes)) != len(self.refined_axes):
            raise ValueError('Refined axes must be unique.')
        return self


class MeshMetrics(StrictModel):
    dimension: Literal[2, 3]
    cells: int = Field(gt=0, le=2**63-1, strict=True)
    measure: float = Field(gt=0, description='Domain area m^2 in 2D; volume m^3 in 3D.')
    minimum_cell_measure: float = Field(gt=0)
    maximum_nonorthogonality_deg: float = Field(ge=0, lt=90)
    maximum_skewness: float = Field(ge=0)


class ExportedExecution(StrictModel):
    exit_code: int = Field(strict=True)
    solver_name: str
    solver_version: str
    command: list[str] = Field(min_length=1)


class StudyRequest(StrictModel):
    format: Literal['whisper-three-grid-study'] = 'whisper-three-grid-study'
    schema_version: Literal['1.0'] = '1.0'
    benchmark_capture: str
    # Explicit order; pyGCS itself silently sorts, so admission occurs first.
    coarse: str
    medium: str
    fine: str
    minimum_refinement_ratio: float = Field(default=1.3, gt=1)
    maximum_fine_gci_fraction: float = Field(default=.05, gt=0)
    maximum_asymptotic_deviation: float = Field(default=.1, gt=0, lt=1)
    maximum_observed_order: float = Field(default=5, gt=0, le=20)
    timeout_seconds: float = Field(default=30, gt=0, le=300)
