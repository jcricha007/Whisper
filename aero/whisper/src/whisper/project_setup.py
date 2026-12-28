"""Explicit SI setup shared by the desktop form and headless project creation."""
from pathlib import Path
import re
import tempfile
from typing import Literal
from pydantic import Field, model_validator
from .models import AnalysisCase, StrictModel, PositiveFloat
from .preparation import ExternalFlowRecipe
from .projects import create_project
from .validation import sha256_file

class ProjectSetup(StrictModel):
    schema_version: Literal['1.0'] = '1.0'
    case_id: str = Field(default='external-flow', pattern=r'^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$')
    mesh: str = Field(min_length=1)
    revision: str = ''
    confirmed_mesh_frame: bool = False
    walls: list[str] = Field(default_factory=lambda:['aircraft'], min_length=1)
    farfield: list[str] = Field(default_factory=lambda:['farfield'], min_length=1)
    symmetry: list[str] = Field(default_factory=list)
    mach: PositiveFloat = .3
    alpha_deg: float = Field(default=0, ge=-90, le=90)
    beta_deg: float = Field(default=0, ge=-90, le=90)
    pressure_pa: PositiveFloat = 101325
    temperature_k: PositiveFloat = 288.15
    viscosity_pa_s: PositiveFloat = 1.7894e-5
    area_m2: PositiveFloat = 1
    length_m: PositiveFloat = 1
    moment_x_m: float = 0
    moment_y_m: float = 0
    moment_z_m: float = 0
    gamma: float = Field(default=1.4, gt=1)
    gas_constant_j_kg_k: PositiveFloat = 287.058
    solver: Literal['EULER','RANS'] = 'EULER'
    turbulence: Literal['SA','SA_NEG','SST'] = 'SA'
    iterations: int = Field(default=1000, ge=1, le=10000000)
    cfl: PositiveFloat = 3

    @model_validator(mode='after')
    def require_frame_declaration(self):
        if not self.confirmed_mesh_frame:
            raise ValueError('Confirm metre mesh coordinates: forward -x, right +y, up +z; no transform is performed.')
        return self

    @model_validator(mode='after')
    def require_unique_marker_roles(self):
        roles = {}
        for role, names in [('wall', self.walls), ('farfield', self.farfield),
                            ('symmetry', self.symmetry)]:
            for name in names:
                if name == 'NONE' or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_.-]*', name):
                    raise ValueError(f'Invalid {role} marker {name!r}; use a safe SU2 marker token.')
                if name in roles:
                    raise ValueError(
                        f'Marker {name!r} appears more than once ({roles[name]} and {role}); '
                        'assign each marker exactly one role.'
                    )
                roles[name] = role
        return self

    def contracts(self, base: Path | None = None):
        mesh = (Path(base or Path.cwd()) / self.mesh).resolve()
        density = self.pressure_pa / (self.gas_constant_j_kg_k*self.temperature_k)
        case = AnalysisCase.model_validate(dict(case_id=self.case_id,
            geometry=dict(uri=str(mesh), sha256=sha256_file(mesh), length_unit='m',
                coordinates=dict(forward='-x', up='+z'), boundary_names=self.walls),
            reference=dict(area_m2=self.area_m2,length_m=self.length_m,
                moment_center_m=[self.moment_x_m,self.moment_y_m,self.moment_z_m]),
            atmosphere=dict(altitude_m=0, pressure_pa=self.pressure_pa,temperature_k=self.temperature_k,
                density_kg_m3=density,dynamic_viscosity_pa_s=self.viscosity_pa_s),
            flow=dict(mach=self.mach,angle_of_attack_deg=self.alpha_deg,sideslip_deg=self.beta_deg),
            fidelity=2,backend='su2',physics_recipe='explicit-steady-3d-setup',
            metadata={'geometry_revision':self.revision,'atmosphere_basis':'explicit pressure/temperature; altitude metadata unused'}))
        recipe = ExternalFlowRecipe(walls=self.walls,farfield=self.farfield,symmetry=self.symmetry,
            solver=self.solver,turbulence=self.turbulence,iterations=self.iterations,cfl=self.cfl,
            gamma=self.gamma,gas_constant_j_kg_k=self.gas_constant_j_kg_k)
        return case,recipe

def create_from_setup(setup: ProjectSetup, output: Path, *, base: Path | None = None,
                      expected_mesh_sha256: str | None = None, checkpoint=lambda: None):
    if expected_mesh_sha256 is not None:
        from .mesh_inspection import read_mesh_bytes, validate_marker_roles
        checkpoint()
        raw = read_mesh_bytes(Path(base or Path.cwd()) / setup.mesh)
        pairs = [(name, role) for role, names in [('wall', setup.walls),
                 ('farfield', setup.farfield), ('symmetry', setup.symmetry)] for name in names]
        if len(pairs) != len(dict(pairs)):
            raise ValueError('Assign every mesh marker exactly once.')
        validate_marker_roles(raw, expected_mesh_sha256, dict(pairs), checkpoint=checkpoint)
        with tempfile.TemporaryDirectory(prefix='whisper-inspected-setup-') as captured:
            mesh = Path(captured)/'mesh.su2'; mesh.write_bytes(raw)
            checkpoint()
            # Preparation consumes these exact private bytes, not the mutable source.
            return create_from_setup(setup.model_copy(update={'mesh': str(mesh)}), output)

    case,recipe = setup.contracts(base)
    with tempfile.TemporaryDirectory(prefix='whisper-setup-') as temporary:
        source = Path(temporary)/'case.json'
        source.write_text(case.model_dump_json(indent=2),encoding='utf-8')
        return create_project(source,recipe,output)
