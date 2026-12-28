"""Atomic canonical 3D SU2 preparation around the standalone workbench."""
from __future__ import annotations

import json
import math
import re
import shutil
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import Field, FiniteFloat

from .manifest import _canonical_hash
from .models import AnalysisCase, StrictModel
from .validation import load_case, sha256_file


class ExternalFlowRecipe(StrictModel):
    schema_version: Literal['1.0'] = '1.0'
    solver: Literal['EULER', 'RANS'] = 'EULER'
    turbulence: Literal['SA', 'SA_NEG', 'SST'] = 'SA'
    walls: list[str] = Field(min_length=1)
    farfield: list[str] = Field(min_length=1)
    symmetry: list[str] = Field(default_factory=list)
    iterations: int = Field(default=1000, ge=1, le=10_000_000)
    cfl: float = Field(default=3, gt=0)
    dimensionalization: Literal['DIMENSIONAL', 'FREESTREAM_PRESS_EQ_ONE'] = 'DIMENSIONAL'
    spatial_order: Literal[1, 2] = 2
    # Optional explicit solver stopping threshold. Release still independently
    # checks every equation, including dimensional energy, after execution.
    convergence_residual_log10: FiniteFloat | None = Field(default=None, lt=0)
    gamma: float = Field(default=1.4, gt=1)
    gas_constant_j_kg_k: float = Field(default=287.058, gt=0)
    wall_mode: Literal['adiabatic', 'isothermal'] = 'adiabatic'
    wall_temperature_k: float = Field(default=288.15, gt=0)


def configuration(case: AnalysisCase, mesh: Path, recipe: ExternalFlowRecipe):
    """Map explicit SI state to a steady compressible SU2 configuration.

    +x downstream/aft, +y right, +z up; nose/forward is -x.
    AOA/sideslip and coefficient signs retain SU2 conventions.
    No axis transform, model downgrade, CAD repair or turbulence calibration.
    """
    from .workbench.cfd_run import update_config
    from .workbench.cfd_run3d import build_run3d_case
    if case.backend != 'su2' or int(case.fidelity) != 2:
        raise ValueError('3D preparation requires the SU2 Tier 2 execution contract; Euler remains inviscid screening.')
    if case.geometry.length_unit != 'm' or case.geometry.coordinates.model_dump(mode='json') != {'forward': '-x', 'up': '+z'}:
        raise ValueError('Supply metre mesh coordinates with declared forward -x and up +z (+x aft, +y right); automatic transforms are not supported.')
    if case.flow.mach <= 0:
        raise ValueError('Compressible preparation requires positive Mach; use the workbench incompressible profile for zero-Mach flow.')
    for name in recipe.walls + recipe.farfield + recipe.symmetry:
        if name == 'NONE' or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_.-]*', name):
            raise ValueError('Boundary names must be safe SU2 marker tokens.')
    if set(case.geometry.boundary_names) != set(recipe.walls):
        raise ValueError('Canonical monitored body boundaries must equal recipe walls.')
    atmosphere, flow, reference = case.atmosphere, case.flow, case.reference
    rho = atmosphere.pressure_pa / (recipe.gas_constant_j_kg_k * atmosphere.temperature_k)
    if not math.isclose(rho, atmosphere.density_kg_m3, rel_tol=.01):
        raise ValueError('Declared density disagrees with the explicit ideal-gas pressure/temperature by more than 1%.')
    speed = flow.mach * math.sqrt(recipe.gamma * recipe.gas_constant_j_kg_k * atmosphere.temperature_k)
    reynolds = rho * speed * reference.length_m / atmosphere.dynamic_viscosity_pa_s
    if flow.reynolds_number is not None and not math.isclose(reynolds, flow.reynolds_number, rel_tol=.01):
        raise ValueError('Declared Reynolds number disagrees with the configured thermodynamic state and constant viscosity by more than 1%.')
    values = {'SOLVER': recipe.solver, 'KIND_TURB_MODEL': recipe.turbulence,
        'FLUID_MODEL': 'IDEAL_GAS', 'INIT_OPTION': 'TD_CONDITIONS',
        'GAMMA_VALUE': str(recipe.gamma), 'GAS_CONSTANT': str(recipe.gas_constant_j_kg_k),
        'MACH_NUMBER': str(flow.mach), 'AOA': str(flow.angle_of_attack_deg),
        'SIDESLIP_ANGLE': str(flow.sideslip_deg),
        'FREESTREAM_PRESSURE': str(atmosphere.pressure_pa),
        'FREESTREAM_TEMPERATURE': str(atmosphere.temperature_k),
        'REF_AREA': str(reference.area_m2), 'REF_LENGTH': str(reference.length_m),
        'ITER': str(recipe.iterations), 'CFL_NUMBER': str(recipe.cfl)}
    if recipe.convergence_residual_log10 is not None:
        values['CONV_RESIDUAL_MINVAL'] = str(recipe.convergence_residual_log10)
    if recipe.spatial_order == 1:
        values['MUSCL_FLOW'] = 'NO'
    values.update({f'REF_ORIGIN_MOMENT_{axis}': str(value)
        for axis, value in zip('XYZ', reference.moment_center_m)})
    text, audit = build_run3d_case(mesh, values, walls=recipe.walls,
        farfield=recipe.farfield, symmetry=recipe.symmetry,
        wall_mode=recipe.wall_mode, wall_temperature=str(recipe.wall_temperature_k))
    updates = {'VISCOSITY_MODEL': 'CONSTANT_VISCOSITY', 'MU_CONSTANT': str(atmosphere.dynamic_viscosity_pa_s)}
    if recipe.dimensionalization != 'DIMENSIONAL':
        updates['REF_DIMENSIONALIZATION'] = recipe.dimensionalization
    text = update_config(text, updates)
    audit['settings'].update(updates)
    audit['mesh'].pop('path', None)
    audit.update(kind='whisper_canonical_3d', derived_density_kg_m3=rho,
        derived_velocity_m_s=speed, derived_reynolds_number=reynolds,
        aerodynamic_validation='not_assessed',
        case_sha256=_canonical_hash(case.model_dump(mode='json')))
    audit['warnings'].append('Generated tetrahedral meshes do not supply a qualified near-wall RANS grid. Import a qualified external boundary-layer mesh and inspect y+ for viscous work.')
    audit['config_sha256'] = __import__('hashlib').sha256(text.encode()).hexdigest()
    return text, audit


def prepare_3d(case_path: Path, recipe: ExternalFlowRecipe, output: Path) -> Path:
    case_path, output = Path(case_path).resolve(), Path(output).resolve()
    case = load_case(case_path)
    mesh = (case_path.parent / case.geometry.uri).resolve()
    if mesh.is_symlink() or not mesh.is_file() or sha256_file(mesh) != case.geometry.sha256:
        raise ValueError('The supplied mesh must exist and match the canonical SHA-256.')
    if output.exists():
        raise ValueError('Output already exists; choose a fresh package folder.')
    # Freeze bytes before generating/auditing the configuration.
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.whisper-prepare-', dir=output.parent))
    try:
        native = staging / 'native'
        native.mkdir()
        shutil.copyfile(mesh, native / 'mesh.su2')
        if sha256_file(native / 'mesh.su2') != case.geometry.sha256:
            raise ValueError('Source mesh changed during preparation.')
        portable = case.model_copy(deep=True)
        portable.geometry.uri = 'native/mesh.su2'
        portable.physics_recipe = 'steady-3d-' + recipe.solver.lower() + ('-' + recipe.turbulence.lower() if recipe.solver == 'RANS' else '')
        text, audit = configuration(portable, native / 'mesh.su2', recipe)
        (native / 'case.cfg').write_text(text, encoding='utf-8', newline='\n')
        for name, data in [('case.json', portable.model_dump(mode='json')),
            ('recipe.json', recipe.model_dump(mode='json')), ('preparation.json', audit)]:
            (staging / name).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        receipt = {'format': 'whisper-prepared-3d', 'schema_version': '1.0',
            'files': {p.relative_to(staging).as_posix(): sha256_file(p)
                for p in sorted(staging.rglob('*')) if p.is_file()}}
        (staging / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
        verify_prepared(staging)
        if output.exists():
            raise ValueError('Output appeared during preparation; refusing to replace it.')
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return output


def verify_prepared(root: Path) -> dict:
    root = Path(root).resolve()
    expected = {'case.json', 'recipe.json', 'preparation.json', 'native/case.cfg', 'native/mesh.su2'}
    receipt = json.loads((root / 'receipt.json').read_text(encoding='utf-8'))
    if receipt.get('format') != 'whisper-prepared-3d' or receipt.get('schema_version') != '1.0' or set(receipt.get('files', {})) != expected:
        raise ValueError('Invalid prepared package inventory.')
    paths = list(root.rglob('*'))
    if any(p.is_symlink() for p in paths) or {p.relative_to(root).as_posix() for p in paths if p.is_file()} != expected | {'receipt.json'}:
        raise ValueError('Prepared package contains unexpected files or symbolic links.')
    for name in expected:
        if sha256_file(root / name) != receipt['files'][name]:
            raise ValueError('Prepared package checksum mismatch: ' + name)
    case = load_case(root / 'case.json')
    if case.geometry.uri != 'native/mesh.su2' or sha256_file(root / case.geometry.uri) != case.geometry.sha256:
        raise ValueError('Prepared mesh identity mismatch.')
    recipe = ExternalFlowRecipe.model_validate_json((root / 'recipe.json').read_text(encoding='utf-8'))
    text, audit = configuration(case, root / 'native/mesh.su2', recipe)
    if (root / 'native/case.cfg').read_text(encoding='utf-8') != text or json.loads((root / 'preparation.json').read_text(encoding='utf-8')) != audit:
        raise ValueError('Prepared configuration does not replay from its canonical case and recipe.')
    return audit
