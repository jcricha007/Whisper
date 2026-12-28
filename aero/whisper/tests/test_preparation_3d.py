import os
"""Canonical 3D checks independent of Oxcart, native SU2 and GUI state."""
import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
from typer.testing import CliRunner

from whisper.cli import app
from whisper.evidence import verify_execution
from whisper.preparation import ExternalFlowRecipe, prepare_3d, verify_prepared
from whisper.su2_results import parse_su2_history, assess_su2_run
from whisper.adapters.su2 import execute_su2
from whisper.workbench.cfd_mesh3d import Mesh3dSettings, validate_settings
from whisper.workbench.cfd_run import parse_config

MESH = '''NDIME= 3
NELEM= 1
10 0 1 2 3 0
NPOIN= 4
0 0 0 0
1 0 0 1
0 1 0 2
0 0 1 3
NMARK= 2
MARKER_TAG= body
MARKER_ELEMS= 2
5 0 1 2
5 0 1 3
MARKER_TAG= outer
MARKER_ELEMS= 2
5 0 2 3
5 1 2 3
'''


@pytest.fixture
def case3d(su2_case):
    path, native, config = su2_case
    mesh = path.parent / 'mesh.su2'
    mesh.write_text(MESH)
    data = json.loads(path.read_text())
    data['geometry']['sha256'] = hashlib.sha256(mesh.read_bytes()).hexdigest()
    data['geometry']['boundary_names'] = ['body']
    data['geometry']['coordinates']['forward'] = '-x'
    data['flow']['reynolds_number'] = None
    path.write_text(json.dumps(data))
    return path


def recipe(**kwargs):
    return ExternalFlowRecipe(walls=['body'], farfield=['outer'], **kwargs)


@pytest.mark.parametrize('solver,turbulence', [('EULER', 'SA'), ('RANS', 'SA'), ('RANS', 'SST')])
def test_portable_package_replays_explicit_state_after_source_removed(case3d, tmp_path, solver, turbulence):
    output = prepare_3d(case3d, recipe(solver=solver, turbulence=turbulence), tmp_path / 'prepared')
    cfg = parse_config((output / 'native/case.cfg').read_text())
    assert cfg['SOLVER'] == solver
    assert cfg['INIT_OPTION'] == 'TD_CONDITIONS'
    assert cfg['FREESTREAM_PRESSURE'] == '101325'
    assert cfg['VISCOSITY_MODEL'] == 'CONSTANT_VISCOSITY'
    assert float(cfg['MU_CONSTANT']) == pytest.approx(.000017894)
    assert cfg['MESH_FILENAME'] == 'mesh.su2'
    moved = tmp_path / 'relocated'
    shutil.move(output, moved)
    case3d.unlink()
    (case3d.parent / 'mesh.su2').unlink()
    audit = verify_prepared(moved)
    assert audit['aerodynamic_validation'] == 'not_assessed'
    assert audit['mesh']['dimension'] == 3
    assert 'path' not in audit['mesh']


@pytest.mark.parametrize('change', ['density', 'reynolds', 'axes', 'unit', 'boundary', 'nan'])
def test_inconsistent_inputs_leave_no_published_or_staging_package(case3d, tmp_path, change):
    data = json.loads(case3d.read_text())
    if change == 'density': data['atmosphere']['density_kg_m3'] = 500
    if change == 'reynolds': data['flow']['reynolds_number'] = 1
    if change == 'axes': data['geometry']['coordinates']['forward'] = '+x'
    if change == 'unit': data['geometry']['length_unit'] = 'mm'
    if change == 'boundary': data['geometry']['boundary_names'] = ['missing']
    if change == 'nan': data['reference']['moment_center_m'][0] = float('nan')
    case3d.write_text(json.dumps(data))
    output = tmp_path / 'prepared'
    with pytest.raises(ValueError): prepare_3d(case3d, recipe(), output)
    assert not output.exists()
    assert not list(tmp_path.glob('.whisper-prepare-*'))


def test_modified_configuration_is_rejected_even_after_rehash(case3d, tmp_path):
    output = prepare_3d(case3d, recipe(), tmp_path / 'prepared')
    cfg = output / 'native/case.cfg'
    cfg.write_text(cfg.read_text().replace('MACH_NUMBER= 0.2', 'MACH_NUMBER= 0.8'))
    receipt = json.loads((output / 'receipt.json').read_text())
    receipt['files']['native/case.cfg'] = hashlib.sha256(cfg.read_bytes()).hexdigest()
    (output / 'receipt.json').write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='replay'): verify_prepared(output)


def test_custom_layer_mesh_is_explicitly_rejected():
    with pytest.raises(ValueError, match='not admitted'):
        validate_settings(replace(Mesh3dSettings(), layer_mode='prisms'))


def test_3d_pitch_does_not_read_planar_pitch_or_yaw(tmp_path):
    history = tmp_path / 'history.csv'
    history.write_text('Inner_Iter,rms[Rho],CL,CD,CSF,CMx,CMy,CMz\n1,-7,.3,.02,.01,.04,.05,.06\n')
    planar = parse_su2_history(history)
    spatial = parse_su2_history(history, dimension=3)
    assert planar.pitching_moments == [.06]
    assert spatial.pitching_moments == [.05]
    assert spatial.rolling_moments == [.04]
    assert spatial.yawing_moments == [.06]
    assert spatial.side_forces == [.01]
    history.write_text('Inner_Iter,rms[Rho],CL,CD,CMz\n1,-7,.3,.02,.06\n')
    assert parse_su2_history(history, dimension=3).pitching_moments is None


def test_input_snapshot_is_pinned_and_relocated_run_is_reassessable(su2_case, tmp_path):
    case, native, config = su2_case
    output = tmp_path / 'run'
    if os.name == 'nt':
        from synthetic_su2_evidence import synthetic_run
        synthetic_run(case,native,config,output)
    else: execute_su2(case_path=case, native_case=native, config=config, output_directory=output)
    assert verify_execution(output)['passed']
    shutil.rmtree(native)
    moved = tmp_path / 'moved'
    output.rename(moved)
    assert verify_execution(moved)['passed']
    assert assess_su2_run(moved).coefficients.lift == .3
    (moved / 'inputs/case.cfg').write_text('modified')
    assert not verify_execution(moved)['passed']
    assert assess_su2_run(moved).status.value == 'failed'


def test_cli_prepares_and_verifies_without_a_solver(case3d, tmp_path):
    settings = tmp_path / 'recipe.json'
    settings.write_text(recipe().model_dump_json())
    runner = CliRunner()
    output = tmp_path / 'prepared'
    result = runner.invoke(app, ['prepare-3d', str(case3d), '--recipe', str(settings), '--output', str(output)])
    assert result.exit_code == 0, result.output
    assert runner.invoke(app, ['verify-prepared', str(output)]).exit_code == 0
    assert runner.invoke(app, ['prepare-3d', str(case3d), '--recipe', str(settings), '--output', str(output)]).exit_code == 2
