"""Canonical orchestration contract tests; the fake process is not CFD evidence."""
import hashlib
import json
import os
import shutil
import sys
import threading
from pathlib import Path

import pytest
from typer.testing import CliRunner

from whisper.cli import app
from whisper.gui import run_and_assess
from whisper.preparation import ExternalFlowRecipe, prepare_3d
from whisper.service import run_native_case, solve_prepared
from whisper.sweeps import AngleSweep, assess_sweep, prepare_sweep, run_sweep, verify_sweep


@pytest.fixture
def canonical(su2_case, tmp_path, monkeypatch):
    case, _, _ = su2_case
    mesh = case.parent / 'mesh.su2'
    mesh.write_text('''NDIME= 3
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
''')
    data = json.loads(case.read_text())
    data['geometry'].update(sha256=hashlib.sha256(mesh.read_bytes()).hexdigest(),
                            boundary_names=['body'], coordinates={'forward': '-x', 'up': '+z'})
    data['flow']['reynolds_number'] = None
    case.write_text(json.dumps(data))
    solver = tmp_path / ('SU2_CFD.exe' if os.name == 'nt' else 'test-solver')
    solver.write_text(f'#!{sys.executable}\n' + '''import sys, os
from pathlib import Path
if '--help' in sys.argv:
 print('TEST-ONLY SU2 fixture');raise SystemExit(0)
if os.environ.get('WHISPER_TEST_FAILURE'):
 raise SystemExit(7)
bad = bool(os.environ.get('WHISPER_TEST_UNCONVERGED'))
columns = 'Inner_Iter,rms[Rho],rms[RhoU],rms[RhoV],rms[RhoW],rms[RhoE],CL,CD,CSF,CMx,CMy,CMz'
rows = [str(i)+','+','.join([str(-2 if bad else -2-i*.25)]*5)+',.3,.02,.001,.002,.003,.004' for i in range(1,31)]
Path('history.csv').write_text(columns+'\\n'+'\\n'.join(rows)+'\\n')
''')
    if os.name == 'nt':
        from synthetic_su2_evidence import fake_owner_type
        monkeypatch.setattr('whisper.standalone_windows.owner_api',fake_owner_type)
    solver.chmod(0o755)
    monkeypatch.setenv('WHISPER_SU2_COMMAND', str(solver))
    return case, ExternalFlowRecipe(walls=['body'], farfield=['outer']), solver


def test_service_keeps_execution_numerics_and_validation_separate(su2_case, tmp_path):
    case, native, config = su2_case
    if os.name == 'nt':
        with pytest.raises(RuntimeError,match='Raw Windows'): run_native_case(case_path=case,native_case=native,config=config,output_directory=tmp_path/'run')
        return
    outcome = run_native_case(case_path=case, native_case=native, config=config,
                              output_directory=tmp_path / 'run')
    assert outcome.summary.execution.value == 'completed'
    assert outcome.summary.integrity == 'passed'
    assert outcome.summary.numerical_checks == 'passed'
    assert outcome.summary.physical_validation == 'not_assessed'
    assert outcome.result.status.value == 'incomplete'
    assert (tmp_path / 'run/job.json').is_file()


def test_native_gui_uses_the_same_service(su2_case, tmp_path):
    case, native, config = su2_case
    if os.name == 'nt':
        with pytest.raises(RuntimeError,match='Raw Windows'): run_and_assess(case_path=case,native_case=native,config=native/config,output_directory=tmp_path/'gui',timeout_seconds=10,executable=sys.executable)
        return
    result = run_and_assess(case_path=case, native_case=native, config=native / config,
        output_directory=tmp_path / 'gui', timeout_seconds=10, executable=sys.executable)
    assert result.status.value == 'incomplete'
    assert json.loads((tmp_path / 'gui/job.json').read_text())['numerical_checks'] == 'passed'


def test_prepared_service_freezes_and_relocates_evidence(canonical, tmp_path):
    case, recipe, solver = canonical
    package = prepare_3d(case, recipe, tmp_path / 'prepared')
    outcome = solve_prepared(package, tmp_path / 'run', executable=str(solver))
    assert outcome.summary.prepared_receipt_sha256 == hashlib.sha256((package / 'receipt.json').read_bytes()).hexdigest()
    assert outcome.summary.numerical_checks == 'passed'
    shutil.rmtree(package)
    assert outcome.result.coefficients.pitching_moment == .003
    assert json.loads((tmp_path / 'run/job.json').read_text())['physical_validation'] == 'not_assessed'


@pytest.mark.parametrize('mode,code,checks', [('good', 0, 'passed'), ('unconverged', 3, 'failed'), ('failure', 4, 'inconclusive')])
def test_cli_solve_exit_codes_are_evidence_based(canonical, tmp_path, monkeypatch, mode, code, checks):
    case, recipe, solver = canonical
    package = prepare_3d(case, recipe, tmp_path / 'prepared')
    if mode != 'good': monkeypatch.setenv('WHISPER_TEST_' + mode.upper(), '1')
    result = CliRunner().invoke(app, ['solve', str(package), '--output', str(tmp_path / 'run'), '--executable', str(solver)])
    assert result.exit_code == code, result.output
    assert json.loads((tmp_path / 'run/job.json').read_text())['numerical_checks'] == checks


def test_solve_rejects_changed_package_before_start(canonical, tmp_path):
    case, recipe, solver = canonical
    package = prepare_3d(case, recipe, tmp_path / 'prepared')
    (package / 'native/case.cfg').write_text('changed')
    with pytest.raises(ValueError, match='checksum'):
        solve_prepared(package, tmp_path / 'run', executable=str(solver))
    assert not (tmp_path / 'run').exists()


@pytest.mark.parametrize('data', [{'alpha_deg':[0,0]}, {'alpha_deg':[91]},
    {'alpha_deg':[float('nan')]}, {'alpha_deg':[float('inf')]},
    {'alpha_deg':list(range(20)), 'beta_deg':list(range(20))}])
def test_invalid_angle_studies_are_rejected(data):
    with pytest.raises(ValueError): AngleSweep.model_validate(data)


def test_sweep_replays_after_original_inputs_are_removed(canonical, tmp_path):
    case, recipe, _ = canonical
    sweep = prepare_sweep(case, recipe, AngleSweep(alpha_deg=[-2,2], beta_deg=[0,3]), tmp_path / 'study')
    case.unlink()
    (case.parent / 'mesh.su2').unlink()
    assert len(verify_sweep(sweep)['points']) == 4
    for i in range(4):
        point = json.loads((sweep / f'point-{i:04d}/case.json').read_text())
        assert point['geometry']['uri'] == 'native/mesh.su2'


def test_sweep_continues_past_unconverged_points_and_reassesses_raw_evidence(canonical, tmp_path, monkeypatch):
    case, recipe, solver = canonical
    sweep = prepare_sweep(case, recipe, AngleSweep(alpha_deg=[0,4]), tmp_path / 'study')
    monkeypatch.setenv('WHISPER_TEST_UNCONVERGED', '1')
    runs = tmp_path / 'runs'
    report = run_sweep(sweep, runs, executable=str(solver))
    assert report['all_executions_completed']
    assert not report['all_numerical_checks_passed']
    assert report['physical_validation'] == 'not_assessed'
    (runs / 'point-0000/result.json').write_text('{"status":"validated"}')
    (runs / 'sweep-report.json').write_text('{"all_numerical_checks_passed":true}')
    assert not assess_sweep(sweep, runs)['all_numerical_checks_passed']
    (runs / 'point-0000/native_case/history.csv').write_text('modified')
    assert assess_sweep(sweep, runs)['points'][0]['integrity'] == 'failed'


def test_study_detects_swapped_runs_and_native_recipe_drift(canonical, tmp_path):
    case, recipe, solver = canonical
    sweep = prepare_sweep(case, recipe, AngleSweep(alpha_deg=[0,4]), tmp_path / 'study')
    runs = tmp_path / 'runs'
    run_sweep(sweep, runs, executable=str(solver))
    shutil.rmtree(runs / 'point-0001')
    shutil.copytree(runs / 'point-0000', runs / 'point-0001')
    assert assess_sweep(sweep, runs)['points'][1]['execution'] == 'invalid'
    shutil.rmtree(runs / 'point-0001')
    point = sweep / 'point-0001'
    alternative = tmp_path / 'alternative'
    shutil.copytree(point / 'native', alternative)
    config = alternative / 'case.cfg'
    config.write_text(config.read_text().replace('MACH_NUMBER= 0.2', 'MACH_NUMBER= 0.9'))
    if os.name == 'nt':
        from synthetic_su2_evidence import synthetic_run
        synthetic_run(point/'case.json',alternative,'case.cfg',runs/'point-0001')
    else:
        run_native_case(case_path=point / 'case.json', native_case=alternative, config='case.cfg',
                        executable=str(solver), output_directory=runs / 'point-0001')
    assert 'native inputs differ' in assess_sweep(sweep, runs)['points'][1]['error']


def test_sweep_cancellation_and_missing_solver_preserve_checkpoint(canonical, tmp_path):
    case, recipe, _ = canonical
    sweep = prepare_sweep(case, recipe, AngleSweep(alpha_deg=[0,4]), tmp_path / 'study')
    cancel = threading.Event()
    cancel.set()
    report = run_sweep(sweep, tmp_path / 'cancelled', cancel=cancel)
    assert all(p['execution'] == 'not_started' for p in report['points'])
    with pytest.raises(ValueError, match='absolute local' if os.name == 'nt' else 'not found'):
        run_sweep(sweep, tmp_path / 'blocked', executable='whisper-missing-test-tool')
    assert (tmp_path / 'blocked/sweep-report.json').is_file()
    with pytest.raises(ValueError, match='fresh'):
        run_sweep(sweep, tmp_path / 'blocked')


def test_cli_sweep_prepares_executes_and_reassesses(canonical, tmp_path):
    case, recipe, solver = canonical
    settings, angles = tmp_path / 'recipe.json', tmp_path / 'angles.json'
    settings.write_text(recipe.model_dump_json())
    angles.write_text(AngleSweep(alpha_deg=[0,4]).model_dump_json())
    study, runs = tmp_path / 'study', tmp_path / 'runs'
    runner = CliRunner()
    assert runner.invoke(app, ['prepare-sweep', str(case), '--recipe', str(settings), '--angles', str(angles), '--output', str(study)]).exit_code == 0
    result = runner.invoke(app, ['run-sweep', str(study), '--output', str(runs), '--executable', str(solver)])
    assert result.exit_code == 0, result.output
    assert runner.invoke(app, ['assess-sweep', str(study), '--runs', str(runs)]).exit_code == 0
