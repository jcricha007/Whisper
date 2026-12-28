"""Shared physics, portable capture and explicit point lifecycle; no real solver."""
import copy
import json
import shutil
import threading
from pathlib import Path

import pytest

from whisper.workbench import cfd_parameter_study as study
from whisper.workbench.cfd_run3d import DEFAULT_VALUES, build_run3d_case
from whisper.workbench.cfd_run import parse_config
from whisper.workbench.cfd_run_stop import STOP_DEFAULTS, config_with_stopping
from test_cfd_transfer import MESH


@pytest.fixture
def case(tmp_path):
    mesh = tmp_path / 'input.su2'
    mesh.write_text(MESH, encoding='utf-8')
    snapshot = dict(inputs=dict(DEFAULT_VALUES, REF_AREA='2.4', REF_LENGTH='1.3',
        REF_ORIGIN_MOMENT_X='0.7', MACH_NUMBER='1.8', CFL_NUMBER='2.2', LINEAR_SOLVER_ITER='18'),
        stopping=dict(STOP_DEFAULTS), options=dict(walls=['aircraft'], farfield=['outer'], symmetry=[],
        wall_mode='adiabatic', wall_temperature='288.15', output_fields=True, output_surface=True, output_restart=True))
    return mesh, snapshot


@pytest.mark.parametrize('physics', [
    {},
    dict(SOLVER='NAVIER_STOKES', INIT_OPTION='TD_CONDITIONS'),
    dict(SOLVER='RANS', KIND_TURB_MODEL='SST', KIND_TRANS_MODEL='LM', SST_OPTIONS='V2003m',
         INIT_OPTION='TD_CONDITIONS', CONV_NUM_METHOD_TURB='SCALAR_UPWIND'),
    dict(TIME_DOMAIN='YES', TIME_STEP='0.002', MAX_TIME='2', TIME_ITER='800', INNER_ITER='70', WINDOW_START_ITER='200'),
    dict(SOLVER='INC_RANS', CONV_NUM_METHOD_FLOW='FDS', CONV_FIELD='RMS_PRESSURE'),
])
def test_study_uses_identical_single_case_configuration(case, physics):
    mesh, snapshot = case
    snapshot['inputs'].update(physics)
    expected, audit = build_run3d_case(mesh, snapshot['inputs'], **snapshot['options'])
    actual, captured = study.build_case(mesh, snapshot)
    assert actual == config_with_stopping(expected, snapshot['stopping'])
    assert captured['settings'] == audit['settings']
    assert snapshot['inputs']['REF_AREA'] == '2.4'


def test_full_snapshot_sweeps_and_relocates_without_original_mesh(case, tmp_path):
    mesh, snapshot = case
    root = tmp_path / 'study'
    original = copy.deepcopy(snapshot)
    result = study.prepare_study(mesh, snapshot, '.7,1.01,2,3', '-2,0,2', '0', root, timeout_seconds=86400)
    assert len(result['points']) == 12
    assert len(list(root.glob('*.su2'))) == 1
    assert snapshot == original
    cfg = parse_config((root / 'point-0004.cfg').read_text())
    assert float(cfg['MACH_NUMBER']) == 1.01 and float(cfg['AOA']) == 0
    for key in ('REF_AREA', 'REF_LENGTH', 'REF_ORIGIN_MOMENT_X', 'CFL_NUMBER', 'LINEAR_SOLVER_ITER'):
        assert float(cfg[key]) == float(snapshot['inputs'][key])
    mesh.unlink()
    moved = tmp_path / 'relocated'
    shutil.move(root, moved)
    assert study.inspect_study(moved) == result
    config = study.save_point(moved, 'point-0004', tmp_path / 'portable-case')
    assert parse_config(config.read_text()) == cfg
    assert config.with_name('mesh.su2').is_file()


@pytest.mark.parametrize('speed,alpha,beta', [('nan','0','0'), ('0','0','0'), ('1,1','0','0'),
    ('1','','0'), ('1','91','0'), ('1','0','inf')])
def test_invalid_axes_rejected(case, speed, alpha, beta):
    with pytest.raises(ValueError): study.matrix(case[1], speed, alpha, beta)


def test_point_count_bound_and_incompressible_speed(case):
    snapshot = case[1]
    with pytest.raises(ValueError, match='1,000'):
        study.matrix(snapshot, ','.join(str(i+1) for i in range(100)), ','.join(str(i) for i in range(11)), '0')
    snapshot['inputs']['SOLVER'] = 'INC_RANS'
    points = study.matrix(snapshot, '10,30', '-2,2', '0')
    assert points[2] == {'INC_SPEED': '30.0', 'AOA': '-2.0', 'SIDESLIP_ANGLE': '0.0'}


def test_unsupported_physics_preserved_and_reported(case, tmp_path):
    mesh, snapshot = case
    snapshot['inputs'].update(TIME_DOMAIN='YES', WINDOW_START_ITER='100')
    result = study.prepare_study(mesh, snapshot, '2', '0', '0', tmp_path / 'study')
    assert result['points'][0]['owned_run_issue']
    assert parse_config((tmp_path / 'study/point-0000.cfg').read_text())['TIME_DOMAIN'] == 'YES'
    with pytest.raises(ValueError, match='cannot run'):
        study.run_point(tmp_path / 'study', 'point-0000', executable='must-not-run', confirmed_mesh_frame=True)


@pytest.mark.parametrize('name', ['mesh.su2', 'study.json', 'point-0000.cfg', 'point-0000.json'])
def test_changed_capture_refuses_launch(case, tmp_path, name, monkeypatch):
    import whisper.legacy_owned_run as runner
    root = tmp_path / 'study'
    study.prepare_study(*case, '2', '0', '0', root)
    with (root / name).open('a') as stream: stream.write('changed')
    monkeypatch.setattr(runner, 'execute_saved_case', lambda *a, **kw: pytest.fail('solver started'))
    with pytest.raises((ValueError, json.JSONDecodeError)):
        study.run_point(root, 'point-0000', executable='must-not-run', confirmed_mesh_frame=True)
    assert not (root / 'runs').exists()


def test_preparation_cancel_and_fresh_output(case, tmp_path):
    cancel = threading.Event(); cancel.set()
    with pytest.raises(ValueError, match='cancelled'):
        study.prepare_study(*case, '2', '0', '0', tmp_path / 'cancelled', cancel=cancel)
    assert not (tmp_path / 'cancelled').exists()
    root = tmp_path / 'study'
    study.prepare_study(*case, '2', '0', '0', root)
    with pytest.raises(FileExistsError): study.prepare_study(*case, '2', '0', '0', root)


def test_point_execution_retry_and_csv_preserve_attempts(case, tmp_path, monkeypatch):
    from queue import SimpleQueue
    import whisper.legacy_owned_run as runner
    root = tmp_path / 'study'
    study.prepare_study(*case, '1.01,2', '0', '0', root, timeout_seconds=12000)
    calls = []
    def fake(config, output, **kwargs):
        calls.append((config, output, kwargs))
        assert kwargs['timeout_seconds'] == 12000 and kwargs['threads'] == 4
        assert kwargs['expected_source_pins']
        native = output / 'native_case'; native.mkdir(parents=True)
        (native / 'history.csv').write_text('"Inner_Iter","CL","CD","CMy"\n1,.2,.03,-.01\n2,.4,.04,-.02\n')
        return dict(directory=str(output), execution='cancelled' if len(calls) == 1 else 'completed')
    monkeypatch.setattr(runner, 'execute_saved_case', fake)
    with pytest.raises(ValueError, match='Confirm metre'):
        study.run_point(root, 'point-0000', executable='fixture')
    study.run_point(root, 'point-0000', executable='fixture', threads=4, confirmed_mesh_frame=True)
    with pytest.raises(ValueError, match='Retry selected'):
        study.run_point(root, 'point-0000', executable='fixture', confirmed_mesh_frame=True)
    progress = SimpleQueue()
    study.run_point(root, 'point-0000', executable='fixture', threads=4, confirmed_mesh_frame=True, retry=True,
                    progress=progress)
    assert calls[0][2]['progress'] is None and calls[1][2]['progress'] is progress
    attempts = study.attempts(root, 'point-0000')
    assert [r['execution'] for _, r in attempts] == ['cancelled', 'completed']
    row = study.point_summary(root, study.inspect_study(root)['points'][0])
    assert row['CL'] == .4 and row['numerical'] == 'not_assessed'
    study.export_csv(root, tmp_path / 'report.csv')
    assert 'not_assessed' in (tmp_path / 'report.csv').read_text()
    assert len(calls) == 2 and calls[0][1] != calls[1][1]
    with pytest.raises(FileExistsError): study.export_csv(root, tmp_path / 'report.csv')


def test_cancelled_execution_keeps_evidence_and_busy_lock(case, tmp_path, monkeypatch):
    import whisper.legacy_owned_run as runner
    from whisper.execution_campaign import _campaign_lock
    root = tmp_path / 'study'
    study.prepare_study(*case, '2', '0', '0', root)
    cancel = threading.Event()
    def fake(*args, **kwargs):
        cancel.set()
        raise RuntimeError('cancelled test owner')
    monkeypatch.setattr(runner, 'execute_saved_case', fake)
    with _campaign_lock(root):
        with pytest.raises(TimeoutError):
            study.run_point(root, 'point-0000', executable='fixture', confirmed_mesh_frame=True)
    with pytest.raises(RuntimeError, match='cancelled test owner'):
        study.run_point(root, 'point-0000', executable='fixture', confirmed_mesh_frame=True, cancel=cancel)
    rows = study.attempts(root, 'point-0000')
    assert rows[-1][1]['execution'] == 'cancelled'
    assert (rows[-1][0] / 'source/mesh.su2').is_file()
