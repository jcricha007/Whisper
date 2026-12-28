"""Captured preparation preserves source/settings and never launches a solver."""
import hashlib
import json
from pathlib import Path
import shutil

import pytest

from test_preparation_3d import MESH
from whisper import captured_project_setup as api
from whisper.projects import open_project
from whisper.workbench.cfd_run import parse_config


def request(mesh, **settings):
    sha = hashlib.sha256(mesh).hexdigest()
    return {'protocol': 1, 'mesh_sha256': sha, 'operation_id': 'wc_' + 'a' * 32,
        'lineage': {'host_project_id': 'host', 'source_id': 'mesh',
            'source_revision': 'sha256:' + sha, 'host_revision': 'sha256:' + 'b' * 64},
        'settings': dict(confirmed_mesh_frame=True, walls=['body'], farfield=['outer'], **settings)}


@pytest.fixture
def mesh():
    return MESH.encode()


@pytest.mark.parametrize('solver,turbulence', [('EULER', 'SA'), ('RANS', 'SA'), ('RANS', 'SST')])
def test_real_preparation_reopen_and_settings(mesh, tmp_path, monkeypatch, solver, turbulence):
    import subprocess
    monkeypatch.setattr(subprocess, 'Popen', lambda *a, **k: pytest.fail('No native process permitted'))
    data = request(mesh, solver=solver, turbulence=turbulence, mach=0.42, area_m2=2.5)
    destination = tmp_path / 'case'
    result = api.prepare_captured_case(data, mesh, destination)
    assert result['solver_started'] is False
    assert result['numerical_validation'] == result['physical_validation'] == 'not_assessed'
    assert result['project_revision'] == 'sha256:' + hashlib.sha256((destination / 'project.json').read_bytes()).hexdigest()
    assert result['capture_revision'] == 'sha256:' + hashlib.sha256((destination / 'capture.json').read_bytes()).hexdigest()
    assert result['lineage'] == data['lineage']
    moved = tmp_path / 'relocated'; destination.rename(moved)
    record, case, recipe = open_project(moved)
    assert case.geometry.uri == 'native/mesh.su2'
    assert case.metadata['geometry_revision'] == data['lineage']['source_revision']
    assert case.flow.mach == 0.42 and case.reference.area_m2 == 2.5
    assert recipe.solver == solver
    assert api.inspect_captured_case(moved) == result
    assert not list((moved / 'jobs').iterdir())
    assert not list(tmp_path.glob('.whisper-capture-*'))


@pytest.mark.parametrize('change', [
    {'confirmed_mesh_frame': False}, {'mach': '0.4'}, {'iterations': True},
    {'area_m2': float('nan')}, {'mesh': '../outside'}, {'revision': 'spoof'},
    {'walls': ['missing']}, {'solver': 'INC_RANS'}],
    ids=['frame', 'string-number', 'bool-int', 'nan', 'mesh-path', 'revision', 'marker', 'solver'])
def test_bad_setup_has_no_visible_output(mesh, tmp_path, change):
    data = request(mesh); data['settings'].update(change)
    with pytest.raises(ValueError): api.prepare_captured_case(data, mesh, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()
    assert not list(tmp_path.glob('.whisper-capture-*'))


@pytest.mark.parametrize('kind', ['empty', 'oversized', 'changed', 'malformed'])
def test_bad_mesh_rejected(mesh, tmp_path, kind, monkeypatch):
    monkeypatch.setattr(api, 'MAX_MESH_BYTES', 1024)
    data = request(mesh)
    value = {'empty': b'', 'oversized': b'x' * (api.MAX_MESH_BYTES + 1),
             'changed': mesh + b' ', 'malformed': b'not a mesh'}[kind]
    if kind == 'malformed': data = request(value)
    with pytest.raises(ValueError): api.prepare_captured_case(data, value, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize('kind', ['protocol', 'hash', 'revision', 'unknown', 'operation'])
def test_request_authority_exact(mesh, tmp_path, kind):
    data = request(mesh)
    if kind == 'protocol': data['protocol'] = True
    elif kind == 'hash': data['mesh_sha256'] = 'bad'
    elif kind == 'revision': data['lineage']['source_revision'] = 'sha256:' + '0' * 64
    elif kind == 'unknown': data['executable'] = 'solver'
    else: data['operation_id'] = '../escape'
    with pytest.raises(ValueError): api.prepare_captured_case(data, mesh, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


def test_cancel_before_publication(mesh, tmp_path, monkeypatch):
    original = api.inspect_captured_case
    def inspect(*args, **kwargs):
        original(*args, **kwargs)
        raise InterruptedError('Cancel before publication')
    monkeypatch.setattr(api, 'inspect_captured_case', inspect)
    with pytest.raises(InterruptedError): api.prepare_captured_case(request(mesh), mesh, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()
    assert not list(tmp_path.glob('.whisper-capture-*'))


def test_successful_publication_wins_cancellation_race(mesh, tmp_path, monkeypatch):
    canceled = False
    publish = api._publish_no_replace
    def raced(stage, output):
        nonlocal canceled
        publish(stage, output); canceled = True
    def checkpoint():
        if canceled: raise InterruptedError('Late cancellation')
    monkeypatch.setattr(api, '_publish_no_replace', raced)
    result = api.prepare_captured_case(request(mesh), mesh, tmp_path / 'out', checkpoint=checkpoint)
    assert canceled and result['project_id']
    assert (tmp_path / 'out' / 'project.json').is_file()


@pytest.mark.parametrize('kind', ['existing', 'raced-empty', 'raced-file'])
def test_never_replaces_destination(mesh, tmp_path, monkeypatch, kind):
    output = tmp_path / 'out'
    if kind == 'existing': output.mkdir()
    else:
        publish = api._publish_no_replace
        def raced(stage, output):
            if kind == 'raced-empty': output.mkdir()
            else: output.write_bytes(b'other owner')
            publish(stage, output)
        monkeypatch.setattr(api, '_publish_no_replace', raced)
    with pytest.raises(OSError): api.prepare_captured_case(request(mesh), mesh, output)
    if kind == 'raced-file': assert output.read_bytes() == b'other owner'
    else: assert output.is_dir() and list(output.iterdir()) == []


@pytest.mark.parametrize('kind', ['project', 'mesh', 'settings', 'unknown', 'link'])
def test_recovery_rejects_tampering(mesh, tmp_path, kind):
    output = tmp_path / 'out'; api.prepare_captured_case(request(mesh), mesh, output)
    if kind == 'project': (output / 'project.json').write_text('{}')
    elif kind == 'mesh': (output / 'prepared/native/mesh.su2').write_bytes(mesh + b' ')
    elif kind in ('settings', 'unknown'):
        p = output / 'capture.json'; data = json.loads(p.read_bytes())
        if kind == 'settings': data['request']['settings']['mach'] = 0.99
        else: data['files']['../elsewhere'] = '0' * 64
        p.write_text(json.dumps(data))
    else:
        p = output / 'capture.json'; original = tmp_path / 'receipt.json'; p.rename(original)
        try: p.symlink_to(original)
        except OSError: pytest.skip('Symlink creation unavailable')
    with pytest.raises(ValueError): api.inspect_captured_case(output)


def test_capture_refuses_linked_parent_without_external_mutation(mesh, tmp_path):
    real = tmp_path / 'real'; real.mkdir(); link = tmp_path / 'link'
    try: link.symlink_to(real, target_is_directory=True)
    except OSError: pytest.skip('Symlink creation unavailable')
    with pytest.raises(ValueError): api.prepare_captured_case(request(mesh), mesh, link / 'out')
    assert list(real.iterdir()) == []


def test_request_complexity_has_total_budget(mesh):
    data = request(mesh); data['settings']['huge'] = [[0] * 128 for _ in range(128)]
    with pytest.raises(ValueError, match='complexity'): api.validate_request(data)


def test_settings_snapshot_detached(mesh):
    data = request(mesh); normalized = api.validate_request(data)
    data['settings']['walls'][0] = 'changed'
    data['lineage']['source_id'] = 'changed'
    assert normalized['settings']['walls'] == ['body']
    assert normalized['lineage']['source_id'] == 'mesh'


def test_recovery_rejects_extra_subtree_before_recursive_replay(mesh, tmp_path, monkeypatch):
    output = tmp_path / 'out'; api.prepare_captured_case(request(mesh), mesh, output)
    (output / 'prepared' / 'unexpected').mkdir()
    monkeypatch.setattr(api, 'verify_prepared', lambda *args: pytest.fail('Must reject before recursive replay'))
    with pytest.raises(ValueError, match='inventory'): api.inspect_captured_case(output)


@pytest.mark.parametrize('error,reason', [
    (InterruptedError('private path'), 'canceled'),
    (FileExistsError('private path'), 'collision'),
    (ValueError('Assign every 3D mesh marker exactly once to wall, farfield or symmetry; wall and farfield are required.'), 'mesh_markers'),
    (ValueError('Mesh must contain 3D cells, points and boundary markers.'), 'malformed_mesh'),
    (ValueError('Captured mesh bytes do not match admitted identity.'), 'changed'),
    (ValueError('Setup values require exact JSON scalar types.'), 'invalid_settings'),
    (RuntimeError('do not expose this path'), 'unavailable'),
], ids=['cancel', 'collision', 'markers', 'mesh', 'changed', 'settings', 'unknown'])
def test_safe_failure_categories(error, reason):
    assert api.failure_reason(error) == reason
