import os
import json
import shutil
import zipfile
from pathlib import Path
import pytest
from typer.testing import CliRunner
from test_preparation_3d import case3d, recipe
from test_canonical_service_and_sweeps import canonical
from whisper.cli import app
from whisper.projects import create_project, open_project, run_project, review_job, review_project
from whisper.project_bundles import export_project, import_project, BundleLimits

@pytest.fixture
def project(case3d, tmp_path):
    root = tmp_path / 'project'
    create_project(case3d, recipe(), root)
    return root

def test_project_capture_and_portable_roundtrip_survive_source_removal(project, case3d, tmp_path):
    identity = open_project(project)[0]
    case3d.unlink()
    bundle = export_project(project, tmp_path / 'case.whisper-project')
    shutil.rmtree(project)
    moved = import_project(bundle, tmp_path / 'moved')
    assert open_project(moved)[0] == identity
    assert review_project(moved)['physical_validation'] == 'not_assessed'

def test_project_rejects_modified_definition_and_overwrite(project):
    with pytest.raises(ValueError): import_project(Path('missing.zip'), project)
    cfg = project / 'prepared/native/case.cfg'
    cfg.write_text('changed')
    with pytest.raises(ValueError): open_project(project)

@pytest.mark.parametrize('name', ['../escape','/absolute','C:/evil','back\\slash','NUL'])
def test_bundle_rejects_unsafe_names(tmp_path, name):
    file = tmp_path / 'bad.zip'
    with zipfile.ZipFile(file, 'w') as z:
        z.writestr('bundle.json', '{"files":[]}')
        z.writestr(name, 'bad')
    with pytest.raises(ValueError): import_project(file, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()
    assert not list(tmp_path.glob('.whisper-import-*'))

def test_bundle_budget(project, tmp_path):
    with pytest.raises(ValueError): export_project(project, tmp_path / 'out.zip', BundleLimits(max_bytes=1))
    assert not (tmp_path / 'out.zip').exists()

def test_captured_job_review_ignores_cached_results_and_detects_drift(canonical, tmp_path):
    case, settings, solver = canonical
    root = tmp_path / 'project'
    create_project(case, settings, root)
    job = run_project(root, executable=str(solver))
    assert review_job(job)['numerical_checks'] == 'passed'
    (job / 'run/result.json').write_text('{"status":"validated"}')
    assert review_job(job)['physical_validation'] == 'not_assessed'
    bundle = export_project(root, tmp_path / 'jobs.zip')
    moved = import_project(bundle, tmp_path / 'moved')
    assert review_project(moved)['jobs'][0]['integrity'] == 'passed'
    (job / 'run/native_case/history.csv').write_text('changed')
    assert review_job(job)['integrity'] == 'failed'

def test_blocked_job_is_retained(project, monkeypatch):
    if os.name == 'nt':
        from synthetic_su2_evidence import fake_owner_type
        monkeypatch.setattr('whisper.standalone_windows.owner_api',fake_owner_type)
    with pytest.raises(ValueError): run_project(project, executable='whisper-missing-tool')
    report = review_project(project)
    if os.name == 'nt':
        assert report['jobs']==[]  # explicit runtime admission refuses before job creation
        return
    assert report['jobs'][0]['recorded_phase'] == 'blocked'
    assert report['jobs'][0]['execution'] == 'not_recorded'

def test_cli_review_export_import(project, tmp_path):
    runner = CliRunner()
    assert runner.invoke(app, ['project','review',str(project)]).exit_code == 0
    archive = tmp_path / 'bundle.zip'
    assert runner.invoke(app, ['project','export',str(project),'--output',str(archive)]).exit_code == 0
    assert runner.invoke(app, ['project','import',str(archive),'--output',str(tmp_path/'imported')]).exit_code == 0
