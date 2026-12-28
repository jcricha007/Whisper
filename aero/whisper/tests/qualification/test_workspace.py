"""Workspace tests import manufactured captures; no CFD runs."""
import json

import pytest
from typer.testing import CliRunner

from whisper.cli import app
from whisper.qualification.capture import capture_run
from whisper.qualification.workspace import (create_workspace,import_workspace_artifact,
    recover_workspace,retry_workspace_artifact,workspace_status)


def run_capture(tmp_path,exported,name='run'):
    capture_run(exported(),tmp_path/name)
    return tmp_path/name


def test_workspace_import_replays_and_detects_stale_artifact(tmp_path,exported):
    source=run_capture(tmp_path,exported)
    create_workspace(tmp_path/'workspace')
    state=import_workspace_artifact(tmp_path/'workspace',source,'baseline')
    assert state['status']=='ready' and state['items'][0]['status']=='passed'
    assert workspace_status(tmp_path/'workspace')==state
    artifact=tmp_path/'workspace/imports/baseline/attempt-001/artifact/files/history'
    artifact.write_text('tampered')
    with pytest.raises(ValueError,match='mismatch'):
        workspace_status(tmp_path/'workspace')


def test_interrupted_import_is_recovered_and_retry_preserves_attempt(tmp_path,exported,monkeypatch):
    source=run_capture(tmp_path,exported);root=tmp_path/'workspace';create_workspace(root)
    from whisper.qualification import workspace as service
    original=service._copy_capture
    def interrupt(source,destination,cancel):
        destination.parent.mkdir(parents=True,exist_ok=True)
        (destination.parent/'partial.log').write_text('retained')
        raise KeyboardInterrupt('simulated')
    monkeypatch.setattr(service,'_copy_capture',interrupt)
    with pytest.raises(KeyboardInterrupt): import_workspace_artifact(root,source,'baseline')
    assert json.loads((root/'workspace.json').read_text())['items'][0]['status']=='running'
    recovered=recover_workspace(root);assert recovered['items'][0]['status']=='failed'
    monkeypatch.setattr(service,'_copy_capture',original)
    state=retry_workspace_artifact(root,source,'baseline')
    assert state['items'][0]['attempts']==2 and state['status']=='ready'
    assert (root/'imports/baseline/attempt-001/partial.log').read_text()=='retained'


def test_workspace_schema_kind_retry_and_overlap_guards(tmp_path,exported):
    source=run_capture(tmp_path,exported);root=tmp_path/'workspace';create_workspace(root)
    with pytest.raises(ValueError,match='overlap'):
        import_workspace_artifact(root,root,'inside')
    state=json.loads((root/'workspace.json').read_text());state['surprise']=1
    (root/'workspace.json').write_text(json.dumps(state))
    with pytest.raises(ValueError,match='Invalid qualification workspace'):
        workspace_status(root)


def test_workspace_cli_parity(tmp_path,exported):
    source=run_capture(tmp_path,exported);runner=CliRunner();root=tmp_path/'workspace'
    result=runner.invoke(app,['qualification','create-workspace','--output',str(root)])
    assert result.exit_code==0,result.output
    result=runner.invoke(app,['qualification','import-workspace-artifact',str(root),str(source),'--name','baseline'])
    assert result.exit_code==0,result.output
    result=runner.invoke(app,['qualification','workspace-status',str(root)])
    assert result.exit_code==0 and json.loads(result.output)['items'][0]['name']=='baseline'


def test_benchmark_workspace_rechecks_catalog(tmp_path,sources):
    from whisper.qualification.capture import capture_benchmark
    capture_benchmark('tmr-flatplate-sa',tmp_path/'benchmark',sources=sources)
    create_workspace(tmp_path/'workspace')
    result=import_workspace_artifact(tmp_path/'workspace',tmp_path/'benchmark','reference')
    assert result['items'][0]['summary']['integrity']=='passed'


def test_workspace_rejects_symlink_parent_before_writing(tmp_path):
    target=tmp_path/'target';target.mkdir();link=tmp_path/'link'
    try:link.symlink_to(target,target_is_directory=True)
    except OSError:pytest.skip('Symlink creation unavailable.')
    with pytest.raises(ValueError,match='Symlink workspace'):
        create_workspace(link/'workspace')
    assert not (target/'workspace').exists()


def test_duplicate_attempt_directory_is_failed_and_recoverable(tmp_path,exported):
    source=run_capture(tmp_path,exported);root=tmp_path/'workspace';create_workspace(root)
    (root/'imports/baseline/attempt-001').mkdir(parents=True)
    result=import_workspace_artifact(root,source,'baseline')
    assert result['items'][0]['status']=='failed'
    assert retry_workspace_artifact(root,source,'baseline')['items'][0]['attempts']==2


def test_failed_review_remains_visible_not_physical_pass(tmp_path,exported):
    def fail(request,root):
        history=root/request['files']['history']
        history.write_text(history.read_text().replace('1e-07','0.1'))
    source=tmp_path/'run';capture_run(exported(mutate=fail),source)
    root=tmp_path/'workspace';create_workspace(root)
    result=import_workspace_artifact(root,source,'baseline')
    assert result['items'][0]['summary']['physical_validation']=='not_assessed'


def test_failed_import_cli_is_nonzero_and_missing_root_stays_missing(tmp_path,exported):
    source=run_capture(tmp_path,exported);root=tmp_path/'workspace';create_workspace(root)
    (root/'imports/baseline/attempt-001').mkdir(parents=True)
    result=CliRunner().invoke(app,['qualification','import-workspace-artifact',str(root),str(source),'--name','baseline'])
    assert result.exit_code==3 and json.loads(result.output)['status']=='failed'
    with pytest.raises(OSError):recover_workspace(tmp_path/'missing')
    assert not (tmp_path/'missing').exists()


def test_substituted_lock_is_rejected(tmp_path,exported):
    root=tmp_path/'workspace';create_workspace(root);target=tmp_path/'untouched';target.write_text('user data')
    try:(root/'.lifecycle.lock').symlink_to(target)
    except OSError:pytest.skip('Symlink creation unavailable.')
    source=run_capture(tmp_path,exported)
    with pytest.raises(ValueError,match='Symlink evidence'):
        import_workspace_artifact(root,source,'baseline')
    assert target.read_text()=='user data'
