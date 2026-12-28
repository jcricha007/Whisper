"""Integration boundaries, immutable upstream snapshot and portable raw review."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile
import pytest
from typer.testing import CliRunner
from whisper.cli import app
from whisper.slipstream import VENDOR,verify_vendor,UPSTREAM_COMMIT
from whisper.slipstream.models import SlipstreamConfig,FoamRuntime
from whisper.slipstream.runner import _ensure_ascii_write_format
from whisper.slipstream.foamshim import parse_command
from whisper.slipstream.evidence import seal,review
from whisper.slipstream.bundles import export_evidence,import_evidence,capture_existing


def test_pinned_stock_source_and_built_ui():
    record=verify_vendor()
    assert record['upstream_commit']==UPSTREAM_COMMIT
    assert (VENDOR/'ui/index.html').is_file()
    assert (VENDOR/'backend/app/foam_template_supersonic/system/fvSchemes').is_file()
    assert len(record['files'])>170
    assert 'SNAPSHOT.json' not in record['files']


def test_owned_cases_write_reviewable_ascii_native_evidence(tmp_path):
    system=tmp_path/'case/system';system.mkdir(parents=True)
    control=system/'controlDict';control.write_text('writeFormat     binary;\n')
    _ensure_ascii_write_format(tmp_path/'case')
    assert control.read_text()=='writeFormat     ascii;\n'
    _ensure_ascii_write_format(tmp_path/'case')
    assert control.read_text()=='writeFormat     ascii;\n'


def test_core_cli_does_not_import_engine_extras():
    result=CliRunner().invoke(app,['slipstream','schema'])
    assert result.exit_code==0 and 'workspace' in result.stdout


def test_runtime_paths_and_family_are_explicit():
    with pytest.raises(ValueError): FoamRuntime(root='/opt/openfoam',version='13')
    with pytest.raises(ValueError): FoamRuntime(root='/opt/space root')
    with pytest.raises(ValueError): SlipstreamConfig(runtime=FoamRuntime(root='/opt/of'),workspace='relative')
    with pytest.raises(ValueError): SlipstreamConfig(runtime=FoamRuntime(root='/opt/of'),workspace='/tmp/w',run_timeout_seconds=float('nan'))


@pytest.fixture
def case(tmp_path,monkeypatch):
    root=tmp_path/'workspace';p=root/'case';p.mkdir(parents=True)
    monkeypatch.setenv('WHISPER_SLIPSTREAM_WORKSPACE',str(root));return p


def test_generated_commands_remain_argv_with_explicit_redirection(case):
    p,argv,log=parse_command(f"cd '{case}' && mpirun -np 6 --oversubscribe simpleFoam -parallel > '{case}/log.simpleFoam' 2>&1")
    assert p==case and argv==['mpirun','-np','6','--oversubscribe','simpleFoam','-parallel'] and log==case/'log.simpleFoam'
    assert parse_command(f'cd "{case}" && postProcess -func onDemandSlice_y_123 -latestTime > log.post 2>&1')[1][0]=='postProcess'
    assert parse_command(f'cd "{case}" && simpleFoam -postProcess -func writeCellCentres -latestTime > log.centres 2>&1')[1][3]=='writeCellCentres'


@pytest.mark.parametrize('cmd',[
    'simpleFoam; touch /tmp/x','blockMesh && touch /tmp/x','mpirun -np 2 bash -c evil',
    'mpirun -np 2 simpleFoam -parallel --mca plm_rsh_agent evil',
    'postProcess -func ../../../evil -latestTime','snappyHexMesh -overwrite | evil',
    'surfaceMeshExtract -patches "(model); evil" /tmp/file',
])
def test_unsupported_command_grammar_is_blocked(case,cmd):
    with pytest.raises(ValueError): parse_command(f"cd '{case}' && {cmd} > '{case}/log' 2>&1")


def test_case_and_output_paths_do_not_escape_owned_workspace(case,tmp_path):
    with pytest.raises(ValueError): parse_command(f'cd {tmp_path} && blockMesh')
    with pytest.raises(ValueError): parse_command(f'cd {case} && blockMesh > {tmp_path}/outside 2>&1')
    (case/'system').mkdir();(case/'system/controlDict').write_text('#codeStream { code evil; }')
    with pytest.raises(ValueError): parse_command(f'cd {case} && blockMesh')


@pytest.fixture
def evidence(tmp_path):
    pytest.importorskip('trimesh')
    root=tmp_path/'run';(root/'whisper-inputs').mkdir(parents=True);(root/'case').mkdir()
    cfg={'unit':'m','wind_speed':15,'quality':'coarse','flow_model':'incompressible'}
    (root/'config.json').write_text(json.dumps(cfg));(root/'model.stl').write_bytes(b'raw surface')
    (root/'whisper-inputs/request.json').write_text(json.dumps({'config':cfg}))
    seal(root,{'status':'error'},[],{'source':'test external identities unavailable'})
    return root


def test_raw_review_never_trusts_cached_result_or_upstream_validation_label(evidence):
    (evidence/'state.json').write_text('{"result":{"converged":true,"cd":1},"status":"done"}')
    report=review(evidence)
    assert report['integrity']=='passed' and report['coefficients'] is None
    assert report['physical_validation']=='not_assessed' and report['numerical_checks']=='inconclusive'
    (evidence/'model.stl').write_bytes(b'modified')
    assert review(evidence)['integrity']=='failed'


def test_nonfinite_terminal_residuals_cannot_reuse_earlier_finite_history(evidence):
    history=''.join(f'Solving for {name}, Initial residual = 1e-6, Final residual = 1e-8\n'
                    for _ in range(40) for name in ('p','Ux','Uy','Uz','k','omega'))
    (evidence/'case/log.simpleFoam').write_text(history+'Solving for Ux, Initial residual = nan, Final residual = nan\n')
    seal(evidence,{'status':'error'},[],{'source':'test external identities unavailable'})
    gates=review(evidence)['quality_gates']
    assert not next(g for g in gates if g['name']=='steady_residuals')['passed']


def test_evidence_archive_roundtrip_survives_source_removal(evidence,tmp_path):
    bundle=export_evidence(evidence,tmp_path/'archive.whisper-slipstream')
    imported=import_evidence(bundle,tmp_path/'moved')
    assert review(imported)['integrity']=='passed'
    assert not (imported/'project.json').exists()  # Evidence import has no execution authority.
    with pytest.raises(ValueError): import_evidence(bundle,imported)


@pytest.mark.parametrize('name',['../escape','/absolute','C:/evil','back\\slash','CON'])
def test_evidence_bundle_rejects_nonportable_paths(tmp_path,name):
    bundle=tmp_path/'bad.zip'
    with zipfile.ZipFile(bundle,'w') as archive:
        archive.writestr(name,'bad');archive.writestr('whisper-bundle.json','{}')
    with pytest.raises(ValueError): import_evidence(bundle,tmp_path/'out')
    assert not (tmp_path/'out').exists()


def test_mesh_log_parser_handles_real_terminal_punctuation():
    from whisper.slipstream.evidence import mesh_checks
    r=mesh_checks('Number of regions: 1 (OK).\nMin volume = 2.2826345e-10.\nMesh non-orthogonality Max: 31 average: 5\nMax skewness = 0.52 OK.\nMesh OK.')
    assert r['min_volume_m3']==2.2826345e-10 and r['mesh_ok']


def test_native_frame_is_never_relabelled_as_prism(evidence):
    report=review(evidence)
    assert 'flow +X' in report['frame'] and 'not a PRISM' in report['frame']


def test_loopback_host_session_cookie_and_original_assets(tmp_path,monkeypatch):
    if os.name=='nt': pytest.skip('Engine runs on Linux/WSL; Windows host tests do not start it natively.')
    pytest.importorskip('fastapi')
    from fastapi.testclient import TestClient
    import whisper.slipstream.server as server
    monkeypatch.setattr(server,'probe',lambda runtime:{'identities':{},'runtime':runtime.model_dump(mode='json')})
    cfg=SlipstreamConfig(runtime=FoamRuntime(root='/test/openfoam'),workspace=str(tmp_path/'work'),python=sys.executable,port=18879)
    application=server.create_app(cfg,'s'*40)
    with TestClient(application,base_url='http://127.0.0.1:18879') as client:
        assert client.get('/api/health').status_code==403
        assert client.get('/whisper/open?token=wrong').status_code==403
        response=client.get('/whisper/open?token='+'s'*40,follow_redirects=True)
        assert response.status_code==200 and 'WHISPER / Slipstream' in response.text
        assert 'token=' not in str(response.url)
        assert client.get('/').status_code==200
        assert client.get('/api/runs').json()==[]
        assert client.get('/whisper/health').json()['upstream_commit']==UPSTREAM_COMMIT
        assert client.post('/whisper/shutdown',headers={'Origin':'https://example.org'}).status_code==403
        assert client.get('/api/runs',headers={'Host':'localhost:18879'}).status_code==403


@pytest.mark.parametrize('cancelled',[False,True])
def test_owned_stage_timeout_and_cancellation_kill_descendants(tmp_path,monkeypatch,cancelled):
    if os.name=='nt': pytest.skip('Native Linux engine process ownership; Windows uses WSL engine.')
    pytest.importorskip('trimesh')
    import threading,time
    from whisper.slipstream.runner import runner_class,Cancelled
    from whisper.slipstream import backend
    workspace=tmp_path/'workspace';case=workspace/'runs/run/case';case.mkdir(parents=True)
    (case.parent/'whisper-inputs').mkdir()
    marker=workspace/'leaked-child'
    shim=workspace/'fake-openfoam'
    shim.write_text('#!'+sys.executable+'\nimport subprocess,sys,time\nsubprocess.Popen([sys.executable,"-c",'+repr('import pathlib,time;time.sleep(1.5);pathlib.Path('+repr(str(marker))+').touch()')+'])\ntime.sleep(10)\n')
    shim.chmod(0o700)
    monkeypatch.setenv('WHISPER_SLIPSTREAM_WORKSPACE',str(workspace))
    monkeypatch.setattr(backend('foamenv'),'find_openfoam',lambda:str(shim))
    Runner=runner_class({'identities':{}},.4)
    owner=Runner(workspace/'runs');owner.whisper_started['run']=time.monotonic()
    owner.states['run']={'id':'run','status':'meshing','config':{}}
    timer=None
    if cancelled:
        timer=threading.Timer(.15,lambda:owner._cancel.add('run'));timer.start()
    with pytest.raises(Cancelled if cancelled else RuntimeError): owner._foam(case,'blockMesh','log.blockMesh','run')
    if timer:timer.join()
    time.sleep(1.6)
    assert not marker.exists() and owner._proc is None
    assert owner.whisper_stages['run'][0]['status']==('cancelled' if cancelled else 'timed_out')


def test_failed_mesh_cannot_reach_a_solver(case,monkeypatch):
    if os.name=='nt':pytest.skip('Engine executes on Linux/WSL.')
    pytest.importorskip('trimesh')
    from whisper.slipstream.runner import runner_class
    (case/'log.checkMesh').write_text('Number of regions: 2\nMin volume = -1\nFailed 2 mesh checks.')
    owner=runner_class({},10)(case.parent/'runs')
    owner.states['run']={'id':'run','config':{}}
    with pytest.raises(ValueError,match='mesh checks failed'):
        owner._foam(case,'mpirun -np 2 simpleFoam -parallel','log.simpleFoam','run')
    assert not (case/'log.simpleFoam').exists()


def test_auxiliary_timeout_kills_child_processes(case,monkeypatch):
    if os.name=='nt':pytest.skip('Engine executes on Linux/WSL.')
    pytest.importorskip('trimesh')
    from whisper.slipstream.auxiliary import AuxiliaryProcesses
    from whisper.slipstream import backend
    import time
    marker=case/'escaped'
    shim=case.parent/'fake-openfoam'
    child='import pathlib,time;time.sleep(.8);pathlib.Path('+repr(str(marker))+').touch()'
    shim.write_text('#!'+sys.executable+'\nimport subprocess,sys,time\nsubprocess.Popen([sys.executable,"-c",'+repr(child)+'])\ntime.sleep(10)\n')
    shim.chmod(0o700)
    monkeypatch.setattr(backend('foamenv'),'find_openfoam',lambda:str(shim))
    owner=AuxiliaryProcesses()
    with pytest.raises(RuntimeError,match='timeout'):owner.run(case,'checkMesh','log.checkMesh',timeout=.15)
    time.sleep(.9)
    assert not marker.exists() and not owner.processes
    owner.shutdown()
    with pytest.raises(RuntimeError,match='stopping'):owner.run(case,'checkMesh','log.checkMesh')
