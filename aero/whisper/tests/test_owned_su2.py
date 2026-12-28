"""Pure stage/finalize tests. No solver or executable probe is launched."""
import hashlib
import json
import subprocess

import pytest
from test_preparation_3d import MESH
from whisper import owned_su2 as api
from whisper.captured_project_setup import prepare_captured_case
from whisper.bounded_run_evidence import inspect_retained_job
from whisper.models import ConvergenceCriteria


def terminal(**updates):
    return dict(status='completed', return_code=0, elapsed_seconds=1., timed_out=False,
                root_exited=True, cleanup_verified=True, output_budget_exceeded=False,
                executable_unchanged=True, **{}) | updates


def runtime():
    return api.admit_runtime(r'C:\SU2\SU2_CFD.exe', '1'*64,
        b'SU2 v8.5.0 "Harrier", The Open-Source CFD Code\nUsage: SU2_CFD.exe [OPTIONS] configfile\n', b'', terminal())


@pytest.fixture
def staged(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, 'Popen', lambda *a, **k: pytest.fail('Pure boundary must never launch'))
    monkeypatch.setattr('whisper.manifest.discover_adapters', lambda **k: pytest.fail('No unrelated discovery'))
    mesh=MESH.encode(); sha=hashlib.sha256(mesh).hexdigest(); root=tmp_path/'project'
    capture=prepare_captured_case({'protocol':1,'operation_id':'wc_fixture','mesh_sha256':sha,
        'lineage':{'host_project_id':'host','source_id':'mesh','source_revision':'sha256:'+sha,'host_revision':'sha256:'+'2'*64},
        'settings':{'confirmed_mesh_frame':True,'walls':['body'],'farfield':['outer']}},mesh,root)
    request={'protocol':1,'operation_id':'run_fixture','project_revision':capture['project_revision'],
        'capture_revision':capture['capture_revision'],'runtime':runtime(), 'timeout_seconds':300,
        'criteria':ConvergenceCriteria().model_dump(mode='json')}
    output=tmp_path/'job'; plan=api.prepare_owned_run(root,request,output)
    assert not (output/'run/stdout.log').exists() and not (output/'run/stderr.log').exists()
    # Simulate the trusted owner's exclusive output creation, without a process.
    (output/'run/stdout.log').write_bytes(b''); (output/'run/stderr.log').write_bytes(b'')
    return root,request,output,plan


def history(output):
    columns='Inner_Iter,rms[Rho],rms[RhoU],rms[RhoV],rms[RhoW],rms[RhoE],CL,CD,CSF,CMx,CMy,CMz'
    rows=[str(i)+','+','.join([str(-2-i*.25)]*5)+',.3,.02,.001,.002,.003,.004' for i in range(1,31)]
    (output/'run/native_case/history.csv').write_text(columns+'\n'+'\n'.join(rows)+'\n')


def pins(request,plan,result):
    return dict(expected_request_sha256=plan['request_sha256'],expected_admission_sha256=plan['admission_sha256'],
        expected_project_revision=request['project_revision'],expected_runtime_sha256='1'*64,
        expected_owner_sha256=result['owner_sha256'],expected_execution_sha256=result['execution_sha256'])


def test_stage_finalize_replay_real_canonical_formats(staged):
    root,request,output,plan=staged
    assert plan['command']==[r'C:\SU2\SU2_CFD.exe','case.cfg']
    assert plan['working_directory']==str(output/'run/native_case')
    assert plan['environment']=={'OMP_NUM_THREADS':'1'}
    for name,digest in plan['launch_files'].items():
        assert hashlib.sha256((output/name).read_bytes()).hexdigest()==digest
    history(output)
    result=api.finalize_owned_run(output,terminal())
    report=inspect_retained_job(output,**pins(request,plan,result))
    assert report['integrity']=='passed' and report['numerical']=='passed'
    assert report['physical']=='not_assessed' and report['coefficients']['lift']==.3
    assert api.finalize_owned_run(output,terminal())==result


@pytest.mark.parametrize('status', ['failed','cancelled','timed_out'])
def test_failed_and_canceled_never_promote(staged,status):
    _,request,output,plan=staged;history(output)
    result=api.finalize_owned_run(output,terminal(status=status,return_code=3,timed_out=status=='timed_out'))
    report=inspect_retained_job(output,**pins(request,plan,result))
    assert report['numerical']!='passed' and report['coefficients'] is None


@pytest.mark.parametrize('status',['blocked','cancelled','unresolved'])
def test_no_root_or_unresolved_only_retains_metadata(staged,status,monkeypatch):
    _,_,output,_=staged
    monkeypatch.setattr('whisper.bounded_run_evidence.capture_job_snapshot',lambda *a,**k:pytest.fail('Do not read live outputs'))
    result=api.finalize_owned_run(output,terminal(status=status,return_code=None,root_exited=False,
        cleanup_verified=status!='unresolved'))
    assert result['execution_sha256'] is None
    owner=json.loads((output/'owner.json').read_bytes())
    assert owner['root_exited'] is False and owner['status']==status
    assert not (output/'run/execution.json').exists()


@pytest.mark.parametrize('changes', [{'return_code':True},{'cleanup_verified':False},
    {'root_exited':False},{'output_budget_exceeded':True},{'executable_unchanged':False},
    {'elapsed_seconds':float('nan')},{'timed_out':True},{'extra':1}],
    ids=['boolcode','cleanup','root','limit','runtime','nan','timeout','unknown'])
def test_false_success_rejected(changes):
    with pytest.raises(ValueError):api.validate_termination(terminal(**changes))


@pytest.mark.parametrize('banner', [b'SU2 v8.4.0 "Harrier", The Open-Source CFD Code',
    b'unknown',b'SU2 v8.5.0 "Harrier", The Open-Source CFD Code\nSU2 v8.4.0',b'x'*65537],
    ids=['old','unknown','ambiguous','oversize'])
def test_runtime_banner_refuses_unknown_or_ambiguous(banner):
    with pytest.raises(ValueError):api.admit_runtime(r'C:\SU2\SU2_CFD.exe','1'*64,banner,b'',terminal())


@pytest.mark.parametrize('path',[r'\\server\SU2_CFD.exe',r'C:\SU2\..\SU2_CFD.exe','SU2_CFD.exe',r'C:\SU2\mpiexec.exe'])
def test_no_wrapper_network_or_path_search(path):
    with pytest.raises(ValueError):api.admit_runtime(path,'1'*64,b'SU2 v8.5.0 "Harrier", The Open-Source CFD Code',b'',terminal())


def test_changed_stage_inputs_refused(staged):
    _,_,output,_=staged;(output/'run/inputs/case.cfg').write_text('changed')
    with pytest.raises(ValueError):api.finalize_owned_run(output,terminal())
    assert not (output/'run/execution.json').exists()


def test_limit_exhaustion_retains_owner_not_success(staged):
    _,_,output,_=staged
    result=api.finalize_owned_run(output,terminal(status='failed',return_code=-1,output_budget_exceeded=True))
    assert result['execution_sha256'] is None
    assert json.loads((output/'owner.json').read_bytes())['output_budget_exceeded'] is True


def test_changed_case_prevents_staging(staged,tmp_path):
    root,request,_,_=staged;(root/'project.json').write_text('{}')
    with pytest.raises(ValueError):api.prepare_owned_run(root,request,tmp_path/'other')
    assert not (tmp_path/'other').exists()


def test_stage_no_overwrite_and_precancel(staged,tmp_path):
    root,request,output,_=staged
    with pytest.raises(FileExistsError):api.prepare_owned_run(root,request,output)
    def cancel():raise InterruptedError('cancel')
    with pytest.raises(InterruptedError):api.prepare_owned_run(root,request,tmp_path/'other',checkpoint=cancel)
    assert not (tmp_path/'other').exists()


def test_probe_past_admitted_duration_is_not_runtime_admission():
    with pytest.raises(ValueError):api.admit_runtime(r'C:\SU2\SU2_CFD.exe','1'*64,
        b'SU2 v8.5.0 "Harrier", The Open-Source CFD Code',b'',terminal(elapsed_seconds=6))


def test_unresolved_can_transition_only_to_confirmed_terminal(staged):
    _,_,output,_=staged
    unresolved=terminal(status='unresolved',return_code=None,root_exited=False,cleanup_verified=False)
    first=api.finalize_owned_run(output,unresolved)
    assert first['execution_sha256'] is None
    history(output)
    done=api.finalize_owned_run(output,terminal())
    assert done['execution_sha256']
    with pytest.raises(ValueError):api.finalize_owned_run(output,terminal(status='failed',return_code=5))


@pytest.mark.parametrize('field,value',[('elapsed_seconds',2.0),('timed_out',True),('stdout_path','../outside')])
def test_recovery_checks_terminal_owner_and_paths(staged,field,value):
    _,_,output,_=staged;history(output);api.finalize_owned_run(output,terminal())
    path=output/'run/execution.json';data=json.loads(path.read_bytes());data[field]=value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):api.finalize_owned_run(output,terminal())


def test_completed_requires_owner_created_logs(staged):
    _,_,output,_=staged;(output/'run/stdout.log').unlink()
    with pytest.raises(ValueError,match='both retained'):api.finalize_owned_run(output,terminal())
    assert not (output/'run/execution.json').exists()
    assert json.loads((output/'state.json').read_bytes())['phase']=='blocked'


def test_failed_start_can_retain_diagnostics_without_logs(staged):
    _,_,output,_=staged;(output/'run/stdout.log').unlink();(output/'run/stderr.log').unlink()
    result=api.finalize_owned_run(output,terminal(status='failed',return_code=None))
    assert result['execution_sha256'] is None


@pytest.mark.parametrize('directive',['INCLUDE= ../../outside.cfg','CONFIG_LIST= ( ../../outside.cfg )','OUTPUT_FILES= ../../outside'])
def test_even_rehashed_arbitrary_cfg_directives_refused_before_stage(staged,tmp_path,directive):
    root,request,_,_=staged
    cfg=root/'prepared/native/case.cfg';cfg.write_bytes(cfg.read_bytes()+('\n'+directive+'\n').encode())
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    receipt=root/'prepared/receipt.json';data=json.loads(receipt.read_bytes());data['files']['native/case.cfg']=digest(cfg)
    receipt.write_text(json.dumps(data))
    project=root/'project.json';data=json.loads(project.read_bytes());data['prepared_receipt_sha256']=digest(receipt)
    project.write_text(json.dumps(data))
    capture=root/'capture.json';data=json.loads(capture.read_bytes())
    for name in data['files']:data['files'][name]=digest(root/name)
    capture.write_text(json.dumps(data))
    changed=request | {'project_revision':'sha256:'+digest(project),'capture_revision':'sha256:'+digest(capture)}
    with pytest.raises(ValueError,match='does not replay'):api.prepare_owned_run(root,changed,tmp_path/'unsafe')
    assert not (tmp_path/'unsafe').exists()


def test_marker_control_in_capture_settings_cannot_reach_owned_stage(staged,tmp_path):
    root,request,_,_=staged
    capture=root/'capture.json';data=json.loads(capture.read_bytes())
    data['request']['settings']['walls']=['body\nINCLUDE=../../outside.cfg']
    capture.write_text(json.dumps(data))
    changed=request | {'capture_revision':'sha256:'+hashlib.sha256(capture.read_bytes()).hexdigest()}
    with pytest.raises(ValueError):api.prepare_owned_run(root,changed,tmp_path/'unsafe')
    assert not (tmp_path/'unsafe').exists()


def test_zero_elapsed_owner_fact_retained_and_canonical_replay(staged):
    _, request, output, plan = staged
    history(output)
    facts = terminal(elapsed_seconds=0)
    result = api.finalize_owned_run(output, facts)
    assert json.loads((output/'owner.json').read_bytes())['elapsed_seconds'] == 0
    assert json.loads((output/'run/execution.json').read_bytes())['elapsed_seconds'] == .000001
    report = inspect_retained_job(output, **pins(request, plan, result))
    assert report['integrity'] == 'passed'
    assert api.finalize_owned_run(output, facts) == result


def retry_args(request, plan):
    return dict(expected_request_sha256=plan['request_sha256'],
        expected_admission_sha256=plan['admission_sha256'],
        expected_project_revision=request['project_revision'],
        expected_capture_revision=request['capture_revision'], expected_runtime_sha256='1'*64,
        operation_id='run_fixture')


def file_bytes(root):
    return {p.relative_to(root).as_posix():p.read_bytes() for p in root.rglob('*') if p.is_file()}


def test_retry_completes_and_repeats_without_byte_changes(staged):
    _,request,output,plan=staged;history(output)
    first=api.retry_owned_run(output, terminal(), **retry_args(request,plan))
    before=file_bytes(output)
    assert api.retry_owned_run(output, terminal(), **retry_args(request,plan)) == first
    assert file_bytes(output)==before
    assert inspect_retained_job(output,**pins(request,plan,first))['integrity']=='passed'


@pytest.mark.parametrize('boundary',[0,1,2])
def test_retry_interruption_publication_boundaries(staged,monkeypatch,boundary):
    _,request,output,plan=staged;history(output)
    original=api._publish_no_replace;count=0
    def interrupted(source,destination):
        nonlocal count
        if count==boundary: raise RuntimeError('interrupted publication')
        count+=1;original(source,destination)
    if boundary<2:
        monkeypatch.setattr(api,'_publish_no_replace',interrupted)
    else:
        original_write=api.write_json
        def stop_state(path,data):
            if path==output/'state.json':raise RuntimeError('interrupted publication')
            return original_write(path,data)
        monkeypatch.setattr(api,'write_json',stop_state)
    with pytest.raises(RuntimeError,match='interrupted publication'):
        api.retry_owned_run(output,terminal(),**retry_args(request,plan))
    monkeypatch.undo()
    result=api.retry_owned_run(output,terminal(),**retry_args(request,plan))
    assert inspect_retained_job(output,**pins(request,plan,result))['integrity']=='passed'


@pytest.mark.parametrize('mutation',['owner','execution','state','manifest','native_input','pin'])
def test_retry_conflict_does_not_mutate_any_bytes(staged,mutation):
    _,request,output,plan=staged;history(output)
    api.finalize_owned_run(output,terminal())
    args=retry_args(request,plan)
    if mutation=='pin':args['expected_admission_sha256']='0'*64
    elif mutation=='native_input':(output/'run/native_case/case.cfg').write_text('altered')
    else:
        name={'owner':'owner.json','execution':'run/execution.json','state':'state.json','manifest':'run/manifest.json'}[mutation]
        path=output/name;data=json.loads(path.read_bytes())
        if mutation=='owner':data['elapsed_seconds']=4
        if mutation=='execution':data['command']=['bad']
        if mutation=='state':data['phase']='failed'
        if mutation=='manifest':data['backend']['available']=False
        path.write_text(json.dumps(data))
    before=file_bytes(output)
    with pytest.raises(ValueError):api.retry_owned_run(output,terminal(),**args)
    assert file_bytes(output)==before


def test_retry_neverstarted_does_not_scan_outputs(staged,monkeypatch):
    _,request,output,plan=staged
    monkeypatch.setattr('whisper.bounded_run_evidence.capture_job_snapshot',lambda *a,**k:pytest.fail('No output scan'))
    facts=terminal(status='cancelled',root_exited=False,return_code=None)
    result=api.retry_owned_run(output,facts,**retry_args(request,plan))
    assert result['execution_sha256'] is None
    before=file_bytes(output)
    assert api.retry_owned_run(output,facts,**retry_args(request,plan))==result
    assert before==file_bytes(output)


def test_retry_detects_source_changed_before_commit(staged,monkeypatch):
    _,request,output,plan=staged;history(output)
    real=api.finalize_owned_run
    def changed_copy(root,facts,**kwargs):
        result=real(root,facts,**kwargs)
        (output/'run/native_case/extra.dat').write_bytes(b'changed during replay')
        return result
    monkeypatch.setattr(api,'finalize_owned_run',changed_copy)
    before=file_bytes(output)
    with pytest.raises(ValueError,match='inventory changed'):
        api.retry_owned_run(output,terminal(),**retry_args(request,plan))
    after=file_bytes(output);after.pop('run/native_case/extra.dat')
    assert after==before


def test_retry_unresolved_refuses_without_output_scan(staged,monkeypatch):
    _,request,output,plan=staged
    monkeypatch.setattr('whisper.bounded_run_evidence.capture_job_snapshot',lambda *a,**k:pytest.fail('No live output scan'))
    before=file_bytes(output)
    with pytest.raises(ValueError,match='confirmed terminal cleanup'):
        api.retry_owned_run(output,terminal(status='unresolved',root_exited=False,return_code=None,cleanup_verified=False),**retry_args(request,plan))
    assert before==file_bytes(output)


@pytest.mark.parametrize('producer_version',['0.11.0','0.12.0'])
def test_retry_preserves_older_producer_version_across_upgrade(staged,tmp_path,monkeypatch,producer_version):
    from whisper import manifest, __version__
    root,request,_,_=staged
    monkeypatch.setattr(manifest,'__version__',producer_version)
    output=tmp_path/'older-producer'
    plan=api.prepare_owned_run(root,request,output)
    (output/'run/stdout.log').write_bytes(b'');(output/'run/stderr.log').write_bytes(b'')
    history(output)
    monkeypatch.setattr(manifest,'__version__',__version__)
    original=(output/'run/manifest.json').read_bytes()
    result=api.retry_owned_run(output,terminal(),**retry_args(request,plan))
    assert (output/'run/manifest.json').read_bytes()==original
    assert json.loads(original)['whisper_version']==producer_version
    assert inspect_retained_job(output,**pins(request,plan,result))['integrity']=='passed'


def test_retry_rejects_altered_recorded_manifest_identity_without_writes(staged):
    _,request,output,plan=staged;history(output)
    path=output/'run/manifest.json';manifest=json.loads(path.read_bytes())
    manifest['manifest_id']='wm_'+'f'*16
    path.write_text(json.dumps(manifest))
    before=file_bytes(output)
    with pytest.raises(ValueError,match='producer identity'):
        api.retry_owned_run(output,terminal(),**retry_args(request,plan))
    assert file_bytes(output)==before
