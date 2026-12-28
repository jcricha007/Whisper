"""Synthetic retained evidence only: no executable or solver is ever started."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import pytest
from test_preparation_3d import case3d, recipe
from whisper.projects import create_project, ProjectRecord, JobRequest, JobState
from whisper.models import AnalysisCase, ArtifactRecord, ExecutionRecord, RunManifest
from whisper.preparation import ExternalFlowRecipe
from whisper.bounded_run_evidence import inspect_retained_job, EvidenceRefused
import whisper.bounded_run_evidence as evidence


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path, data): path.write_text(json.dumps(data, sort_keys=True),encoding='utf-8')
def record(path, root): return ArtifactRecord(path=path.relative_to(root).as_posix(),size_bytes=path.stat().st_size,sha256=digest(path))

@pytest.fixture
def retained(case3d,tmp_path,monkeypatch):
    monkeypatch.setattr(subprocess,'Popen',lambda *a,**k:(_ for _ in ()).throw(AssertionError('No subprocess allowed')))
    project=tmp_path/'project';create_project(case3d,recipe(),project)
    job=tmp_path/'wj_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa';job.mkdir()
    shutil.copyfile(project/'project.json',job/'project.json')
    run=job/'run';run.mkdir()
    shutil.copytree(project/'prepared/native',run/'inputs')
    shutil.copytree(project/'prepared/native',run/'native_case')
    case=AnalysisCase.model_validate_json((project/'prepared/case.json').read_bytes())
    rec=ProjectRecord.model_validate_json((project/'project.json').read_bytes())
    request=JobRequest(job_id=job.name,project=rec,case=case,recipe=recipe(),
        native_inputs={p.name:digest(p) for p in (run/'inputs').iterdir()},executable='C:/fixture/SU2_CFD.exe')
    write(job/'request.json',request.model_dump(mode='json'))
    state=JobState(job_id=job.name,request_sha256=digest(job/'request.json'),phase='completed',started_at_utc='2026-01-01T00:00:00Z')
    write(job/'state.json',state.model_dump(mode='json'))
    pins=dict(expected_request_sha256=digest(job/'request.json'),expected_project_revision='sha256:'+digest(job/'project.json'),expected_runtime_sha256='1'*64)
    write(job/'admission.json',dict(protocol=1,kind='whisper-owned-run-admission',operation_id='fixture',job_id=job.name,project_sha256=digest(job/'project.json'),case_sha256=rec.case_sha256,capture_sha256='2'*64,request_sha256=pins['expected_request_sha256'],accepted_project_revision=pins['expected_project_revision'],runtime={'protocol':1,'kind':'whisper-su2-admission','executable':request.executable,'executable_sha256':'1'*64,'version':'8.5.0','mode':'native-windows-serial','probe_stdout_sha256':'3'*64,'probe_stderr_sha256':'4'*64,'environment':{'OMP_NUM_THREADS':'1'}}))
    pins['expected_admission_sha256']=digest(job/'admission.json')
    write(job/'owner.json',dict(protocol=1,cleanup_verified=True,request_sha256=pins['expected_request_sha256'],status='completed',return_code=0,elapsed_seconds=1.0,timed_out=False,root_exited=True,output_budget_exceeded=False,executable_unchanged=True))
    manifest=RunManifest(manifest_id='wm_'+'a'*16,case_sha256=rec.case_sha256,case=case,
        geometry_qualification=dict(uri='mesh.su2',resolved_path=None,extension='.su2',size_bytes=1,declared_sha256=case.geometry.sha256,actual_sha256=case.geometry.sha256,passed=True,checks=[]),
        backend=dict(name='su2',role='fixture',source_url='https://su2code.github.io',license_id='LGPL',integration_mode='executable',numerical_authority=True,tiers=[2],available=True,version='8.5.0',execution_enabled=True,detail='synthetic evidence fixture'),whisper_version='fixture',environment=dict(python_version='fixture',operating_system='fixture',operating_system_release='fixture',machine='fixture'),ready=True)
    write(run/'manifest.json',manifest.model_dump(mode='json'))
    (run/'stdout.log').write_text('synthetic\n');(run/'stderr.log').write_text('')
    columns='Inner_Iter,rms[Rho],rms[RhoU],rms[RhoV],rms[RhoW],rms[RhoE],CL,CD,CSF,CMx,CMy,CMz'
    rows=[str(i)+','+','.join([str(-2-i*.25)]*5)+',.3,.02,.001,.002,.003,.004' for i in range(1,31)]
    (run/'native_case/history.csv').write_text(columns+'\n'+'\n'.join(rows)+'\n')
    execution=ExecutionRecord(run_id='wr_'+'b'*16,manifest_id=manifest.manifest_id,case_sha256=rec.case_sha256,geometry_sha256=case.geometry.sha256,config_path='case.cfg',input_snapshot_directory='inputs',executable_sha256='1'*64,backend='su2',backend_version='8.5.0',adapter_version='fixture',command=[request.executable,'case.cfg'],environment={},working_directory='native_case',started_at_utc='2026-01-01T00:00:00Z',finished_at_utc='2026-01-01T00:00:01Z',elapsed_seconds=1,status='completed',return_code=0,timed_out=False,stdout_path='stdout.log',stderr_path='stderr.log',input_artifacts=[record(p,run/'inputs') for p in sorted((run/'inputs').iterdir())],output_artifacts=[record(p,run) for p in sorted(run.rglob('*')) if p.is_file()],warning='Synthetic fixture, not CFD evidence')
    write(run/'execution.json',execution.model_dump(mode='json'))
    return job,pins


def rehash_run(job):
    path=job/'run/execution.json';data=json.loads(path.read_text());data['output_artifacts']=[record(p,job/'run').model_dump(mode='json') for p in sorted((job/'run').rglob('*')) if p.is_file() and p.name not in ('execution.json','result.json','job.json')];write(path,data)


def test_verified_actual_history_no_cached_results(retained):
    job,pins=retained;before={p.relative_to(job):p.read_bytes() for p in job.rglob('*') if p.is_file()}
    report=inspect_retained_job(job,**pins)
    assert report['integrity']=='passed' and report['numerical']=='passed' and report['physical']=='not_assessed'
    assert report['coefficients']['lift']==.3 and report['convergence']['original_count']==30
    assert report['coefficients']['pitching_moment']==.003
    assert before=={p.relative_to(job):p.read_bytes() for p in job.rglob('*') if p.is_file()}
    write(job/'run/result.json',{'status':'validated','coefficients':{'lift':999}})
    assert inspect_retained_job(job,**pins)['coefficients']['lift']==.3

@pytest.mark.parametrize('what',['request','runtime','project'])
def test_pinned_identity_refused(retained,what):
    job,pins=retained;pins['expected_'+{'request':'request_sha256','runtime':'runtime_sha256','project':'project_revision'}[what]]=('sha256:' if what=='project' else '')+'0'*64
    with pytest.raises(EvidenceRefused):inspect_retained_job(job,**pins)

@pytest.mark.parametrize('kind',['tamper','missing','malformed'])
def test_untrusted_history_never_displays_zero_coefficients(retained,kind):
    job,pins=retained;p=job/'run/native_case/history.csv'
    if kind=='missing':p.unlink()
    else:p.write_text('Iter,CL,CD\n1,0.3,0.02\n')
    if kind=='malformed':rehash_run(job)
    report=inspect_retained_job(job,**pins)
    assert report['coefficients'] is None and report['convergence'] is None
    assert report['numerical']!='passed'

@pytest.mark.parametrize('owner',[None,False])
def test_unverified_cleanup_withholds_results(retained,owner):
    job,pins=retained
    if owner is None:(job/'owner.json').unlink()
    else:
        data=json.loads((job/'owner.json').read_text());data['cleanup_verified']=owner;data['status']='unresolved';data['root_exited']=False;data['return_code']=None;write(job/'owner.json',data)
    report=inspect_retained_job(job,**pins)
    assert report['coefficients'] is None and report['numerical']=='inconclusive'

@pytest.mark.parametrize('field,value',[('config_path','../outside'),('stdout_path','../outside'),('working_directory','/outside')])
def test_execution_paths_are_admitted_before_legacy_replay(retained,field,value,monkeypatch):
    job,pins=retained;p=job/'run/execution.json';data=json.loads(p.read_text());data[field]=value;write(p,data)
    monkeypatch.setattr(evidence,'verify_execution',lambda *a:(_ for _ in ()).throw(AssertionError('legacy replay should not be reached')))
    with pytest.raises(EvidenceRefused):inspect_retained_job(job,**pins)

@pytest.mark.parametrize('limit',['MAX_TOTAL_BYTES','MAX_FILE_BYTES','MAX_RECORD_BYTES','MAX_FILES','MAX_ENTRIES','MAX_DEPTH','MAX_HISTORY_ROWS'])
def test_budget_exhaustion_never_returns_partial_pass(retained,limit,monkeypatch):
    job,pins=retained;monkeypatch.setattr(evidence,limit,1)
    with pytest.raises((EvidenceRefused,ValueError)):inspect_retained_job(job,**pins)


def test_cancel_during_snapshot_no_return(retained):
    job,pins=retained;calls=0
    def stop():
        nonlocal calls
        calls+=1
        if calls>5:raise InterruptedError('cancelled')
    with pytest.raises(InterruptedError):inspect_retained_job(job,checkpoint=stop,**pins)


def test_changed_original_after_capture_refused(retained,monkeypatch):
    job,pins=retained;original=evidence._read;calls=0
    def changed(root,name,identity,checkpoint,**kwargs):
        nonlocal calls
        raw=original(root,name,identity,checkpoint,**kwargs)
        if root==job and name=='run/stdout.log':
            calls+=1
            if calls==1:(job/name).write_bytes((job/name).read_bytes()+b'changed')
        return raw
    monkeypatch.setattr(evidence,'_read',changed)
    with pytest.raises(EvidenceRefused):inspect_retained_job(job,**pins)


def test_symlink_refused(retained,tmp_path):
    job,pins=retained;target=tmp_path/'outside';target.write_text('outside')
    try:(job/'link').symlink_to(target)
    except OSError:pytest.skip('Symlink privilege unavailable')
    with pytest.raises(EvidenceRefused):inspect_retained_job(job,**pins)


def test_display_sampling_does_not_change_native_gate_history(retained,monkeypatch):
    job,pins=retained;monkeypatch.setattr(evidence,'MAX_CHART_POINTS',5)
    report=inspect_retained_job(job,**pins)
    assert report['convergence']['sampled'] is True and report['convergence']['display_count']==5
    assert report['convergence']['original_count']==30 and report['numerical']=='passed'

@pytest.mark.parametrize('field,value',[('cleanup_verified',1),('root_exited',False),('output_budget_exceeded',True),('executable_unchanged',False),('return_code',7),('elapsed_seconds',True),('status','failed')])
def test_terminal_receipt_consistency(retained,field,value):
    job,pins=retained;p=job/'owner.json';data=json.loads(p.read_text());data[field]=value;write(p,data)
    with pytest.raises(EvidenceRefused):inspect_retained_job(job,**pins)


def test_saved_terminal_pins_detect_changed_receipt(retained):
    job,pins=retained
    pins.update(expected_owner_sha256=digest(job/'owner.json'),expected_execution_sha256=digest(job/'run/execution.json'))
    assert inspect_retained_job(job,**pins)['snapshot_binding']=='terminal_receipts_bound'
    (job/'owner.json').write_text((job/'owner.json').read_text()+' ')
    with pytest.raises(EvidenceRefused):inspect_retained_job(job,**pins)


def test_admission_receipt_is_pinned_not_only_runtime_hash(retained):
    job,pins=retained
    (job/'admission.json').write_text((job/'admission.json').read_text()+' ')
    with pytest.raises(EvidenceRefused):inspect_retained_job(job,**pins)

@pytest.mark.parametrize('owner_mode',['absent','unresolved','never_started'])
def test_unresolved_metadata_only_never_reads_outputs(retained,monkeypatch,owner_mode):
    job,pins=retained
    if owner_mode=='absent':(job/'owner.json').unlink()
    else:
        data=json.loads((job/'owner.json').read_text());data.update(status='unresolved' if owner_mode=='unresolved' else 'blocked',root_exited=False,cleanup_verified=owner_mode=='never_started',return_code=None);write(job/'owner.json',data)
    def forbidden(*args,**kwargs):raise AssertionError('Live/unresolved outputs must not be traversed or assessed')
    monkeypatch.setattr(evidence,'capture_job_snapshot',forbidden)
    monkeypatch.setattr(evidence,'assess_su2_run',forbidden)
    report=inspect_retained_job(job,**pins)
    assert report['evidence_capture_scope']=='fixed_metadata_only'
    assert report['coefficients'] is None and report['log_tails']=={}
    assert not any(p.startswith('run/') for p in report['source_files'])


def test_missing_optional_moments_keep_real_coefficients_without_zero_or_crash(retained):
    job,pins=retained
    p=job/'run/native_case/history.csv'
    p.write_text('Iter,rms[Rho],CL,CD\n'+'\n'.join(f'{i},{-2-i*.25},.3,.02' for i in range(1,31))+'\n')
    rehash_run(job)
    report=inspect_retained_job(job,**pins)
    assert report['integrity']=='passed' and report['numerical']=='failed'
    assert report['coefficients']['lift']==.3
    assert report['coefficients']['rolling_moment'] is None
    assert set(report['convergence']['series'])=={'iteration','density_residual','CL','CD'}
    assert any(g['name']=='rolling_moment_tail_stability' and not g['passed'] for g in report['gates'])


def test_zero_owner_elapsed_matches_canonical_positive_floor(retained):
    job,pins=retained
    p=job/'owner.json';data=json.loads(p.read_text());data['elapsed_seconds']=0;write(p,data)
    p=job/'run/execution.json';data=json.loads(p.read_text());data['elapsed_seconds']=.000001;write(p,data)
    report=inspect_retained_job(job,**pins)
    assert report['elapsed_seconds']==0 and report['integrity']=='passed' and report['coefficients']['lift']==.3


def test_direntry_zero_identity_uses_full_lstat_without_weakening_capture(retained, monkeypatch):
    """Windows3.12 DirEntry metadata may have zero dev/ino unlike lstat/fstat."""
    from types import SimpleNamespace
    real_os = evidence.os
    calls = []
    class Entry:
        def __init__(self, entry): self.entry = entry
        def __getattr__(self, name): return getattr(self.entry, name)
        def stat(self, *, follow_symlinks=True):
            calls.append(self.entry.path)
            info = self.entry.stat(follow_symlinks=follow_symlinks)
            fields = {name:getattr(info,name) for name in dir(info) if name.startswith('st_')}
            fields.update(st_dev=0,st_ino=0)
            return SimpleNamespace(**fields)
    class Scan:
        def __init__(self,path): self.iterator=real_os.scandir(path)
        def __enter__(self): return self
        def __exit__(self,*args): self.iterator.close()
        def __iter__(self): return self
        def __next__(self): return Entry(next(self.iterator))
    class OSProxy:
        def __getattr__(self,name): return getattr(real_os,name)
        def scandir(self,path): return Scan(path)
    monkeypatch.setattr(evidence,'os',OSProxy())
    job,pins=retained
    report=inspect_retained_job(job,**pins)
    assert report['integrity']=='passed' and report['coefficients']['lift']==.3
    assert calls == []  # Directory-entry identity is never compared to an fd.
    actual=(job/'request.json').lstat()
    scanned=evidence._scan(job,lambda:None)['request.json']
    assert scanned[:2] == (actual.st_dev,actual.st_ino)


def test_path_and_handle_ctime_semantics_can_differ_but_remain_stable(retained,monkeypatch):
    from types import SimpleNamespace
    real_os=evidence.os
    class OSProxy:
        def __getattr__(self,name): return getattr(real_os,name)
        def fstat(self,fd):
            info=real_os.fstat(fd)
            fields={name:getattr(info,name) for name in dir(info) if name.startswith('st_')}
            fields['st_ctime_ns'] += 1000000
            return SimpleNamespace(**fields)
    monkeypatch.setattr(evidence,'os',OSProxy())
    job,pins=retained
    assert inspect_retained_job(job,**pins)['integrity']=='passed'


def test_handle_same_api_ctime_change_is_still_refused(retained,monkeypatch):
    from types import SimpleNamespace
    real_os=evidence.os;calls=0
    class OSProxy:
        def __getattr__(self,name): return getattr(real_os,name)
        def fstat(self,fd):
            nonlocal calls
            calls+=1
            info=real_os.fstat(fd)
            fields={name:getattr(info,name) for name in dir(info) if name.startswith('st_')}
            fields['st_ctime_ns'] += 1000000+calls
            return SimpleNamespace(**fields)
    monkeypatch.setattr(evidence,'os',OSProxy())
    job,pins=retained
    with pytest.raises(EvidenceRefused,match='changed during capture'):
        inspect_retained_job(job,**pins)


def test_path_same_api_ctime_change_is_still_refused(retained,monkeypatch):
    from types import SimpleNamespace
    real_lstat=Path.lstat;calls=0
    job,pins=retained;target=job/'request.json'
    def changed(path,*args,**kwargs):
        nonlocal calls
        info=real_lstat(path,*args,**kwargs)
        if path!=target:return info
        calls+=1
        fields={name:getattr(info,name) for name in dir(info) if name.startswith('st_')}
        fields['st_ctime_ns'] += calls
        return SimpleNamespace(**fields)
    monkeypatch.setattr(Path,'lstat',changed)
    with pytest.raises(EvidenceRefused,match='changed before capture'):
        inspect_retained_job(job,**pins)

@pytest.mark.parametrize('field',['st_dev','st_ino','st_mode','st_size','st_mtime_ns'])
def test_cross_api_comparable_identity_change_is_refused(retained,monkeypatch,field):
    from types import SimpleNamespace
    real_os=evidence.os
    class OSProxy:
        def __getattr__(self,name): return getattr(real_os,name)
        def fstat(self,fd):
            info=real_os.fstat(fd)
            fields={name:getattr(info,name) for name in dir(info) if name.startswith('st_')}
            fields[field]+=1
            return SimpleNamespace(**fields)
    monkeypatch.setattr(evidence,'os',OSProxy())
    job,pins=retained
    with pytest.raises(EvidenceRefused,match='changed at open'):
        inspect_retained_job(job,**pins)
