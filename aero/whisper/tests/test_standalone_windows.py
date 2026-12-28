"""Fake owner only: these tests never probe or run a solver."""
import json
import os
from pathlib import Path
import threading

import pytest
from test_preparation_3d import case3d
from whisper import standalone_windows as api
from whisper.preparation import prepare_3d, ExternalFlowRecipe
from whisper.evidence import verify_execution


def facts(**updates):
    return dict(status='completed',return_code=0,elapsed_seconds=1.,timed_out=False,
        root_exited=True,cleanup_verified=True,output_budget_exceeded=False,
        executable_unchanged=True)|updates


@pytest.fixture
def prepared(case3d,tmp_path,monkeypatch):
    package=tmp_path/'prepared'
    prepare_3d(case3d,ExternalFlowRecipe(walls=['body'],farfield=['outer'],iterations=15),package)
    monkeypatch.chdir(tmp_path)
    exe=str(tmp_path/'SU2_CFD.exe') if os.name=='nt' else r'C:\SU2\SU2_CFD.exe'
    Path(exe).write_bytes(b'fake trusted image, never executed')
    calls=[]
    class Owner:
        def __init__(self,image,digest,cwd,stdout_path,stderr_path,*,probe=False,timeout_seconds=300,pre_resume=None):
            calls.append(probe)
            if pre_resume:pre_resume()
            self.finished=True;self.termination=facts()
            self.stdout=b'SU2 v8.5.0 "Harrier", The Open-Source CFD Code\n' if probe else b'fake run'
            self.stderr=b''
            stdout_path.write_bytes(self.stdout);stderr_path.write_bytes(self.stderr)
            if not probe:
                (cwd/'history.csv').write_text('Inner_Iter,rms[Rho],rms[RhoU],rms[RhoV],rms[RhoW],rms[RhoE],CL,CD,CSF,CMx,CMy,CMz\n1,-2,-2,-2,-2,-2,.3,.02,.001,.002,.003,.004\n')
        def close(self):pass
        def cancel(self):self.termination=facts(status='cancelled',return_code=3)
    monkeypatch.setattr(api,'owner_api',lambda:Owner)
    monkeypatch.setattr('subprocess.Popen',lambda *a,**k:pytest.fail('No real process'))
    return package,exe,calls,Owner


def test_canonical_windows_uses_single_shared_owner_for_probe_and_run(prepared,tmp_path):
    package,exe,calls,_=prepared;out=tmp_path/'run'
    record=api.execute_prepared(package,out,executable=exe,timeout_seconds=60)
    assert calls==[True,False]
    assert record.status.value=='completed' and record.environment=={'OMP_NUM_THREADS':'1'}
    assert verify_execution(out)['passed']
    assert json.loads((out/'owner.json').read_bytes())['cleanup_verified'] is True
    import hashlib
    runtime=json.loads((out/'runtime.json').read_bytes())
    for channel in ('stdout','stderr'):
        assert hashlib.sha256((out/('probe-'+channel+'.log')).read_bytes()).hexdigest()==runtime['probe_'+channel+'_sha256']


def test_precancel_never_probes_or_stages(prepared,tmp_path):
    package,exe,calls,_=prepared;event=threading.Event();event.set()
    with pytest.raises(InterruptedError):api.execute_prepared(package,tmp_path/'run',executable=exe,cancel=event)
    assert not calls and not (tmp_path/'run').exists()


@pytest.mark.parametrize('exe',[None,'SU2_CFD',r'\\server\SU2_CFD.exe',r'C:\x\mpiexec.exe'])
def test_requires_explicit_local_direct_executable(prepared,tmp_path,exe):
    package,_,calls,_=prepared
    with pytest.raises(ValueError):api.execute_prepared(package,tmp_path/'run',executable=exe)
    assert calls==[]


def test_invalid_prepared_inputs_refuse_before_probe(prepared,tmp_path):
    package,exe,calls,_=prepared
    (package/'native/case.cfg').write_text('INCLUDE= external.cfg')
    with pytest.raises(ValueError):api.execute_prepared(package,tmp_path/'run',executable=exe)
    assert calls==[]


def test_dependency_failure_is_before_staging(prepared,tmp_path,monkeypatch):
    package,exe,calls,_=prepared
    def absent():raise RuntimeError('missing compatible owner')
    monkeypatch.setattr(api,'owner_api',absent)
    with pytest.raises(RuntimeError,match='compatible owner'):api.execute_prepared(package,tmp_path/'run',executable=exe)
    assert not calls and not (tmp_path/'run').exists()


def test_source_mutation_during_probe_refuses_resume(prepared,tmp_path,monkeypatch):
    package,exe,calls,Owner=prepared
    class Changed(Owner):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            if kwargs.get('probe'):(package/'native/case.cfg').write_text('changed')
    monkeypatch.setattr(api,'owner_api',lambda:Changed)
    with pytest.raises(ValueError,match='source changed'):api.execute_prepared(package,tmp_path/'run',executable=exe)
    assert not (tmp_path/'run/execution.json').exists()


def test_planning_never_probes_detected_executable(case3d,monkeypatch):
    from whisper.manifest import build_manifest
    monkeypatch.setattr('subprocess.run',lambda *a,**k:pytest.fail('Planning must not probe'))
    report=build_manifest(case3d)
    assert not report.ready and report.backend.version is None


@pytest.mark.skipif(os.name != 'nt', reason='Windows metadata path')
def test_windows_metadata_never_uses_uname_shell_fallback(case3d, monkeypatch):
    from whisper import manifest
    monkeypatch.setattr(manifest.platform, 'uname', lambda: pytest.fail('No uname fallback'))
    monkeypatch.setattr('subprocess.Popen', lambda *a, **k: pytest.fail('No metadata process'))
    report = manifest.build_manifest(case3d)
    assert report.environment.operating_system == 'Windows'
    assert report.environment.operating_system_release


def test_raw_windows_adapter_refuses_before_discovery(case3d,tmp_path,monkeypatch):
    from whisper.adapters import su2
    from types import SimpleNamespace
    monkeypatch.setattr(su2,'os',SimpleNamespace(name='nt'))
    monkeypatch.setattr(su2,'build_manifest',lambda *a,**k:pytest.fail('No raw discovery'))
    with pytest.raises(RuntimeError,match='whisper solve'):
        su2.execute_su2(case_path=case3d,native_case=tmp_path,config='arbitrary.cfg',output_directory=tmp_path/'run')


def test_incompatible_shared_package_is_actionable(monkeypatch):
    import oxcart_owned_process
    monkeypatch.setattr(oxcart_owned_process,'API_VERSION',99)
    with pytest.raises(RuntimeError,match=r'matching local wheel for oxcart-owned-process 0\.3\.1'):api.owner_api()


def test_missing_shared_package_is_actionable(monkeypatch):
    import builtins
    original=builtins.__import__
    def without_owner(name,*args,**kwargs):
        if name=='oxcart_owned_process':raise ImportError('not installed')
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',without_owner)
    with pytest.raises(RuntimeError,match='no solver was started'):api.owner_api()


def test_cancel_after_probe_prevents_solver_start(prepared,tmp_path,monkeypatch):
    package,exe,calls,Owner=prepared;event=threading.Event()
    class Canceled(Owner):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            if kwargs.get('probe'):event.set()
    monkeypatch.setattr(api,'owner_api',lambda:Canceled)
    with pytest.raises(InterruptedError):api.execute_prepared(package,tmp_path/'run',executable=exe,cancel=event)
    assert calls==[True] and not (tmp_path/'run').exists()


def test_service_windows_path_retains_existing_outcome(prepared,tmp_path,monkeypatch):
    from whisper import service
    from types import SimpleNamespace
    import os
    package,exe,calls,_=prepared
    monkeypatch.setattr(service,'os',SimpleNamespace(name='nt',fdopen=os.fdopen,replace=os.replace))
    outcome=service.solve_prepared(package,tmp_path/'run',executable=exe,timeout_seconds=60)
    assert calls==[True,False] and outcome.execution.status.value=='completed'
    assert outcome.summary.physical_validation=='not_assessed'
    assert outcome.result.status.value=='incomplete'


def test_cancel_waits_for_cleanup_fact(monkeypatch):
    event=threading.Event();event.set();events=[]
    class Pending:
        finished=False
        termination=facts(status='cancelled',return_code=3)
        def cancel(self):events.append('cancel')
        def close(self):events.append('closed')
    owner=Pending()
    def tick(_):events.append('wait');owner.finished=True
    monkeypatch.setattr(api.time,'sleep',tick)
    terminal=api._wait(owner,event)
    assert terminal['status']=='cancelled' and events==['cancel','wait','closed']


@pytest.mark.parametrize('linked',['source','output_parent'])
def test_windows_service_rejects_link_before_probe(prepared,tmp_path,monkeypatch,linked):
    from whisper import service
    from types import SimpleNamespace
    import os
    package,exe,calls,_=prepared
    link=tmp_path/'linked'
    try:link.symlink_to(package if linked=='source' else tmp_path,target_is_directory=True)
    except OSError:pytest.skip('Symlink creation unavailable; Windows junction acceptance covers platform')
    monkeypatch.setattr(service,'os',SimpleNamespace(name='nt',fdopen=os.fdopen,replace=os.replace))
    source=link if linked=='source' else package
    output=tmp_path/'run' if linked=='source' else link/'run'
    with pytest.raises(ValueError):service.solve_prepared(source,output,executable=exe)
    assert calls==[] and not (tmp_path/'run').exists()


def test_neverstarted_cancel_retains_facts_without_output_scan(prepared,tmp_path,monkeypatch):
    package,exe,calls,Owner=prepared
    class NeverStarted(Owner):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            if not kwargs.get('probe'):
                self.termination=facts(status='cancelled',root_exited=False,return_code=None)
    monkeypatch.setattr(api,'owner_api',lambda:NeverStarted)
    monkeypatch.setattr('whisper.bounded_run_evidence.capture_job_snapshot',lambda *a,**k:pytest.fail('Never-started output scan'))
    out=tmp_path/'run'
    with pytest.raises(RuntimeError,match='without output assessment'):api.execute_prepared(package,out,executable=exe)
    assert json.loads((out/'owner.json').read_bytes())['root_exited'] is False
    assert not (out/'execution.json').exists()


def test_cli_solve_missing_owner_reports_actionable_block(prepared,tmp_path,monkeypatch):
    from whisper import service
    from whisper.cli import app
    from typer.testing import CliRunner
    from types import SimpleNamespace
    package,exe,calls,_=prepared
    monkeypatch.setattr(service,'os',SimpleNamespace(name='nt'))
    def missing():raise RuntimeError('Install matching local ownership wheel; no solver started.')
    monkeypatch.setattr(api,'owner_api',missing)
    result=CliRunner().invoke(app,['solve',str(package),'--output',str(tmp_path/'run'),'--executable',exe])
    assert result.exit_code==2 and 'ownership wheel' in result.output
    assert calls==[] and not (tmp_path/'run').exists()


def test_interrupt_during_finished_poll_does_not_abandon_owner(monkeypatch):
    events=[]
    class Interrupted:
        count=0
        termination=facts(status='cancelled',return_code=3)
        @property
        def finished(self):
            self.count+=1
            if self.count==1:raise KeyboardInterrupt
            return self.count>=3
        def cancel(self):events.append('cancel')
        def close(self):events.append('close')
    monkeypatch.setattr(api.time,'sleep',lambda _:events.append('wait'))
    result=api._wait(Interrupted(),None)
    assert result['cleanup_verified'] and events==['cancel','wait','close']


@pytest.mark.parametrize('stage',['probe','solver'])
def test_sigint_inside_owner_constructor_defers_until_cleanup(prepared,tmp_path,monkeypatch,stage):
    import signal
    package,exe,calls,Owner=prepared;events=[];pending=[]
    previous=signal.getsignal(signal.SIGINT)
    class Interrupted(Owner):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            if kwargs.get('probe',False)==(stage=='probe'):
                self.finished=False;pending.append(self)
                signal.getsignal(signal.SIGINT)(signal.SIGINT,None)
                events.append('constructor_returned')
        def cancel(self):
            events.append('cancel');super().cancel()
        def close(self):events.append('close')
    monkeypatch.setattr(api,'owner_api',lambda:Interrupted)
    def tick(_):
        events.append('cleanup');pending[0].finished=True
    monkeypatch.setattr(api.time,'sleep',tick)
    if stage=='probe':
        with pytest.raises(ValueError):api.execute_prepared(package,tmp_path/'run',executable=exe)
        assert calls==[True] and not (tmp_path/'run').exists()
    else:
        record=api.execute_prepared(package,tmp_path/'run',executable=exe)
        assert record.status.value=='cancelled' and calls==[True,False]
    assert events[-3:]==['cancel','cleanup','close']
    assert signal.getsignal(signal.SIGINT) is previous


def test_manufactured_retained_fixture_preserves_assessment_coverage(case3d,tmp_path):
    from synthetic_su2_evidence import synthetic_run
    from whisper.su2_results import assess_su2_run
    out=tmp_path/'synthetic'
    package=tmp_path/'synthetic-prepared'
    prepare_3d(case3d,ExternalFlowRecipe(walls=['body'],farfield=['outer']),package)
    synthetic_run(package/'case.json',package/'native','case.cfg',out)
    assert verify_execution(out)['passed']
    assert assess_su2_run(out).status.value=='incomplete'
    (out/'native_case/history.csv').write_text('tampered')
    assert assess_su2_run(out).status.value=='failed'


def test_background_gui_execution_never_changes_signal_handler(monkeypatch,tmp_path):
    events=[]
    monkeypatch.setattr(api.signal,'signal',lambda *a:pytest.fail('GUI worker must not modify process signal handler'))
    monkeypatch.setattr(api,'_execute_prepared',lambda *a,**k:events.append(k['cancel'].is_set()))
    thread=threading.Thread(target=lambda:api.execute_prepared(tmp_path,tmp_path/'run',executable='unused'))
    thread.start();thread.join()
    assert events==[False]


def test_project_cli_missing_owner_refuses_before_job_creation(prepared,tmp_path,monkeypatch):
    from whisper import projects
    from whisper.cli import app
    from typer.testing import CliRunner
    from types import SimpleNamespace
    package,exe,calls,_=prepared
    project=tmp_path/'project'
    projects.create_project(package/'case.json',ExternalFlowRecipe(walls=['body'],farfield=['outer'],iterations=15),project)
    monkeypatch.setattr(projects,'os',SimpleNamespace(name='nt'))
    def missing():raise RuntimeError('Install matching local ownership wheel; no solver started.')
    monkeypatch.setattr(api,'owner_api',missing)
    result=CliRunner().invoke(app,['project','run',str(project),'--executable',exe])
    assert result.exit_code==2 and 'ownership wheel' in result.output
    assert not list((project/'jobs').iterdir()) and calls==[]


def test_distribution_source_and_runtime_versions_agree():
    import tomllib
    from whisper import __version__
    metadata=tomllib.loads((Path(__file__).parents[1]/'pyproject.toml').read_text())
    assert metadata['project']['version']==__version__=='0.17.0'
    assert metadata['project']['optional-dependencies']['windows-owned']==['oxcart-owned-process==0.3.1']

