"""No real solver/probe: trusted fake owner tests orchestration only."""
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import threading
import queue
import pytest
from test_legacy_capsule import MESH,config,facts
from whisper import legacy_owned_run as api
from whisper.legacy_capsule import inspect_capsule


def sha(raw):return hashlib.sha256(raw).hexdigest()

def diagnostics(threads):
    return (f"OPENMP DISPLAY ENVIRONMENT BEGIN\n  _OPENMP = '201511'\n  [host] OMP_DYNAMIC = 'FALSE'\n"
            f"  [host] OMP_NUM_THREADS = '{threads}'\n  [host] OMP_THREAD_LIMIT = '{threads}'\nOPENMP DISPLAY ENVIRONMENT END\n").encode()


@pytest.fixture
def saved(tmp_path,monkeypatch):
    source=tmp_path/'saved';source.mkdir();raw=config()
    (source/'case.cfg').write_bytes(raw);(source/'mesh.su2').write_bytes(MESH)
    (source/'case.json').write_text(json.dumps(dict(config_sha256=sha(raw),mesh={'sha256':sha(MESH)},boundaries={'wall':['aircraft'],'farfield':['outer'],'symmetry':[]})))
    monkeypatch.chdir(tmp_path)
    executable=str(tmp_path/'SU2_CFD.exe') if os.name=='nt' else r'C:\SU2\SU2_CFD.exe'
    Path(executable).write_bytes(b'fake image never executed')
    calls=[]
    class Owner:
        launches=[]
        def __init__(self,image,digest,cwd,stdout_path,stderr_path,*,probe=False,pre_resume=None,**kwargs):
            calls.append(probe);self.closed=False;self.cancelled=False
            self.launches.append(dict(probe=probe,**kwargs))
            if pre_resume:pre_resume()
            self.finished=True;self.termination=facts()
            self.stdout=b'SU2 v8.5.0 "Harrier", The Open-Source CFD Code\n-t,--threads INT Number of OpenMP threads per MPI rank.' if probe else b'fake execution'
            self.stderr=b'' if kwargs.get('threads',1)==1 else diagnostics(kwargs['threads'])
            stdout_path.write_bytes(self.stdout);stderr_path.write_bytes(self.stderr)
        def cancel(self):self.cancelled=True
        def close(self):self.closed=True
    monkeypatch.setattr(api,'owner_api',lambda:Owner)
    monkeypatch.setattr('subprocess.Popen',lambda *a,**k:pytest.fail('No real process'))
    return source,executable,calls,Owner


def execute(saved,tmp_path,**kw):
    source,exe,_,_=saved
    return api.execute_saved_case(source/'case.cfg',tmp_path/'capsule',executable=exe,confirmed_mesh_frame=True,**kw)


def test_owned_probe_then_run_preserves_inputs_and_separate_evidence(saved,tmp_path):
    source,_,calls,_=saved;before={p.name:p.read_bytes() for p in source.iterdir()}
    result=execute(saved,tmp_path)
    assert calls==[True,False] and result['execution']=='completed'
    assert before=={p.name:p.read_bytes() for p in source.iterdir()}
    report=inspect_capsule(tmp_path/'capsule',expected_receipt_sha256=result['receipt_sha256'])
    assert report['integrity']=='passed' and result['numerical']==result['physical']=='not_assessed'


@pytest.mark.parametrize('option',[{'execution_mode':'MPI'},{'threads':0},{'processes':2},{'campaign':True}])
def test_unsupported_refuses_before_probe(saved,tmp_path,option):
    with pytest.raises(ValueError):execute(saved,tmp_path,**option)
    assert not saved[2] and not (tmp_path/'capsule').exists()


def test_bad_config_before_probe(saved,tmp_path):
    source,_,calls,_=saved;raw=(source/'case.cfg').read_bytes()+b'INCLUDE=other.cfg\n'
    (source/'case.cfg').write_bytes(raw)
    record=json.loads((source/'case.json').read_bytes());record['config_sha256']=sha(raw)
    (source/'case.json').write_text(json.dumps(record))
    with pytest.raises(ValueError):execute(saved,tmp_path)
    assert not calls


def test_precancel_and_collision_no_probe(saved,tmp_path):
    cancel=threading.Event();cancel.set()
    with pytest.raises(InterruptedError):execute(saved,tmp_path,cancel=cancel)
    (tmp_path/'capsule').mkdir()
    progress = queue.SimpleQueue()
    with pytest.raises(FileExistsError):execute(saved,tmp_path,progress=progress)
    assert not saved[2] and progress.empty()


def test_retry_metadata_only_idempotent_and_conflict(saved,tmp_path):
    result=execute(saved,tmp_path);out=tmp_path/'capsule';before={p.relative_to(out).as_posix():p.read_bytes() for p in out.rglob('*') if p.is_file()}
    kwargs=dict(expected_admission_sha256=result['admission_sha256'],expected_runtime_sha256=result['runtime_sha256'],expected_terminal_sha256=sha((out/'terminal.json').read_bytes()))
    assert api.retry_capsule_finalization(out,**kwargs)==result
    assert saved[2]==[True,False] and before=={p.relative_to(out).as_posix():p.read_bytes() for p in out.rglob('*') if p.is_file()}
    with pytest.raises(ValueError):api.retry_capsule_finalization(out,**(kwargs|{'expected_terminal_sha256':'0'*64}))
    assert before=={p.relative_to(out).as_posix():p.read_bytes() for p in out.rglob('*') if p.is_file()}


def test_pending_write_failure_waits_cleanup_before_error(tmp_path,monkeypatch):
    class Owner:
        status=SimpleNamespace(state='unresolved')
        termination=facts();closed=False;cancelled=False
        @property
        def finished(self):return self.cancelled
        def cancel(self):self.cancelled=True
        def close(self):assert self.finished;self.closed=True
    owner=Owner();original=api._once
    def failing(path,raw):
        if path.name=='ownership-pending.json':raise OSError('disk full')
        original(path,raw)
    monkeypatch.setattr(api,'_once',failing)
    with pytest.raises(RuntimeError,match='cleanup completed'):api._wait(owner,None,tmp_path)
    assert owner.cancelled and owner.closed and (tmp_path/'terminal.json').exists()


def test_terminal_write_failure_still_closes_owner(tmp_path,monkeypatch):
    owner=SimpleNamespace(finished=True,termination=facts(),closed=False)
    owner.close=lambda:setattr(owner,'closed',True)
    monkeypatch.setattr(api,'_once',lambda *a:(_ for _ in ()).throw(OSError('disk full')))
    with pytest.raises(OSError):api._wait(owner,None,tmp_path)
    assert owner.closed


def test_task_busy_until_work_releases():
    entered=threading.Event();release=threading.Event();events=queue.Queue()
    def work(cancel):entered.set();release.wait(2);return {'execution':'cancelled'}
    task=api.CapsuleTask(work,events);task.start();assert entered.wait(1)
    task.cancel();assert task.poll() is None and task.cancel_event.is_set()
    release.set();task.thread.join(2)
    assert task.poll()==0 and events.get_nowait()==('capsule_done',task)


@pytest.mark.parametrize('openmp',[False,True])
@pytest.mark.parametrize('kind',['transfer','saved3d'])
@pytest.mark.parametrize('mpi_count',['1','2','16',''])
def test_windows_ui_dispatch_owned_no_legacy_fallback(saved,tmp_path,monkeypatch,kind,mpi_count,openmp):
    from unittest.mock import Mock
    from whisper.workbench import cfd_transfer_ui as ui
    from whisper.workbench.cfd_run3d_ui import Run3dFrame
    source,executable,_,_=saved
    values=lambda value:SimpleNamespace(get=lambda:value)
    host=SimpleNamespace(run_process=None,_optimization_running=lambda:False,
        run_su2_executable=values(executable),run_execution_mode=values('serial'),run_processes=values(mpi_count),
        run_openmp_enabled=values(openmp),run_threads=values('8'))
    frame=object.__new__(Run3dFrame) if kind=='saved3d' else object.__new__(ui.TransferFrame)
    frame.host=host;frame.process=None;frame.config_path=source/'case.cfg';frame.manifest_name='case.json'
    frame.winfo_exists=lambda:True;frame.events=queue.Queue();frame.message=Mock();frame.console=Mock()
    frame.message.get=lambda:frame.message.set.call_args.args[0]
    frame.after=Mock();frame._error=Mock()
    if kind=='saved3d':
        frame.tabs=Mock();frame.console_tab=Mock();frame.display_tabs=Mock();frame.live_tab=Mock();frame.configuration_tab=Mock()
    monkeypatch.setattr(ui,'os',SimpleNamespace(name='nt'))
    monkeypatch.setattr(ui.messagebox,'askyesno',lambda *a,**k:True)
    monkeypatch.setattr(ui.simpledialog,'askinteger',lambda *a,**k:30)
    monkeypatch.setattr(ui.filedialog,'asksaveasfilename',lambda *a,**k:str(tmp_path/'capsule'))
    monkeypatch.setattr(ui,'AccuracyRun',lambda *a,**k:pytest.fail('No legacy accuracy controller'))
    original_task=api.CapsuleTask
    closures=[]
    class InspectedTask(original_task):
        def __init__(self,work,events):
            import tkinter as tk
            assert 'self' not in work.__code__.co_freevars
            assert not any(isinstance(cell.cell_contents,(tk.Misc,tk.Variable)) for cell in (work.__closure__ or ()))
            closures.append(work.__code__.co_freevars)
            super().__init__(work,events)
    monkeypatch.setattr(api,'CapsuleTask',InspectedTask)
    frame.run_case();task=frame.process
    assert isinstance(task,api.CapsuleTask) and host.run_process is task
    frame.run_case();assert frame._error.called  # repeated click cannot launch twice
    # Antivirus and file synchronization can delay both on-disk operations.
    task.thread.join(30)
    assert task.done.is_set() and task.error is None
    frame.poll();assert frame.process is None and host.run_process is None
    assert frame._capsule_directory==tmp_path/'capsule'
    assert saved[3].launches[-1].get('threads',1)==(8 if openmp else 1)
    assert json.loads((tmp_path/'capsule/admission.json').read_bytes())['context']['threads']==(8 if openmp else 1)
    frame.view_results();review=frame.process
    review.thread.join(30)
    assert review.done.is_set() and review.error is None
    frame.poll()
    assert 'Read-only' in frame.message.set.call_args.args[0] and saved[2]==[True,False]
    assert len(closures)==2  # execution and read-only review carry no Tk instance
    if kind=='saved3d':
        frame.tabs.select.assert_called_with(frame.console_tab)
        frame.display_tabs.select.assert_called_with(frame.configuration_tab)
    else:
        assert not hasattr(frame,'tabs') and not hasattr(frame,'display_tabs')


def test_windows_manual_refusal_before_source_save_and_cancel_uses_owner(monkeypatch):
    from unittest.mock import Mock
    from whisper.workbench import cfd_ui,cfd_transfer_ui
    monkeypatch.setattr(cfd_ui,'os',SimpleNamespace(name='nt'))
    notice=Mock();monkeypatch.setattr(cfd_ui.messagebox,'showinfo',notice)
    host=SimpleNamespace(_save_run_config=Mock(side_effect=AssertionError('Source save reached')))
    cfd_ui.CfdUI._start_su2_run(host)
    assert notice.called and not host._save_run_config.called
    release=threading.Event();events=queue.Queue()
    task=api.CapsuleTask(lambda cancel:release.wait(2),events);task.start()
    host.run_process=task;host.status=Mock()
    monkeypatch.setattr('whisper.workbench.cfd_study_run.stop_process_tree',lambda *a:pytest.fail('No PID/taskkill path'))
    cfd_ui.CfdUI._cancel_su2_run(host)
    cfd_transfer_ui._stop_solver(task)
    assert task.cancel_event.is_set() and task.poll() is None
    release.set();task.thread.join(3)


@pytest.mark.parametrize('mode,openmp,threads',[('MPI',False,'8'),('serial',True,'257')])
def test_windows_ui_refuses_parallel_without_source_write_or_dialog(saved,monkeypatch,mode,openmp,threads):
    from unittest.mock import Mock
    from whisper.workbench import cfd_transfer_ui as ui
    source,executable,calls,_=saved;before={p.name:p.read_bytes() for p in source.iterdir()}
    value=lambda v:SimpleNamespace(get=lambda:v)
    host=SimpleNamespace(run_process=None,_optimization_running=lambda:False,run_su2_executable=value(executable),
        run_execution_mode=value(mode),run_processes=value('2'),run_openmp_enabled=value(openmp),run_threads=value(threads))
    frame=SimpleNamespace(host=host,process=None,config_path=source/'case.cfg',_error=Mock())
    monkeypatch.setattr(ui.messagebox,'askyesno',lambda *a,**k:pytest.fail('Unsupported mode reached confirmation'))
    ui.TransferFrame._run_owned_case(frame)
    assert frame._error.called and not calls and before=={p.name:p.read_bytes() for p in source.iterdir()}
    assert ('MPI is not supported' if mode == 'MPI' else 'OpenMP threads must be') in str(frame._error.call_args.args[0])


def test_ui_task_start_failure_clears_only_neverstarted(monkeypatch):
    from unittest.mock import Mock
    from whisper.workbench.cfd_transfer_ui import TransferFrame
    frame=SimpleNamespace(process=None,host=SimpleNamespace(run_process=None),after=Mock(),poll=Mock())
    task=api.CapsuleTask(lambda cancel:None,queue.Queue())
    monkeypatch.setattr(task.thread,'start',lambda:(_ for _ in ()).throw(RuntimeError('start failed')))
    with pytest.raises(RuntimeError):TransferFrame._start_capsule_task(frame,task)
    assert frame.process is None and frame.host.run_process is None


def test_ui_after_failure_cancels_but_retains_started_owner():
    from unittest.mock import Mock
    from whisper.workbench.cfd_transfer_ui import TransferFrame
    import tkinter as tk
    release=threading.Event()
    frame=SimpleNamespace(process=None,host=SimpleNamespace(run_process=None),after=Mock(side_effect=tk.TclError('destroyed')),poll=Mock())
    task=api.CapsuleTask(lambda cancel:release.wait(2),queue.Queue())
    with pytest.raises(RuntimeError,match='cancellation requested'):TransferFrame._start_capsule_task(frame,task)
    assert frame.process is task and frame.host.run_process is task and task.cancel_event.is_set()
    assert task.poll() is None
    release.set();task.thread.join(3)


def test_retry_after_receipt_write_failure_never_executes_again(saved,tmp_path,monkeypatch):
    original=api._once
    def fail_receipt(path,raw):
        if path.name=='receipt.json':raise OSError('simulated interrupted publication')
        return original(path,raw)
    monkeypatch.setattr(api,'_once',fail_receipt)
    with pytest.raises(OSError):execute(saved,tmp_path)
    assert (tmp_path/'capsule/terminal.json').exists() and saved[2]==[True,False]
    monkeypatch.setattr(api,'_once',original)
    result=api.retry_saved_capsule(tmp_path/'capsule')
    assert result['execution']=='completed' and saved[2]==[True,False]


def test_source_mutation_before_owned_resume_refuses(saved,tmp_path,monkeypatch):
    source,_,calls,Owner=saved
    class MutatingOwner(Owner):
        def __init__(self,*args,**kwargs):
            if not kwargs.get('probe',False):
                (source/'case.cfg').write_bytes(b'changed')
            super().__init__(*args,**kwargs)
    monkeypatch.setattr(api,'owner_api',lambda:MutatingOwner)
    with pytest.raises(ValueError,match='source changed'):execute(saved,tmp_path)
    assert not (tmp_path/'capsule/receipt.json').exists()


def test_probe_cancel_does_not_launch_solver(saved,tmp_path,monkeypatch):
    _,_,calls,Owner=saved;cancel=threading.Event()
    class CancelingOwner(Owner):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            if kwargs.get('probe',False):cancel.set()
    monkeypatch.setattr(api,'owner_api',lambda:CancelingOwner)
    with pytest.raises(InterruptedError):execute(saved,tmp_path,cancel=cancel)
    assert calls==[True] and not (tmp_path/'capsule').exists()


def test_confirmed_source_pin_change_refuses_before_probe(saved,tmp_path):
    source,_,calls,_=saved
    _,_,_,pins=api.read_saved_case(source/'case.cfg','case.json')
    raw=(source/'case.cfg').read_bytes()+b'% edited after confirmation\n';(source/'case.cfg').write_bytes(raw)
    audit=json.loads((source/'case.json').read_bytes());audit['config_sha256']=sha(raw)
    (source/'case.json').write_text(json.dumps(audit))
    with pytest.raises(ValueError,match='since confirmation'):
        execute(saved,tmp_path,expected_source_pins={str(p):pin for p,pin in pins.items()})
    assert not calls and not (tmp_path/'capsule').exists()


def test_metadata_retry_conflicting_receipt_preserves_all_bytes(saved,tmp_path):
    execute(saved,tmp_path);out=tmp_path/'capsule'
    (out/'receipt.json').write_bytes(b'conflict')
    before={p.relative_to(out).as_posix():p.read_bytes() for p in out.rglob('*') if p.is_file()}
    with pytest.raises(ValueError):api.retry_saved_capsule(out)
    assert before=={p.relative_to(out).as_posix():p.read_bytes() for p in out.rglob('*') if p.is_file()}


def test_runtime_missing_dependency_never_probes_or_stages(saved,tmp_path,monkeypatch):
    monkeypatch.setattr(api,'owner_api',lambda:(_ for _ in ()).throw(RuntimeError('matching ownership package required')))
    with pytest.raises(RuntimeError):execute(saved,tmp_path)
    assert not saved[2] and not (tmp_path/'capsule').exists()


def test_source_symlink_refuses_before_probe(saved,tmp_path):
    source,exe,calls,_=saved;link=tmp_path/'linked'
    try:link.symlink_to(source,target_is_directory=True)
    except OSError:pytest.skip('Symlink creation unavailable')
    with pytest.raises(ValueError):api.execute_saved_case(link/'case.cfg',tmp_path/'capsule',executable=exe,confirmed_mesh_frame=True)
    assert not calls


def test_neverstarted_terminal_is_metadata_only_no_output_scan(saved,tmp_path,monkeypatch):
    from whisper import legacy_capsule
    _,_,_,Owner=saved
    class BlockedOwner(Owner):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            if not kwargs.get('probe',False):
                self.termination=facts(status='blocked',return_code=None,root_exited=False)
    monkeypatch.setattr(api,'owner_api',lambda:BlockedOwner)
    monkeypatch.setattr('whisper.bounded_run_evidence.capture_job_snapshot',lambda *a,**k:pytest.fail('No neverstarted output scan'))
    result=execute(saved,tmp_path)
    assert result['execution']=='blocked'
    report=legacy_capsule.inspect_capsule(tmp_path/'capsule')
    assert report['evidence_scope']=='metadata_only'

