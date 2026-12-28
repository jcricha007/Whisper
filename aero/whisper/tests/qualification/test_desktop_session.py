"""Headless client/service parity tests. Manufactured evidence, never CFD."""
import json
import queue
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from whisper.qualification.capture import capture_benchmark
from whisper.qualification.cli import app
from whisper.qualification.desktop import BenchmarkSession, compare_or_study
from whisper.workbench.qualification_ui import QualificationFrame


def plan(tmp_path,sources,exported):
    capture_benchmark('tmr-flatplate-sa',tmp_path/'benchmark',sources=sources)
    source=exported()
    request=tmp_path/'plan.json'
    request.write_text(json.dumps({'benchmark':'tmr-flatplate-sa','benchmark_capture':'benchmark',
        'cases':[{'name':'baseline','run_request':source.relative_to(tmp_path).as_posix()}]}))
    return request,source


def test_session_import_create_advance_inspect_matches_cli(tmp_path,sources,exported):
    request,_=plan(tmp_path,sources,exported);session=BenchmarkSession()
    assert session.create('import',request,tmp_path/'campaign')['status']=='pending'
    result=session.advance();assert result['status']=='complete'
    cli=CliRunner().invoke(app,['campaign-status',str(tmp_path/'campaign')])
    assert cli.exit_code==0 and json.loads(cli.output)==result
    assert session.advance()==result
    # New desktop session reopens disk state, not a cached result.
    other=BenchmarkSession();assert other.open('import',tmp_path/'campaign')==result
    (tmp_path/'campaign/runs/baseline/attempt-001/review.json').write_text('{}')
    with pytest.raises(ValueError):other.inspect()


def test_failed_open_preserves_selection_and_cancel_blocks_advance(tmp_path,sources,exported):
    request,_=plan(tmp_path,sources,exported);session=BenchmarkSession()
    session.create('import',request,tmp_path/'campaign')
    with pytest.raises((ValueError,OSError)):session.open('execution',tmp_path/'missing')
    assert session.campaign_path==tmp_path/'campaign' and session.campaign_kind=='import'
    assert session.cancel_pending()['status']=='cancelled'
    with pytest.raises(ValueError,match='cancelled'):session.advance()


def test_review_failure_explicit_retry_retains_attempt(tmp_path,sources,exported):
    request,source=plan(tmp_path,sources,exported);data=json.loads(source.read_text())
    execution=source.parent/data['files']['execution'];record=json.loads(execution.read_text())
    record['exit_code']=9;execution.write_text(json.dumps(record))
    session=BenchmarkSession();session.create('import',request,tmp_path/'campaign')
    assert session.advance()['status']=='failed'
    record['exit_code']=0;execution.write_text(json.dumps(record))
    assert session.retry('baseline')['status']=='pending'
    assert session.advance()['cases'][0]['attempts']==2
    assert (tmp_path/'campaign/runs/baseline/attempt-001/capture/receipt.json').exists()


def test_execution_dispatch_preserves_cancel_and_explicit_executable(monkeypatch,tmp_path):
    from whisper import execution_campaign as service
    seen=[]
    monkeypatch.setattr(service,'execution_campaign_status',lambda root:{'status':'pending'})
    monkeypatch.setattr(service,'advance_execution_campaign',lambda root,**kw:seen.append((root,kw)) or {'status':'pending'})
    session=BenchmarkSession();session.open('execution',tmp_path)
    cancel=threading.Event();session.advance(cancel=cancel,executable='explicit-su2')
    assert seen==[(tmp_path,{'cancel':cancel,'executable':'explicit-su2'})]


def test_comparison_actions_call_shared_services(monkeypatch,tmp_path):
    from whisper.qualification import reference_compare,comparison,campaign_study
    for kind,module,name in [('reference',reference_compare,'compare_reference'),
            ('campaign',comparison,'compare_campaign'),('three-grid',campaign_study,'run_campaign_study')]:
        seen=[]
        monkeypatch.setattr(module,name,lambda request,output:seen.append((request,output)) or {'passed':False})
        assert compare_or_study(kind,tmp_path/'request.json',tmp_path/'output')=={'passed':False}
        assert seen==[(tmp_path/'request.json',tmp_path/'output')]
    with pytest.raises(ValueError):compare_or_study('arbitrary',tmp_path,tmp_path)


class Text:
    def __init__(self):self.value=''
    def set(self,value):self.value=value
    def delete(self,*args):self.value=''
    def insert(self,where,value):self.value+=value


class Details(Text):
    visible = False

    @property
    def frame(self):
        return self

    def winfo_manager(self):
        return 'pack' if self.visible else ''

    def toggle(self):
        self.visible = not self.visible


def frame_stub():
    stop_states = []
    details = Details()
    return SimpleNamespace(running=False,closed=False,cancel=threading.Event(),events=queue.Queue(),
        task_id=0,on_success=None,message=Text(),details=details,after=lambda *args:'timer',poll=lambda:None,
        toggle_details=details.toggle,stop_button=SimpleNamespace(state=stop_states.append),stop_states=stop_states)


def test_worker_double_click_close_and_stale_event_headless():
    frame=frame_stub();release=threading.Event();calls=[]
    def work():calls.append(1);release.wait(2);return {'status':'pending'}
    QualificationFrame.task(frame,work)
    QualificationFrame.task(frame,work)
    assert calls==[1]
    assert frame.stop_states == [['!disabled']] and not frame.details.visible
    frame.events.put((0,'done',{'stale':True}))
    QualificationFrame.poll(frame)
    assert frame.running and not frame.details.value
    release.set();frame.worker.join(2);QualificationFrame.poll(frame)
    assert not frame.running and json.loads(frame.details.value)=={'status':'pending'}
    assert frame.stop_states == [['!disabled'], ['disabled']] and frame.details.visible
    frame.closed=True
    assert QualificationFrame.task(frame,work) is None
    assert calls==[1]


def test_selection_callback_only_runs_after_success_headless():
    frame=frame_stub();selected=[]
    def failure():raise ValueError('invalid artifact')
    QualificationFrame.task(frame,failure,lambda result:selected.append(result))
    frame.worker.join(2);QualificationFrame.poll(frame)
    assert selected==[] and 'invalid artifact' in frame.message.value
    assert frame.details.visible and frame.stop_states[-1] == ['disabled']
    QualificationFrame.task(frame,lambda:{'status':'ready'},lambda result:selected.append(result))
    frame.worker.join(2);QualificationFrame.poll(frame)
    assert selected==[{'status':'ready'}]
    assert frame.details.visible and frame.stop_states[-1] == ['disabled']


def test_workspace_open_and_new_do_not_prompt_while_busy(monkeypatch):
    frame=frame_stub();frame.running=True
    def unexpected(**kw):raise AssertionError('busy UI opened dialog')
    monkeypatch.setattr('tkinter.filedialog.askdirectory',unexpected)
    frame.output=unexpected
    QualificationFrame.new_workspace(frame);QualificationFrame.open_workspace(frame)


def test_close_signals_cancellation_and_ignores_late_worker_event():
    frame=frame_stub();frame.timer='timer';cancelled=[]
    frame.after_cancel=lambda timer:cancelled.append(timer)
    details = frame.details
    QualificationFrame.task(frame,frame.cancel.wait)
    QualificationFrame.destroyed(frame,SimpleNamespace(widget=frame))
    frame.worker.join(2)
    assert frame.closed and frame.cancel.is_set() and not frame.worker.is_alive()
    assert cancelled==['timer']
    QualificationFrame.poll(frame)
    assert details.value==''


def test_active_stop_does_not_cancel_unrelated_processes():
    frame=frame_stub();frame.running=True
    QualificationFrame.stop_active(frame)
    assert frame.cancel.is_set() and 'Stop requested' in frame.message.value


def test_cancel_pending_while_busy_does_not_pretend_to_cancel_campaign():
    frame=frame_stub();frame.running=True
    QualificationFrame.cancel_campaign(frame)
    assert not frame.cancel.is_set()
    assert 'after the task finishes' in frame.message.value


def test_lock_wait_cancels_promptly_without_entering_owner_section(tmp_path):
    from whisper.execution_campaign import _campaign_lock
    cancel=threading.Event();errors=[];entered=threading.Event()
    def waiter():
        try:
            with _campaign_lock(tmp_path,cancel=cancel):entered.set()
        except Exception as exc:errors.append(exc)
    with _campaign_lock(tmp_path):
        worker=threading.Thread(target=waiter);worker.start()
        cancel.set();worker.join(1)
        assert not worker.is_alive() and not entered.is_set()
        assert errors and 'cancelled' in str(errors[0])
    # Cancelled waiter never released the actual owner's lock or poisoned reuse.
    with _campaign_lock(tmp_path):pass


def test_lock_wait_is_bounded_without_cancel(tmp_path):
    from whisper.execution_campaign import _campaign_lock
    with _campaign_lock(tmp_path):
        with pytest.raises(TimeoutError,match='lifecycle owner'):
            with _campaign_lock(tmp_path,timeout_seconds=.01):pass


def test_shared_execution_lock_rejects_symlink_before_write(tmp_path):
    from whisper.execution_campaign import _campaign_lock
    target=tmp_path/'user-data';target.write_text('user data')
    root=tmp_path/'campaign';root.mkdir()
    try:(root/'.lifecycle.lock').symlink_to(target)
    except OSError:pytest.skip('Symlink creation unavailable.')
    with pytest.raises(ValueError,match='Symlink'):
        with _campaign_lock(root):pass
    assert target.read_text()=='user data'


def test_shared_execution_lock_rejects_hardlink_before_write(tmp_path):
    from whisper.execution_campaign import _campaign_lock
    target=tmp_path/'user-data';target.write_text('user data')
    root=tmp_path/'campaign';root.mkdir()
    try:(root/'.lifecycle.lock').hardlink_to(target)
    except OSError:pytest.skip('Hardlink creation unavailable.')
    with pytest.raises(ValueError,match='non-linked'):
        with _campaign_lock(root):pass
    assert target.read_text()=='user data'


def test_windows_lock_does_not_write_before_acquisition(tmp_path,monkeypatch):
    """Simulated msvcrt ordering, not a Windows kernel integration test."""
    import sys
    from whisper import execution_campaign as service
    calls=[]
    def locking(fd,mode,count):
        if mode==1:
            # The first two probes simulate a different Windows byte-range owner.
            assert (tmp_path/'.lifecycle.lock').read_bytes()==b''
            calls.append('probe')
            if len(calls)<3:raise OSError(13,'locked')
        else:
            calls.append('unlock')
            assert (tmp_path/'.lifecycle.lock').read_bytes()==b'0'
    monkeypatch.setitem(sys.modules,'msvcrt',SimpleNamespace(LK_NBLCK=1,LK_UNLCK=2,locking=locking))
    monkeypatch.setattr(service.time,'sleep',lambda seconds:None)
    with service._campaign_lock(tmp_path):
        assert calls==['probe','probe','probe']
    assert calls[-1]=='unlock'


def test_worker_does_not_own_frame_or_selection_callback():
    """A late worker must never be the last owner of Tk state."""
    import gc
    import weakref
    from functools import partial

    class Frame:
        pass

    frame = Frame()
    frame.__dict__.update(vars(frame_stub()))
    frame.timer = 'timer'
    frame.after_cancel = lambda timer: None
    release = threading.Event()
    events = frame.events
    # This callback deliberately owns the frame: only the UI may retain it.
    callback = partial(setattr, frame, 'selection')
    QualificationFrame.task(frame, release.wait, callback)
    worker = frame.worker
    frame_ref = weakref.ref(frame)
    QualificationFrame.destroyed(frame, SimpleNamespace(widget=frame))
    del callback, frame
    gc.collect()
    try:
        assert frame_ref() is None
    finally:
        release.set()
        worker.join(2)
    assert not worker.is_alive()
    completion = events.get_nowait()
    assert completion == (1, 'done', True)


def test_close_releases_owned_tk_variables_on_ui_thread():
    released = []
    owner = threading.get_ident()

    class VariableSentinel:
        def __init__(self, name):
            self.name = name
        def __del__(self):
            released.append((self.name, threading.get_ident()))

    frame = frame_stub()
    frame.timer = 'timer'
    frame.after_cancel = lambda timer: None
    names = ('benchmark', 'campaign_mode', 'campaign_label', 'message',
             'wedge_label', 'wedge_executable', 'wedge_threads', 'wedge_timeout')
    for name in names:
        setattr(frame, name, VariableSentinel(name))
    QualificationFrame.destroyed(frame, SimpleNamespace(widget=frame))
    assert sorted(released) == sorted((name, owner) for name in names)
    QualificationFrame.destroyed(frame, SimpleNamespace(widget=frame))
    assert len(released) == len(names)


def test_close_breaks_owned_widget_cycles_without_worker_gc():
    """Model ScrolledText's wrapper/master cycle, not just StringVar lifetime."""
    import weakref

    class Frame:
        pass

    owner = threading.get_ident()
    finalized = []

    class OwnedChild:
        def __init__(self, master, name):
            self.master = master
            self.name = name
        def __del__(self):
            finalized.append((self.name, threading.get_ident()))

    frame = Frame()
    frame.__dict__.update(vars(frame_stub()))
    frame.timer = 'timer'
    frame.after_cancel = lambda timer: None
    release = threading.Event()
    QualificationFrame.task(frame, release.wait)
    worker = frame.worker
    # An owned widget links back through master, exactly as ScrolledText's
    # wrapper does. A host may likewise refer to this view.
    frame.details = OwnedChild(frame, 'details')
    frame.host = OwnedChild(frame, 'host')
    frame_ref = weakref.ref(frame)
    QualificationFrame.destroyed(frame, SimpleNamespace(widget=frame))
    del frame
    try:
        # No gc.collect here: relying on later GC is the Windows crash bug.
        assert frame_ref() is None
        assert sorted(finalized) == [('details', owner), ('host', owner)]
    finally:
        release.set()
        worker.join(2)
    assert not worker.is_alive()
