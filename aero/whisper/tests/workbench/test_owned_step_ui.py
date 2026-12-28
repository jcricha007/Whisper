"""Actual Tk controls with a fake owned worker; no geometry import."""
import gc,threading,time
from pathlib import Path
import pytest
from test_cfd_study_setup import root,ui
from test_owned_step import owned
from whisper import owned_step as api


@pytest.fixture(autouse=True)
def retired_tk_cycles():
    assert threading.current_thread() is threading.main_thread()
    gc.collect();yield;gc.collect()


@pytest.fixture
def panel(root,ui,owned,tmp_path,monkeypatch):
    ui.dimension.set('3D');ui._refresh_tabs();frame=ui.mesh3d_frame
    frame.source.set(str(owned[0]));errors=[]
    # Exercise completed owned work within its explicit admission limits.
    for key,value in {'max_nodes':500000,'max_cells':1000000,'max_seconds':3600}.items():
        frame.settings[key].set(str(value))
    monkeypatch.setattr(frame,'_error',lambda error:errors.append(str(error)))
    monkeypatch.setattr('whisper.workbench.cfd_mesh3d_ui.filedialog.askdirectory',lambda **kw:str(tmp_path))
    tasks=[]
    start=api.StepTask.start
    def tracked(task):tasks.append(task);start(task)
    monkeypatch.setattr(api.StepTask,'start',tracked)
    yield frame,errors
    for task in tasks:task.cancel()
    deadline=time.monotonic()+5
    while any(t.thread.is_alive() for t in tasks) and time.monotonic()<deadline:
        root.update();time.sleep(.01)
    for task in tasks:
        task.thread.join(timeout=0);assert not task.thread.is_alive()


def drain(root,frame):
    deadline=time.monotonic()+5
    while frame.process is not None and time.monotonic()<deadline:
        root.update();time.sleep(.01)
    assert frame.process is None


@pytest.mark.parametrize('operation',['mesh3d','measure_step'])
def test_owned_controls_result_keeps_prior_run(root,ui,panel,operation):
    frame,errors=panel;ui.run3d_frame.mesh.set('previous.su2')
    frame._start_owned_step(operation);drain(root,frame)
    assert not errors and ui.run3d_frame.mesh.get()=='previous.su2'
    assert str(frame.bar['mode']) == 'determinate'
    assert float(frame.bar['value']) == 100, frame.message.get()
    assert (frame.directory/'mesh_receipt.json').is_file()
    if operation=='measure_step':assert 'No mesh settings changed' in frame.message.get()
    else:assert frame.latest_result['owned_step'] and frame.latest_result['eligible_for_run']


def test_modal_source_drift_no_worker(panel,owned,monkeypatch):
    frame,errors=panel
    def choose(**kw):owned[0].write_bytes(owned[0].read_bytes()+b'\n');return str(owned[0].parent)
    monkeypatch.setattr('whisper.workbench.cfd_mesh3d_ui.filedialog.askdirectory',choose)
    frame._start_owned_step('measure_step')
    assert errors and 'changed' in errors[0] and frame.process is None and not owned[1]


def test_cancelled_folder_no_draft(panel,owned,monkeypatch):
    frame,errors=panel
    monkeypatch.setattr('whisper.workbench.cfd_mesh3d_ui.filedialog.askdirectory',lambda **kw:'')
    frame._start_owned_step('mesh3d')
    assert not errors and frame.process is None and not owned[1]


def test_thread_start_failure_releases_busy(panel,monkeypatch):
    frame,errors=panel
    monkeypatch.setattr(api.StepTask,'start',lambda task:(_ for _ in ()).throw(RuntimeError('start failed')))
    frame._start_owned_step('measure_step')
    assert errors and frame.process is None and frame.host.run_process is None
    assert frame.drafts._leases==0


def test_cancel_waits_for_exact_worker(root,panel,monkeypatch):
    frame,errors=panel;entered=threading.Event();release=threading.Event()
    def work(*args,cancel,**kwargs):
        entered.set();release.wait(4)
        raise InterruptedError('synthetic cancelled')
    monkeypatch.setattr(api,'execute_step',work)
    frame._start_owned_step('measure_step');assert entered.wait(1)
    task=frame.process;frame.cancel()
    assert frame.process is task and frame.host.run_process is task and task.cancel_event.is_set()
    release.set();drain(root,frame)
    assert frame.host.run_process is None and not errors


def test_owned_mesh_reports_live_stages_and_failure_never_completes(root,panel,monkeypatch):
    from tkinter import ttk
    frame,errors=panel;entered=threading.Event();release=threading.Event()
    def work(source,directory,**kwargs):
        output=directory/'outputs';output.mkdir(parents=True)
        (output/'events.jsonl').write_text('{"stage":"Generating tetrahedral fluid volume","seconds":1}\n')
        kwargs['on_progress'](dict(stdout='Info : [ 50%] Meshing volume 1\n',stderr='',stdout_bytes=40,stderr_bytes=0))
        entered.set();release.wait(4);raise ValueError('synthetic mesher failure')
    monkeypatch.setattr(api,'execute_step',work)
    frame._start_owned_step('mesh3d');assert entered.wait(1)
    try:
        deadline=time.monotonic()+3
        while float(frame.bar['value'])<70 and time.monotonic()<deadline:
            root.update();time.sleep(.01)
        assert float(frame.bar['value'])==72.5
        assert 'Estimated progress' in frame.bar.caption.get()
        assert ttk.Style(frame).lookup(frame.bar['style'],'background')=='#28a745'
    finally:release.set()
    drain(root,frame)
    assert float(frame.bar['value'])<100 and 'failure' in frame.message.get()


def test_after_failure_cancels_but_retains_owner(panel,monkeypatch):
    frame,errors=panel;release=threading.Event()
    def work(*args,cancel,**kwargs):
        while not cancel.is_set():time.sleep(.01)
        release.wait(4);raise InterruptedError('cancelled')
    monkeypatch.setattr(api,'execute_step',work)
    monkeypatch.setattr(frame,'after',lambda *a,**kw:(_ for _ in ()).throw(RuntimeError('schedule failed')))
    frame._start_owned_step('measure_step');task=frame.process
    try:
        assert errors and task is not None and frame.host.run_process is task and task.cancel_event.is_set()
    finally:release.set()


def test_worker_closure_does_not_capture_tk(root,panel,monkeypatch):
    frame,errors=panel;original=api.StepTask
    class Checked(original):
        def __init__(self,work,**kwargs):
            values=[cell.cell_contents for cell in (work.__closure__ or ())]
            assert all(value is not frame and value is not frame.host and value is not root for value in values)
            super().__init__(work,**kwargs)
    monkeypatch.setattr(api,'StepTask',Checked)
    frame._start_owned_step('measure_step');drain(root,frame);assert not errors


@pytest.mark.parametrize('broken',['append','after','message'])
def test_live_poll_delivery_failure_cancels_without_releasing_owner(root,panel,monkeypatch,broken):
    frame,errors=panel;entered=threading.Event();release=threading.Event()
    def work(*args,cancel,on_progress,**kwargs):
        on_progress(dict(stdout='diagnostic',stderr='',stdout_bytes=10,stderr_bytes=0))
        entered.set();release.wait(4);raise InterruptedError('cancelled')
    monkeypatch.setattr(api,'execute_step',work)
    frame._start_owned_step('measure_step');assert entered.wait(1)
    task=frame.process
    if frame.timer is not None:frame.after_cancel(frame.timer);frame.timer=None
    def fail(*a,**k):raise RuntimeError('delivery lost')
    try:
        if broken=='message':monkeypatch.setattr(frame.message,'set',fail)
        else:monkeypatch.setattr(frame,broken,fail)
        frame._poll_owned_step()
        assert task.cancel_event.is_set() and frame.process is task and frame.host.run_process is task
        assert not task.done.is_set()
    finally:release.set()


@pytest.mark.parametrize('execution,integrity',[('failed','passed'),('timed_out','passed'),('completed','failed')])
def test_measurement_payload_from_failed_owner_not_promoted(root,panel,monkeypatch,execution,integrity):
    frame,errors=panel
    monkeypatch.setattr(api,'execute_step',lambda *a,**k:dict(report=dict(execution=execution,integrity=integrity,result=dict(status='completed',payload=dict(reference_length_m=2.)))))
    frame._start_owned_step('measure_step');drain(root,frame)
    assert 'did not complete successfully' in frame.message.get()
    assert float(frame.bar['value']) < 100
    assert not frame.message.get().startswith('Measured STEP')
