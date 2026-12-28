"""Embedding authority and lifecycle, never actual native geometry execution."""
from dataclasses import asdict
import gc,threading,time
from types import SimpleNamespace
import pytest
from whisper import mesh_embedding as embed,owned_step as api
from test_owned_step import owned
from whisper.workbench.cfd_mesh3d import Mesh3dSettings


def test_source_pin_and_guard_before_stage(owned,tmp_path):
    with pytest.raises(ValueError,match='digest changed'):
        api.execute_step(owned[0],tmp_path/'wrong',operation='measure_step',expected_source_sha256='0'*64)
    assert not (tmp_path/'wrong').exists() and not owned[1]
    def refuse():raise ValueError('revoked')
    with pytest.raises(ValueError,match='revoked'):
        api.execute_step(owned[0],tmp_path/'revoked',operation='measure_step',pre_launch_guard=refuse)
    assert not (tmp_path/'revoked').exists() and not owned[1]


def test_guard_before_stage_resume_import_but_not_after_terminal(owned,tmp_path,monkeypatch):
    checks=[]
    def guard():checks.append('admitted')
    from hashlib import sha256
    result=api.execute_step(owned[0],tmp_path/'case',settings=asdict(Mesh3dSettings()),expected_source_sha256=sha256(owned[0].read_bytes()).hexdigest(),pre_launch_guard=guard)
    assert len(checks)==5  # initial, before stage, preconstruction, resume, import
    assert result['report']['integrity']=='passed'


def test_source_binding_is_bounded_and_requires_digest():
    with pytest.raises(ValueError):embed.SourceBinding('x','bad','source','HELIX','unknown')
    value=embed.SourceBinding('x','0'*64,'source','HELIX','Units/frame not declared',('Preserve warning',))
    assert value.producer=='HELIX' and value.warnings==('Preserve warning',)


@pytest.fixture
def mounted(owned,tmp_path,monkeypatch):
    import tkinter as tk
    assert threading.current_thread() is threading.main_thread();gc.collect()
    try:root=tk.Tk()
    except tk.TclError:pytest.skip('Tk display unavailable')
    root.withdraw();attempts=[];errors=[];tasks=[]
    def reserve(operation,settings):
        attempt=embed.MeshAttempt(str(tmp_path/('case'+str(len(attempts)))),'mesh_'+str(len(attempts)),lambda:None)
        attempts.append((operation,settings,attempt));return attempt
    controller=embed.mount(root,reserve_attempt=reserve);controller.frame.pack()
    from hashlib import sha256
    controller.bind_source(embed.SourceBinding(str(owned[0]),sha256(owned[0].read_bytes()).hexdigest(),'Accepted STEP','HELIX','Units/frame unknown',('Original warning',)))
    monkeypatch.setattr(controller.frame,'_error',lambda error:errors.append(str(error)))
    start=api.StepTask.start
    def track(task):tasks.append(task);start(task)
    monkeypatch.setattr(api.StepTask,'start',track)
    yield root,controller,attempts,errors
    controller.cancel()
    deadline=time.monotonic()+5
    while any(t.thread.is_alive() for t in tasks) and time.monotonic()<deadline:
        root.update();time.sleep(.01)
    for task in tasks:task.thread.join(0);assert not task.thread.is_alive()
    controller.running();controller.unmount();root.destroy();gc.collect()


def drain(root,controller):
    end=time.monotonic()+5
    while controller.running() and time.monotonic()<end:root.update();time.sleep(.01)
    assert not controller.running()


@pytest.mark.parametrize('operation',['mesh3d','measure_step'])
def test_embedded_controls_reuse_native_settings_and_preserve_association(mounted,operation):
    root,c,attempts,errors=mounted
    c.frame._start_owned_step(operation);drain(root,c)
    result=c.take_outcome()
    assert not errors and result['error'] is None and result['attempt']==attempts[0][2]
    assert result['outcome']['report']['execution']=='completed'
    assert 'Original warning' in c.association.get() and 'HELIX' in c.association.get()
    assert 'retained for explicit project acceptance' in c.frame.message.get()
    assert c.frame.host is None and c.take_outcome() is None


def test_cancelled_reservation_no_task(mounted,monkeypatch):
    root,c,attempts,errors=mounted
    monkeypatch.setattr(c,'reserve_attempt',lambda *a:None)
    c.frame._start_owned_step('measure_step')
    assert not c.running() and not errors and c.take_outcome() is None


def test_source_rebind_during_modal_refuses(mounted,monkeypatch):
    root,c,attempts,errors=mounted;old=c.binding
    def change(*args):
        c.bind_source(embed.SourceBinding(old.path,old.sha256,'Other reference',old.producer,old.units_frame_note))
        return embed.MeshAttempt('unused','id',lambda:None)
    monkeypatch.setattr(c,'reserve_attempt',change)
    c.frame._start_owned_step('measure_step')
    assert errors and 'changed during confirmation' in errors[-1] and not c.running()


def test_embedded_standalone_actions_refuse(mounted):
    root,c,attempts,errors=mounted
    for action in ('choose_source','choose_output','view_mesh','preview_mesh','save_mesh','use_latest'):getattr(c.frame,action)()
    assert len(errors)==6 and not attempts


def test_close_and_rebind_wait_for_exact_cleanup(mounted,monkeypatch):
    root,c,attempts,errors=mounted;entered=threading.Event();release=threading.Event()
    def work(*args,cancel,**kwargs):
        entered.set();release.wait(4);return dict(root='retained',receipt_sha256='0'*64,report={})
    monkeypatch.setattr(api,'execute_step',work)
    c.frame._start_owned_step('measure_step');assert entered.wait(1)
    task=c.frame.process
    try:
        assert c.request_close() is False and task.cancel_event.is_set()
        with pytest.raises(RuntimeError):c.unmount()
        with pytest.raises(RuntimeError):c.bind_source(c.binding)
        assert c.frame.process is task
    finally:release.set()
    drain(root,c)
    outcome=c.take_outcome();assert outcome['outcome']['root']=='retained'
    assert outcome['attempt']==attempts[0][2]


def test_failed_delivery_still_retains_completed_receipt(mounted,monkeypatch):
    root,c,attempts,errors=mounted
    c.frame._start_owned_step('measure_step')
    task=c.frame.process;task.thread.join(3);assert task.done.is_set()
    monkeypatch.setattr(c.frame.message,'set',lambda value:(_ for _ in ()).throw(RuntimeError('surface lost')))
    assert not c.running()
    outcome=c.take_outcome();assert outcome['outcome']['report']['integrity']=='passed'
    assert c.frame.process is None


def test_worker_closure_has_no_native_controller_or_tk(mounted,monkeypatch):
    root,c,attempts,errors=mounted;original=api.StepTask
    class Checked(original):
        def __init__(self,work,**kwargs):
            values=[cell.cell_contents for cell in (work.__closure__ or ())]
            assert all(v is not c and v is not c.frame and v is not root for v in values)
            super().__init__(work,**kwargs)
    monkeypatch.setattr(api,'StepTask',Checked)
    c.frame._start_owned_step('measure_step');drain(root,c)
    assert not errors


def test_embedded_settings_without_standalone_host():
    from whisper.workbench.cfd_mesh3d_ui import Mesh3dFrame
    class Variable:
        def __init__(self,value):self.value=value
        def get(self):return self.value
    values=asdict(Mesh3dSettings())
    panel=SimpleNamespace(host=None,embedding=SimpleNamespace(variables={}),settings={k:Variable(v) for k,v in values.items() if k!='optimize'},feature_visibility={},layer_keys=set(),optimize=Variable(values['optimize']))
    assert asdict(Mesh3dFrame.collect_settings(panel))==values


def test_late_authority_revocation_does_not_erase_terminal(owned,tmp_path,monkeypatch):
    original=api.owner_api();revoked=[]
    class Owner(original):
        def close(self):super().close();revoked.append(True)
    monkeypatch.setattr(api,'owner_api',lambda:Owner)
    def guard():
        if revoked:raise ValueError('late revoked')
    result=api.execute_step(owned[0],tmp_path/'retained',operation='measure_step',pre_launch_guard=guard)
    assert revoked and result['report']['integrity']=='passed'
    assert (tmp_path/'retained/mesh_receipt.json').is_file()


def test_terminal_sink_runs_before_done_without_polling(tmp_path):
    entered=threading.Event();finish=threading.Event();result={'root':str(tmp_path),'receipt_sha256':'a'*64}
    def sink(value):
        assert value is result
        entered.set();finish.wait(3)
        (tmp_path/'retained-pin').write_text(value['receipt_sha256'])
    task=api.StepTask(lambda cancel:result,retain_outcome=sink)
    task.start();assert entered.wait(1)
    assert task.result is result and not task.done.is_set()
    task.cancel();finish.set();task.thread.join(3)
    assert task.done.is_set() and task.error is None and (tmp_path/'retained-pin').read_text()=='a'*64


def test_terminal_sink_failure_keeps_native_result_and_never_replays():
    calls=[];result={'root':'retained-native','receipt_sha256':'b'*64}
    def work(cancel):calls.append(1);return result
    def fail(value):raise OSError('original host path unavailable')
    task=api.StepTask(work,retain_outcome=fail);task.start();task.thread.join(3)
    assert task.done.is_set() and task.result is result and calls==[1]
    assert 'host outcome retention failed' in task.error


def test_clear_source_during_live_attempt_preserves_terminal_sink(mounted,monkeypatch):
    root,c,attempts,errors=mounted;entered=threading.Event();finish=threading.Event();retained=[]
    def work(*args,**kwargs):entered.set();finish.wait(3);return {'root':'original-evidence','receipt_sha256':'c'*64}
    monkeypatch.setattr(api,'execute_step',work)
    old=c.reserve_attempt
    def reserve(operation,settings):
        value=old(operation,settings)
        return embed.MeshAttempt(value.directory,value.job_id,value.pre_launch_guard,retained.append)
    monkeypatch.setattr(c,'reserve_attempt',reserve)
    c.frame._start_owned_step('measure_step');assert entered.wait(1);task=c.frame.process
    try:
        c.clear_source()
        assert c.binding is None and c.frame.source.get()=='' and task.cancel_event.is_set()
        assert c.frame.process is task and c.running()
    finally:finish.set()
    task.thread.join(3)  # Deliberately no Tk poll before durable sink.
    assert retained and retained[0]['root']=='original-evidence'
    drain(root,c);outcome=c.take_outcome()
    assert outcome['outcome']==retained[0] and outcome['error'] is None
    c.frame._start_owned_step('measure_step')
    assert errors and 'Choose a local solid STEP' in errors[-1]


def test_clear_source_preserves_unconsumed_completed_outcome(mounted):
    root,c,attempts,errors=mounted
    c.frame._start_owned_step('measure_step');drain(root,c)
    c.clear_source();value=c.take_outcome()
    assert value['outcome']['receipt_sha256'] and c.binding is None
