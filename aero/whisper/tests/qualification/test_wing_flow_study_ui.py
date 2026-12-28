"""Windows Tk lifecycle and real service integration, manufactured flow only."""
import queue
import threading
import tkinter as tk
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_wing_flow import native_fixture, run_fixture  # noqa: F401
from whisper.qualification import wing_flow_study as service
from whisper.workbench import wing_flow_study_ui as ui


@pytest.fixture
def desktop():
    root = tk.Tk()
    root.geometry('1000x720')
    errors = []
    owner = SimpleNamespace(closed=False, running=False, cancel=threading.Event(),
        events=queue.Queue(), task_id=0, message=tk.StringVar(master=root), output=lambda _: None)
    def task(work, callback=None):
        try:
            result = work()
        except Exception as exc:
            errors.append(exc)
            owner.message.set(str(exc))
            return
        if callback:
            callback(result)
    owner.task = task
    pane = ui.WingFlowStudyPane(root, owner)
    pane.pack(fill='both', expand=True)
    root.update()
    try:
        yield root, pane, owner, errors
    finally:
        root.destroy()


def populate(native_fixture, tmp_path):
    study = tmp_path/'study'
    service.prepare_wing_flow_study(native_fixture.root, service.WingFlowStudyPlan(iterations=[80,120]), study)
    for n in (80,120):
        flow = tmp_path/f'flow-{n}'
        run_fixture(native_fixture,flow,iterations=n)
        service.import_wing_flow_study_case(study,f'iterations-{n}',flow)
    return study


def test_desktop_prepare_validation_and_cancel(desktop,native_fixture,tmp_path,monkeypatch):
    root,pane,owner,errors=desktop
    pane.source.set(str(native_fixture.root))
    pane.budgets.set('120,80')
    owner.output=lambda _: pytest.fail('Invalid budgets opened output dialog')
    pane.prepare()
    assert 'increasing' in owner.message.get()
    pane.budgets.set('80,120')
    owner.output=lambda _: ''
    pane.prepare()
    assert pane.path is None
    owner.output=lambda _: str(tmp_path/'study')
    pane.prepare()
    assert not errors
    assert pane.report['status']=='pending'
    assert len(pane.table.get_children())==2
    pane.cancel_pending()
    assert {r['status'] for r in pane.report['cases']}=={'cancelled'}
    assert not native_fixture.calls


def test_desktop_import_retry_plot_and_comparison(desktop,native_fixture,tmp_path,monkeypatch):
    root,pane,owner,errors=desktop
    study=populate(native_fixture,tmp_path)
    pane.show(study,service.inspect_wing_flow_study(study))
    assert pane.table.item('iterations-80','values')[4]=='0.03'
    pane.table.selection_set('iterations-80')
    pane.refresh()
    assert pane.table.selection()==('iterations-80',)
    pane.selected()
    assert '1: captured (import)' in pane.summary.get()
    plotted=[]
    monkeypatch.setattr(ui.WingFlowPane,'_plot',lambda self, histories: plotted.extend(histories))
    pane.plot()
    assert [name for name,_ in plotted]==['80 iterations','120 iterations']
    pane.compare();root.update()
    windows=[w for w in pane.winfo_children() if isinstance(w,tk.Toplevel)]
    assert len(windows)==1
    tables=[w for w in windows[0].winfo_children() if isinstance(w,ui.ttk.Treeview)]
    assert len(tables[0].get_children())==3
    windows[0].destroy()
    pane.retry()
    assert pane.report['cases'][0]['status']=='pending'
    assert pane.table.item('iterations-80','values')[4]==''
    with pytest.raises(ValueError,match='current captured'):
        ui.selected_flow(study,'iterations-80')
    assert len(ui.study_histories(study))==1
    monkeypatch.setattr(ui.filedialog,'askdirectory',lambda **kw: str(tmp_path/'flow-80'))
    pane.import_case()
    assert pane.report['cases'][0]['attempts']==2
    assert not errors


def test_snapshot_readonly_export_keeps_working_selection(desktop,native_fixture,tmp_path):
    root,pane,owner,errors=desktop
    study=populate(native_fixture,tmp_path)
    pane.show(study,service.inspect_wing_flow_study(study))
    owner.output=lambda _: str(tmp_path/'snapshot')
    pane.export()
    assert pane.path==study
    snapshot=tmp_path/'snapshot'
    pane.show(snapshot,service.inspect_wing_flow_study(snapshot))
    pane.table.selection_set('iterations-80')
    for method in (pane.retry,pane.cancel_pending,pane.recover,pane.import_case,pane.advance,pane.export):
        method()
    assert 'read-only' in owner.message.get()
    assert pane.path==snapshot and not errors
    assert ui.selected_flow(snapshot,'iterations-80')[1]['iterations_requested']==80


def test_busy_closed_and_failed_open_preserve_selection(desktop,native_fixture,tmp_path,monkeypatch):
    root,pane,owner,errors=desktop
    study=populate(native_fixture,tmp_path)
    pane.show(study,service.inspect_wing_flow_study(study))
    monkeypatch.setattr(ui.filedialog,'askdirectory',lambda **kw: str(tmp_path/'missing'))
    pane.open()
    assert errors and pane.path==study
    errors.clear()
    monkeypatch.setattr(ui.filedialog,'askdirectory',lambda **kw: pytest.fail('Busy dialog'))
    owner.running=True
    methods=(pane.prepare,pane.open,pane.browse,pane.refresh,pane.advance,pane.import_case,pane.retry,pane.cancel_pending,pane.recover,pane.export,pane.plot,pane.readiness,pane.compare)
    for method in methods:
        method()
    owner.running=False;owner.closed=True
    for method in methods:
        method()
    assert pane.path==study and not errors


def test_readiness_repeated_windows_and_destroyed_callbacks(desktop,native_fixture,tmp_path):
    root,pane,owner,errors=desktop
    study=populate(native_fixture,tmp_path)
    pane.show(study,service.inspect_wing_flow_study(study))
    pane.table.selection_set('iterations-80')
    pane.readiness();root.update()
    windows=[w for w in pane.winfo_children() if isinstance(w,tk.Toplevel)]
    assert len(windows)==1
    windows[0].destroy()
    pane.readiness();root.update()
    assert len([w for w in pane.winfo_children() if isinstance(w,tk.Toplevel)])==1
    pane.destroy()
    assert pane.owner is None and pane.summary is None
    pane.show(study,{})
    pane._readiness((study,{}))
    pane._comparisons({})
    pane._plot([])
    assert not errors

def test_entrypoint_reuses_window_and_reopens(desktop):
    root,pane,owner,errors=desktop
    flow=ui.WingFlowPane(root,owner)
    flow.source.set('chosen-mesh')
    flow.studies();root.update()
    first=flow._study_window
    child=next(w for w in first.winfo_children() if isinstance(w,ui.WingFlowStudyPane))
    assert child.source.get()=='chosen-mesh'
    flow.studies();root.update()
    assert flow._study_window is first
    first.destroy()
    flow.studies();root.update()
    assert flow._study_window is not first
    owner.running=True
    second=flow._study_window
    flow.studies()
    assert flow._study_window is second
    flow.destroy()
    assert not errors


def test_readiness_result_survives_owner_poll_serialization(desktop, native_fixture, tmp_path):
    from whisper.workbench.qualification_ui import QualificationFrame
    root, pane, owner, errors = desktop
    study = populate(native_fixture, tmp_path)
    pane.show(study, service.inspect_wing_flow_study(study))
    pane.table.selection_set('iterations-80')
    from tkinter.scrolledtext import ScrolledText
    from tkinter import ttk
    owner.stop_button = ttk.Button(root)
    owner.details = ScrolledText(root)
    owner.details.pack()
    scheduled = []
    owner.after = lambda delay, callback: scheduled.append(delay) or 'test-timer'
    owner.poll = lambda: QualificationFrame.poll(owner)
    def task(work, callback=None):
        owner.running = True
        owner.task_id += 1
        owner.on_success = callback
        owner.events.put((owner.task_id, 'done', work()))
        QualificationFrame.poll(owner)
    owner.task = task
    pane.readiness()
    root.update()
    assert not owner.running and owner.on_success is None
    assert scheduled == [100]
    assert 'source_receipt_sha256' in owner.details.get('1.0', 'end')
    assert len([w for w in pane.winfo_children() if isinstance(w, tk.Toplevel)]) == 1
    pane.refresh()
    assert scheduled == [100, 100]
    assert not errors


def test_prepare_forwards_owned_cancellation(desktop, native_fixture, tmp_path):
    root, pane, owner, errors = desktop
    pane.source.set(str(native_fixture.root))
    pane.budgets.set('80,120')
    owner.output = lambda _: str(tmp_path/'study')
    submitted = []
    owner.task = lambda work, callback=None: submitted.append(work)
    pane.prepare()
    assert len(submitted) == 1
    assert submitted[0].keywords['cancel'] is owner.cancel
    owner.cancel.set()
    with pytest.raises(ValueError, match='cancelled'):
        submitted[0]()
    assert not (tmp_path/'study').exists()


def test_close_study_during_readiness_export_keeps_owner_callback_safe(desktop, native_fixture, tmp_path):
    root, pane, owner, errors = desktop
    study = populate(native_fixture, tmp_path)
    pane.show(study, service.inspect_wing_flow_study(study))
    pane.table.selection_set('iterations-80')
    pane.readiness()
    window = next(w for w in pane.winfo_children() if isinstance(w, tk.Toplevel))
    button = next(w for w in window.winfo_children() if isinstance(w, ui.ttk.Button) and w.cget('text') == 'Export portable review...')
    submitted = []
    owner.output = lambda _: str(tmp_path/'readiness')
    owner.task = lambda work, callback=None: submitted.append((work, callback))
    button.invoke()
    assert len(submitted) == 1
    pane.destroy()
    assert pane.owner is None
    work, callback = submitted[0]
    callback(work())
    assert 'Readiness review exported' in owner.message.get()
    owner.closed = True
    owner.message = None
    callback({})
    assert not errors
