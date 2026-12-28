"""Desktop widgets with fake trusted owner; no actual executable is launched."""
import time
import gc
import threading
import tkinter as tk
from types import SimpleNamespace
import pytest
from test_legacy_owned_run import saved
from whisper.workbench.cfd_ui import CfdUI
from whisper.workbench import cfd_transfer_ui


@pytest.fixture(autouse=True)
def collect_retired_tk_cycles_on_owner_thread():
    # Retire prior modules' root cycles before this test starts any worker.
    assert threading.current_thread() is threading.main_thread()
    gc.collect()
    # After return, test root/app locals are released before owner-thread collection.
    yield
    assert threading.current_thread() is threading.main_thread()
    gc.collect()


@pytest.mark.parametrize('kind',['saved3d','transfer'])
def test_actual_saved_capsule_widgets_run_review_and_preserve_source(saved,tmp_path,monkeypatch,kind):
    try:root=tk.Tk()
    except tk.TclError:pytest.skip('Tk desktop required')
    root.withdraw();app=None;tasks=[]
    try:
        monkeypatch.setattr('tkinter.messagebox.showerror',lambda *a,**k:pytest.fail(str(a)))
        app=CfdUI(root);app.dimension.set('3D');app._refresh_tabs()
        frame=app.run3d_frame if kind=='saved3d' else app.transfer_frame
        source,executable,calls,_=saved
        if kind=='transfer':(source/'transfer.json').write_bytes((source/'case.json').read_bytes())
        before={p.name:p.read_bytes() for p in source.iterdir()}
        frame.config_path=source/'case.cfg'
        app.run_su2_executable.set(executable);app.run_execution_mode.set('serial')
        app.run_processes.set('1');app.run_openmp_enabled.set(False)
        monkeypatch.setattr(cfd_transfer_ui,'os',SimpleNamespace(name='nt'))
        monkeypatch.setattr(cfd_transfer_ui.messagebox,'askyesno',lambda *a,**k:True)
        monkeypatch.setattr(cfd_transfer_ui.simpledialog,'askinteger',lambda *a,**k:30)
        monkeypatch.setattr(cfd_transfer_ui.filedialog,'asksaveasfilename',lambda *a,**k:str(tmp_path/'capsule'))
        frame.run_case()
        tasks.append(app.run_process)
        deadline=time.monotonic()+5
        while app.run_process is not None and time.monotonic()<deadline:root.update();time.sleep(.01)
        assert app.run_process is None and 'not assessed' in frame.message.get()
        assert frame._capsule_directory==tmp_path/'capsule' and calls==[True,False]
        frame.view_results()
        tasks.append(app.run_process)
        deadline=time.monotonic()+5
        while app.run_process is not None and time.monotonic()<deadline:root.update();time.sleep(.01)
        assert app.run_process is None and 'Read-only' in frame.message.get()
        if kind=='saved3d':
            assert frame.tabs.select()==str(frame.console_tab)
            assert frame.display_tabs.select()==str(frame.configuration_tab)
        else:
            assert not hasattr(frame,'tabs') and frame.console.winfo_manager()=='pack'
        assert before=={p.name:p.read_bytes() for p in source.iterdir()}
    finally:
        if app is not None and app.run_process is not None and app.run_process not in tasks:
            tasks.append(app.run_process)
        for task in tasks:
            if task is not None:
                task.cancel();task.thread.join(5)
                assert not task.thread.is_alive(), 'Owned test worker must drain before Tk destruction'
        root.destroy()


def test_windows_owned_run_displays_native_samples_before_exit(saved, tmp_path, monkeypatch):
    """Hold a fake owner open until Tk sees its first rows, then hit the cap."""
    from whisper import legacy_owned_run
    source, executable, _, Owner = saved
    output = tmp_path / 'new'
    release = threading.Event()

    class LiveOwner(Owner):
        def __init__(self, image, digest, cwd, stdout, stderr, **kwargs):
            super().__init__(image, digest, cwd, stdout, stderr, **kwargs)
            if not kwargs.get('probe'):
                self.status = SimpleNamespace(state='running')
                (cwd / 'history.csv').write_text('Inner_Iter,rms[Rho],CL,CD\n0,-2,.2,.01\n249,-4,.23,.02\n')
                stdout.write_text('Warning: live diagnostic\n')
                self.finished = False

        @property
        def finished(self):
            return self.ready or release.is_set()

        @finished.setter
        def finished(self, value):
            self.ready = value

    monkeypatch.setattr(legacy_owned_run, 'owner_api', lambda: LiveOwner)
    monkeypatch.setattr(cfd_transfer_ui, 'os', SimpleNamespace(name='nt'))
    monkeypatch.setattr(cfd_transfer_ui.messagebox, 'askyesno', lambda *a, **kw: True)
    monkeypatch.setattr(cfd_transfer_ui.simpledialog, 'askinteger', lambda *a, **kw: 30)
    monkeypatch.setattr(cfd_transfer_ui.filedialog, 'asksaveasfilename', lambda **kw: str(output))
    monkeypatch.setattr(cfd_transfer_ui.messagebox, 'showerror', lambda *a, **kw: pytest.fail(str(a)))
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip('Tk desktop required')
    root.withdraw()
    task = None
    try:
        app = CfdUI(root, hosted=True)
        app.run_su2_executable.set(executable)
        app.run_execution_mode.set('serial')
        app.run_openmp_enabled.set(False)
        frame = app.run3d_frame
        frame.config_path = source / 'case.cfg'
        frame.inputs['ITER'].set('7')  # The saved snapshot has a budget of 1,000.
        frame.run_case()
        task = app.run_process
        monitor = frame.run_iterations
        deadline = time.monotonic() + 6
        while 'running' not in monitor.status.get() and time.monotonic() < deadline:
            root.update()
            time.sleep(.01)
        monitor.refresh()
        assert task is not None and not task.done.is_set()
        assert 'running' in monitor.status.get()
        assert frame.display_tabs.select() == str(frame.live_tab)
        assert monitor.reader.directory == output / 'native_case'
        assert monitor.bar['value'] == 25 and '250 / 1,000' in monitor.budget_text.get()
        assert 'live diagnostic' in monitor.console.get('1.0', 'end')
        assert 'CL 0.23' in monitor.metrics.get()
        assert frame.run_button.instate(['disabled'])
        with (output / 'native_case/history.csv').open('a') as history:
            history.write('999,-5.6,.25,.02\n')
        with (output / 'stdout.log').open('a') as log:
            log.write('Maximum number of iterations reached (ITER = 1000) before convergence.\n')
        release.set()
        task.thread.join(4)
        deadline = time.monotonic() + 4
        while app.run_process is not None and time.monotonic() < deadline:
            root.update()
            time.sleep(.01)
        assert task.error is None and app.run_process is None
        assert monitor.bar['value'] == 100 and 'did not converge' in monitor.status.get()
        assert frame.run_button.instate(['!disabled'])
        assert 'did not converge' in frame.message.get()
        # Retiring the widget must release its Tk timer even if a poll is pending.
        frame._run_poll = frame.after(100, frame.poll)
        pending = frame._run_poll
        frame.destroy()
        assert pending not in root.tk.call('after', 'info')
    finally:
        release.set()
        if task is not None:
            task.thread.join(5)
        root.destroy()
