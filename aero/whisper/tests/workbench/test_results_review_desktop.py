"""Real Tk acceptance; opt in on a display host, otherwise skip explicitly."""
import gc
import json
import threading
import weakref
import os
import time
from pathlib import Path
import tkinter as tk

import pytest

from whisper.workbench.cfd_results import ResultTable
from whisper.workbench.results_readiness_ui import ResultsReadinessWindow
from whisper.workbench.wall_loads_ui import WallLoadsDialog
from whisper.workbench.wall_loads import REQUIRED

pytestmark = pytest.mark.skipif(os.environ.get('WHISPER_TEST_REVIEW_DESKTOP') != '1',
                               reason='Set WHISPER_TEST_REVIEW_DESKTOP=1 on a desktop host')


@pytest.fixture
def root():
    root = tk.Tk()
    errors = []
    root.report_callback_exception = lambda *args: errors.append(args)
    try:
        yield root
        root.update()
        assert not errors, errors
    finally:
        root.destroy()


def history(path):
    numeric = {'Inner_Iter': tuple(range(200)), 'rms[Rho]': (-7.,)*200, 'CL': (.3,)*200}
    return ResultTable(path, tuple(numeric), tuple(tuple(str(v[i]) for v in numeric.values()) for i in range(200)), numeric)


def poll(root, ready, timeout=10):
    end = time.monotonic()+timeout
    while not ready() and time.monotonic()<end:
        root.update()
        time.sleep(.01)
    root.update()
    assert ready(), 'UI work did not complete'


@pytest.mark.filterwarnings('error::pytest.PytestUnraisableExceptionWarning')
def test_readiness_destroy_releases_tk_wrappers_on_ui_thread(root):
    was_enabled = gc.isenabled()
    gc.disable()
    window = None
    try:
        window = ResultsReadinessWindow(root, None)
        root.update()
        resources = [weakref.ref(window.message), weakref.ref(window.action),
                     *(weakref.ref(variable) for variable in window.values.values())]
        owner = weakref.ref(window)
        window.destroy()
        assert all(ref() is None for ref in resources)
        window = None
        assert owner() is None, 'Destroyed readiness window retained a Python cycle'
        worker = threading.Thread(target=gc.collect)
        worker.start()
        worker.join(timeout=5)
        assert not worker.is_alive()
    finally:
        if window is not None:
            window.destroy()
            window = None
        gc.collect()
        if was_enabled:
            gc.enable()


def test_readiness_widgets_policy_and_export(root, tmp_path, monkeypatch):
    window = ResultsReadinessWindow(root, history(tmp_path/'history.csv'))
    root.update()
    assert window.winfo_viewable()
    assert len(window.tree.get_children()) == 7
    assert window.tree.item('0','values')[1] == 'criterion met'
    assert window.tree.item('2','values')[1] == 'missing'
    window.values['residual'].set('-8')
    window.refresh()
    root.update()
    assert window.tree.item('0','values')[1] == 'needs review'
    window.tree.selection_set('2')
    window._selected()
    assert 'mass flux' in window.action.get()
    destination = tmp_path/'review.json'
    monkeypatch.setattr('whisper.workbench.results_readiness_ui.filedialog.asksaveasfilename', lambda **_: str(destination))
    window.export()
    exported = json.loads(destination.read_text())
    assert exported['status'] == 'incomplete'
    assert exported['criteria']['maximum_log10_residual'] == -8
    window.values['samples'].set('invalid')
    window.refresh()
    assert window.message.get()
    window.destroy()


def test_readiness_replay_failure_does_not_reuse_prior_report(root, tmp_path, monkeypatch):
    window = ResultsReadinessWindow(root, None)
    root.update()
    monkeypatch.setattr('whisper.workbench.results_readiness_ui.filedialog.askdirectory', lambda **_: str(tmp_path))
    monkeypatch.setattr('whisper.workbench.results_readiness_ui.replay_benchmark', lambda _: {'gates': {'conservation': False}})
    window.choose_capture()
    poll(root, lambda: window.poll_id is None)
    assert window.verified_report['report']['gates']['conservation'] is False
    def fail(_):
        raise ValueError('capture hash mismatch')
    monkeypatch.setattr('whisper.workbench.results_readiness_ui.replay_benchmark', fail)
    window.choose_capture()
    poll(root, lambda: window.poll_id is None)
    assert window.verified_report is None
    assert 'capture hash mismatch' in window.native_text.get('1.0','end')
    assert str(window.replay_button['state']) == 'normal'
    window.destroy()


def test_wall_dialog_controls_actual_csv_and_export(root, tmp_path, monkeypatch):
    path = tmp_path/'wall.csv'
    path.write_text(','.join(REQUIRED)+'\n1,0,0,0,1,0,0,10\n9,0,0,0,1,0,0,20\n')
    dialog = WallLoadsDialog(root, path)
    root.update()
    assert dialog.winfo_viewable()
    dialog.start()
    assert dialog.report is None
    assert 'Confirm units' in dialog.message.get()
    dialog.normal.set('body_outward')
    dialog.confirmed.set(True)
    dialog.solver_force.set('-190 0 0')
    dialog.start()
    poll(root, lambda: dialog.timer is None)
    assert dialog.report is not None, dialog.message.get()
    assert dialog.report['statistics']['pressure_pa']['area_mean'] == 19
    assert dialog.report['force_n'] == (-190,0,0)
    assert dialog.report['force_comparison']['difference_norm'] == 0
    assert str(dialog.export['state']) == 'normal'
    destination = tmp_path/'wall-report.json'
    monkeypatch.setattr('whisper.workbench.wall_loads_ui.filedialog.asksaveasfilename', lambda **_: str(destination))
    dialog.save()
    assert json.loads(destination.read_text())['force_n'] == [-190,0,0]
    dialog.destroy()
