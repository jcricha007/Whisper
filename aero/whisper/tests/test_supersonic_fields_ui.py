"""Real Windows/Tk workflow tests using manufactured data only."""
import json
import time
import tkinter as tk
import threading
from pathlib import Path
import pytest
from whisper.workbench import supersonic_fields_ui as ui
from whisper.supersonic_fields import SupersonicFieldRequest, export_fields
from test_wedge import field


@pytest.fixture
def frame(tmp_path):
    root = tk.Tk(); root.withdraw()
    widget = ui.SupersonicFieldsFrame(root); widget.pack()
    source = tmp_path/'samples.csv'; field(source)
    widget.variables['source'].set(str(source))
    yield widget
    if root.winfo_exists(): root.destroy()


def finish(widget):
    deadline = time.monotonic() + 15
    while widget.running and time.monotonic() < deadline:
        widget.update(); time.sleep(.01)
    assert not widget.running


def test_real_inspection_invalidates_old_results(frame):
    frame.inspect(); finish(frame)
    assert frame.report['summary']['sample_count'] == 3750
    assert 'not assessed' in frame.status.get()
    frame.variables['gamma'].set('1')
    assert frame.report is None
    assert frame.details.get('1.0','end').strip() == ''
    frame.inspect()
    assert not frame.running and frame.report is None
    assert 'greater than 1' in frame.status.get()


def test_request_load_is_atomic_and_cancel_preserves(frame, monkeypatch, tmp_path):
    old = frame.request().model_dump()
    monkeypatch.setattr(ui.filedialog, 'askopenfilename', lambda **kw: '')
    frame.load_request(); assert frame.request().model_dump() == old
    bad = tmp_path/'bad.json'; bad.write_text('{"gamma":1}')
    monkeypatch.setattr(ui.filedialog, 'askopenfilename', lambda **kw: str(bad))
    frame.load_request(); assert frame.request().model_dump() == old
    good = tmp_path/'good.json'; good.write_text(json.dumps(old | {'gamma': 1.6}))
    monkeypatch.setattr(ui.filedialog, 'askopenfilename', lambda **kw: str(good))
    frame.load_request(); assert frame.request().gamma == 1.6


def test_export_replay_and_repeated_click(frame, monkeypatch, tmp_path):
    capture = tmp_path/'capture'
    monkeypatch.setattr(ui.filedialog, 'asksaveasfilename', lambda **kw: str(capture))
    frame.export(); frame.export(); finish(frame)
    assert frame.capture == str(capture)
    assert frame.variables['source'].get() == str(capture/'source.csv')
    assert (capture/'fields.vtp').is_file()
    frame.export(); finish(frame)
    assert frame.report is None and 'fresh' in frame.status.get()
    monkeypatch.setattr(ui.filedialog, 'askdirectory', lambda **kw: str(capture))
    frame.replay(); finish(frame)
    assert frame.report['physical_validation'] == 'not_assessed'
    assert frame.capture == str(capture)


def test_close_during_work_never_touches_destroyed_tk(frame):
    entered, release = threading.Event(), threading.Event()
    def work():
        entered.set(); release.wait(5)
        return {'not': 'used'}
    frame._start(work)
    assert entered.wait(2)
    frame.destroy(); release.set()
    assert frame.closed and frame.timer is None


def test_partial_region_rejected(frame):
    frame.variables['upstream_min'].set('0,0')
    frame.inspect()
    assert not frame.running and frame.report is None
