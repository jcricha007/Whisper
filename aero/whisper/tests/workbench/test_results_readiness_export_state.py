"""Test report selection and export without starting a solver or using a display."""
import json
from queue import Queue
from types import SimpleNamespace

from whisper.workbench import results_readiness_ui as ui


class Value:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class Tree:
    def __init__(self):
        self.rows = {}

    def get_children(self):
        return tuple(self.rows)

    def delete(self, *rows):
        for row in rows:
            del self.rows[row]

    def insert(self, parent, position, *, iid, values):
        self.rows[iid] = values


def window_for_review():
    window = object.__new__(ui.ResultsReadinessWindow)
    window.values = {key: Value(value) for key, value in
                     zip(('samples', 'residual', 'change', 'floor'), ('100', '-6', '.01', '.01'))}
    window.table = None
    window.tree = Tree()
    window.action = Value('')
    window.message = Value('')
    window.tab = 'advisory'
    window.tabs = SimpleNamespace(select=lambda: window.tab, index=lambda tab: int(tab == 'replay'))
    window.export_state = Value(None)
    window.export_button = SimpleNamespace(configure=lambda *, state: window.export_state.set(state))
    window.report = None
    window.verified_report = None
    return window


def test_invalid_review_clears_old_rows_and_cannot_export_them(tmp_path, monkeypatch):
    window = window_for_review()
    destination = tmp_path / 'review.json'
    dialogs = []

    def choose(**_):
        dialogs.append(True)
        return str(destination)

    monkeypatch.setattr(ui.filedialog, 'asksaveasfilename', choose)
    window.refresh()
    assert window.report is not None and window.tree.rows
    window.values['samples'].set('invalid')
    window.refresh()
    window.export()
    assert dialogs == [] and not destination.exists()
    assert window.report is None and not window.tree.rows
    assert 'Review again' in window.action.get()
    assert window.export_state.get() == 'disabled'

    window.values['samples'].set('120')
    window.refresh()
    assert window.export_state.get() == 'normal'
    window.export()
    assert len(dialogs) == 1
    assert json.loads(destination.read_text(encoding='utf-8')) == window.report


def test_export_availability_belongs_to_selected_tab(tmp_path, monkeypatch):
    window = window_for_review()
    window.refresh()
    assert window.export_state.get() == 'normal'
    window.tab = 'replay'
    window._sync_export_state()
    assert window.export_state.get() == 'disabled'
    source = tmp_path / 'retained'
    source.mkdir()
    window.verified_report = {'source': str(source), 'report': {'status': 'fixture'}}
    window._sync_export_state()
    assert window.export_state.get() == 'normal'

    window.values['samples'].set('invalid')
    window.tab = 'advisory'
    window.refresh()
    assert window.export_state.get() == 'disabled'
    window.tab = 'replay'
    window._sync_export_state()
    assert window.export_state.get() == 'normal'
    destination = tmp_path / 'replay.json'
    monkeypatch.setattr(ui.filedialog, 'asksaveasfilename', lambda **_: str(destination))
    window.export()
    assert json.loads(destination.read_text(encoding='utf-8')) == window.verified_report



def test_replay_completion_updates_export_without_using_advisory_report(tmp_path):
    window = window_for_review()
    window.refresh()
    window.tab = 'replay'
    window._sync_export_state()
    assert window.export_state.get() == 'disabled'
    window.events = Queue()
    window.replay_button = SimpleNamespace(configure=lambda **_: None)
    window.native_text = SimpleNamespace(configure=lambda **_: None,
                                         insert=lambda *_: None, delete=lambda *_: None)
    report = {'source': str(tmp_path), 'report': {'status': 'fixture'}}
    window.events.put(report)
    window._poll()
    assert window.export_state.get() == 'normal'
    assert window._displayed_report() is report
    window.verified_report = None  # The next replay clears the prior result before dispatch.
    window.events.put(ValueError('fixture replay failed'))
    window._poll()
    assert window.export_state.get() == 'disabled'
    assert window._displayed_report() is None
    window.tab = 'advisory'
    assert window._displayed_report() is window.report
