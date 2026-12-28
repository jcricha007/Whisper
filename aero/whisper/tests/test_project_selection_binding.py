import queue
from unittest.mock import Mock

from whisper.workbench import project_ui


class Field:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


def frame_for_test():
    frame = object.__new__(project_ui.ProjectFrame)
    frame.closed = False
    frame.running = True
    frame.project = Field('Fixture A')
    frame._visible_folder = 'Fixture A'
    frame._task_folder = 'Fixture A'
    frame.active_job = None
    frame.events = queue.Queue()
    frame.on_task_success = None
    frame.project_entry = Mock()
    frame.project_browse = Mock()
    frame.message = Field('')
    frame.details = Mock()
    frame.after = Mock()
    return frame


def test_busy_picker_cannot_replace_the_task_project(monkeypatch):
    frame = frame_for_test()
    dialog = Mock(return_value='Fixture B')
    monkeypatch.setattr(project_ui.filedialog, 'askdirectory', dialog)
    frame.choose_project()
    dialog.assert_not_called()
    assert frame.project.get() == 'Fixture A'


def test_modal_picker_rechecks_busy_state_before_accepting_a_path(monkeypatch):
    frame = frame_for_test()
    frame.running = False

    def chooser(**kwargs):
        frame.running = True
        return 'Fixture B'

    monkeypatch.setattr(project_ui.filedialog, 'askdirectory', chooser)
    frame.choose_project()
    assert frame.project.get() == 'Fixture A'


def test_changed_folder_drops_older_output_and_completion_callback():
    frame = frame_for_test()
    callback = frame.on_task_success = Mock()
    frame.project.set('Fixture B')
    frame._project_selected()
    frame.events.put(('done', {'fixture': 'A'}))
    frame.poll()
    callback.assert_not_called()
    frame.details.insert.assert_not_called()
    frame.details.delete.assert_called_with('1.0', 'end')
    assert 'another project' in frame.message.get()
    assert not frame.running
    frame.project_entry.configure.assert_called_once_with(state='normal')
    frame.project_browse.configure.assert_called_once_with(state='normal')


def test_unchanged_folder_retains_success_callback_for_a_new_import():
    frame = frame_for_test()
    frame.on_task_success = lambda result: frame.project.set(result)
    frame.events.put(('done', 'New imported fixture'))
    frame.poll()
    assert frame.project.get() == 'New imported fixture'
    frame.details.insert.assert_called_once_with('end', '"New imported fixture"')
