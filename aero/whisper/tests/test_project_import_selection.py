import queue
import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, patch

from whisper.workbench.project_ui import ProjectFrame


class ImportSelectionTests(unittest.TestCase):
    def test_selection_is_updated_only_after_success_and_without_overriding_new_input(self):
        for outcome, current, expected in (
            ("error", "original", None),
            ("done", "original", "restored"),
            ("done", "new selection", None),
        ):
            with self.subTest(outcome=outcome, current=current):
                project = Mock()
                project.get.return_value = "original"
                frame = SimpleNamespace(project=project, closed=False, cancel_event=Mock(),
                                        events=queue.Queue(), details=Mock(), message=Mock(), after=Mock(),
                                        active_job=None, running=False, poll=Mock(), on_task_success=None,
                                        project_entry=Mock(), project_browse=Mock(), _task_folder=None)
                frame._set_project_busy = partial(ProjectFrame._set_project_busy, frame)
                frame.task = partial(ProjectFrame.task, frame)
                with (
                    patch("whisper.workbench.project_ui.filedialog.askopenfilename", return_value="bundle.zip"),
                    patch("whisper.workbench.project_ui.filedialog.asksaveasfilename", return_value="restored"),
                    patch("whisper.workbench.project_ui.threading.Thread") as worker,
                    patch("whisper.workbench.project_ui.import_project") as unpack,
                ):
                    ProjectFrame.unpack(frame)
                    project.set.assert_not_called()
                    self.assertTrue(frame.running)
                    self.assertIsNotNone(frame.on_task_success)
                    unpack.return_value = "restored"
                    if outcome == "error":
                        unpack.side_effect = ValueError("Invalid bundle")
                    worker.call_args.kwargs["target"]()
                    project.set.assert_not_called()
                project.get.return_value = current
                ProjectFrame.poll(frame)
                self.assertIsNone(frame.on_task_success)
                self.assertFalse(frame.running)
                self.assertIsNone(frame._task_folder)
                self.assertEqual(frame.project_entry.configure.call_args.kwargs, {"state": "normal"})
                if expected is None:
                    project.set.assert_not_called()
                else:
                    project.set.assert_called_once_with(expected)
