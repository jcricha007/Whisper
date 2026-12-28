import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from whisper.workbench.project_ui import ProjectFrame


class ProjectTimeoutInputTests(unittest.TestCase):
    def test_invalid_timeout_does_not_start_a_task(self):
        for text in ("", "not a number", "nan", "inf", "-inf", "0", "-3"):
            with self.subTest(text=text):
                frame = self.make_frame(text)
                with patch("whisper.workbench.project_ui.messagebox.showerror") as error:
                    ProjectFrame.run(frame)
                frame.task.assert_not_called()
                self.assertIn("finite, positive", error.call_args.args[1])

    def test_positive_fractional_timeout_reaches_worker_submission(self):
        frame = self.make_frame("0.5")
        ProjectFrame.run(frame)
        frame.task.assert_called_once()

    @staticmethod
    def make_frame(text):
        return SimpleNamespace(
            running=False,
            host=SimpleNamespace(run_process=None, _optimization_running=lambda: False),
            timeout=SimpleNamespace(get=lambda: text),
            project=SimpleNamespace(get=lambda: "project"),
            executable=SimpleNamespace(get=lambda: ""),
            task=Mock(),
        )
