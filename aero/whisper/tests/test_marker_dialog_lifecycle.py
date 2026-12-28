import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from whisper.workbench.project_setup_ui import MarkerDialog


class MarkerDialogLifecycleTests(unittest.TestCase):
    def test_teardown_cancels_queued_poll_and_worker(self):
        dialog = SimpleNamespace(
            closed=False, cancel_event=Mock(), poll_timer="timer",
            after_cancel=Mock(), events=Mock(),
        )
        MarkerDialog.destroyed(dialog, SimpleNamespace(widget=object()))
        self.assertFalse(dialog.closed)
        dialog.after_cancel.assert_not_called()

        MarkerDialog.destroyed(dialog, SimpleNamespace(widget=dialog))
        self.assertTrue(dialog.closed)
        dialog.after_cancel.assert_called_once_with("timer")
        dialog.cancel_event.set.assert_called_once()
        self.assertIsNone(dialog.poll_timer)

        MarkerDialog.poll(dialog)
        dialog.events.get_nowait.assert_not_called()
