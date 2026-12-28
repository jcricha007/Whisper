from types import SimpleNamespace
from unittest.mock import Mock

from whisper.gui import WhisperGUI


def test_close_cancels_pending_event_poll_without_rearming():
    root = Mock()
    gui = SimpleNamespace(root=root, cancel=Mock(), _closed=False, _poll_timer="timer", events=Mock(),
                          _poll_events=Mock())
    WhisperGUI._on_destroy(gui, SimpleNamespace(widget=object()))
    root.after_cancel.assert_not_called()
    WhisperGUI._on_destroy(gui, SimpleNamespace(widget=root))
    root.after_cancel.assert_called_once_with("timer")
    gui.cancel.set.assert_called_once()
    assert gui._poll_timer is None
    WhisperGUI._poll_events(gui)
    gui.events.get_nowait.assert_not_called()
    root.after.assert_not_called()
