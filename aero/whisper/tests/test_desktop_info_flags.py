import sys
from types import ModuleType
from unittest.mock import Mock

import pytest

import whisper
from whisper import __main__


@pytest.mark.parametrize("flag,expected", [("-h", "Usage:"), ("--help", "Usage:"), ("--version", whisper.__version__)])
def test_informational_flags_do_not_launch_gui(monkeypatch, capsys, flag, expected):
    ui = ModuleType("whisper.workbench.cfd_ui")
    ui.main = Mock(return_value=3)
    monkeypatch.setitem(sys.modules, ui.__name__, ui)
    monkeypatch.setattr(sys, "argv", ["whisper", flag])
    assert __main__.main() == 0
    ui.main.assert_not_called()
    assert expected in capsys.readouterr().out


def test_plain_invocation_still_delegates_to_desktop(monkeypatch):
    ui = ModuleType("whisper.workbench.cfd_ui")
    ui.main = Mock(return_value=7)
    monkeypatch.setitem(sys.modules, ui.__name__, ui)
    monkeypatch.setattr(sys, "argv", ["whisper"])
    assert __main__.main() == 7
    ui.main.assert_called_once_with()
