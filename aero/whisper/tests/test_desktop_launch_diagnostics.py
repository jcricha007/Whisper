from unittest.mock import Mock

from whisper.workbench import cfd_ui


def test_launch_without_gui_display_explains_next_step(monkeypatch, capsys):
    root = Mock(side_effect=cfd_ui.tk.TclError("display unavailable"))
    workbench = Mock()
    monkeypatch.setattr(cfd_ui.tk, "Tk", root)
    monkeypatch.setattr(cfd_ui, "CfdUI", workbench)
    assert cfd_ui.main() == 1
    workbench.assert_not_called()
    report = capsys.readouterr()
    assert report.out == ""
    assert "Unable to start the WHISPER desktop: display unavailable" in report.err
    assert "python -m whisper.cli --version" in report.err
