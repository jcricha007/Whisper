from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from whisper.workbench.project_ui import ProjectFrame


def test_export_requires_a_project_before_asking_for_destination():
    frame = SimpleNamespace(project=Mock(), message=Mock(), task=Mock())
    frame.project.get.return_value = "   "
    with patch("whisper.workbench.project_ui.filedialog.asksaveasfilename", return_value="out") as picker:
        ProjectFrame.export(frame)
    picker.assert_not_called()
    frame.task.assert_not_called()
    assert "Choose a saved project folder" in frame.message.set.call_args.args[0]


def test_export_does_not_use_a_project_selected_while_dialog_was_open():
    frame = SimpleNamespace(project=Mock(), message=Mock(), task=Mock(), closed=False)
    frame.project.get.side_effect = ("project-first", "project-other")
    with patch("whisper.workbench.project_ui.filedialog.asksaveasfilename", return_value="out"):
        ProjectFrame.export(frame)
    frame.task.assert_not_called()
    assert "selection changed" in frame.message.set.call_args.args[0]


def test_export_keeps_the_original_project_and_chosen_destination():
    frame = SimpleNamespace(project=Mock(), message=Mock(), task=Mock(), closed=False)
    frame.project.get.return_value = "project-first"
    with (
        patch("whisper.workbench.project_ui.filedialog.asksaveasfilename", return_value="out"),
        patch("whisper.workbench.project_ui.export_project", return_value=Path("out")) as exporter,
    ):
        ProjectFrame.export(frame)
        work = frame.task.call_args.args[0]
        assert work() == "out"
    exporter.assert_called_once_with(Path("project-first"), Path("out"))
