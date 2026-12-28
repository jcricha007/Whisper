from types import SimpleNamespace
from unittest.mock import Mock, patch

from whisper.workbench.project_ui import ProjectFrame


def test_project_creation_updates_selection_only_after_completion(tmp_path):
    recipe = tmp_path / "recipe.json"
    payload = '{"label": "échantillon"}'
    recipe.write_bytes(payload.encode("utf-8"))
    frame = SimpleNamespace(project=Mock(), closed=False, case=Mock(), recipe=Mock(), task=Mock())
    frame.project.get.return_value = "prior"
    frame.case.get.return_value = str(tmp_path / "case.json")
    frame.recipe.get.return_value = str(recipe)
    dest = str(tmp_path / "new")
    with patch("whisper.workbench.project_ui.filedialog.asksaveasfilename", return_value=dest):
        ProjectFrame.create(frame)
    frame.project.set.assert_not_called()

    work = frame.task.call_args.args[0]
    success = frame.task.call_args.kwargs["on_success"]
    with (
        patch("whisper.workbench.project_ui.ExternalFlowRecipe.model_validate_json") as validate,
        patch("whisper.workbench.project_ui.create_project") as create,
    ):
        create.return_value.model_dump.return_value = {"format": "synthetic"}
        assert work() == {"format": "synthetic"}
        validate.assert_called_once_with(payload)
    frame.project.set.assert_not_called()
    frame.project.get.return_value = "another"
    success({"format": "synthetic"})
    frame.project.set.assert_not_called()
    frame.project.get.return_value = "prior"
    success({"format": "synthetic"})
    frame.project.set.assert_called_once_with(dest)
