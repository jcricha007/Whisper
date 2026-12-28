import json
from unittest.mock import Mock, patch

from typer.testing import CliRunner

from whisper.cli import app


def test_describe_returns_checked_definition_without_job_replay(tmp_path):
    record = Mock()
    record.model_dump.return_value = {"project_id": "example"}
    case = Mock()
    case.model_dump.return_value = {"case_id": "coupon"}
    recipe = Mock()
    recipe.model_dump.return_value = {"solver": "EULER"}
    with (
        patch("whisper.projects.open_project", return_value=(record, case, recipe)) as read,
        patch("whisper.projects.review_job", side_effect=AssertionError),
        patch("whisper.project_cli.run_project", side_effect=AssertionError),
    ):
        result = CliRunner().invoke(app, ["project", "describe", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {
        "format": "whisper-project-definition", "schema_version": "1.0",
        "project": {"project_id": "example"}, "case": {"case_id": "coupon"},
        "recipe": {"solver": "EULER"},
        "prepared_definition_checked": True, "job_evidence_checked": False,
    }
    read.assert_called_once_with(tmp_path)


def test_describe_reports_missing_project(tmp_path):
    result = CliRunner().invoke(app, ["project", "describe", str(tmp_path)])
    assert result.exit_code == 2
    assert not result.stdout
    assert "project.json" in result.stderr
