import json
from types import SimpleNamespace
from unittest.mock import patch

from typer.testing import CliRunner

from whisper.cli import app


def test_compare_separates_project_ids_from_definition_identity(tmp_path):
    left = SimpleNamespace(project_id="a", case_sha256="1" * 64, prepared_receipt_sha256="2" * 64)
    right = SimpleNamespace(project_id="b", case_sha256="1" * 64, prepared_receipt_sha256="3" * 64)
    with (
        patch("whisper.projects.open_project", side_effect=[(left, None, None), (right, None, None)]) as read,
        patch("whisper.projects.review_job", side_effect=AssertionError),
    ):
        result = CliRunner().invoke(app, ["project", "compare-definitions",
                                        str(tmp_path / "a"), str(tmp_path / "b")])
    assert result.exit_code == 0, result.output
    values = json.loads(result.stdout)
    assert values["same_project_id"] is False
    assert values["same_case"] is True
    assert values["same_prepared_definition"] is False
    assert values["job_evidence_checked"] is False
    assert read.call_count == 2


def test_compare_reports_reader_refusal_without_partial_report(tmp_path):
    result = CliRunner().invoke(app, ["project", "compare-definitions",
                                    str(tmp_path / "a"), str(tmp_path / "b")])
    assert result.exit_code == 2
    assert not result.stdout
    assert "PROJECT BLOCKED" in result.stderr
