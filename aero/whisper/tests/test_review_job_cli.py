import json
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from whisper.cli import app


@pytest.mark.parametrize(("execution", "integrity", "numerics", "exit_code"), [
    ("completed", "passed", "passed", 0),
    ("completed", "failed", "inconclusive", 3),
    ("completed", "passed", "failed", 3),
    ("not_recorded", "not_assessed", "inconclusive", 4),
])
def test_review_job_uses_single_saved_directory(tmp_path, execution, integrity, numerics, exit_code):
    directory = tmp_path / "wj_review"
    report = dict(execution=execution, integrity=integrity, numerical_checks=numerics,
                  physical_validation="not_assessed")
    with (
        patch("whisper.projects.review_job", return_value=report) as review,
        patch("whisper.projects.solve_prepared", side_effect=AssertionError),
    ):
        result = CliRunner().invoke(app, ["project", "review-job", str(directory)])
    assert result.exit_code == exit_code, result.output
    assert json.loads(result.stdout) == report
    review.assert_called_once_with(directory)


def test_review_job_refuses_missing_records_with_existing_reader(tmp_path):
    directory = tmp_path / "wj_review"
    directory.mkdir()
    result = CliRunner().invoke(app, ["project", "review-job", str(directory)])
    assert result.exit_code == 2
    assert not result.stdout
    assert "PROJECT BLOCKED" in result.stderr
    assert "request.json" in result.stderr
