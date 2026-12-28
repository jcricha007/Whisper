import json
from unittest.mock import patch

from typer.testing import CliRunner

from whisper.cli import app


def test_compact_project_review_keeps_id_errors_and_strict_exit(tmp_path):
    jobs = [{"job_id": "coupon", "recorded_phase": "completed", "execution": "completed",
             "integrity": "passed", "numerical_checks": "failed", "quality_gates": [{"full": True}],
             "physical_validation": "not_assessed", "error": "retained issue"}]
    original = dict(project={"project_id": "saved"}, case={"data": "not compact"},
                    recipe={"data": "not compact"}, jobs=jobs,
                    physical_validation="not_assessed", limitations=["not a solve"])
    with patch("whisper.project_cli.review_project", return_value=original) as read:
        result = CliRunner().invoke(app, ["project", "review", str(tmp_path),
                                        "--summary-only", "--require-passing-jobs"])
    read.assert_called_once_with(tmp_path)
    assert result.exit_code == 3
    summary = json.loads(result.stdout)
    assert summary["format"] == "whisper-project-review-summary"
    assert summary["job_count"] == 1
    assert summary["project"] == original["project"]
    assert summary["limitations"] == original["limitations"]
    assert "case" not in summary and "recipe" not in summary
    assert summary["jobs"][0]["error"] == "retained issue"
    assert "quality_gates" not in summary["jobs"][0]
    assert "quality_gates" in original["jobs"][0]
