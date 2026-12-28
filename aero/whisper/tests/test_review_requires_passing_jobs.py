import json
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from whisper.cli import app


def job(execution="completed", integrity="passed", numerical_checks="passed"):
    return dict(execution=execution, integrity=integrity,
                numerical_checks=numerical_checks, physical_validation="not_assessed")


@pytest.mark.parametrize(("jobs", "strict_exit", "default_exit"), [
    ([], 4, 0),
    ([job()], 0, 0),
    ([job(), job(numerical_checks="failed")], 3, 0),
    ([job(execution="not_recorded")], 4, 0),
    ([job(integrity="failed")], 3, 3),
])
def test_review_strict_exit_is_opt_in_and_preserves_report(
        tmp_path, jobs, strict_exit, default_exit):
    report = dict(jobs=jobs, physical_validation="not_assessed")
    with patch("whisper.project_cli.review_project", return_value=report):
        args = ["project", "review", str(tmp_path)]
        runner = CliRunner()
        checked = runner.invoke(app, [*args, "--require-passing-jobs"])
        default = runner.invoke(app, args)
    assert checked.exit_code == strict_exit
    assert default.exit_code == default_exit
    assert json.loads(checked.stdout) == json.loads(default.stdout) == report
