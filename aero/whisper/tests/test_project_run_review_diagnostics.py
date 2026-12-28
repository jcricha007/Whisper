import json
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from whisper.cli import app


@pytest.mark.parametrize("error", [
    FileNotFoundError("retained state is missing"),
    ValueError("retained state does not match captured request"),
])
def test_run_keeps_path_and_explains_unreadable_retained_end_state(tmp_path, error):
    job = tmp_path / "wj_saved"
    with (
        patch("whisper.project_cli.run_project", return_value=job),
        patch("whisper.projects.review_job", side_effect=error) as review,
    ):
        out = CliRunner().invoke(app, ["project", "run", str(tmp_path)])
    assert out.exit_code == 2
    assert json.loads(out.stdout) == str(job)
    assert "PROJECT BLOCKED" in out.stderr
    assert str(error) in out.stderr
    review.assert_called_once_with(job)
