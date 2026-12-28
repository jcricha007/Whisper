import json

import pytest

from typer.testing import CliRunner

from whisper import project_cli


def test_project_cli_exposes_saved_lifecycle_only(tmp_path, monkeypatch):
    rows = [{"job_id": "archive-1", "phase": "completed", "review": "required"},
            {"job_id": "archive-2", "phase": "running", "review": "required"}]
    def records(project):
        assert project == tmp_path
        return rows
    monkeypatch.setattr(project_cli, 'list_jobs', records)
    monkeypatch.setattr(project_cli, 'run_project', lambda *a, **k: pytest.fail('list-jobs launched a job'))
    result = CliRunner().invoke(project_cli.app, ['list-jobs', str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {
        'format': 'whisper-project-job-list', 'schema_version': '1.0',
        'scope': 'recorded_lifecycle_only', 'jobs': rows,
    }


def test_project_cli_reports_unavailable_saved_records(tmp_path, monkeypatch):
    def unavailable(_):
        raise FileNotFoundError("project metadata is missing")
    monkeypatch.setattr(project_cli, 'list_jobs', unavailable)
    result = CliRunner().invoke(project_cli.app, ['list-jobs', str(tmp_path)])
    assert result.exit_code == 2
    assert not result.stdout
    assert 'project metadata is missing' in result.stderr
