import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from whisper import projects


class PortableRecordEncodingTests(unittest.TestCase):
    def test_lifecycle_read_uses_utf8_for_project_request_and_state(self):
        payload = '{"label": "café 日本語"}'
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            job = path / "jobs" / "record"
            job.mkdir(parents=True)
            for file in (path / "project.json", job / "request.json", job / "state.json"):
                file.write_bytes(payload.encode("utf-8"))
            record = SimpleNamespace(project_id="shared")
            request = SimpleNamespace(job_id="record", project=record)
            state = SimpleNamespace(job_id="record", request_sha256="hash", phase="cancelled",
                                    started_at_utc=None, finished_at_utc=None, error=None)
            original = Path.read_text

            def use_legacy_default(file, encoding=None, **kwargs):
                return original(file, encoding=encoding or "cp1252", **kwargs)

            with (
                patch.object(Path, "read_text", use_legacy_default),
                patch.object(projects.ProjectRecord, "model_validate_json", return_value=record) as parse_record,
                patch.object(projects.JobRequest, "model_validate_json", return_value=request) as parse_request,
                patch.object(projects.JobState, "model_validate_json", return_value=state) as parse_state,
                patch.object(projects, "sha256_file", return_value="hash"),
            ):
                self.assertEqual(projects.list_jobs(path)[0]["phase"], "cancelled")
            for parser in (parse_record, parse_request, parse_state):
                parser.assert_called_once_with(payload)
