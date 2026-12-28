"""Verify diagnostics inspect the captured failed job, without importing SALOME."""
import json
from pathlib import Path
import runpy

import pytest

from whisper.salome_job import file_hash, prepare_job


load_capture = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                 "scripts/diagnose_salome_job.py"))["load_capture"]


@pytest.fixture
def failed_job(tmp_path):
    source = tmp_path / "body.step"
    source.write_text("ISO-10303-21;\nEND-ISO-10303-21;\n")
    job = prepare_job(source, tmp_path / "job")
    request = json.loads((job / "request.json").read_text())
    (job / "result.json").write_text(json.dumps(dict(
        job_id=request["job_id"], request_sha256=file_hash(job / "request.json"),
        status="failed", reason="ComputeError(subShapeID=143)")))
    return job


def test_failed_capture_is_read_without_mutating_it(failed_job):
    before = {p.name: p.read_bytes() for p in failed_job.iterdir()}
    request, result = load_capture(failed_job)
    assert request["job_id"] == result["job_id"]
    assert {p.name: p.read_bytes() for p in failed_job.iterdir()} == before


def test_changed_geometry_is_rejected(failed_job):
    (failed_job / "geometry.step").write_text("changed")
    with pytest.raises(ValueError, match="Captured file changed"):
        load_capture(failed_job)


@pytest.mark.parametrize("change", [{"job_id": "other"}, {"request_sha256": "other"}, {"status": "completed"}])
def test_stale_or_successful_result_is_rejected(failed_job, change):
    path = failed_job / "result.json"
    record = json.loads(path.read_text())
    record.update(change)
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        load_capture(failed_job)
