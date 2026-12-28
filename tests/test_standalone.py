"""Standalone launch and Windows process ownership across package boundaries."""
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def test_check_runs_outside_the_checkout(tmp_path):
    result = subprocess.run(
        [sys.executable, "-I", str(ROOT / "run_whisper.py"), "--check"],
        cwd=tmp_path, text=True, capture_output=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["workbench"] == "CfdUI"
    assert report["owned_process"] == "0.3.1"
    assert report["slipstream_files_verified"] > 170
    assert report["vulcan_preview_curves"] > 0
    assert report["solver_run"] is False
