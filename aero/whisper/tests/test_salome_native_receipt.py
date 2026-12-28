"""Saved-report bookkeeping tests; fixtures are synthetic, not native evidence."""
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_salome_native.py"
verify_native_run = runpy.run_path(str(SCRIPT))["verify_native_run"]


@pytest.fixture
def saved_run(tmp_path):
    (tmp_path / "native.xml").write_text(
        '<testsuites><testsuite><testcase name="test_native_salome_external_sphere"/>'
        '</testsuite></testsuites>', encoding="utf-8")
    job = tmp_path / "pytest-work" / "test_native_sphere0" / "native"
    job.mkdir(parents=True)
    (job / "roundtrip.json").write_text(json.dumps({
        "status": "native_sphere_roundtrip_pass",
        "reports": {"MED": {"nodes": 4, "cells": 1}},
    }), encoding="utf-8")
    return tmp_path, job


def test_current_directory_alias_is_counted_once(saved_run):
    root, job = saved_run
    alias = job.parent.with_name("test_native_spherecurrent")
    try:
        alias.symlink_to(job.parent, target_is_directory=True)
    except OSError as exc:
        if os.name == "nt" and exc.winerror == 1314:
            pytest.skip("Windows symbolic-link privilege unavailable")
        raise
    matches = list((root / "pytest-work").glob("*/native/roundtrip.json"))
    assert len(matches) == 2  # Reproduces the former finalizer's false failure.
    assert "4 nodes, 1 tetrahedra" in verify_native_run(root)


def test_duplicate_resolved_paths_are_counted_once(saved_run, monkeypatch):
    root, job = saved_run
    original = Path.glob
    def aliases(path, pattern):
        if path == root / "pytest-work":
            return iter([job / "roundtrip.json", job / ".." / "native" / "roundtrip.json"])
        return original(path, pattern)
    monkeypatch.setattr(Path, "glob", aliases)
    assert "4 nodes, 1 tetrahedra" in verify_native_run(root)


def test_distinct_duplicate_receipts_still_fail(saved_run):
    root, job = saved_run
    other = root / "pytest-work" / "another0" / "native"
    other.mkdir(parents=True)
    (other / "roundtrip.json").write_bytes((job / "roundtrip.json").read_bytes())
    with pytest.raises(ValueError, match="2 distinct files"):
        verify_native_run(root)


def test_missing_receipt_still_fails(saved_run):
    root, job = saved_run
    (job / "roundtrip.json").unlink()
    with pytest.raises(ValueError, match="0 distinct files"):
        verify_native_run(root)


@pytest.mark.parametrize("tag", ["skipped", "failure", "error"])
def test_unsuccessful_native_test_still_fails(saved_run, tag):
    root, _ = saved_run
    (root / "native.xml").write_text(
        '<testsuites><testsuite><testcase name="test_native_salome_external_sphere">'
        f'<{tag}/></testcase></testsuite></testsuites>', encoding="utf-8")
    with pytest.raises(ValueError, match="did not pass"):
        verify_native_run(root)


def test_cli_verifies_existing_results_without_salome(saved_run):
    root, _ = saved_run
    completed = subprocess.run([sys.executable, str(SCRIPT), str(root)],
                               capture_output=True, text=True, check=True)
    assert "WHISPER NATIVE SPHERE PASS:" in completed.stdout
    assert (root / "PASS.txt").read_text(encoding="utf-8").strip() in completed.stdout


def test_vulcan_cannot_accept_sphere_results(saved_run):
    root, job = saved_run
    with pytest.raises(ValueError, match="native vulcan test"):
        verify_native_run(root, "vulcan")
    xml = root / "native.xml"
    xml.write_text(xml.read_text().replace("test_native_salome_external_sphere", "test_native_salome_vulcan"))
    with pytest.raises(ValueError, match="receipt did not pass"):
        verify_native_run(root, "vulcan")
    receipt = job / "roundtrip.json"
    receipt.write_text(receipt.read_text().replace("native_sphere_roundtrip_pass", "native_vulcan_roundtrip_pass"))
    completed = subprocess.run([sys.executable, str(SCRIPT), str(root), "--case", "vulcan"],
                               capture_output=True, text=True, check=True)
    assert "WHISPER NATIVE VULCAN PASS:" in completed.stdout
