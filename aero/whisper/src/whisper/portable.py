"""Copy a saved WHISPER session to or from a closed VALINOR project."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import BadZipFile

from .exchange import EXTENSION, inspect_session, import_skyfall, parse, publish_new

BRIDGE = Path(__file__).resolve().parents[4] / "integration/valinor/bin/Release/net10.0-windows/WhisperBridge.exe"
ERRORS = (OSError, ValueError, BadZipFile, subprocess.SubprocessError, RuntimeError, EOFError)


def _call(job):
    if not BRIDGE.is_file():
        raise ValueError("Build the optional VALINOR helper first. See integration/valinor/README.md.")
    child = subprocess.run([str(BRIDGE)], input=json.dumps(job) + "\n", capture_output=True,
                           encoding="utf-8", timeout=300, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if child.returncode:
        raise ValueError(child.stderr.strip() or "The VALINOR helper did not complete the operation.")
    return parse(child.stdout)


def _path(value, suffix):
    path = Path(value).absolute()
    if path.suffix.lower() != suffix or path.is_symlink():
        raise ValueError(f"Choose a regular {suffix} file.")
    return path


def transfer(operation, *, project=None, session=None, destination=None, expected=None,
             document=None, revision=None):
    if operation not in {"create", "add", "revise", "extract", "list"}:
        raise ValueError("Unknown transfer operation.")
    job = {"Operation": operation, "Expected": expected, "Document": document, "Revision": revision}
    if operation != "create":
        job["Project"] = str(_path(project, ".valinor"))
        if operation != "list" and not expected:
            raise ValueError("Review the project first and supply its snapshot.")
    if revision and operation not in ("list", "extract"):
        raise ValueError("Historical snapshots are read-only.")
    if operation == "list":
        return _call(job)
    if operation == "revise" and not document:
        raise ValueError("Select the document to revise.")
    extracting = operation == "extract"
    target = _path(destination, EXTENSION if extracting else ".valinor")
    if target.exists():
        raise FileExistsError("Select a new filename. Existing files are never replaced.")
    if not extracting:
        source = _path(session, EXTENSION)
        job.update(Session=str(source), SessionHash=inspect_session(source)["sha256"])
    # The helper only sees a temporary destination. Validate before publishing.
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".whisper-copy-") as directory:
        staged = Path(directory) / ("document" + target.suffix)
        job["Output"] = str(staged)
        result = _call(job)
        digest = result["sha256" if extracting else "snapshot"]
        if extracting and inspect_session(staged)["sha256"] != digest:
            raise ValueError("Exported session does not match the selected project entry.")
        publish_new(staged, target, digest)
    return result


def main(argv):
    parser = argparse.ArgumentParser(prog="run_whisper.py --valinor", description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    for action in ("preview", "create", "list", "add", "revise", "extract", "import-skyfall"):
        cmd = sub.add_parser(action)
        if action == "import-skyfall":
            cmd.add_argument("source")
        if action in ("list", "add", "revise", "extract"):
            cmd.add_argument("project")
        if action in ("create", "add", "revise", "preview"):
            cmd.add_argument("session")
        if action not in ("list", "preview"):
            cmd.add_argument("destination")
        if action in ("add", "revise", "extract"):
            cmd.add_argument("--expected", required=True)
        if action in ("revise", "extract"):
            cmd.add_argument("--document", required=action == "revise")
        if action in ("list", "extract"):
            cmd.add_argument("--revision")
    options = vars(parser.parse_args(argv))
    try:
        if options["operation"] == "preview":
            result = inspect_session(options["session"])
        elif options["operation"] == "import-skyfall":
            result = import_skyfall(options["source"], options["destination"])
        else:
            result = transfer(**options)
        print(json.dumps(result, indent=2))
        return 0
    except ERRORS as exc:
        print(f"WHISPER copy failed. {exc}", file=sys.stderr)
        return 1
