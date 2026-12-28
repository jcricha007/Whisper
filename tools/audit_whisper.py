"""Compare the tracked WHISPER source and Windows runtime without modifying either repository."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ("aero/whisper/src/", "software/owned-process/src/")


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def inventory(root, ref):
    commit = git(root, "rev-parse", "--verify", "--end-of-options", ref + "^{commit}").decode().strip()
    raw = git(root, "ls-tree", "-rz", commit, "--", "aero/whisper", "software/owned-process")
    items = {}
    for line in raw.split(b"\0"):
        if line:
            header, path = line.split(b"\t", 1)
            items[path.decode()] = header.decode()
    for prefix in RUNTIME:
        if not any(path.startswith(prefix) for path in items):
            raise ValueError(f"Missing application tree at {prefix} in {commit}")
    return commit, items


def compare(reference, src="HEAD", dst="HEAD"):
    upstream, before = inventory(reference, src)
    target, after = inventory(ROOT, dst)
    groups = {}
    changes = {}
    for path in sorted(before.keys() | after.keys()):
        part = path.split("/")
        category = ("owned-process" if part[0] == "software" else "top" if len(part) == 3 else part[2])
        state = ("added" if path not in before else "absent" if path not in after
                 else "same" if before[path] == after[path] else "changed")
        groups.setdefault(category, Counter())[state] += 1
        if path.startswith(RUNTIME) and state != "same":
            changes[path] = state
    return dict(source=upstream, target=target, groups=groups, runtime_changes=changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--source", default="HEAD")
    parser.add_argument("--target", default="HEAD")
    parser.add_argument("--require-identical-runtime", action="store_true")
    opts = parser.parse_args()
    report = compare(opts.reference, opts.source, opts.target)
    print(json.dumps(report, indent=2))
    if opts.require_identical_runtime and report["runtime_changes"]:
        raise SystemExit(1)
