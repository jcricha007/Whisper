"""Deterministic case loading, hashing, and validation helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path

from .models import AnalysisCase


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_case(path: str | Path) -> AnalysisCase:
    """Load a canonical case without repairing or mutating its contents."""

    return AnalysisCase.from_json_file(path)

