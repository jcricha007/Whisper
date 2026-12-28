"""Deterministic geometry-file qualification without CFD numerics."""

from __future__ import annotations

from pathlib import Path

from .models import (
    AnalysisCase,
    CheckStatus,
    GeometryCheck,
    GeometryQualification,
)
from .validation import sha256_file


SUPPORTED_EXTENSIONS = {
    ".stl", ".step", ".stp", ".iges", ".igs", ".obj", ".ply", ".su2", ".cgns"
}


def _check(name: str, passed: bool, detail: str) -> GeometryCheck:
    return GeometryCheck(
        name=name,
        status=CheckStatus.PASS if passed else CheckStatus.FAIL,
        detail=detail,
    )


def qualify_geometry(case: AnalysisCase, case_path: str | Path) -> GeometryQualification:
    """Verify the submitted local artifact without repairing or parsing it.

    Topology, watertightness, and mesh suitability require a separately admitted
    geometry tool. Whisper 002 deliberately limits its built-in work to file and
    provenance checks.
    """

    uri = case.geometry.uri
    checks: list[GeometryCheck] = []
    if "://" in uri:
        checks.append(_check("local_uri", False, "Remote URIs are not supported in Whisper 002."))
        return GeometryQualification(
            uri=uri, resolved_path=None, extension=None,
            declared_sha256=case.geometry.sha256, passed=False, checks=checks,
        )

    raw_path = Path(uri)
    path = raw_path if raw_path.is_absolute() else Path(case_path).resolve().parent / raw_path
    path = path.resolve()
    checks.append(_check("local_uri", True, "Geometry resolves to a local path."))

    exists = path.exists()
    checks.append(_check("exists", exists, f"Resolved path: {path}"))
    is_file = exists and path.is_file()
    checks.append(_check("regular_file", is_file, "Geometry must be a regular file."))

    extension = path.suffix.lower() or None
    supported = extension in SUPPORTED_EXTENSIONS
    checks.append(_check(
        "supported_extension", supported,
        f"Extension {extension!r}; supported: {sorted(SUPPORTED_EXTENSIONS)}",
    ))

    size = path.stat().st_size if is_file else None
    nonempty = size is not None and size > 0
    checks.append(_check("nonempty", nonempty, f"Size: {size} bytes."))

    actual_sha = sha256_file(path) if nonempty else None
    hash_matches = actual_sha == case.geometry.sha256
    checks.append(_check(
        "sha256", hash_matches,
        f"Declared {case.geometry.sha256}; actual {actual_sha}.",
    ))

    passed = all(item.status == CheckStatus.PASS for item in checks)
    return GeometryQualification(
        uri=uri,
        resolved_path=str(path),
        extension=extension,
        size_bytes=size,
        declared_sha256=case.geometry.sha256,
        actual_sha256=actual_sha,
        passed=passed,
        checks=checks,
    )
