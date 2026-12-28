"""Compare a retained NeuralFoil screen with a separately captured 2D Scirocco review."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import stat
from typing import Literal

from pydantic import Field, StrictBool, field_validator

from whisper.adapters.neuralfoil import assess_section
from whisper.models import Sha256, StrictModel

MAX_CAPTURE_BYTES = 256 * 1024
MAX_SOURCE_BYTES = 16 * 1024 * 1024
_CONVENTION = "unit-chord-2d-quarter-chord-neuralfoil-signs"


class SciroccoPoint(StrictModel):
    alpha_deg: float = Field(strict=True, ge=-90, le=90)
    cl: float = Field(strict=True)
    cd: float = Field(strict=True, ge=0)
    cm: float = Field(strict=True)
    converged: StrictBool

    @field_validator("converged")
    @classmethod
    def require_convergence(cls, value):
        if value is not True:
            raise ValueError("A Scirocco point must record convergence.")
        return value


class SciroccoCapture(StrictModel):
    format: Literal["whisper-scirocco-capture"]
    schema_version: Literal["1.0"]
    source_build_sha256: Sha256
    source_result_sha256: Sha256
    version: str = Field(min_length=1, max_length=80)
    airfoil_sha256: Sha256
    coefficient_convention: Literal["unit-chord-2d-quarter-chord-neuralfoil-signs"]
    reynolds_number: float = Field(strict=True, gt=0)
    mach: float = Field(strict=True, ge=0, le=0)
    mode: Literal["viscous"]
    n_crit: float = Field(strict=True, gt=0)
    xtr_upper: float = Field(strict=True, ge=0, le=1)
    xtr_lower: float = Field(strict=True, ge=0, le=1)
    points: list[SciroccoPoint] = Field(min_length=1, max_length=256)


def _read(path: Path, limit: int) -> bytes:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
        raise ValueError(f"Expected a regular file no larger than {limit} bytes: {path.name}")
    with path.open("rb") as stream:
        contents = stream.read(limit + 1)
    if len(contents) > limit:
        raise ValueError(f"Input exceeds {limit} bytes: {path.name}")
    return contents


def _unique_json_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compare_section(screening_root: Path, capture_path: Path, source_result: Path) -> dict:
    """Read and compare matched records; never invoke or qualify either backend."""
    raw = _read(Path(capture_path), MAX_CAPTURE_BYTES)
    capture = SciroccoCapture.model_validate(json.loads(raw, object_pairs_hook=_unique_json_object))
    if _sha(_read(Path(source_result), MAX_SOURCE_BYTES)) != capture.source_result_sha256:
        raise ValueError("Scirocco source result hash mismatch.")
    root = Path(screening_root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected a regular NeuralFoil screening directory.")
    # Static, retained workspaces only: reject linked, special or oversized
    # members before the existing assessor replays its inventory and hashes.
    for name in ("screening-execution.json", "request.json", "airfoil.dat",
                 "stdout.log", "stderr.log", "native.json"):
        path = root / name
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue  # The assessor decides which members are required.
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_SOURCE_BYTES:
            raise ValueError(f"Unsupported NeuralFoil screening member: {name}")
    report = assess_section(root)
    if report["status"] != "screening":
        raise ValueError("NeuralFoil screen must be complete and clear its confidence gate.")
    request = report["request"]
    for field in ("airfoil_sha256", "reynolds_number", "n_crit", "xtr_upper", "xtr_lower"):
        if request[field] != getattr(capture, field):
            raise ValueError(f"Section comparison input mismatch: {field}.")
    points = {point.alpha_deg: point for point in capture.points}
    if len(points) != len(capture.points) or set(points) != set(request["alpha_deg"]):
        raise ValueError("Require one Scirocco point per exact NeuralFoil alpha; no interpolation.")
    rows = []
    for baseline in report["points"]:
        match = points[baseline["alpha_deg"]]
        row = {name: {"neuralfoil": baseline[name], "scirocco": getattr(match, name),
                      "scirocco_minus_neuralfoil": getattr(match, name) - baseline[name]}
               for name in ("cl", "cd", "cm")}
        if any(not math.isfinite(values["scirocco_minus_neuralfoil"]) for values in row.values()):
            raise ValueError("Nonfinite coefficient difference.")
        rows.append({"alpha_deg": match.alpha_deg, **row})
    return {
        "format": "whisper-section-comparison",
        "schema_version": "1.0",
        "status": "screening_comparison_only",
        "physical_validation": "not_assessed",
        "coefficient_convention": _CONVENTION,
        "airfoil_sha256": capture.airfoil_sha256,
        "neuralfoil_request_sha256": report["request_sha256"],
        "neuralfoil_artifacts": report["artifacts"],
        "scirocco_capture_sha256": _sha(raw),
        "scirocco_source_result_sha256": capture.source_result_sha256,
        "scirocco_declared_build_sha256": capture.source_build_sha256,
        "scirocco_declared_version": capture.version,
        "points": rows,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screening_root", type=Path)
    parser.add_argument("scirocco_capture", type=Path)
    parser.add_argument("scirocco_source_result", type=Path)
    args = parser.parse_args(argv)
    try:
        result = compare_section(args.screening_root, args.scirocco_capture, args.scirocco_source_result)
    except (ValueError, OSError, RecursionError) as exc:
        parser.exit(2, f"Section comparison refused: {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
