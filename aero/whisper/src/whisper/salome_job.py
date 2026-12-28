"""Portable, inspectable SALOME/SMESH jobs; no native imports in WHISPER.

This module captures jobs and verifies exports. The salome_run adapter can
execute them in an installed SALOME environment. Neither promotes output to
solver-qualified evidence.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import tempfile
import uuid


MAX_STEP_BYTES = 256 * 1024 * 1024
MAX_ARTIFACT_BYTES = 512 * 1024 * 1024


@dataclass(frozen=True)
class SalomeSettings:
    body_size_mm: float = 30.0
    farfield_size_mm: float = 600.0
    minimum_size_mm: float = 0.1
    growth_rate: float = 0.2
    upstream_lengths: float = 3.0
    downstream_lengths: float = 6.0
    lateral_lengths: float = 3.0
    vertical_lengths: float = 3.0
    wall_marker: str = "aircraft"
    farfield_marker: str = "farfield"
    max_nodes: int = 2_000_000
    max_cells: int = 5_000_000
    chordal_error_mm: float = 0.0  # Zero preserves NETGEN's default sizing.
    thin_ring_size_mm: float = 0.0  # Zero disables explicit ring/seam submeshes.


def validate_settings(settings):
    for key, value in asdict(settings).items():
        if key.endswith("marker"):
            if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", value):
                raise ValueError("Boundary names must start with a letter and use letters, digits or underscores.")
        elif key.startswith("max_"):
            if type(value) is not int or not 1 <= value <= 20_000_000:
                raise ValueError(f"{key} must be an integer from 1 to 20,000,000.")
        elif key in {"chordal_error_mm", "thin_ring_size_mm"}:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative; zero uses default sizing.")
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive.")
    if not settings.minimum_size_mm <= settings.body_size_mm <= settings.farfield_size_mm:
        raise ValueError("Use minimum spacing <= body spacing <= farfield spacing.")
    if settings.growth_rate > 1:
        raise ValueError("NETGEN growth rate must be greater than zero and at most one.")
    if settings.thin_ring_size_mm and not settings.minimum_size_mm <= settings.thin_ring_size_mm <= settings.body_size_mm:
        raise ValueError("Use minimum spacing <= thin-ring spacing <= body spacing.")
    if settings.wall_marker == settings.farfield_marker:
        raise ValueError("Wall and farfield names must differ.")


def file_hash(path, limit=MAX_ARTIFACT_BYTES):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError(f"Expected a regular file within the size limit: {path.name}")
    digest = hashlib.sha256()
    count = 0
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            count += len(block)
            if count > limit:
                raise ValueError(f"File exceeds inspection size limit: {path.name}")
            digest.update(block)
    return digest.hexdigest()


def read_record(path):
    path = Path(path)
    file_hash(path, 1024 * 1024)
    return json.loads(path.read_text(encoding="utf-8"))


def write_record(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def prepare_job(source, destination, settings=SalomeSettings()):
    """Capture STEP and parameters in a new folder without altering the source."""
    validate_settings(settings)
    source, destination = Path(source).absolute(), Path(destination).absolute()
    if source.suffix.lower() not in {".step", ".stp"}:
        raise ValueError("Select a closed-solid STEP file.")
    source_hash = file_hash(source, MAX_STEP_BYTES)
    with source.open("rb") as stream:
        header = stream.read(4096)
    if b"ISO-10303-21" not in header:
        raise ValueError("Select a STEP data file, not a Git LFS pointer or another format.")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Choose a new SALOME job folder; existing jobs are never overwritten.")
    if not destination.parent.is_dir():
        raise ValueError("Choose an existing parent folder.")
    from . import salome_worker
    worker = Path(salome_worker.__file__).read_bytes()
    request = dict(schema=1, job_id=uuid.uuid4().hex, source_sha256=source_hash,
                   settings=asdict(settings), coordinate_units="m", backend="SALOME/SMESH NETGEN")
    stage = Path(tempfile.mkdtemp(prefix=".whisper-salome-", dir=destination.parent))
    try:
        shutil.copyfile(source, stage / "geometry.step")
        if file_hash(stage / "geometry.step", MAX_STEP_BYTES) != source_hash or file_hash(source, MAX_STEP_BYTES) != source_hash:
            raise ValueError("STEP changed during capture; prepare a new job from a stable file.")
        (stage / "mesh_job.py").write_bytes(worker)
        write_record(stage / "request.json", request)
        write_record(stage / "manifest.json", dict(schema=1, job_id=request["job_id"],
            files={name: file_hash(stage / name) for name in ("geometry.step", "request.json", "mesh_job.py")}))
        (stage / "README.txt").write_text(
            "WHISPER SALOME / SMESH experimental meshing job\n\n"
            "Requires SALOME with GEOM, SMESH and the open-source NETGEN plugin.\n"
            "In a SALOME-configured terminal, run from this folder:\n"
            "  salome shell -- python mesh_job.py\n"
            "Or load mesh_job.py through SALOME's File > Load Script.\n"
            "Keep the complete folder together when moving between Windows and Linux.\n\n"
            "Outputs: mesh.med, mesh.unv, result.json, mesher.log.\n"
            "STEP-declared units are respected; exported coordinates are metres.\n"
            "Count limits are checked after Compute; they are not memory/time limits.\n"
            "Tetrahedra only. No viscous layers, SU2 conversion or solver admission.\n"
            "Return to WHISPER > SALOME / SMESH > Inspect completed job.\n",
            encoding="utf-8")
        # All staging paths are newly created beneath the selected parent.
        from .captured_project_setup import _publish_no_replace
        _publish_no_replace(stage, destination)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return destination


def inspect_job(directory):
    """Verify captured bytes and declared exports; never execute a job on read."""
    root = Path(directory)
    manifest, request = read_record(root / "manifest.json"), read_record(root / "request.json")
    expected = {"geometry.step", "request.json", "mesh_job.py"}
    if manifest.get("schema") != 1 or set(manifest.get("files", {})) != expected:
        raise ValueError("Unsupported SALOME job manifest.")
    for name, pin in manifest["files"].items():
        if file_hash(root / name, MAX_STEP_BYTES) != pin:
            raise ValueError(f"Captured job file changed: {name}")
    if request.get("schema") != 1 or request.get("job_id") != manifest.get("job_id") or request.get("coordinate_units") != "m":
        raise ValueError("SALOME job identity or units differ from the manifest.")
    validate_settings(SalomeSettings(**request["settings"]))
    if request.get("source_sha256") != manifest["files"]["geometry.step"]:
        raise ValueError("Captured STEP does not match the requested source.")
    if not (root / "result.json").exists():
        return dict(status="prepared", job_id=request["job_id"], eligible_for_run=False)
    result = read_record(root / "result.json")
    if result.get("job_id") != request["job_id"] or result.get("request_sha256") != manifest["files"]["request.json"]:
        raise ValueError("Result does not belong to this captured job.")
    if result.get("status") == "failed":
        return dict(status="failed", reason=result.get("reason", "SMESH failed"), eligible_for_run=False)
    if result.get("status") != "completed" or result.get("coordinate_units") != "m":
        raise ValueError("Unsupported or incomplete SALOME result.")
    if set(result.get("files", {})) != {"mesh.med", "mesh.unv"}:
        raise ValueError("Expected both MED and UNV exports.")
    for name, pin in result["files"].items():
        if not (root / name).stat().st_size or file_hash(root / name) != pin:
            raise ValueError(f"Mesh export is missing, empty or changed: {name}")
    for key, limit in (("nodes", request["settings"]["max_nodes"]), ("cells", request["settings"]["max_cells"])):
        if type(result.get(key)) is not int or not 1 <= result[key] <= limit:
            raise ValueError("Reported mesh counts are invalid or exceed the requested limit.")
    groups = result.get("boundary_faces", {})
    names = {request["settings"]["wall_marker"], request["settings"]["farfield_marker"]}
    if set(groups) != names or any(type(n) is not int or n <= 0 for n in groups.values()):
        raise ValueError("Reported boundary groups are incomplete.")
    # These are backend-reported counts and file integrity, not a topology or
    # physical-quality inspection of MED/UNV. Do not infer solver readiness.
    return dict(result, status="exports_verified", eligible_for_run=False,
                qualification="not_assessed")
