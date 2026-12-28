"""Native-case execution adapter for official SU2."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
from datetime import UTC, datetime
from pathlib import Path

from whisper import __version__
from whisper.execution import run_process
from whisper.manifest import build_manifest
from whisper.models import ArtifactRecord, ExecutionRecord, ExecutionStatus
from whisper.validation import load_case, sha256_file


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _inventory(root: Path, *, exclude: set[str] | None = None) -> list[ArtifactRecord]:
    _reject_symlinks(root)
    excluded = exclude or set()
    records = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix()
        if relative in excluded:
            continue
        records.append(ArtifactRecord(path=relative, size_bytes=path.stat().st_size,
            sha256=sha256_file(path)))
    return records


def _reject_symlinks(root: Path) -> None:
    links = [path for path in root.rglob("*") if path.is_symlink()]
    if links:
        names = ", ".join(str(path.relative_to(root)) for path in links[:5])
        raise ValueError(f"Native case contains unsupported symbolic links: {names}")


def read_su2_config(path: Path) -> dict[str, str]:
    """Read scalar SU2 assignments needed for preflight without rewriting them."""
    assignments: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.split("%", 1)[0].strip()
        if not line or "=" not in line:
            continue
        key, value = line.split("=", 1)
        assignments[key.strip().upper()] = value.strip().strip("'\"")
    return assignments


def _verify_native_mesh(*, config_path: Path, native_case: Path,
    expected_sha256: str) -> Path:
    assignments = read_su2_config(config_path)
    mesh_value = assignments.get("MESH_FILENAME")
    if not mesh_value:
        raise ValueError("SU2 config must declare MESH_FILENAME for provenance verification.")
    mesh_relative = Path(mesh_value)
    if mesh_relative.is_absolute() or ".." in mesh_relative.parts:
        raise ValueError("MESH_FILENAME must stay inside the native case directory.")
    mesh_path = native_case / mesh_relative
    if not mesh_path.is_file():
        raise ValueError(f"Configured SU2 mesh does not exist: {mesh_relative}")
    actual_sha256 = sha256_file(mesh_path)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            "Configured SU2 mesh hash does not match the canonical geometry hash: "
            f"expected {expected_sha256}, actual {actual_sha256}."
        )
    return mesh_path


def execute_su2(*, case_path: str | Path, native_case: str | Path,
    config: str | Path, output_directory: str | Path, timeout_seconds: float = 3600,
    executable: str | None = None, cancel: threading.Event | None = None,
    process_runner=None) -> ExecutionRecord:
    """Stage and run an existing SU2 case; do not generate or alter its numerics."""
    if os.name == 'nt':
        raise RuntimeError('Raw Windows SU2 configuration execution is unsupported. Use whisper solve PACKAGE --executable C:\\path\\SU2_CFD.exe or the canonical project Run action.')
    case_path = Path(case_path).resolve()
    case = load_case(case_path)
    if case.backend != "su2":
        raise ValueError("The SU2 adapter requires case.backend == 'su2'.")
    requested = executable or os.environ.get("WHISPER_SU2_COMMAND", "SU2_CFD")
    from .probes import executable_backend
    from whisper.models import FidelityTier
    capability = executable_backend(name='su2', env_var='WHISPER_SU2_COMMAND', default_command='SU2_CFD',
        version_args=('--help',), role='Primary compressible CFD backend',
        source_url='https://github.com/su2code/SU2', license_id='LGPL-2.1-or-later',
        tiers=(FidelityTier.ENGINEERING_CFD,), execution_supported=True, command_override=requested)
    manifest = build_manifest(case_path, selected_capability=capability)
    if not manifest.geometry_qualification.passed:
        raise ValueError("Geometry-file qualification failed; SU2 was not started.")

    source = Path(native_case).resolve()
    if not source.is_dir():
        raise ValueError(f"Native SU2 case directory does not exist: {source}")
    _reject_symlinks(source)
    config_relative = Path(config)
    if config_relative.is_absolute() or ".." in config_relative.parts:
        raise ValueError("The SU2 config must be a relative path inside the native case.")
    if not (source / config_relative).is_file():
        raise ValueError(f"SU2 config does not exist inside native case: {config_relative}")
    _verify_native_mesh(config_path=source / config_relative, native_case=source,
        expected_sha256=case.geometry.sha256)
    source_inventory = _inventory(source)

    destination = Path(output_directory).resolve()
    if _inside(destination, source):
        raise ValueError("Output directory cannot be inside the native case directory.")
    if destination.exists():
        raise ValueError(f"Output directory already exists: {destination}")

    requested = executable or os.environ.get("WHISPER_SU2_COMMAND", "SU2_CFD")
    resolved = shutil.which(requested)
    if resolved is None:
        raise ValueError(f"SU2 executable {requested!r} was not found.")
    solver_sha256 = sha256_file(Path(resolved))

    staged = destination / "native_case"
    destination.mkdir(parents=True)
    shutil.copytree(source, staged)
    if _inventory(staged) != source_inventory or _inventory(source) != source_inventory:
        raise ValueError("Native inputs changed during staging; SU2 was not started.")
    _verify_native_mesh(config_path=staged / config_relative, native_case=staged,
        expected_sha256=case.geometry.sha256)
    # Keep the pre-run configuration/restarts even if SU2 rewrites native files.
    shutil.copytree(staged, destination / "inputs")
    (destination / "manifest.json").write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    input_artifacts = _inventory(staged)
    stdout_path = destination / "stdout.log"
    stderr_path = destination / "stderr.log"
    command = [resolved, config_relative.as_posix()]
    started = datetime.now(UTC)
    try:
        # A trusted in-process supervisor may keep serial solver children inside
        # its participant process group. Never supplied through a case/CLI file.
        runner = process_runner or run_process
        outcome = runner(command=command, working_directory=staged,
            stdout_path=stdout_path, stderr_path=stderr_path,
            timeout_seconds=timeout_seconds, cancel=cancel)
    except KeyboardInterrupt:
        outcome = None
        status = ExecutionStatus.CANCELLED
    else:
        status = outcome.status
    finished = datetime.now(UTC)
    try:
        executable_changed = sha256_file(Path(resolved)) != solver_sha256
    except OSError:
        executable_changed = True
    if executable_changed:
        status = ExecutionStatus.FAILED

    identity = hashlib.sha256(json.dumps({"manifest": manifest.manifest_id,
        "started": started.isoformat(), "command": command}, sort_keys=True).encode()).hexdigest()
    record = ExecutionRecord(run_id=f"wr_{identity[:16]}", manifest_id=manifest.manifest_id,
        case_sha256=manifest.case_sha256, geometry_sha256=case.geometry.sha256,
        config_path=config_relative.as_posix(),
        input_snapshot_directory="inputs",
        executable_sha256=solver_sha256,
        backend="su2", backend_version=manifest.backend.version or "unknown",
        adapter_version=__version__, command=command,
        environment={name: os.environ[name] for name in
            ("OMP_NUM_THREADS", "SU2_HOME", "SU2_RUN") if name in os.environ},
        working_directory="native_case",
        started_at_utc=started.isoformat(), finished_at_utc=finished.isoformat(),
        elapsed_seconds=(outcome.elapsed_seconds if outcome else max((finished-started).total_seconds(), 0.000001)),
        status=status, return_code=outcome.return_code if outcome else None,
        timed_out=outcome.timed_out if outcome else False, stdout_path="stdout.log",
        stderr_path="stderr.log", input_artifacts=input_artifacts,
        output_artifacts=_inventory(destination, exclude={"execution.json"}),
        warning=("Execution success is not aerodynamic validation. Mesh/domain independence, "
            "conservation, near-wall evidence and reference validation remain required."
            + (" Selected executable changed during the run." if executable_changed else "")))
    (destination / "execution.json").write_text(json.dumps(record.model_dump(mode="json"),
        indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if status == ExecutionStatus.CANCELLED and outcome is None:
        raise KeyboardInterrupt
    return record

