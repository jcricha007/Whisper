"""Reproducible run-manifest construction."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import sysconfig
import tempfile
from stat import S_IMODE, S_ISREG
from pathlib import Path

from . import __version__
from .adapters import discover_adapters
from .geometry import qualify_geometry
from .models import BackendSnapshot, RunManifest, RuntimeEnvironment
from .validation import load_case


def _canonical_hash(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _runtime_environment() -> RuntimeEnvironment:
    # platform.uname() can invoke a shell on restricted Windows machines.
    # Manifest planning must remain free of process launches, including metadata.
    if sys.platform == 'win32':
        version = sys.getwindowsversion()
        architecture = sysconfig.get_platform()
        return RuntimeEnvironment(
            python_version=platform.python_version(),
            operating_system='Windows',
            operating_system_release=f'{version.major}.{version.minor}.{version.build}',
            machine={'win-amd64': 'AMD64', 'win-arm64': 'ARM64', 'win32': 'x86'}.get(architecture, architecture),
        )
    return RuntimeEnvironment(
        python_version=platform.python_version(), operating_system=platform.system(),
        operating_system_release=platform.release(), machine=platform.machine(),
    )


def build_manifest(case_path: str | Path, *, su2_command: str | None = None,
                   selected_capability=None) -> RunManifest:
    case = load_case(case_path)
    case_payload = case.model_dump(mode="json")
    case_sha = _canonical_hash(case_payload)
    geometry = qualify_geometry(case, case_path)

    # Trusted explicit selected-backend admission avoids unrelated discovery/probes.
    capabilities = ({selected_capability.name: selected_capability} if selected_capability is not None
                    else {item.name: item for item in discover_adapters(su2_command=su2_command, probe_executables=False)})
    if case.backend not in capabilities:
        raise ValueError(f"Unknown backend {case.backend!r}; inspect 'whisper adapters'.")
    capability = capabilities[case.backend]
    backend = BackendSnapshot(
        name=capability.name,
        role=capability.role,
        source_url=capability.source_url,
        license_id=capability.license_id,
        integration_mode=capability.integration_mode,
        numerical_authority=capability.numerical_authority,
        tiers=list(capability.tiers),
        available=capability.available,
        version=capability.version,
        execution_enabled=capability.execution_enabled,
        detail=capability.detail,
    )

    blockers: list[str] = []
    if not geometry.passed:
        blockers.append("Geometry-file qualification failed.")
    if case.fidelity not in capability.tiers:
        blockers.append(
            f"Backend {case.backend!r} does not declare Tier {int(case.fidelity)} support."
        )
    if not capability.available:
        blockers.append(f"Backend {case.backend!r} is not available in this environment.")
    if not capability.execution_enabled:
        blockers.append(f"Backend {case.backend!r} execution is not enabled by this adapter.")

    identity = _canonical_hash({
        "case_sha256": case_sha,
        "geometry_sha256": geometry.actual_sha256,
        "backend": backend.name,
        "backend_version": backend.version,
        "whisper_version": __version__,
    })
    return RunManifest(
        manifest_id=f"wm_{identity[:16]}",
        case_sha256=case_sha,
        case=case,
        geometry_qualification=geometry,
        backend=backend,
        whisper_version=__version__,
        environment=_runtime_environment(),
        ready=not blockers,
        blockers=blockers,
    )


def write_manifest(case_path: str | Path, output_path: str | Path) -> RunManifest:
    manifest = build_manifest(case_path)
    output_path = Path(output_path).resolve()
    try:
        old_mode = output_path.stat().st_mode
    except FileNotFoundError:
        old_mode = None
    if old_mode is not None:
        if not S_ISREG(old_mode):
            raise OSError(f"Manifest destination is not a regular file: {output_path}")
        os.close(os.open(output_path, os.O_WRONLY))
    text = json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    staged = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output_path.parent,
            prefix=".whisper-manifest-", delete=False,
        ) as stream:
            staged = Path(stream.name)
            stream.write(text)
        if old_mode is not None:
            staged.chmod(S_IMODE(old_mode))
        staged.replace(output_path)
    except BaseException as exc:
        if staged is not None:
            try:
                staged.unlink(missing_ok=True)
            except OSError as cleanup_error:
                exc.add_note(f"Could not remove staged manifest: {cleanup_error}")
        raise
    return manifest


