"""Side-effect-light discovery of optional Python and executable backends."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import shutil
import subprocess

from whisper.models import FidelityTier
from whisper import __version__

from .base import AdapterCapability


def builtin_geometry_capability() -> AdapterCapability:
    return AdapterCapability(
        name="geometry",
        role="Built-in geometry qualification",
        source_url="https://github.com/Project-Oxcart/Project-Oxcart",
        license_id="LicenseRef-Project-Oxcart",
        integration_mode="builtin",
        numerical_authority=False,
        tiers=(FidelityTier.GEOMETRY,),
        available=True,
        version=__version__,
        execution_enabled=True,
        detail="Part of the standalone Whisper core.",
    )


def python_backend(
    *, name: str, module: str, distribution: str, role: str,
    source_url: str, license_id: str, tiers: tuple[FidelityTier, ...],
    execution_supported: bool = False,
    supported_versions: tuple[str, ...] | None = None,
) -> AdapterCapability:
    if importlib.util.find_spec(module) is None:
        return AdapterCapability(
            name=name, role=role, source_url=source_url, license_id=license_id,
            integration_mode="python", numerical_authority=True, tiers=tiers,
            available=False, version=None,
            execution_enabled=False,
            detail=f"Optional Python module '{module}' is not installed.",
        )
    try:
        version = importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        version = "unknown"
    admitted = supported_versions is None or version in supported_versions
    return AdapterCapability(
        name=name, role=role, source_url=source_url, license_id=license_id,
        integration_mode="python", numerical_authority=True, tiers=tiers,
        available=True, version=version,
        execution_enabled=execution_supported and admitted,
        detail=(f"Installed version is not admitted; supported versions: {supported_versions}."
                if execution_supported and not admitted else
                "Backend detected; bounded section screening is implemented."
                if execution_supported else "Backend detected; execution adapter is not implemented."),
    )


def executable_backend(
    *, name: str, env_var: str, default_command: str, version_args: tuple[str, ...],
    role: str, source_url: str, license_id: str,
    tiers: tuple[FidelityTier, ...], execution_supported: bool = False,
    command_override: str | None = None, probe: bool = True,
) -> AdapterCapability:
    requested = command_override or os.environ.get(env_var, default_command)
    resolved = shutil.which(requested)
    if resolved is None:
        return AdapterCapability(
            name=name, role=role, source_url=source_url, license_id=license_id,
            integration_mode="executable", numerical_authority=True, tiers=tiers,
            available=False, version=None,
            execution_enabled=False,
            detail=f"Executable '{requested}' was not found; override with {env_var}.",
        )
    if not probe:
        return AdapterCapability(name=name, role=role, source_url=source_url,
            license_id=license_id, integration_mode="executable", numerical_authority=True,
            tiers=tiers, available=True, version=None, execution_enabled=False,
            detail="Executable path detected without execution; explicit selected-runtime admission is required.")
    version = "detected"
    try:
        process = subprocess.run(
            [resolved, *version_args], capture_output=True, text=True,
            timeout=5, check=False,
        )
        first_line = (process.stdout or process.stderr).strip().splitlines()
        if first_line and process.returncode == 0:
            version = first_line[0][:200]
    except (OSError, subprocess.SubprocessError):
        version = "detected; version unavailable"
    return AdapterCapability(
        name=name, role=role, source_url=source_url, license_id=license_id,
        integration_mode="executable", numerical_authority=True, tiers=tiers,
        available=True, version=version,
        execution_enabled=execution_supported,
        detail=(
            "Backend detected; native-case execution is enabled."
            if execution_supported
            else "Backend detected; execution adapter is not implemented."
        ),
    )


def service_backend(
    *, name: str, env_var: str, role: str, source_url: str, license_id: str,
    tiers: tuple[FidelityTier, ...],
) -> AdapterCapability:
    endpoint = os.environ.get(env_var)
    if not endpoint:
        return AdapterCapability(
            name=name, role=role, source_url=source_url, license_id=license_id,
            integration_mode="service", numerical_authority=True, tiers=tiers,
            available=False, version=None, execution_enabled=False,
            detail=f"Service endpoint is not configured; set {env_var}.",
        )
    return AdapterCapability(
        name=name, role=role, source_url=source_url, license_id=license_id,
        integration_mode="service", numerical_authority=True, tiers=tiers,
        available=True, version="configured", execution_enabled=False,
        detail=(f"Service endpoint {endpoint!r} is configured; health and execution "
                "adapters are not implemented in Whisper 002."),
    )

