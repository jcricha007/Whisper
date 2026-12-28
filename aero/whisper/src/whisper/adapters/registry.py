"""Registry for every backend admitted to the Whisper boundary."""

from __future__ import annotations

from whisper.models import FidelityTier

from .base import AdapterCapability
from .probes import (
    builtin_geometry_capability,
    executable_backend,
    python_backend,
    service_backend,
)


def discover_adapters(*, su2_command: str | None = None, probe_executables: bool = True) -> list[AdapterCapability]:
    """Return stable capability records without importing optional backends."""

    import os
    probe_executables = probe_executables and os.name != "nt"
    return [
        builtin_geometry_capability(),
        python_backend(
            name="neuralfoil", module="neuralfoil", distribution="neuralfoil",
            role="Incompressible 2D section screening with native analysis confidence",
            source_url="https://github.com/peterdsharpe/NeuralFoil",
            license_id="MIT", tiers=(FidelityTier.SCREENING,),
            execution_supported=True, supported_versions=('0.3.3',),
        ),
        python_backend(
            name="aerosandbox", module="aerosandbox", distribution="aerosandbox",
            role="Tier 1 differentiable screening and optimization",
            source_url="https://github.com/peterdsharpe/AeroSandbox",
            license_id="MIT",
            tiers=(FidelityTier.SCREENING,),
        ),
        python_backend(
            name="nfoil", module="nfoil", distribution="nfoil",
            role="Tier 1 two-dimensional subsonic section analysis",
            source_url="https://github.com/cayetanomarmur/NFoil",
            license_id="MIT-provenance-review-required",
            tiers=(FidelityTier.SCREENING,),
        ),
        service_backend(
            name="slipstream", env_var="WHISPER_SLIPSTREAM_URL",
            role="OpenFOAM virtual-wind-tunnel workflow service",
            source_url="https://github.com/OwenTWebb/slipstream",
            license_id="MIT",
            tiers=(FidelityTier.ENGINEERING_CFD, FidelityTier.ADVANCED),
        ),
        executable_backend(
            name="su2", env_var="WHISPER_SU2_COMMAND", default_command="SU2_CFD",
            version_args=("--help",), role="Primary compressible CFD backend",
            source_url="https://github.com/su2code/SU2",
            license_id="LGPL-2.1-or-later",
            tiers=(FidelityTier.ENGINEERING_CFD,), execution_supported=True,
            command_override=su2_command, probe=probe_executables,
        ),
        executable_backend(
            name="openfoam", env_var="WHISPER_OPENFOAM_COMMAND",
            default_command="foamVersion", version_args=(),
            role="Meshing, secondary CFD, and later advanced physics",
            source_url="https://develop.openfoam.com/Development/openfoam",
            license_id="GPL-3.0-or-later",
            tiers=(FidelityTier.ENGINEERING_CFD, FidelityTier.ADVANCED), probe=probe_executables,
        ),
    ]

