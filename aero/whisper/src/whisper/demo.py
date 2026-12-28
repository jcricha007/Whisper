"""Pinned installation of the official SU2 NACA0012 QuickStart case."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen

from whisper.models import AnalysisCase


@dataclass(frozen=True)
class DemoAsset:
    name: str
    url: str
    size_bytes: int
    git_blob_sha1: str


@dataclass(frozen=True)
class DemoInstallation:
    root: Path
    case_path: Path
    native_case: Path
    config_path: Path
    suggested_output: Path


DEMO_ASSETS = (
    DemoAsset(
        name="inv_NACA0012.cfg",
        url=("https://raw.githubusercontent.com/su2code/SU2/v8.5.0/"
            "QuickStart/inv_NACA0012.cfg"),
        size_bytes=13086,
        git_blob_sha1="8a66537ad519e2acecaf368249d17f53cc683d96",
    ),
    DemoAsset(
        name="mesh_NACA0012_inv.su2",
        url=("https://raw.githubusercontent.com/su2code/SU2/v8.5.0/"
            "QuickStart/mesh_NACA0012_inv.su2"),
        size_bytes=485272,
        git_blob_sha1="0c809e5807ecc404a2ef69608b7aa4a17a992162",
    ),
)

WHISPER_CONFIG_NAME = "whisper_NACA0012.cfg"
WHISPER_HISTORY_OVERRIDE = (
    b"\n% ---------------- WHISPER REPORTING OVERRIDE -------------------------------%\n"
    b"% Preserve the official solver inputs while recording aerodynamic coefficients.\n"
    b"HISTORY_OUTPUT= (ITER, RMS_RES, AERO_COEFF)\n"
)


def git_blob_sha1(content: bytes) -> str:
    """Return the Git object identity used to pin an upstream asset."""
    header = f"blob {len(content)}\0".encode("ascii")
    return hashlib.sha1(header + content, usedforsecurity=False).hexdigest()


def _download(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": "Whisper-CFD/0.6.1"})
    with urlopen(request, timeout=30) as response:
        return response.read()


def _verified_asset(asset: DemoAsset, downloader: Callable[[str], bytes]) -> bytes:
    content = downloader(asset.url)
    if len(content) != asset.size_bytes:
        raise ValueError(
            f"Downloaded {asset.name} has size {len(content)}, expected {asset.size_bytes}."
        )
    actual = git_blob_sha1(content)
    if actual != asset.git_blob_sha1:
        raise ValueError(
            f"Downloaded {asset.name} does not match the pinned upstream Git identity."
        )
    return content


def _case(mesh_sha256: str) -> AnalysisCase:
    return AnalysisCase.model_validate({
        "schema_version": "1.0",
        "case_id": "su2-v8.5.0-quickstart-naca0012",
        "geometry": {
            "uri": "native_case/mesh_NACA0012_inv.su2",
            "sha256": mesh_sha256,
            "length_unit": "m",
            "coordinates": {"forward": "+x", "up": "+y"},
            "watertight_required": False,
            "boundary_names": ["airfoil"],
        },
        "reference": {
            "area_m2": 1.0,
            "length_m": 1.0,
            "span_m": 1.0,
            "chord_m": 1.0,
            "moment_center_m": [0.25, 0.0, 0.0],
        },
        "atmosphere": {
            "altitude_m": 0.0,
            "pressure_pa": 101325.0,
            "temperature_k": 288.15,
            "density_kg_m3": 1.225,
            "dynamic_viscosity_pa_s": 1.7894e-5,
        },
        "flow": {
            "mach": 0.8,
            "angle_of_attack_deg": 1.25,
            "sideslip_deg": 0.0,
        },
        "fidelity": 2,
        "backend": "su2",
        "physics_recipe": "su2-v8.5.0-quickstart-euler-naca0012",
        "source": "official-su2-v8.5.0-quickstart",
        "metadata": {
            "classification": "solver_integration_verification",
            "upstream_release": "v8.5.0",
            "experimental_validation": False,
        },
    })


def _reporting_config(upstream: bytes) -> bytes:
    """Derive a run config that changes SU2 reporting, not the CFD problem."""
    if b"HISTORY_OUTPUT" in upstream:
        raise ValueError(
            "Pinned SU2 configuration now defines HISTORY_OUTPUT; review the "
            "Whisper reporting override before updating the asset pin."
        )
    return upstream.rstrip(b"\r\n") + b"\n" + WHISPER_HISTORY_OVERRIDE


def install_su2_demo(destination: str | Path, *,
    downloader: Callable[[str], bytes] = _download,
    assets: Sequence[DemoAsset] = DEMO_ASSETS) -> DemoInstallation:
    """Install verified upstream inputs plus a reporting-only Whisper run config."""
    destination = Path(destination).resolve()
    if destination.exists():
        raise ValueError(f"Demo destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    downloaded = {asset.name: _verified_asset(asset, downloader) for asset in assets}
    required = {"inv_NACA0012.cfg", "mesh_NACA0012_inv.su2"}
    if set(downloaded) != required:
        raise ValueError(f"Demo assets must be exactly: {', '.join(sorted(required))}")

    with tempfile.TemporaryDirectory(prefix="whisper-demo-",
        dir=destination.parent) as temporary:
        stage = Path(temporary) / destination.name
        native = stage / "native_case"
        native.mkdir(parents=True)
        for name, content in downloaded.items():
            (native / name).write_bytes(content)
        run_config = _reporting_config(downloaded["inv_NACA0012.cfg"])
        (native / WHISPER_CONFIG_NAME).write_bytes(run_config)
        mesh_sha256 = hashlib.sha256(downloaded["mesh_NACA0012_inv.su2"]).hexdigest()
        case = _case(mesh_sha256)
        case_path = stage / "case.json"
        case_path.write_text(json.dumps(case.model_dump(mode="json"), indent=2,
            sort_keys=True) + "\n", encoding="utf-8")
        (stage / "SOURCE.json").write_text(json.dumps({
            "release": "v8.5.0",
            "repository": "https://github.com/su2code/SU2",
            "classification": "solver_integration_verification",
            "assets": [asset.__dict__ for asset in assets],
            "derived_config": {
                "name": WHISPER_CONFIG_NAME,
                "source": "native_case/inv_NACA0012.cfg",
                "source_sha256": hashlib.sha256(
                    downloaded["inv_NACA0012.cfg"]).hexdigest(),
                "sha256": hashlib.sha256(run_config).hexdigest(),
                "change_scope": "reporting_only",
                "history_output": ["ITER", "RMS_RES", "AERO_COEFF"],
            },
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(stage, destination)

    return DemoInstallation(
        root=destination,
        case_path=destination / "case.json",
        native_case=destination / "native_case",
        config_path=destination / "native_case" / WHISPER_CONFIG_NAME,
        suggested_output=destination / "runs" / "naca0012-001",
    )
