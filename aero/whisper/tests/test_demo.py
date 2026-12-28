import hashlib
import json
from pathlib import Path

import pytest

from whisper.demo import (WHISPER_CONFIG_NAME, DemoAsset, git_blob_sha1,
    install_su2_demo)


def _asset(name: str, content: bytes) -> DemoAsset:
    return DemoAsset(name=name, url=f"test://{name}", size_bytes=len(content),
        git_blob_sha1=git_blob_sha1(content))


def test_git_blob_identity_matches_known_value():
    assert git_blob_sha1(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"


def test_demo_install_is_verified_and_creates_canonical_case(tmp_path: Path):
    config = b"MESH_FILENAME= mesh_NACA0012_inv.su2\n"
    mesh = b"NDIME= 2\nNPOIN= 0\nNELEM= 0\n"
    assets = (_asset("inv_NACA0012.cfg", config),
        _asset("mesh_NACA0012_inv.su2", mesh))
    content = {asset.url: value for asset, value in zip(assets, (config, mesh))}
    installed = install_su2_demo(tmp_path / "demo",
        downloader=content.__getitem__, assets=assets)
    payload = json.loads(installed.case_path.read_text())
    assert payload["backend"] == "su2"
    assert payload["flow"]["mach"] == 0.8
    assert payload["geometry"]["sha256"] == hashlib.sha256(mesh).hexdigest()
    assert (installed.native_case / "inv_NACA0012.cfg").read_bytes() == config
    run_config = installed.config_path.read_bytes()
    assert installed.config_path.name == WHISPER_CONFIG_NAME
    assert run_config.startswith(config)
    assert run_config.count(b"HISTORY_OUTPUT") == 1
    assert b"HISTORY_OUTPUT= (ITER, RMS_RES, AERO_COEFF)" in run_config
    source = json.loads((installed.root / "SOURCE.json").read_text())
    assert source["derived_config"]["change_scope"] == "reporting_only"
    assert source["derived_config"]["source_sha256"] == hashlib.sha256(
        config).hexdigest()
    assert source["derived_config"]["sha256"] == hashlib.sha256(
        run_config).hexdigest()
    assert installed.suggested_output == installed.root / "runs" / "naca0012-001"


def test_demo_refuses_to_replace_existing_destination(tmp_path: Path):
    destination = tmp_path / "demo"
    destination.mkdir()
    with pytest.raises(ValueError, match="already exists"):
        install_su2_demo(destination, downloader=lambda _: b"")


def test_demo_rejects_changed_upstream_content(tmp_path: Path):
    config = b"config"
    mesh = b"mesh"
    assets = (_asset("inv_NACA0012.cfg", config),
        _asset("mesh_NACA0012_inv.su2", mesh))
    with pytest.raises(ValueError, match="size"):
        install_su2_demo(tmp_path / "demo", downloader=lambda _: b"changed",
            assets=assets)


def test_demo_stops_if_upstream_adds_its_own_history_output(tmp_path: Path):
    config = b"HISTORY_OUTPUT= (ITER, RMS_RES)\n"
    mesh = b"mesh"
    assets = (_asset("inv_NACA0012.cfg", config),
        _asset("mesh_NACA0012_inv.su2", mesh))
    content = {asset.url: value for asset, value in zip(assets, (config, mesh))}
    with pytest.raises(ValueError, match="review the Whisper reporting override"):
        install_su2_demo(tmp_path / "demo", downloader=content.__getitem__,
            assets=assets)
