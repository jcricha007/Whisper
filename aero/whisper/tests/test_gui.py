from pathlib import Path

import pytest

from whisper.gui import relative_config, resolve_su2_executable


def test_explicit_su2_executable_is_resolved(tmp_path: Path):
    executable = tmp_path / "SU2_CFD.exe"
    executable.write_bytes(b"test")
    assert resolve_su2_executable(str(executable)) == str(executable.resolve())


def test_missing_explicit_su2_executable_is_rejected(tmp_path: Path):
    assert resolve_su2_executable(str(tmp_path / "missing.exe")) is None


def test_config_is_relative_to_native_case(tmp_path: Path):
    native = tmp_path / "native"
    nested = native / "configs"
    nested.mkdir(parents=True)
    config = nested / "case.cfg"
    config.touch()
    assert relative_config(native, config) == "configs/case.cfg"


def test_config_outside_native_case_is_rejected(tmp_path: Path):
    native = tmp_path / "native"
    native.mkdir()
    config = tmp_path / "case.cfg"
    config.touch()
    with pytest.raises(ValueError, match="inside"):
        relative_config(native, config)
