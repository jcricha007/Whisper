"""ParaView startup discovery using empty fixture files, without launching them."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from whisper.workbench import cfd_view as view
from whisper.workbench.paraview_embedded import find_pvpython


@pytest.fixture
def windows(tmp_path, monkeypatch):
    monkeypatch.setattr(view, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(view.shutil, "which", lambda name: None)
    for key in ("ProgramFiles", "ProgramFiles(x86)", "ProgramW6432", "LOCALAPPDATA", "PARAVIEW_HOME"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("SystemDrive", str(tmp_path))
    return tmp_path / "workspace"


def install(folder, *, python=True):
    exe = folder / "bin" / "paraview.exe"
    exe.parent.mkdir(parents=True)
    exe.touch()
    if python:
        exe.with_name("pvpython.exe").touch()
    return exe.resolve()


def test_nested_portable_install_and_matching_renderer(windows):
    exe = install(windows / "ParaView-6.2.1" / "ParaView-6.2.1-Windows-Python3.12-msvc2017-AMD64")
    selected = view.find_paraview_executable()
    assert selected == str(exe)
    assert find_pvpython(selected) == str(exe.with_name("pvpython.exe"))


def test_numeric_versions_and_python_support(windows, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(windows.parent / "Local"))
    install(windows / "ParaView-6.9.2")
    install(windows / "ParaView-7.0.0", python=False)
    expected = install(windows.parent / "Local" / "Programs" / "ParaView 6.10.0")
    assert view.find_paraview_executable() == str(expected)


def test_path_home_and_extra_roots_override_automatic_versions(windows, monkeypatch):
    install(windows / "ParaView-7.0")
    explicit = install(windows.parent / "My tools")
    home = install(windows.parent / "Configured")
    path = install(windows.parent / "On PATH")
    assert view.find_paraview_executable(explicit.parent) == str(explicit)
    monkeypatch.setenv("PARAVIEW_HOME", f'"{home.parent.parent}"')
    assert view.find_paraview_executable(explicit.parent) == str(home)
    monkeypatch.setattr(view.shutil, "which", lambda name: str(path))
    assert view.find_paraview_executable() == str(path)
    path.with_name("pvpython.exe").unlink()
    assert view.find_paraview_executable() == str(home)


def test_external_only_fallback_and_bounded_search(windows):
    install(windows / "some project" / "ParaView-9.0")
    install(windows / "ParaView-logs")
    install(windows / "ParaView" / "ParaView-8" / "ParaView-8.1")
    assert view.find_paraview_executable() == ""
    fallback = install(windows / "ParaView-6.2", python=False)
    assert view.find_paraview_executable() == str(fallback)


def test_unreadable_folder_does_not_block_startup(windows, monkeypatch):
    blocked = windows.parent / "Program Files"
    monkeypatch.setenv("ProgramFiles", str(blocked))
    original = Path.glob

    def glob(directory, *args, **kwargs):
        if directory == blocked:
            raise PermissionError
        return original(directory, *args, **kwargs)

    monkeypatch.setattr(Path, "glob", glob)
    exe = install(windows / "ParaView-6.2")
    assert view.find_paraview_executable() == str(exe)


def test_non_windows_path_is_preserved(windows, monkeypatch):
    monkeypatch.setattr(view, "sys", SimpleNamespace(platform="linux"))
    exe = windows.parent / "paraview"
    exe.touch()
    monkeypatch.setattr(view.shutil, "which", lambda name: str(exe) if name == "paraview" else None)
    assert view.find_paraview_executable() == str(exe.resolve())


def test_non_windows_home_finds_installation_outside_path(windows, monkeypatch):
    monkeypatch.setattr(view, "sys", SimpleNamespace(platform="linux"))
    root = windows.parent / "ParaView Portable Install"
    executable = root / "bin" / "paraview"
    executable.parent.mkdir(parents=True)
    executable.write_text("#!/bin/sh\nexit 99\n", encoding="ascii")
    executable.chmod(0o755)
    renderer = executable.with_name("pvpython")
    renderer.write_text("#!/bin/sh\nexit 99\n", encoding="ascii")
    renderer.chmod(0o755)
    monkeypatch.setenv("PARAVIEW_HOME", f'"{root}"')

    selected = view.find_paraview_executable()

    assert selected == str(executable.resolve())
    assert find_pvpython(selected) == str(renderer.resolve())


def test_non_windows_extra_root_accepts_native_bin_directory(windows, monkeypatch):
    monkeypatch.setattr(view, "sys", SimpleNamespace(platform="linux"))
    executable = windows.parent / "explicit location" / "bin" / "paraview"
    executable.parent.mkdir(parents=True)
    executable.touch()
    executable.chmod(0o755)
    assert view.find_paraview_executable(executable.parent) == str(executable.resolve())


def test_non_windows_home_skips_nonexecutable_native_file(windows, monkeypatch):
    monkeypatch.setattr(view, "sys", SimpleNamespace(platform="linux"))
    root = windows.parent / "Configured"
    root.mkdir()
    blocked = root / "paraview"
    blocked.touch()
    fallback = install(windows.parent / "explicit fallback")
    monkeypatch.setenv("PARAVIEW_HOME", str(root))
    monkeypatch.setattr(view.os, "access", lambda path, mode: False)

    assert view.find_paraview_executable(fallback.parent) == str(fallback)
