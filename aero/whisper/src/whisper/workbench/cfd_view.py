"""Discovery and launch helpers for CFD result visualization."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from typing import Iterable


PARAVIEW_EXTENSIONS = {
    ".case",
    ".foam",
    ".pvd",
    ".pvtp",
    ".pvtu",
    ".vtk",
    ".vtm",
    ".vtp",
    ".vtu",
}
TABLE_EXTENSIONS = {".csv", ".tsv"}
SUPPORTED_EXTENSIONS = PARAVIEW_EXTENSIONS | TABLE_EXTENSIONS


@dataclass(frozen=True)
class ResultFile:
    """One displayable result found in an SU2 case directory."""

    path: Path
    kind: str
    size_bytes: int
    modified: datetime


def classify_result(path: Path, *, expected_surface_stems: Iterable[str] = ()) -> str:
    """Return a concise user-facing category for a result file."""
    suffix = path.suffix.lower()
    stem = path.stem.lower()
    surface = "surface" in stem or any(
        stem == Path(value).stem.lower() or stem.startswith(f"{Path(value).stem.lower()}_")
        for value in expected_surface_stems if value.strip())
    if suffix in PARAVIEW_EXTENSIONS:
        if surface:
            return "Surface dataset"
        if suffix == ".pvd":
            return "Time-series dataset"
        return "Volume dataset"
    if "history" in stem or "conv" in stem:
        return "Convergence table"
    if surface:
        return "Surface table"
    return "Data table"


def scan_case_results(
    case_directory: Path,
    *,
    expected_table_stems: Iterable[str] = (),
    expected_surface_stems: Iterable[str] = (),
) -> list[ResultFile]:
    """Find supported result files in a case directory, newest first."""
    directory = case_directory.expanduser().resolve()
    if not directory.is_dir():
        raise ValueError("Choose an existing CFD case folder.")
    expected = {Path(value).stem.lower() for value in expected_table_stems if value.strip()}
    surface_stems = tuple(expected_surface_stems)
    standard_table_terms = ("history", "surface", "flow", "force", "coefficient", "convergence", "table")
    results: list[ResultFile] = []
    for path in directory.iterdir():
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        if path.suffix.lower() in TABLE_EXTENSIONS:
            stem = path.stem.lower()
            expected_match = any(stem == name or stem.startswith(f"{name}_") for name in expected)
            if not expected_match and not any(term in stem for term in standard_table_terms):
                continue
        try:
            stat = path.stat()
        except OSError:
            continue
        results.append(
            ResultFile(
                path=path,
                kind=classify_result(path, expected_surface_stems=surface_stems),
                size_bytes=stat.st_size,
                modified=datetime.fromtimestamp(stat.st_mtime),
            )
        )
    return sorted(results, key=lambda result: (result.modified, result.path.name.lower()), reverse=True)


def _windows_paraview_roots() -> Iterable[Path]:
    for variable in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)", "LOCALAPPDATA"):
        value = os.environ.get(variable, "").strip()
        if value:
            yield Path(value)
            if variable == "LOCALAPPDATA":
                yield Path(value) / "Programs"
    drive = os.environ.get("SystemDrive") or "C:"
    yield Path(f"{drive}/workspace")


_INSTALLATION = re.compile(r"ParaView(?:[-_ ]*([0-9]+(?:[.][0-9]+)*)(?:[-_ ].*)?)?", re.I)


def _installation_dirs(parent: Path) -> Iterable[Path]:
    """Look only at ParaView folders, never recursively search a drive."""
    try:
        for child in parent.glob("ParaView*", case_sensitive=False):
            if not _INSTALLATION.fullmatch(child.name):
                continue
            try:
                if child.is_dir():
                    yield child
            except OSError:
                continue
    except OSError:
        return


def _version(installation: Path) -> tuple[int, ...]:
    # Ignore the Python, compiler and architecture suffixes of portable builds.
    match = _INSTALLATION.fullmatch(installation.name)
    return tuple(map(int, match[1].split("."))) if match and match[1] else ()


def _paraview_candidates(extra_roots: Iterable[Path]) -> Iterable[Path]:
    executable = "paraview.exe" if sys.platform == "win32" else "paraview"
    discovered = shutil.which(executable)
    if discovered:
        yield Path(discovered)
    configured = os.environ.get("PARAVIEW_HOME", "").strip().strip('"')
    roots = list(extra_roots)
    if configured:
        roots.insert(0, Path(configured))
    for root in roots:
        if sys.platform != "win32":
            # Explicit POSIX roots can be configured without adding them to PATH.
            for directory in (root, root / "bin"):
                candidate = directory / executable
                if os.access(candidate, os.X_OK):
                    yield candidate
        yield root / "paraview.exe"
        yield root / "bin" / "paraview.exe"
        if sys.platform == "win32":
            for child in sorted(_installation_dirs(root), key=_version, reverse=True):
                yield child / "bin" / "paraview.exe"

    if sys.platform == "win32":
        installations = []
        for parent in dict.fromkeys(_windows_paraview_roots()):
            for directory in _installation_dirs(parent):
                installations.append(directory)
                # ZIP extractions often have a version folder around the release.
                installations.extend(_installation_dirs(directory))
        for installation in sorted(installations, key=_version, reverse=True):
            yield installation / "bin" / "paraview.exe"


def find_paraview_executable(*extra_roots: Path) -> str:
    """Prefer an installation that can also run the embedded 3D viewer."""
    fallback = ""
    for candidate in _paraview_candidates(extra_roots):
        try:
            if not candidate.is_file():
                continue
            executable = candidate.resolve()
            if any(executable.with_name(name).is_file() for name in ("pvpython.exe", "pvpython")):
                return str(executable)
            if not fallback:
                fallback = str(executable)
        except (OSError, RuntimeError):
            continue  # Inaccessible files and symlink loops must not block startup.
    return fallback


def build_paraview_command(executable: str, result_path: Path) -> list[str]:
    """Validate and construct a ParaView launch command."""
    executable_path = Path(executable.strip().strip('"')).expanduser()
    if not executable_path.is_file():
        raise ValueError("Choose an existing ParaView executable.")
    result = result_path.expanduser().resolve()
    if not result.is_file():
        raise ValueError("Choose an existing result file.")
    if result.suffix.lower() not in PARAVIEW_EXTENSIONS:
        raise ValueError("The selected file is a table, not a ParaView dataset.")
    return [str(executable_path.resolve()), str(result)]


def open_with_default_application(path: Path) -> None:
    """Open a file or directory using the operating system's default application."""
    target = path.expanduser().resolve()
    if not target.exists():
        raise ValueError(f"The selected path does not exist: {target}")
    if platform.system() == "Windows":
        os.startfile(target)  # type: ignore[attr-defined]
    elif platform.system() == "Darwin":
        subprocess.Popen(["open", str(target)])
    else:
        subprocess.Popen(["xdg-open", str(target)])
