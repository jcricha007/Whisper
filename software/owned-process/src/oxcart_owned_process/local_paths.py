"""Optimistic local-only path admission; not a filesystem sandbox."""
import os
from pathlib import Path, PureWindowsPath
import stat

def _local_absolute(value):
    """Lexical admission only: reject network/device targets before filesystem calls."""
    raw = os.fspath(value)
    windows = PureWindowsPath(raw)
    if raw.startswith(("\\\\", "//")) or windows.drive.startswith("\\\\"):
        raise ValueError("network/UNC/device paths are not admitted for bound writes")
    path = Path(raw)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("bound paths must be absolute without traversal")
    if path.parts[:2] in (("/", "dev"), ("/", "proc"), ("/", "sys")):
        raise ValueError("device/kernel paths are not admitted for bound writes")
    reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                *(f"LPT{i}" for i in range(1, 10))}
    if any(part.split(".")[0].upper() in reserved for part in path.parts[1:]):
        raise ValueError("device names are not admitted for bound writes")
    return path


def _admit_local(value, *, allow_missing=False, require_file=False):
    """Check each existing component without following symlinks/reparse points.

    The returned stat is from lstat, never resolve/stat/samefile on an external
    target. This optimistic walk is not a cross-process filesystem lock.
    """
    path = _local_absolute(value)
    current = Path(path.anchor)
    info = current.lstat()
    if not stat.S_ISDIR(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
        raise ValueError("bound path anchor is not an admitted local directory")
    for index, part in enumerate(path.parts[1:]):
        current = current / part
        try:
            info = current.lstat()
        except FileNotFoundError:
            if allow_missing:
                return path, None
            raise
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError("symbolic link/reparse point is not admitted in a bound path")
        last = index == len(path.parts[1:]) - 1
        if not last and not stat.S_ISDIR(info.st_mode):
            raise ValueError("bound path parent is not a directory")
        if last and not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)):
            raise ValueError("bound path is a device or special file")
    if require_file and not stat.S_ISREG(info.st_mode):
        raise ValueError("bound file must be regular")
    return path, info


