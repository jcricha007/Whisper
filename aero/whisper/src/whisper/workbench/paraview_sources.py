"""VTU revision identities for the pvpython worker and offline comparison."""
import hashlib
from pathlib import Path


def _stamp(path):
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def revision(path):
    file = Path(path)
    if file.suffix.lower() != ".vtu":
        return None
    return [_stamp(file), _stamp(file.with_name("case.cfg"))]


def _digest(file):
    value = hashlib.sha256()
    with file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def pin(path):
    file = Path(path)
    config = file.with_name("case.cfg")
    if (file.is_symlink() or not file.is_file() or config.is_symlink()
            or (config.exists() and not config.is_file())):
        raise ValueError("Use a regular VTU and configuration for comparison.")
    before = revision(file)
    if not before or not before[0]:
        raise ValueError("Select a single existing VTU dataset.")
    data = dict(volume_sha256=_digest(file),
                config_sha256=_digest(file.with_name("case.cfg")) if before[1] else None)
    if before != revision(file):
        raise ValueError("Source changed during comparison. Reopen both fields.")
    return data
