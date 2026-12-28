"""Process-specific bounded diagnostic capture, not host resource browsing."""
import os
import stat
from .local_paths import _admit_local


def read_owned_log(path, max_bytes):
    """Read one admitted log and refuse identity/length changes during capture."""
    _, before = _admit_local(path, require_file=True)
    if before.st_nlink != 1 or before.st_size > max_bytes:
        raise ValueError('Owned log exceeds bounds or has ambiguous hardlinks')
    fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_NOFOLLOW', 0))
    with os.fdopen(fd, 'rb') as stream:
        opened = os.fstat(stream.fileno())
        if not stat.S_ISREG(opened.st_mode):
            raise ValueError('Owned log changed to special file')
        data = stream.read(before.st_size + 1)
        after = os.fstat(stream.fileno())
    _, current = _admit_local(path, require_file=True)
    signature = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)
    if len(data) != before.st_size or not (signature(before) == signature(opened) == signature(after) == signature(current)):
        raise ValueError('Owned log changed during capture')
    return data
