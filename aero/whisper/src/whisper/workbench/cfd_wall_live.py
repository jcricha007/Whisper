"""Discover current-run wall snapshots and reject files changing during a read."""

from pathlib import Path
import re

from .cfd_results import read_result_table
from .cfd_wall_vtu import wall_csv_for_volume


def file_stamp(path):
    info = path.stat()
    return info.st_mtime_ns, info.st_size, info.st_ino


class WallSnapshotWatcher:
    """Ignore previous-run files, including volumes whose surface CSV appears later."""

    def __init__(self, directory, config, *, fresh=False):
        self.directory = Path(directory)
        self.surface = Path(config.get("SURFACE_FILENAME", "surface_flow").strip().strip('"')).stem
        self.volume = Path(config.get("VOLUME_FILENAME", "flow").strip().strip('"')).stem
        self.baseline = {}
        if fresh:
            for path, _suffix in self.outputs():
                try:
                    self.baseline[path] = file_stamp(path)
                except OSError:
                    pass

    def outputs(self):
        if not self.directory.is_dir():
            return
        for path in self.directory.iterdir():
            suffix = None
            if path.suffix.lower() == ".vtk" and path.stem.startswith(self.surface):
                suffix = path.stem[len(self.surface):]
            elif path.suffix.lower() == ".vtu" and path.stem.startswith(self.volume):
                suffix = path.stem[len(self.volume):]
            if suffix is None or (suffix != "" and re.fullmatch(r"_\d+", suffix) is None):
                continue
            yield path, suffix

    def candidates(self):
        results = []
        for path, suffix in self.outputs():
            try:
                stamp = file_stamp(path)
                if stamp[1] == 0:
                    continue
                sources = (self.directory / f"{self.surface}{suffix}.csv",) if path.suffix.lower() == ".vtu" else ()
                signature = (stamp, *(file_stamp(source) for source in sources))
            except OSError:
                continue
            results.append((path, signature))
        # Prefer the inexpensive surface file when both products are written.
        return sorted(results, key=lambda item: (item[1][0][0], item[0].suffix == ".vtk"), reverse=True)

    def poll(self):
        # Read promptly: waiting for identical stamps across one-second polls
        # would starve a steady run that overwrites output more often than that.
        for path, signature in self.candidates():
            if self.baseline.get(path) == signature[0]:
                continue
            return path, signature
        return None


def read_wall_snapshot(path):
    """Validate both the volume and its point-ID mask before accepting a read."""
    sources = (wall_csv_for_volume(path),) if path.suffix.lower() == ".vtu" else ()
    paths = (path, *sources)
    before = tuple(file_stamp(source) for source in paths)
    table = read_result_table(path)
    if tuple(file_stamp(source) for source in paths) != before:
        raise ValueError("Output is still being written; waiting for a complete snapshot.")
    return table
