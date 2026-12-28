"""Live wall monitoring accepts complete current-run snapshots, not stale files."""

import pytest

from whisper.workbench.cfd_wall_live import WallSnapshotWatcher, read_wall_snapshot
from test_cfd_yplus import surface_text
from test_cfd_wall_vtu import make_volume


def test_new_run_ignores_existing_outputs_but_accepts_overwrites(tmp_path):
    path = tmp_path / "surface_flow.vtk"
    path.write_text(surface_text())
    watcher = WallSnapshotWatcher(tmp_path, {}, fresh=True)
    assert watcher.poll() is None
    path.write_text(surface_text((1, 2, 3, 40)))
    assert watcher.poll()[0] == path
    # No two-poll debounce: frequently overwritten steady output stays live.
    path.write_text(surface_text((2, 3, 4, 50)))
    assert watcher.poll()[0] == path


def test_old_volume_does_not_become_current_when_mask_appears(tmp_path):
    volume, csv = make_volume(tmp_path)
    contents = csv.read_bytes()
    csv.unlink()
    watcher = WallSnapshotWatcher(tmp_path, {}, fresh=True)
    csv.write_bytes(contents)
    assert watcher.poll() is None
    volume.write_bytes(volume.read_bytes() + b"\n")
    assert watcher.poll()[0] == volume


def test_custom_names_suffixes_and_missing_masks(tmp_path):
    volume, csv = make_volume(tmp_path, volume="wing", surface="wall", suffix="_00002")
    config = {"VOLUME_FILENAME": '"wing.dat"', "SURFACE_FILENAME": "wall.dat"}
    watcher = WallSnapshotWatcher(tmp_path, config)
    assert watcher.poll()[0] == volume
    before = watcher.poll()[1]
    csv.write_text(csv.read_text() + "\n")
    assert watcher.poll()[1] != before
    csv.unlink()
    assert watcher.poll() is None
    (tmp_path / "wall_bad.vtk").write_text(surface_text())
    (tmp_path / "wall_00003.vtk").write_text("")
    assert watcher.poll() is None
    latest = tmp_path / "wall_00003.vtk"
    latest.write_text(surface_text())
    assert watcher.poll()[0] == latest


def test_snapshot_rejects_primary_file_changed_during_read(tmp_path, monkeypatch):
    from whisper.workbench import cfd_wall_live
    path = tmp_path / "surface_flow.vtk"
    path.write_text(surface_text())
    read = cfd_wall_live.read_result_table

    def interrupted(source):
        table = read(source)
        source.write_text(surface_text((1, 2, 3, 90)))
        return table

    monkeypatch.setattr(cfd_wall_live, "read_result_table", interrupted)
    with pytest.raises(ValueError, match="still being written"):
        read_wall_snapshot(path)


def test_snapshot_rejects_mask_changed_during_volume_read(tmp_path, monkeypatch):
    from whisper.workbench import cfd_wall_live
    volume, csv = make_volume(tmp_path)
    read = cfd_wall_live.read_result_table

    def interrupted(source):
        table = read(source)
        if source == volume:
            csv.write_text(csv.read_text() + "\n")
        return table

    monkeypatch.setattr(cfd_wall_live, "read_result_table", interrupted)
    with pytest.raises(ValueError, match="still being written"):
        read_wall_snapshot(volume)


def test_unmodified_volume_reads_only_wall_values(tmp_path):
    volume, _csv = make_volume(tmp_path)
    table = read_wall_snapshot(volume)
    assert max(table.numeric[table.y_plus]) == 4
    assert len(table.rows) == 3
