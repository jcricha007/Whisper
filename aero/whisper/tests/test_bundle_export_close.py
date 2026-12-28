from contextlib import contextmanager
from pathlib import Path

import pytest

from whisper import project_bundles


def test_bundle_export_cleans_partial_output_on_close_failure(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    (root / "note.txt").write_text("local report", encoding="utf-8")
    destination = tmp_path / "report.whisper-project"
    monkeypatch.setattr(project_bundles, "open_project", lambda _: None)
    monkeypatch.setattr(project_bundles, "list_jobs", lambda _: [])
    original_open = Path.open

    @contextmanager
    def fails_on_close(file, mode, args, kwargs):
        with original_open(file, mode, *args, **kwargs) as stream:
            yield stream
        raise OSError("simulated delayed write failure")

    def open_with_fault(file, mode="r", *args, **kwargs):
        if file == destination and mode == "xb":
            return fails_on_close(file, mode, args, kwargs)
        return original_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_with_fault)
    with pytest.raises(OSError, match="delayed write failure"):
        project_bundles.export_project(root, destination)
    assert not destination.exists()
    assert not list(tmp_path.glob(".whisper-bundle-*"))


def test_bundle_export_preserves_output_created_during_export(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    (root / "note.txt").write_text("local report", encoding="utf-8")
    destination = tmp_path / "report.whisper-project"
    monkeypatch.setattr(project_bundles, "open_project", lambda _: None)

    def create_competing_output(_):
        destination.write_bytes(b"other export")
        return []

    monkeypatch.setattr(project_bundles, "list_jobs", create_competing_output)
    with pytest.raises(FileExistsError):
        project_bundles.export_project(root, destination)
    assert destination.read_bytes() == b"other export"
    assert not list(tmp_path.glob(".whisper-bundle-*"))
