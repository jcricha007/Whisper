"""Temporary mesh lifetime, explicit saves and preservation of user files."""
from pathlib import Path

import pytest

from whisper.workbench.cfd_mesh_drafts import MeshDraftStore


@pytest.fixture
def draft():
    store = MeshDraftStore()
    folder = store.begin()
    mesh = folder / "generated.su2"
    mesh.write_bytes(b"First mesh\n")
    store.promote(mesh, object(), "airfoil.su2")
    yield store
    store.close()


def test_saving_is_atomic_and_drafts_never_overwrite_saved_mesh_without_explicit_save(draft, tmp_path):
    output = tmp_path / "chosen.su2"
    draft.save(output)
    assert draft.saved() == output
    first = draft.path.parent
    work = draft.begin()
    assert first.exists() and output.read_bytes() == b"First mesh\n"
    mesh = work / "generated.su2"
    mesh.write_bytes(b"Second mesh\n")
    draft.promote(mesh, object(), "airfoil.su2")
    assert not first.exists()
    with pytest.raises(ValueError, match="Save this mesh"):
        draft.saved()
    assert output.read_bytes() == b"First mesh\n"
    draft.save(output)
    assert output.read_bytes() == b"Second mesh\n"
    draft.close()
    assert not work.exists() and output.read_bytes() == b"Second mesh\n"


def test_failed_save_preserves_existing_file_and_leaves_no_partial_output(draft, tmp_path, monkeypatch):
    output = tmp_path / "chosen.su2"
    output.write_bytes(b"Existing mesh")
    def fail(*args):
        raise OSError("Cannot replace output")
    monkeypatch.setattr("whisper.workbench.cfd_mesh_drafts.os.replace", fail)
    with pytest.raises(OSError):
        draft.save(output)
    assert output.read_bytes() == b"Existing mesh"
    assert list(tmp_path.iterdir()) == [output]
    assert draft.saved_path is None


def test_changed_draft_or_saved_file_cannot_be_silently_loaded(draft, tmp_path):
    output = tmp_path / "chosen.su2"
    draft.save(output)
    output.write_bytes(b"Changed saved file")
    with pytest.raises(ValueError, match="missing or changed"):
        draft.saved()
    draft.path.write_bytes(b"Changed draft")
    with pytest.raises(ValueError, match="generated mesh changed"):
        draft.save(output)
    assert output.read_bytes() == b"Changed saved file"
    assert list(tmp_path.iterdir()) == [output]


def test_cannot_save_into_owned_temporary_workspace_or_wrong_extension(draft, tmp_path):
    with pytest.raises(ValueError, match="permanent folder"):
        draft.save(draft.path.parent / "chosen.su2")
    with pytest.raises(ValueError, match=".su2 extension"):
        draft.save(tmp_path / "mesh.dat")
    with pytest.raises(ValueError, match="successful mesh"):
        MeshDraftStore().save(tmp_path / "mesh.su2")


def test_failed_attempts_are_cleaned_on_next_attempt_without_losing_good_draft(draft):
    good = draft.path
    failed = draft.begin()
    (failed / "mesher.log").write_text("Failed")
    later = draft.begin()
    assert not failed.exists() and good.exists()
    draft.close()
    assert not good.parent.exists() and not later.exists()
