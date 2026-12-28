"""Retention requires an intact retained copy plus a matching audit entry."""
import importlib.util
from pathlib import Path

import pytest

from whisper.qualification.capture import digest, seal, verify

spec = importlib.util.spec_from_file_location("prune_m6_work", Path(__file__).parents[2]/"scripts/prune_m6_work.py")
work = importlib.util.module_from_spec(spec)
spec.loader.exec_module(work)


@pytest.fixture(params=[work.MATCHED, *work.RECIPES.values()])
def evidence(tmp_path, monkeypatch, request):
    run = tmp_path/"study-edges"
    run.mkdir()
    mesh = run/work.MESH
    mesh.write_bytes(b"retained mesh")
    seal(run, request.param)
    pin = digest(mesh)
    monkeypatch.setattr(work, "VARIANTS", {"fixture": (pin, None)})
    summary = tmp_path/"summary.csv"
    summary.write_text(f"mesh_sha256,receipt_sha256\n{pin},{digest(run/'receipt.json')}\n")
    for name in ("cad-edges-grid", "inputs", "verified-other", "phase-rebuild-test"):
        folder = tmp_path/name
        folder.mkdir()
        (folder/"mesh.su2").write_bytes(mesh.read_bytes())
    seal(tmp_path/"verified-other", work.STUDY)
    (tmp_path/"phase-rebuild-test"/"mesh.su2").write_bytes(b"different")
    return [run.name], [summary]


@pytest.mark.parametrize("trial", ["inboard", "fixed", "interior", "interior2", "tip", "tip-core",
                                   "tip-core2", "tip-normal"])
def test_local_staging_only(trial):
    assert work.STAGING.fullmatch(f"series-{trial}-grid")
    assert not work.STAGING.fullmatch(f"series-{trial}-run")


def test_nested_parent_requires_matching_sealed_capture(tmp_path, evidence):
    parent = tmp_path/"qualification-rebuild-interior"/"parent"/"parent"
    parent.mkdir(parents=True)
    grid = parent/"mesh.su2"
    grid.write_bytes(b"retained mesh")
    assert any(r["staging"] == grid.relative_to(tmp_path).as_posix()
               for r in work.prune(tmp_path, *evidence))
    seal(parent, work.STUDY)
    assert len(work.prune(tmp_path, *evidence)) == 1


def test_preview_protects_sealed_and_unrelated_files(tmp_path, evidence):
    rows = work.prune(tmp_path, *evidence)
    assert [r["staging"] for r in rows] == ["cad-edges-grid/mesh.su2"]
    copy = tmp_path/rows[0]["staging"]
    assert copy.exists()
    manifest = tmp_path/"removed.jsonl"
    assert work.prune(tmp_path, *evidence, manifest) == rows
    assert not copy.exists() and manifest.read_text().count("retained_capture") == 1
    assert work.prune(tmp_path, *evidence) == []
    verify(tmp_path/"study-edges")
    verify(tmp_path/"verified-other")
    assert (tmp_path/"inputs"/"mesh.su2").exists()
    assert (tmp_path/"phase-rebuild-test"/"mesh.su2").exists()


def test_only_named_series_staging_is_eligible(tmp_path, evidence):
    for name in ("series-f2-grid", "series-f2-run", "series-other-grid", "series-x-grid",
                 "series-x-rebuild", "series-x-run", "series-x-review"):
        folder = tmp_path/name
        folder.mkdir()
        (folder/"mesh.su2").write_bytes(b"retained mesh")
    rows = work.prune(tmp_path, *evidence)
    assert [r["staging"] for r in rows] == ["cad-edges-grid/mesh.su2", "series-f2-grid/mesh.su2",
                                           "series-x-grid/mesh.su2", "series-x-rebuild/mesh.su2"]


@pytest.mark.parametrize("failure", ["receipt", "mesh", "audit", "manifest", "traversal"])
def test_fail_closed(tmp_path, evidence, failure):
    names, tables = evidence
    manifest = tmp_path/"removed.jsonl"
    if failure == "receipt":
        (tmp_path/names[0]/"extra").touch()
    if failure == "mesh":
        (tmp_path/names[0]/work.MESH).write_bytes(b"changed")
    if failure == "audit":
        tables[0].write_text("mesh_sha256,receipt_sha256\n")
    if failure == "manifest":
        manifest.touch()
    if failure == "traversal":
        names[0] = "../outside"
    with pytest.raises((ValueError, FileExistsError)):
        work.prune(tmp_path, names, tables, manifest)
    assert (tmp_path/"cad-edges-grid"/"mesh.su2").exists()
