import json
import os
from pathlib import Path

import pytest

from whisper.qualification import m6_matrix as matrix
from whisper.qualification.capture import digest, seal


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    old = tmp_path / "old"
    old.mkdir()
    step = old / "geometry.stp"
    step.write_bytes(b"offline test")
    monkeypatch.setattr(matrix.recovery, "_assets", lambda: [("test.stp", step.name, digest(step))])
    seal(old, matrix.recovery.KIND)
    root = tmp_path / "prepared folder"
    matrix.recovery.prepare(old, root)
    return root


def test_prepare_once_without_importing_old_results(prepared, tmp_path):
    native = tmp_path / "native"
    (prepared / "old.json").write_text("not a recipe")
    first = matrix.stage(prepared, native)
    assert len(first["shared_sha256"]) == 13
    assert len(set(first["layer_sha256"].values())) == len(set(first["grid_sha256"].values())) == 4
    assert not (native / "old.json").exists()
    report = matrix.run(native, profile="auto")
    assert report["status"] == "pending" and not report["selected"] and len(report["pending"]) == 4
    assert not (native / "meshes").exists()
    retained = native / "meshes/baseline"
    retained.mkdir(parents=True)
    assert matrix.stage(prepared, native) == first and retained.exists()
    with pytest.raises(ValueError, match="Unsealed"):
        matrix.run(native)
    (native / "definition/baseline.json").write_text("{}")
    with pytest.raises(ValueError, match="hash"):
        matrix.stage(prepared, native)
    with pytest.raises(ValueError, match="separate"):
        matrix.stage(prepared, prepared / "nested")


@pytest.mark.parametrize("member", [matrix.LAYERS, matrix.GRID, "system/controlDict"])
def test_only_one_axis_can_change_each_dictionary(prepared, monkeypatch, member):
    real = matrix.case_files

    def changed(*args):
        files = real(*args)
        if args[-2:] == ("background_fine", "strict_quality"):
            files[member] += "changed"
        return files

    monkeypatch.setattr(matrix, "case_files", changed)
    with pytest.raises(ValueError, match="Uncontrolled"):
        matrix.run(prepared)


def test_collapsed_variant_refused(prepared, monkeypatch):
    real = matrix.case_files
    monkeypatch.setattr(matrix, "case_files", lambda *args: real(*args[:-1], "baseline"))
    with pytest.raises(ValueError, match="distinct"):
        matrix.run(prepared)


@pytest.mark.parametrize("options", [dict(meshes=-1), dict(meshes=5), dict(meshes=True),
                                     dict(operations=1), dict(profile="other"), dict(operations=12, profile="auto")])
def test_invalid_budgets_rejected_before_work(prepared, options):
    with pytest.raises(ValueError):
        matrix.run(prepared, **options)
    assert not (prepared / "meshes").exists()


def _row(*fractions, eligible=True):
    return dict(status="eligible" if eligible else "blocked", checks={"quality": eligible},
                regions=[dict(layer_area_fraction=f) for f in fractions])


def _screen():
    return dict(status="screened", pending=[], selectable=["baseline", "compact20"],
                meshes={"baseline": _row(.99, 1), "compact20": _row(.995, .997),
                        "strict_quality": _row(1, eligible=False), "compact20_strict_quality": _row(1, eligible=False)})


def test_opt_in_flow_follows_screening(prepared, monkeypatch):
    calls = []
    screen = _screen()

    def advance(path, limit, **kw):
        calls.append(("mesh", limit))
        return screen

    def solve(path, selected, limit, **kw):
        calls.append((selected, limit))
        return dict(status="compared")

    monkeypatch.setattr(matrix.recovery, "advance", advance)
    monkeypatch.setattr(matrix.flow, "run", solve)
    assert matrix.run(prepared, meshes=4)["study"] is None
    report = matrix.run(prepared, meshes=4, profile="auto", operations=11)
    assert calls == [("mesh", 4), ("mesh", 4), ("compact20", 11)]
    assert report["selected"] == "compact20" and report["numerical_qualification"] == "blocked"
    assert report["trials"]["strict_quality"]["failed_checks"] == ["quality"]
    screen["meshes"]["baseline"] = _row(.995, 1)
    assert matrix.run(prepared, meshes=1, profile="auto")["selected"] == "baseline"
    with pytest.raises(ValueError, match="screening"):
        matrix.run(prepared, meshes=1, profile="strict_quality", operations=1)


@pytest.mark.parametrize("status", ["pending", "blocked"])
def test_no_flow_until_mesh_matrix_is_screened(prepared, status, monkeypatch):
    screen = _screen()
    screen["status"] = status
    monkeypatch.setattr(matrix.recovery, "review", lambda _: screen)
    monkeypatch.setattr(matrix.flow, "run", lambda *a, **kw: pytest.fail("unexpected flow"))
    assert matrix.run(prepared, profile="auto", operations=11)["study"] is None


def test_live_matrix_matches_baseline_and_candidate(tmp_path):
    if not os.environ.get("WHISPER_M6_MESH"):
        pytest.skip("Set WHISPER_M6_MESH to the retained native level 4 mesh.")
    source = Path(os.environ["WHISPER_M6_MESH"])
    workspace = tmp_path / "prepared"
    matrix.recovery.prepare(source, workspace)
    assert len(matrix.run(workspace)["pending"]) == 4
    records = {}
    for name in ("baseline", "candidate"):
        path = source.parents[1] / name / "wing"
        plan = matrix.recovery.WingPlan.model_validate_json((path / "plan.json").read_bytes())
        _, records[name] = matrix.recovery.inspect_mesh_capture(path, plan)
    rows = matrix.comparison(dict(meshes=records))
    assert rows["baseline"]["first_layer_check"]["counts"]["face_tet_quality"] == 64798
    assert rows["candidate"]["first_layer_check"]["counts"]["face_tet_quality"] == 64596
    assert all(r["worst_span"]["layer_area_fraction"] == 0 and r["unsupported_faces"] == 51 for r in rows.values())
    json.dumps(rows, allow_nan=False)
