import json
import os
from pathlib import Path

import pytest

from whisper.qualification import m6_recovery_run as m
from whisper.qualification.capture import digest, seal

NAMES = ["baseline", "compact20", "strict_quality", "compact20_strict_quality"]


def test_layer_transients_are_separate_from_the_census(tmp_path):
    path = tmp_path / "mesh.log"
    path.write_text("Layer addition iteration 0\nExtruding 30 out of 50 faces.\n"
                    "Added 201 out of 300 cells.\nLayer addition iteration 1\n"
                    "Extruding 29 out of 50 faces.\nAdded 31 out of 300 cells.\n")
    report = m.layer_history(path)
    assert report["largest_drop"] == dict(start=0, end=1, cells=170)
    assert report["passes"][-1]["added"] == 31
    path.write_text(path.read_text() + "Layer addition iteration 2\n")
    assert m.layer_history(path)["status"] == "unavailable"
    assert m.layer_history(tmp_path / "missing")["largest_drop"] is None


def _log():
    lines = ["Layer addition iteration 0", "Checking faces in error :",
             "    non-orthogonality > 65 degrees : 98", "Detected 98 illegal faces",
             "Checking mesh with layer ...", "Checking faces in error :"]
    for i, label in enumerate(m._FACE_CHECKS):
        lines.append(f"    {label} 1e-08 : {7 if i == 2 else 0}")
    lines.extend(["Detected 7 illegal faces", "Extruding 10 out of 40 faces. Removed extrusion at 4 faces.",
                  "Added 30 out of 60 cells."])
    return "\n".join(lines) + "\n"


def test_only_post_layer_errors_are_attributed(tmp_path):
    log = tmp_path / "log"
    log.write_text(_log() + "Layer addition iteration 1\nExtruding 5 out of 40 faces.\nAdded 10 out of 60 cells.\n")
    result = m.layer_history(log)
    first, second = result["passes"]
    assert result["largest_drop"]["cells"] == 20
    assert first["layer_check"]["illegal_faces"] == 7
    assert first["layer_check"]["largest_checks"] == ["face_tet_quality"]
    assert first["layer_check"]["removed_extrusions"] == 4
    assert second["layer_check"] is None


@pytest.mark.parametrize("old,new", [
    ("Detected 7", "Detected 9"),
    ("Removed extrusion at 4", "Removed extrusion at 41"),
    ("faces with face twist", "faces with concavity"),
    ("Checking mesh with layer ...", ""),
    ("Checking mesh with layer ...", "Checking mesh with layer ...\nChecking mesh with layer ..."),
    ("faces with face-decomposition tet quality", "unknown criterion"),
])
def test_inconsistent_layer_check_never_supplies_counts(tmp_path, old, new):
    log = tmp_path / "log"
    log.write_text(_log().replace(old, new))
    assert m.layer_history(log)["passes"][0]["layer_check"] is None


def test_duplicate_addition_and_zero_errors(tmp_path):
    log = tmp_path / "log"
    log.write_text(_log().replace("Detected 7", "Detected 0").replace(": 7", ": 0"))
    assert m.layer_history(log)["passes"][0]["layer_check"]["largest_checks"] == []
    log.write_text(_log() + "Added 10 out of 60 cells.\n")
    assert m.layer_history(log)["status"] == "unavailable"


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    old = tmp_path / "source"
    old.mkdir()
    step = old / "geometry.stp"
    step.write_bytes(b"test data")
    pin = digest(step)
    monkeypatch.setattr(m, "_assets", lambda: [("wing.stp", "geometry.stp", pin)])
    seal(old, m.KIND)
    root = tmp_path / "matrix"
    assert m.prepare(old, root)["pending"] == NAMES
    return root


def test_frozen_matrix_and_source_pins(workspace):
    requests = m.definition(workspace)
    for name, plan in requests.items():
        assert plan.layer_profile == name and plan.mode == "mesh" and plan.surface_level == 5
        assert plan.layer_shrinker == "displacement_laplacian"
    folder = workspace / "definition"
    (folder / "sources/wing.stp").write_bytes(b"changed")
    (folder / "receipt.json").unlink()
    seal(folder, m.DEFINITION)
    with pytest.raises(ValueError, match="source changed"):
        m.review(workspace)


def test_resealed_unsafe_request_is_rejected(workspace):
    folder = workspace / "definition"
    p = folder / "baseline.json"
    p.write_text(json.dumps(json.loads(p.read_bytes()) | {"mode": "solve"}))
    (folder / "receipt.json").unlink()
    seal(folder, m.DEFINITION)
    with pytest.raises(ValueError, match="plan changed"):
        m.review(workspace)


def test_partial_directory_cannot_be_overwritten(workspace):
    (workspace / "meshes/baseline").mkdir(parents=True)
    with pytest.raises(ValueError, match="Unsealed"):
        m.review(workspace)


@pytest.mark.parametrize("field", ["runtime", "surface_sha256"])
def test_controls_must_match(field):
    controls = dict(runtime={"tool": "1" * 64}, surface_sha256="2" * 64)
    with pytest.raises(ValueError, match="changed"):
        m.match_controls(controls, controls | {field: "x"})


@pytest.mark.parametrize("winner", [None, "strict_quality"])
def test_resume_skips_negative_and_positive_results(workspace, monkeypatch, winner):
    seen = []
    monkeypatch.setattr(m, "native_only", lambda _: None)

    def acquire(path, plan, *, sources, **kw):
        assert (sources / "wing.stp").read_bytes() == b"test data"
        assert path.name == plan.layer_profile
        seen.append(path.name)
        path.mkdir(parents=True)
        (path / "receipt.json").write_text("{}")

    def inspect(path, plan):
        return dict(runtime={"bin": "a" * 64}, surface_sha256="b" * 64), dict(
            status="eligible" if plan.layer_profile == winner else "blocked")

    monkeypatch.setattr(m, "acquire_wing", acquire)
    monkeypatch.setattr(m, "inspect_mesh_capture", inspect)
    assert m.advance(workspace, limit=3)["selectable"] == []
    report = m.advance(workspace)
    assert report["status"] == ("screened" if winner else "blocked")
    assert report["selectable"] == ([winner] if winner else [])
    assert m.advance(workspace) == report
    assert seen == NAMES


def test_live_offline_preparation_and_blocked_capture(tmp_path):
    if not os.environ.get("WHISPER_M6_MESH"):
        pytest.skip("Set WHISPER_M6_MESH to the retained level 4 displacement mesh.")
    source = Path(os.environ["WHISPER_M6_MESH"])
    root = tmp_path / "recovery"
    assert m.prepare(source, root)["pending"] == NAMES
    assert digest(root / "definition/sources" / m.STEP_PATH) == m.STEP_SHA256
    plan = m.WingPlan.model_validate(m.read_json(source / "plan.json"))
    _, result = m.inspect_mesh_capture(source, plan)
    assert result["status"] == "blocked" and result["unsupported_faces"] == 51
    assert result["layer_history"]["largest_drop"]["cells"] == 163794
    first = result["layer_history"]["passes"][0]["layer_check"]
    assert first["counts"]["face_tet_quality"] == 64596
    assert first["illegal_faces"] == 69217 and first["removed_extrusions"] == 3402
    assert not result["checks"]["complete_wall_census"]
    assert not result["checks"]["layers_in_every_span_bin"]
    with pytest.raises(ValueError, match="different requested plan"):
        m.inspect_mesh_capture(source, m.baseline())
