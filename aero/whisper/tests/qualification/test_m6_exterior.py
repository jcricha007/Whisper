"""Full-wing control checks stay independent of production mesh selection."""
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "validation/m6_recovery"
REPAIR = runpy.run_path(str(ROOT / "scripts/m6_exterior.py"))
STUDY = runpy.run_path(str(ROOT / "scripts/m6_prism_spacing.py"))
SPEC = importlib.util.spec_from_file_location("checker", ROOT / "scripts/check_m6_wall_patches.py")
checker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(checker)


def record(name):
    return json.loads((DATA / (name + ".json")).read_bytes())


@pytest.mark.parametrize("name", ["joined-wing", "wall-patches"])
def test_original_native_reports_reconcile_with_controls(name):
    control = record(name)
    result = record(name + "-native")
    assert result["runtime_sha256"] == record("level5-stages")["runtime_sha256"]
    assert result["controls_sha256"] == sha256((DATA / (name + ".json")).read_bytes()).hexdigest()
    assert len(result["receipt_sha256"]) == 64
    for row in result["cases"].values():
        assert row["predicted_count"] == row["native_count"]
        assert row["prediction_matches"] and not row["overrides"]
    if name == "joined-wing":
        row = result["cases"]["joined.msh"]
        assert row["msh_sha256"] == control["msh_sha256"]
        assert row["partition_matches"] and not row["extended_metrics"]["complete"]
        assert row["extended_metrics"]["cells"] == control["total_cells"]
        assert row["extended_metrics"]["measure_m3"] == pytest.approx(control["fluid_volume"], abs=1e-8)
        assert row["native_partition"] == row["predicted_partition"]
        for key, value in row["native_partition"].items():
            assert value == control["determinant_estimate"][key]
    else:
        cases = {e["export"]["file"]: e for p in (control, control["level_tail"])
                 for e in p["patches"].values()}
        assert len(cases) == len(result["cases"]) == 18
        for filename, expected in cases.items():
            row = result["cases"][filename]
            assert row["msh_sha256"] == expected["export"]["sha256"]
            assert row["native_count"] == sum(expected[k] for k in
                                              ("failed_interior", "failed_perimeter", "failed_cap"))
            assert math.isclose(row["native_min"], min(expected["min_det"], expected["min_cap_det"]),
                                rel_tol=1e-4)
            assert row["extended_metrics"]["cells"] == expected["hexes"]
            assert row["extended_metrics"]["complete"] == filename.startswith("level_tail_edge_control_")


def test_subdivision_preserves_signed_volume_and_faces():
    points = np.vstack([np.zeros(3), np.eye(3), np.full(3, .25)])
    parent = np.array([[0, 1, 2, 3]])
    children = REPAIR["split"](parent, 4)
    xyz = points[children]
    np.testing.assert_allclose(np.linalg.det(xyz[:, 1:] - xyz[:, :1]), np.full(4, .25))
    triangles = children[:, REPAIR["FACES"]].reshape(-1, 3)
    faces, counts = np.unique(np.sort(triangles), axis=0, return_counts=True)
    assert (counts == 2).sum() == 6
    assert {tuple(row) for row in faces[counts == 1]} == {
        tuple(sorted(face)) for face in REPAIR["FACES"]}


def test_fixed_vertices_never_move():
    nodes = np.vstack([np.zeros(3), np.eye(3)])
    original = nodes.copy()
    result = REPAIR["adjust"](nodes, np.array([[0, 1, 2, 3]]), np.zeros((1, 4), dtype=bool),
                              [0], np.ones(4, dtype=bool), np.zeros(4, dtype=bool))
    assert not len(result)
    np.testing.assert_array_equal(original, nodes)


@pytest.mark.parametrize("fault", ["wing", "volume", "tet", "row", "count"])
def test_control_rejects_drift(fault):
    original, test = record("joined-wing"), record("exterior-wing")
    REPAIR["verify_control"](original, test, test["edits"])
    if fault == "wing":
        test["wall"]["faces"] -= 1
    elif fault == "volume":
        test["fluid_volume"] -= 1e-5
    elif fault == "tet":
        test["determinant_estimate"]["tets_below"] = 1
    elif fault == "row":
        test["determinant_estimate"]["prisms_below_by_layer"][0] -= 1
    else:
        test["tetrahedra"] -= 1
    with pytest.raises(ValueError):
        REPAIR["verify_control"](original, test, test["edits"])


def test_orientation_and_cell_centres():
    base = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    points = np.vstack([base, base + [0., 0., 1.]])
    np.testing.assert_allclose(STUDY["prism_centres"](points[None]), [[1/3, 1/3, .5]])
    with pytest.raises(ValueError, match="pyramid"):
        STUDY["prism_centres"](points[None, [0, 2, 1, 3, 5, 4]])
    with pytest.raises(ValueError, match="Non-manifold"):
        STUDY["_pairs"](np.array([[1, 2], [2, 1], [1, 2]]))


def test_weight_rejects_non_bracketing_cells():
    normal = np.array([[0., 0., 1.]])
    mid = np.zeros_like(normal)
    assert STUDY["_low_weight"](mid, normal, -normal, .01 * normal)[0]
    assert not STUDY["_low_weight"](mid, normal, -normal, normal)[0]
    with pytest.raises(ValueError):
        STUDY["_low_weight"](mid, normal, normal, 2 * normal)


def test_prism_study_separates_sampled_area_from_native_counts():
    report = record("prism-spacing")
    assert report["identical_prism_corners"]
    for name, data in report["weights"].items():
        assert data["msh_sha256"] == record(name)["msh_sha256"]
        assert (sum(data["prism_sides_by_row"]) + sum(data["prism_caps_by_pair"])
                + data["mixed"] + data["tetrahedron_pairs"]) == data["total"] == 79
    native = record("joined-wing-native")["cases"]["joined.msh"]
    assert any("small interpolation weight" in m and m.endswith(" 79") for m in native["messages"])
    profiles = report["spacing"]["profiles"]
    assert profiles["original"]["below_by_row"] == native["native_partition"]["prisms_below_by_layer"]
    assert profiles["original"]["failed"] < profiles["level_tail"]["failed"]
    assert profiles["uniform_ten"]["first_height"] > 500 * profiles["original"]["first_height"]
    assert profiles["fixed_first_ten"]["columns_clear"] == 0
    for sample in report["spacing"]["samples"]:
        assert 0 <= sample["minimum_fraction"] == min(sample["sampled_area_by_bin"]) <= 1
        assert sample["projected_prisms_ten_rows"] == 10 * 21830 * sample["edge_divisor"]**2


def test_exterior_hash_and_dispatch(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(checker.subprocess, "run",
                        lambda args: calls.append(args) or SimpleNamespace(returncode=2))
    (tmp_path / "exterior.msh").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="differs"):
        checker.main([str(tmp_path), "--exterior", "--native"])
    with pytest.raises(SystemExit):
        checker.main([str(tmp_path), "--exterior", "--joined"])
    monkeypatch.setattr(checker, "joined_control", lambda path, name: {name: (record("exterior-wing"), b"x")})
    monkeypatch.setattr(checker, "os", SimpleNamespace(name="nt"))
    monkeypatch.setitem(checker.LAUNCH, "_mapped", lambda prefix, path: path.name)
    assert checker.main([str(tmp_path), "--exterior"]) == 0 and not calls
    assert checker.main([str(tmp_path), "--exterior", "--native"]) == 2
    assert len(calls) == 1 and calls[0][-3:] == [tmp_path.name, "--native", "--exterior"]


@pytest.mark.skipif(not os.getenv("WHISPER_JOINED_MSH"), reason="Needs the original Windows joined mesh")
def test_live_exterior_and_spacing(tmp_path):
    source = Path(os.environ["WHISPER_JOINED_MSH"])
    out = tmp_path / "control"
    result = REPAIR["run"](source, out)
    assert result["msh_sha256"] == record("exterior-wing")["msh_sha256"]
    assert checker.main([str(out), "--exterior"]) == 0
    report = STUDY["run"](source, out / "exterior.msh")
    assert report == record("prism-spacing")


@pytest.mark.parametrize("condition", ["clean", "missing", "inverted", "open"])
def test_orientation_comparison_requires_positive_volume_evidence(tmp_path, monkeypatch, condition):
    from whisper import execution
    expected = dict(record("wall-patches")["patches"]["graded_mid"], orientation_baseline=563)
    calls = []

    def process(**kw):
        calls.append(kw["command"])
        text = "OPENFOAM=2612 www.openfoam.com\n"
        if len(calls) == 2:
            text += "cells: 1044\n"
            if condition != "missing":
                text += "Min volume = 1e-12. Max volume = 1e-6. Total volume = 1e-4.\n"
            if condition == "inverted":
                text += "***Zero or negative cell volume detected.\n"
            elif condition == "open":
                text += "***Open cells found, max cell openness: 1\n"
            text += "Failed 1 mesh checks.\n"
        kw["stdout_path"].write_text(text + "End\n")
        return SimpleNamespace(status=SimpleNamespace(value="completed"), return_code=0)

    monkeypatch.setattr(execution, "run_process", process)
    result = checker.acquire(tmp_path / "case", SimpleNamespace(root="foam"), expected, b"data")
    assert calls[0][-3:] == ["gmshToFoam", "-keepOrientation", "control.msh"]
    assert calls[1][-3:] == ["checkMesh", "-allGeometry", "-allTopology"]
    assert checker.COMMANDS["convert"] == ["gmshToFoam", "control.msh"]
    assert result["previous_negative_volumes"] == 563
    assert result["positive_volume_check"] == (condition == "clean")
    assert not result["prediction_matches"] and not result["extended_metrics"]["complete"]


@pytest.mark.skipif(not os.getenv("WHISPER_M6_PATCHES"), reason="Needs the original Windows patch exports")
def test_live_orientation_sign_counts():
    import gmsh
    folder = Path(os.environ["WHISPER_M6_PATCHES"])
    selected = checker.orientation_controls(folder)
    assert len(selected) == 6
    # Compare aggregate counts only. The native summaries do not contain
    # a per-cell correspondence for the negative volume messages.
    sides = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        for name in checker.controls(folder):
            gmsh.clear()
            gmsh.open(str(folder / name))
            mesh = gmsh.model.mesh
            tags, xyz, _ = mesh.getNodes()
            nodes = np.full((int(tags.max()) + 1, 3), np.nan)
            nodes[tags] = xyz.reshape(-1, 3)
            cells = nodes[mesh.getElementsByType(5)[1].reshape(-1, 8)]
            faces = cells[:, sides]
            normals = np.cross(faces[:, :, 2] - faces[:, :, 0], faces[:, :, 3] - faces[:, :, 1])
            offset = faces[:, :, 0] - cells.mean(axis=1)[:, None]
            suspect = ((normals * offset).sum(axis=2) < 0).any(axis=1)
            assert suspect.sum() == (selected[name][0]["orientation_baseline"] if name in selected else 0)
    finally:
        gmsh.finalize()
