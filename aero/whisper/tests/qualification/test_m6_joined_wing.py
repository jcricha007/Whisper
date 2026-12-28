"""Geometry diagnostics have no route into M6 mesh selection or flow."""
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy

import pytest

np = pytest.importorskip("numpy")
ROOT = Path(__file__).resolve().parents[2]
wing = runpy.run_path(str(ROOT / "scripts/m6_joined_wing.py"))
study = wing["PATCH"]["STAGE"]


def record(name):
    return json.loads((ROOT / "validation/m6_recovery" / (name + ".json")).read_bytes())


def test_returned_background_matches_native_matrix_and_staged_recipes():
    background = record("level5-background")
    previous = record("level5-stages")
    for key in ("original_report_sha256", "source_sha256", "surface_sha256", "runtime_sha256"):
        assert background[key] == previous[key]
    assert background["baseline_sha256"] == previous["cases"]["baseline"]["receipt_sha256"]
    cases = background["cases"]
    assert tuple(cases) == study["BACKGROUNDS"]
    for name, result in cases.items():
        files = study["inputs"](name)
        assert result["recipe_sha256"] == sha256(files[study["DICT"]]).hexdigest()
        assert result["background_sha256"] == sha256(files[study["GRID"]]).hexdigest()
        assert result["status"] == "diagnostic" and not result["overrides"]
        if "prediction" in result:
            prediction = study["box_estimate"](study["GRADING"] if name == "original_box" else study["BOUNDED"])
            assert prediction == result["prediction"]
            assert prediction["below_threshold"] == result["native_below_threshold"]
            assert prediction["minimum"] == pytest.approx(result["native_minimum"])
        assert result["extended_metrics"]["complete"] == (name != "original_box")
    snapped = cases["bounded_snapped"]
    assert sum(snapped["reasons"].values()) == snapped["unsupported_faces"] == 63
    assert snapped["layer_history"] is None and snapped["cell_sets"]["added"] == 0


def square():
    wall = np.array([[0, 1, 2], [0, 2, 3]])
    stacks = np.array([[np.r_[face + 4*i, face + 4*(i+1)] for i in range(2)] for face in wall])
    sides = np.array([[a, b, b+4, a+4] for i in (0, 4)
                      for a, b in [(i, i+1), (i+1, i+2), (i+2, i+3), (i+3, i)]])
    return wall, stacks.reshape(-1, 6), sides


def test_two_joined_columns_keep_every_exposed_side():
    wall, prisms, sides = square()
    stacks, boundary = wing["columns"](wall, prisms, sides[::-1], 2)
    assert boundary.tolist() == [[True, True, False], [False, True, True]]
    np.testing.assert_array_equal(stacks[:, -1, 3:], wall + 8)


@pytest.mark.parametrize("fault", ["count", "interface", "split", "collapse", "side"])
def test_cannot_credit_a_partial_or_cracked_layer(fault):
    wall, prisms, sides = square()
    if fault == "count":
        prisms = prisms[:-1]
    if fault == "interface":
        prisms[1, 0] = 9
    if fault == "split":
        prisms[-1, 3] = 99
    if fault == "collapse":
        prisms[-1, 5] = 0
    if fault == "side":
        sides[-1] = sides[0]
    with pytest.raises(ValueError):
        wing["columns"](wall, prisms, sides, 2)


def test_tet_interface_must_match_exactly():
    tets = np.array([[0, 1, 2, 3], [1, 0, 2, 4]])
    top = np.array([[0, 1, 3]])
    outer = np.array([[1, 2, 3], [2, 0, 3], [4, 0, 1], [4, 1, 2], [4, 2, 0]])
    mask = wing["interface"](tets, top, outer)
    assert mask.sum() == 5
    with pytest.raises(ValueError, match="Unmatched"):
        wing["interface"](tets, top, outer[:-1])


def test_rank_deficient_tensor_and_unit_cube():
    vectors = np.array([np.vstack([np.eye(3), -np.eye(3)])] * 3)
    exterior = np.array([[False]*6, [False]*2 + [True]*4, [True]*6])
    np.testing.assert_allclose(wing["_quality"](vectors, exterior), [1, 0, 0])


def test_joined_record_keeps_failed_estimates_and_all_wall_bins():
    r = record("joined-wing")
    assert r["reference_recipe_sha256"] == record("level5-stages")["cases"]["baseline"]["recipe_sha256"]
    assert r["step_sha256"] == wing["STEP_SHA256"]
    wall, estimate = r["wall"], r["determinant_estimate"]
    assert sum(wall["faces_by_bin"]) == wall["faces"] == r["interface_triangles"]
    assert len(wall["area_by_bin"]) == len(wall["span_bins"])-1 == 8
    assert min(wall["area_by_bin"]) > 0
    assert sum(wall["area_by_bin"]) == pytest.approx(wall["measured_area"])
    assert r["prisms"] == r["prism_layers"] * wall["faces"]
    assert r["prisms"] + r["tetrahedra"] == r["total_cells"] < 1500000
    assert r["fluid_volume"] + r["wing_volume"] == pytest.approx(600, abs=1e-8)
    assert sum(estimate["prisms_below_by_layer"]) == estimate["prisms_below"] > 0
    assert estimate["tet_min"] == 0 and estimate["tets_below"] > 0


@pytest.mark.skipif(not os.getenv("WHISPER_WING_REPLAY"), reason="Requires the archived STEP")
def test_live_joined_generation_and_msh_reopen(tmp_path):
    pytest.importorskip("gmsh")
    source = Path(os.environ["WHISPER_WING_REPLAY"]) / "geometry.stp"
    folder = tmp_path / "control"
    result = wing["run"](source, folder)
    assert result == json.loads((folder / "summary.json").read_bytes())
    assert result["msh_sha256"] == wing["digest"](folder / "joined.msh")
    previous = record("joined-wing")
    for key in ("prisms", "tetrahedra", "prism_layers", "interface_triangles", "projected_symmetry_quads"):
        assert result[key] == previous[key]
    assert result["wall"]["faces_by_bin"] == previous["wall"]["faces_by_bin"]
    assert result["boundary_faces"] == previous["boundary_faces"]
    assert result["determinant_estimate"]["prisms_below"] == previous["determinant_estimate"]["prisms_below"]
    with pytest.raises(ValueError, match="fresh"):
        wing["run"](source, folder)
