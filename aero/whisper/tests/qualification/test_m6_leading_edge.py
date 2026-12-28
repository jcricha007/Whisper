"""Two CAD skins with a shared, conforming leading edge. No wing admission."""
import json
import math
import os
from pathlib import Path
import runpy

import pytest

if not (Path(__file__).resolve().parents[2] / "validation/m6_recovery/level5-stages.json").is_file():
    pytest.skip("Requires the separate WHISPER validation archive (m6_recovery/level5-stages.json)", allow_module_level=True)

np = pytest.importorskip("numpy")
HERE = Path(__file__).resolve().parents[2] / "scripts"
B = runpy.run_path(str(HERE / "m6_leading_edge.py"))
CHECK = runpy.run_path(str(HERE / "check_m6_sectors.py"))
MEM = runpy.run_path(str(HERE / "check_m6_memory.py"))
MANIFEST = CHECK["manifest"](False, True)
REPORT = json.loads(MANIFEST.read_bytes())


def test_captured_bands_match_pinned_inputs_and_native_metrics():
    from hashlib import sha256

    raw = (B["DATA"] / "leading-edge-native.json").read_bytes()
    assert sha256(raw).hexdigest() == "69135d5304a827b60bd3abb1a7e07b681966315845b601c50e272d8bb35a85a1"
    capture = json.loads(raw)
    for key in ("runtime_sha256", "source_sha256"):
        assert capture[key] == CHECK["PINS"][key]
    assert capture["checker_sha256"] == "3b89a942fecac9072cf104d8c36426dcee2b12b83dd5ab75931ffb3a6ed43101"
    assert capture["importer_sha256"] == "133a3cc872a5da4ff159c597ffa5e1afffa2783b4a5283e55bb10c6ab158da13"
    assert capture["stage_sha256"] == B["P"]["digest"](HERE / "m6_stage_study.py")
    assert capture["controls_sha256"] == B["P"]["digest"](MANIFEST)
    cases = {name + ".msh": (row, b"") for name, row in REPORT["cases"].items()}
    assert capture["agrees"] is True and CHECK["agrees"](cases, capture["cases"])
    for name, (expected, _) in cases.items():
        row = capture["cases"][name]
        metrics = row["extended_metrics"]
        assert row["native_count"] == row["predicted_count"] == 0
        assert metrics["measure_m3"] == pytest.approx(expected["volume"], rel=1e-9)
        assert metrics["minimum_cell_measure_m3"] == pytest.approx(expected["min_volume"], rel=1e-9, abs=0)
        assert metrics["maximum_skewness"] < .76
    swapped = dict(zip(cases, reversed(list(capture["cases"].values()))))
    assert not CHECK["agrees"](cases, swapped)


def test_join_rejects_cracks_and_missing_layers():
    a = np.zeros((17, 5, 3))
    assert B["join_halves"]([a, a]).shape == (17, 9, 3)
    broken = a.copy()
    broken[7, 0, 1] += 1e-6
    with pytest.raises(ValueError, match="mismatch"):
        B["join_halves"]([a, broken])
    s = B["S"]
    shape = (16, 8)
    index, cells = s["topology"](17, True, shape=shape, transitions=3)
    mask, p, q, bd = s["census"](index, cells, 17, True, shape=shape, transitions=3)
    columns = B["W"]["SEC"]["BUDGET"]["SPACING"]["straight_columns"]
    assert columns(index, cells, bd[0]).sum() == 128
    assert columns(index, cells[1:], bd[0]).sum() == 127
    with pytest.raises(ValueError, match="Interrupted"):
        B["W"]["SEC"]["connectivity"](index, cells[1:], (p, q), bd[0], shape=shape, cuts=((1, 4),))


def test_band_provenance_and_pitch_controls():
    assert REPORT["surfaces"] == [10, 11] and REPORT["shared_edge"] == 21
    assert REPORT["span_bounds"] == [.005, .995]
    assert not REPORT["full_wing_admitted"] and not REPORT["flow_started"]
    assert REPORT["wall_treatment"] == "wall_function"
    assert REPORT["spacing_sha256"] == B["P"]["digest"](B["DATA"] / "wall-function-spacing.json")
    rejected, accepted = REPORT["tip_controls"]
    assert rejected["pitch_m"] == .0022 and accepted["pitch_m"] == .0015
    assert not rejected["passes_local"] and accepted["passes_local"]
    assert rejected["max_nonorthogonality"] > 65 > accepted["max_nonorthogonality"]
    assert set(REPORT["cases"]) == {"leading_edge", "edge_stress"}
    for key, row in REPORT["cases"].items():
        assert row["hexes"] == row["connected_cells"] == 57120
        assert row["seam_faces"] == [7280, 108]
        assert row["ten_row_columns"] == 4480 and row["outer_faces"] == 560
        assert row["min_first_m"] == (.0012 if key == "edge_stress" else .0024)
        assert row["max_first_m"] == .0024
        assert B["W"]["SEC"]["acceptable"](row) and row["export"]["min_jacobian"] > 0


def test_band_replaces_its_own_area_once_in_planning_estimate(capsys):
    base = json.loads(CHECK["manifest"](True).read_bytes())["memory"]
    row = REPORT["cases"]["leading_edge"]
    remaining = math.ceil((base["measured_area"] - row["wall_area_m2"]) / base["smallest_sector_m2"])
    assert remaining == 11204
    budget = dict(base, cells_first_ten=remaining * 320 + row["ten_row_columns"] * 10,
                  cells_stack_with_cap=remaining * 408 + row["hexes"],
                  exterior_cells=(remaining * 4 + row["outer_faces"]) * 29)
    budget["cells_total"] = budget["cells_stack_with_cap"] + budget["exterior_cells"]
    snap = json.loads((B["DATA"] / "box-memory-host.json").read_bytes())
    result = MEM["screen"]({"memory": budget}, snap["windows"], snap["ubuntu"])
    assert result["required_cells"] == 5944256
    assert result["guest_required_gib"] == pytest.approx(9.72401)
    assert result["fits_snapshot"] and not result["flow_authorized"]
    assert MEM["main"](["--leading-edge", "--recorded"]) == 0
    replay = json.loads(capsys.readouterr().out)
    assert replay["wall_treatment"] == "wall_function" and replay["leading_edge_band"]
    assert replay["screen"] == result
    with pytest.raises(ValueError):
        MEM["with_leading_edge"]({"wall_treatment": "wall_resolved"})


def test_mixed_and_stale_controls_fail_before_launch(tmp_path):
    with pytest.raises(ValueError):
        CHECK["manifest"](True, True)
    with pytest.raises(SystemExit):
        CHECK["main"]([str(tmp_path), "--leading-edge", "--wall-function"])
    (tmp_path / "leading_edge.msh").write_bytes(b"unrelated")
    with pytest.raises(ValueError):
        CHECK["main"]([str(tmp_path), "--leading-edge", "--native"])


@pytest.mark.skipif(not os.getenv("WHISPER_WING_REPLAY"), reason="Requires original M6 capture")
def test_regenerated_band_and_independent_wall_faces(tmp_path):
    meshio = pytest.importorskip("meshio")
    pv = pytest.importorskip("pyvista")
    folder = tmp_path / "band"
    assert B["run"](Path(os.environ["WHISPER_WING_REPLAY"]), folder) == REPORT
    assert CHECK["main"]([str(folder), "--leading-edge"]) == 0
    for name, (row, _) in CHECK["controls"](folder, leading_edge=True).items():
        mesh = meshio.read(folder / name)
        grid = pv.UnstructuredGrid({pv.CellType.HEXAHEDRON: mesh.cells_dict["hexahedron"]}, mesh.points)
        assert grid.n_cells == row["hexes"]
        assert grid.cell_quality("scaled_jacobian")["scaled_jacobian"].min() > .2
        volume = grid.compute_cell_sizes(length=False, area=False)["Volume"]
        assert volume.min() > 0 and volume.sum() == pytest.approx(row["volume"], rel=1e-10)
        skin = grid.extract_surface(algorithm="dataset_surface")
        ids = skin["vtkOriginalPointIds"][skin.faces.reshape(-1, 5)[:, 1:]]
        assert len(ids) == len(mesh.cells_dict["quad"]) == 19816
        assert set(map(tuple, np.sort(ids, axis=1))) == set(map(tuple, np.sort(mesh.cells_dict["quad"], axis=1)))
        groups, counts = np.unique(mesh.cell_data_dict["gmsh:physical"]["quad"], return_counts=True)
        assert dict(zip(groups, counts)) == {1: 4480, 2: 560, 3: 14776}
