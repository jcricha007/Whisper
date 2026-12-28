"""Round ten remains mesh-only even if a budget projection fits."""
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import runpy

import pytest

if not (Path(__file__).resolve().parents[2] / "validation/m6_recovery/level5-stages.json").is_file():
    pytest.skip("Requires the separate WHISPER validation archive (m6_recovery/level5-stages.json)", allow_module_level=True)

np = pytest.importorskip("numpy")
ROOT = Path(__file__).resolve().parents[2]
SEC = runpy.run_path(str(ROOT / "scripts/m6_wall_sectors.py"))
CHECK = runpy.run_path(str(ROOT / "scripts/check_m6_sectors.py"))
REPORT = json.loads(CHECK["MANIFEST"].read_bytes())


def test_returned_openfoam_report():
    from hashlib import sha256

    raw = (SEC["DATA"] / "wall-sectors-native.json").read_bytes()
    assert sha256(raw).hexdigest() == "d22041d975471b31e6731404102ecad50c847096ea00edb236e1a4db11bff799"
    native = json.loads(raw)
    for key in ("source_sha256", "runtime_sha256"):
        assert native[key] == CHECK["PINS"][key]
    assert native["controls_sha256"] == sha256(CHECK["MANIFEST"].read_bytes()).hexdigest()
    assert native["agrees"] is True and native["child_peak_rss_kib"] > 0
    cases = {key + ".msh": (case, b"") for key, case in REPORT["cases"].items()}
    assert CHECK["agrees"](cases, native["cases"])
    for key, (case, _) in cases.items():
        result = native["cases"][key]
        metrics = result["extended_metrics"]
        assert 0 < metrics["minimum_cell_measure_m3"] <= metrics["measure_m3"]
        assert math.isclose(metrics["measure_m3"], case["volume"], rel_tol=1e-4)


def test_joined_spacing_and_height_envelope():
    x, y, distance = SEC["axes"]()
    assert distance.shape == (65, 24)
    assert (np.diff(x) > 0).all() and (np.diff(y, axis=1) > 0).all()
    np.testing.assert_allclose(distance, distance[::-1], rtol=0, atol=0)
    assert distance[0, 1] == pytest.approx(5e-6)
    assert distance[32, 1] == pytest.approx(20.5e-6)
    assert np.all(np.diff(distance[:33, 1]) > 0)
    np.testing.assert_allclose(distance[:, -2], REPORT["wall_thickness"], rtol=1e-12)
    rows = np.diff(distance, axis=1)
    np.testing.assert_allclose(rows[:, :10], rows[:, :1] * 1.3 ** np.arange(10))
    ratio = rows[:, 1:] / rows[:, :-1]
    assert ratio.min() > .99999999 and ratio.max() < 1.30000001
    with pytest.raises(ValueError, match="envelope"):
        SEC["columns"](np.full(65, 5.), rows=21)


def test_cut_join_cannot_pass_connectivity():
    s = SEC["S"]
    index, cells = s["topology"](23, True, shape=(64, 16), transitions=4)
    _, a, b, boundary = s["census"](index, cells, 23, True, shape=(64, 16), transitions=4)
    result = SEC["connectivity"](index, cells, (a, b), boundary[0])
    assert result == dict(connected_cells=13440, seam_faces=[240, 240, 240, 912], ten_row_columns=1024)
    x = index[cells, 0].mean(axis=1)
    keep = (x[a // 6] < 32) == (x[b // 6] < 32)
    with pytest.raises(ValueError, match="Disconnected"):
        SEC["connectivity"](index, cells, (a[keep], b[keep]), boundary[0])


def test_cost_keeps_exterior_and_host_allowance():
    r = REPORT["memory"]
    assert r["equivalent_sectors"] == 14872 and r["exterior_per_cap"] == 29
    assert r["cells_first_ten"] == 14872 * 1024 * 10
    assert r["cells_total"] == 14872 * (13440 + 64 * 29)
    assert r["estimated_gib"] == pytest.approx(8 + r["cells_total"] * 260 / 2**30)
    assert r["within_modeled_budget"] and 63 < r["estimated_gib"] < 64 < r["stress_320_gib"]
    assert r["max_bytes_per_cell"] == 264 and r["area_difference_at_minimum_scale"] > 0
    assert not REPORT["full_wing_admitted"] and not REPORT["flow_started"]
    assert REPORT["unsupported_faces"] == 51 and REPORT["measured_faces"] == 9672
    assert len(REPORT["rejected"]) == 2
    assert all(row["max_nonorthogonality"] > 65 and not SEC["acceptable"](row)
               for row in REPORT["rejected"])
    joined = json.loads((SEC["DATA"] / "joined-wing.json").read_bytes())
    assert not SEC["estimate"]([(2.38, 5.)], joined, 13440, 64)["within_modeled_budget"]
    with pytest.raises(ValueError):
        SEC["estimate"]([(1., math.nan)], joined, 13440, 64)


def test_native_agreement_requires_complete_clean_imports():
    cases, results = {}, {}
    for key, row in REPORT["cases"].items():
        name = key + ".msh"
        cases[name] = (row, b"")
        results[name] = dict(msh_sha256=row["export"]["sha256"], native_count=0,
                             prediction_matches=True, volume_matches=True, native_min=row["min_det"],
                             overrides=[], messages=[], extended_metrics=dict(complete=True, mesh_ok=True,
                                 cells=row["hexes"], maximum_nonorthogonality_deg=row["max_nonorthogonality"]))
    agrees = CHECK["agrees"]
    assert agrees(cases, results)
    for key, value in (("native_count", 1), ("volume_matches", False), ("native_min", .0009),
                       ("overrides", ["0/polyMesh/points"]), ("messages", ["failure"]),
                       ("msh_sha256", "0" * 64), ("prediction_matches", False)):
        bad = deepcopy(results)
        bad[name][key] = value
        assert not agrees(cases, bad)
    results[name]["extended_metrics"]["maximum_nonorthogonality_deg"] = 65.
    assert not agrees(cases, results)
    del results[name]
    assert not agrees(cases, results)


def test_missing_or_replaced_mesh_stops_before_launch(tmp_path):
    first = next(iter(REPORT["cases"]))
    (tmp_path / (first + ".msh")).write_bytes(b"substitute")
    with pytest.raises(ValueError, match="differs"):
        CHECK["main"]([str(tmp_path), "--native"])


@pytest.mark.skipif(not os.getenv("WHISPER_WING_REPLAY"), reason="Requires retained level 4 solve")
def test_regenerate_sectors_and_reopen_in_vtk(tmp_path):
    meshio = pytest.importorskip("meshio")
    pv = pytest.importorskip("pyvista")
    dest = tmp_path / "sectors"
    actual = SEC["run"](Path(os.environ["WHISPER_WING_REPLAY"]), dest)
    assert actual == REPORT
    assert CHECK["main"]([str(dest)]) == 0
    for name, (row, _) in CHECK["controls"](dest).items():
        mesh = meshio.read(dest / name)
        cells = mesh.cells_dict["hexahedron"]
        grid = pv.UnstructuredGrid({pv.CellType.HEXAHEDRON: cells}, mesh.points)
        assert grid.n_cells == row["connected_cells"] == 13440
        assert (grid.cell_quality("scaled_jacobian")["scaled_jacobian"] > .14).all()
        assert (grid.compute_cell_sizes(length=False, area=False)["Volume"] > 0).all()
        skin = grid.extract_surface(algorithm="dataset_surface")
        faces = skin["vtkOriginalPointIds"][skin.faces.reshape(-1, 5)[:, 1:]]
        assert len(faces) == len(mesh.cells_dict["quad"]) == 3392
        assert set(map(tuple, np.sort(faces, axis=1))) == set(map(tuple, np.sort(mesh.cells_dict["quad"], axis=1)))
