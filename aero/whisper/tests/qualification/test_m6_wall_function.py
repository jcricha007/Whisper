"""Keep the experimental wall function separate from the wall-resolved campaign."""
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy

import pytest

if not (Path(__file__).resolve().parents[2] / "validation/m6_recovery/level5-stages.json").is_file():
    pytest.skip("Requires the separate WHISPER validation archive (m6_recovery/level5-stages.json)", allow_module_level=True)

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
HERE = Path(__file__).resolve().parents[2] / "scripts"
REVIEW = runpy.run_path(str(HERE / "review_m6_wall_function_spacing.py"))
WF = REVIEW["WF"]
CHECK = runpy.run_path(str(HERE / "check_m6_sectors.py"))
MEM = runpy.run_path(str(HERE / "check_m6_memory.py"))
MODEL = json.loads(CHECK["manifest"](True).read_bytes())


def test_layout_has_separate_evidence_and_calibrated_screen(capsys):
    assert CHECK["manifest"](True) != CHECK["manifest"](False)
    assert MEM["main"](["--wall-function", "--recorded"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["wall_treatment"] == MODEL["wall_treatment"] == "wall_function"
    assert MODEL["y_plus_band"] == [30, 300]
    screen = data["screen"]
    assert screen["model_bytes_per_cell"] == 1742 and screen["available_cell_budget"] == 11834983
    assert screen["required_cells"] == 11299 * (408 + 4*29)
    assert screen["guest_required_gib"] == pytest.approx(9.6857552454)
    assert screen["stress_25pct_more_cells_gib"] == pytest.approx(12.08712803)
    assert screen["fits_snapshot"] and not screen["flow_authorized"]
    assert not MODEL["full_wing_admitted"] and not MODEL["flow_started"]
    for row in MODEL["cases"].values():
        for control in [row, *row["endpoint_checks"]]:
            assert control["hexes"] == control["connected_cells"] == 408
            assert control["seam_faces"] == [56, 108] and control["ten_row_columns"] == 32
            assert control["outer_faces"] == 4 and WF["SEC"]["acceptable"](control)


def test_spacing_exploration_preserves_failures_and_limits():
    data = json.loads((WF["DATA"] / "wall-function-spacing.json").read_bytes())
    assert data["source_receipt_sha256"] == json.loads(CHECK["MANIFEST"].read_bytes())["source_receipt_sha256"]
    assert data["unsupported_faces"] == 51 and data["measured_faces"] == 9672
    assert not data["full_wing_admitted"] and not data["flow_started"]
    assert data["uniform_1_7_mm"]["minimum_fraction"] < .99
    assert len(data["span_bins"]) == 8 and len(data["trials"]) == 110
    assert sum(min(row["minimum_fractions"]) >= .99 for row in data["trials"]) == 28
    chosen = data["selected"]
    assert chosen["slope"] == .015 and chosen["target"] == 160
    assert min(chosen["minimum_fractions"]) == max(min(r["minimum_fractions"]) for r in data["trials"])
    for key, value in zip(("lower_friction", "leave_one_out", "higher_friction"),
                          chosen["minimum_fractions"], strict=True):
        assert value == min(data[key]["fraction_by_bin"]) and value >= .99
    assert all(WF["SEC"]["acceptable"](row) for row in data["sites"].values())


@pytest.mark.skipif(not os.getenv("WHISPER_WING_REPLAY"), reason="Requires original retained wing")
def test_spacing_replays_on_retained_wing():
    data = json.loads((WF["DATA"] / "wall-function-spacing.json").read_bytes())
    assert REVIEW["study"](Path(os.environ["WHISPER_WING_REPLAY"])) == data


def test_native_modeled_wall_receipt_matches_the_export_and_runtime():
    path = WF["DATA"] / "wall-function-sectors-native.json"
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == "0c46f29260dabfb0f2e5102fdc076451e1e29e2769919bfc3b79476b275c7db4"
    native = json.loads(raw)
    # This native capture predates --leading-edge. Pin the checker from aadf4e2a.
    assert native["checker_sha256"] == "bca6c06336f751bc7ba16a9d9f4eb35bfd82f02e0443ab3f6cec08b735a0cf05"
    for key, source in (("controls", CHECK["manifest"](True)),
                        ("stage", HERE / "m6_stage_study.py"), ("importer", HERE / "check_m6_wall_patches.py")):
        assert native[key + "_sha256"] == sha256(source.read_bytes()).hexdigest()
    for key in ("source_sha256", "runtime_sha256"):
        assert native[key] == CHECK["PINS"][key]
    cases = {k + ".msh": (v, b"") for k, v in MODEL["cases"].items()}
    assert native["agrees"] and CHECK["agrees"](cases, native["cases"])
    for key, row in native["cases"].items():
        metrics = row["extended_metrics"]
        assert metrics["minimum_cell_measure_m3"] > 0
        assert metrics["measure_m3"] == pytest.approx(cases[key][0]["volume"], rel=1e-4)
        assert metrics["maximum_skewness"] < 1
        assert row["native_min"] > .015
    old = json.loads(CHECK["MANIFEST"].read_bytes())
    assert not CHECK["agrees"]({k + ".msh": (v, b"") for k, v in old["cases"].items()}, native["cases"])


def test_smooth_thickness_meets_common_envelope_in_two_directions():
    first = np.linspace(.0012, .0024, 45).reshape(9, 5)
    x, y, offsets = WF["axes"](first)
    assert (np.diff(x) > 0).all() and (np.diff(y, axis=-1) > 0).all()
    np.testing.assert_allclose(offsets[..., 1], first, rtol=1e-12, atol=0)
    np.testing.assert_allclose(offsets[..., -2], WF["ENVELOPE"], rtol=1e-12, atol=0)
    h = np.diff(offsets, axis=-1)
    ratios = h[..., 1:] / h[..., :-1]
    assert ratios.min() >= 1 - 1e-12 and ratios.max() <= 1.3 + 1e-12
    for bad in (np.zeros(9), np.full(9, np.inf), np.full(10, .002)):
        with pytest.raises(ValueError):
            WF["axes"](bad)


@pytest.mark.parametrize("omit", [True, False])
def test_sparse_spacing_matches_dense_envelope_even_with_isolated_faces(omit):
    x = np.array([[0., 0., 0.], [.002, 0., 0.], [.006, .001, 0.], [.202, 0., 0.]])
    target = np.array([.0012, .0024, .0017, .0022])
    actual = REVIEW["interpolate"](x, target, x, omit_self=omit)
    d = REVIEW["SLOPE"] * np.linalg.norm(x[:, None] - x[None, :], axis=2)
    if omit:
        np.fill_diagonal(d, np.inf)
        bumped = target.copy()
        bumped[0] = .0024
        assert REVIEW["interpolate"](x, bumped, x, omit_self=True)[0] == actual[0]
    else:
        assert (np.abs(actual[:, None] - actual[None, :]) <= d + 1e-15).all()
    expected = .5 * ((target - d).max(axis=1) + (target + d).min(axis=1))
    np.testing.assert_allclose(actual, expected, atol=1e-15, rtol=0)


def test_bad_or_incomplete_input_refused(tmp_path):
    with pytest.raises(ValueError):
        REVIEW["interpolate"]([[0., 0., 0.]], [.002], [[0., 0., 0.]])
    with pytest.raises(ValueError):
        WF["estimate"]({}, {})
    with pytest.raises(ValueError):
        CHECK["main"]([str(tmp_path), "--wall-function", "--native"])


@pytest.mark.skipif(not os.getenv("WHISPER_WING_REPLAY"), reason="Requires the pinned original wing")
def test_export_roundtrip_and_boundary_permutations(tmp_path):
    meshio = pytest.importorskip("meshio")
    pv = pytest.importorskip("pyvista")
    folder = tmp_path / "sectors"
    source = Path(os.environ["WHISPER_WING_REPLAY"]) / "geometry.stp"
    assert WF["run"](source, folder) == MODEL
    assert CHECK["main"]([str(folder), "--wall-function"]) == 0
    with pytest.raises(ValueError):
        CHECK["controls"](folder)
    for name, (row, _) in CHECK["controls"](folder, modeled=True).items():
        mesh = meshio.read(folder / name)
        grid = pv.UnstructuredGrid({pv.CellType.HEXAHEDRON: mesh.cells_dict["hexahedron"]}, mesh.points)
        assert grid.n_cells == row["hexes"]
        assert grid.cell_quality("scaled_jacobian")["scaled_jacobian"].min() > .16
        assert grid.compute_cell_sizes(length=False, area=False)["Volume"].min() > 0
        skin = grid.extract_surface(algorithm="dataset_surface")
        ids = skin["vtkOriginalPointIds"][skin.faces.reshape(-1, 5)[:, 1:]]
        assert len(ids) == len(mesh.cells_dict["quad"]) == 352
        assert set(map(tuple, np.sort(ids, axis=1))) == set(map(tuple, np.sort(mesh.cells_dict["quad"], axis=1)))
