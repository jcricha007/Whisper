"""Regression checks for assembling, mirroring and auditing M6 skin meshes."""
import json
from pathlib import Path
import runpy

import pytest

if not (Path(__file__).resolve().parents[2] / "validation/m6_recovery/level5-stages.json").is_file():
    pytest.skip("Requires the separate WHISPER validation archive (m6_recovery/level5-stages.json)", allow_module_level=True)

np = pytest.importorskip("numpy")
HERE = Path(__file__).resolve().parents[2] / "scripts"
M = runpy.run_path(str(HERE / "m6_main_skin.py"))
A = runpy.run_path(str(HERE / "review_m6_skin_export.py"))
CHECK = A["CHECK"]


def half():
    i, j = np.mgrid[0:9, 0:17]
    xyz = np.stack([j*.0022, (8-i)*.003, .0001*np.cos(.4*j)], axis=2)
    n = np.zeros_like(xyz)
    n[..., 2] = 1.
    return xyz, n, .0018 + .0004*np.sin(.3*j + .2*i)


def test_slabs_match_monolithic_mesh():
    data = M["mirror"](*half())
    (nodes, cells, boundary), row = M["assemble"](*data)
    (ref, whole, patches), expected = M["B"]["mesh"](*data)
    assert len(nodes) == len(ref) == len(np.unique(nodes, axis=0))
    assert len(cells) == len(whole) == row["hexes"] == row["connected_cells"]
    assert list(map(len, boundary)) == list(map(len, patches))
    for k in ("volume", "min_volume", "min_weight", "min_det", "max_nonorthogonality", "wall_area_m2"):
        assert row[k] == pytest.approx(expected[k], rel=1e-10, abs=0)
    assert row["ten_row_columns"] == 256
    assert row["outer_faces"] == 32
    assert row["shared_slab_faces"] == 216
    assert not (nodes[np.concatenate(boundary), 1] == 0).all(axis=1).any()
    assert 6*len(cells) == 2*row["internal_faces"] + sum(map(len, boundary))


def test_gaps_crossings_and_incomplete_transitions_rejected():
    x, n, h = half()
    x[-1, :, 1] += 1e-7
    with pytest.raises(ValueError, match="mirror"):
        M["mirror"](x, n, h)
    x, n, h = half()
    n[-2, :, 1] = -1.
    with pytest.raises(ValueError, match="crosses"):
        M["mirror"](x, n, h)
    with pytest.raises(ValueError, match="transition"):
        M["template"](10)
    with pytest.raises(ValueError, match="dimensions"):
        M["assemble"](x[:-1], n[:-1], h[:-1])


def test_chord_spacing_preserves_nose_and_aft_station():
    for graded in (True, False):
        v = M["chord_parameters"](np.array([.56, .84, 1.]), 304, graded)
        assert v.shape == (3, 305)
        assert np.diff(v, axis=1).min() > 0
        np.testing.assert_allclose(v[:, -1], .995, atol=1e-12, rtol=0)
        np.testing.assert_allclose(v[:, 4], .006/np.array([.56, .84, 1.]))


def test_vtk_reads_join_and_rejects_wrong_volume(tmp_path):
    gmsh = pytest.importorskip("gmsh")
    pytest.importorskip("pyvista")
    mesh, row = M["assemble"](*M["mirror"](*half()))
    path = tmp_path / "test.msh"
    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        row["export"] = M["S"]["export"](gmsh, path, *mesh)
    finally:
        gmsh.finalize()
    row["root_shared_faces"] = row["shared_slab_faces"]
    result = A["audit"](path, row, True)
    assert result["paired_root_faces"] == 216
    assert result["min_scaled_jacobian"] > 0
    with pytest.raises(ValueError, match="volume"):
        A["audit"](path, dict(row, volume=row["volume"]*2), True)


def test_orphan_and_duplicate_surfaces_rejected():
    q = np.arange(12, dtype=np.int32).reshape(3, 4)
    sides = [A["_keys"](q[:2]), A["_keys"](q[1:, ::-1])]
    A["match_faces"](sides, q[[0, 2]], 1)
    with pytest.raises(ValueError, match="Unmatched"):
        A["match_faces"](sides, q[[0, 0]], 1)
    with pytest.raises(ValueError, match="Unmatched"):
        A["match_faces"](sides + [sides[0]], q[[0, 2]], 1)


@pytest.mark.parametrize("skin, count, expected", [
    ("main_skin", 4341120, 5778148),
    ("both_wings", 6697728, 8933152),
])
def test_published_mesh_and_cost_evidence(skin, count, expected, capsys):
    from hashlib import sha256

    path = CHECK["manifest"](False, skin=skin)
    audit = json.loads(path.with_name(path.stem + "-vtk.json").read_bytes())
    data = json.loads(path.read_bytes())
    row = data["cases"][skin]
    assert audit["controls_sha256"] == sha256(path.read_bytes()).hexdigest()
    assert audit["msh_sha256"] == row["export"]["sha256"]
    assert audit["cells"] == row["hexes"] == row["connected_cells"] == count
    assert audit["volume"] == pytest.approx(row["volume"], rel=1e-6)
    assert audit["min_volume"] > 0 and audit["min_scaled_jacobian"] > 0
    assert audit["exterior_faces"] == row["side_faces"] + row["ten_row_columns"] + row["outer_faces"]
    assert audit["shared_faces"] == row["shared_slab_faces"]
    assert data["step_sha256"] == M["P"]["STEP_SHA256"]
    assert not data["full_wing_admitted"] and not data["flow_started"]
    assert M["W"]["SEC"]["acceptable"](row)
    if skin == "both_wings":
        assert audit["paired_root_faces"] == row["root_shared_faces"] == 8208
        assert data["mirrored"] and max(data["root_shift_m"]) < 1e-5
        before, after = data["root_controls"]
        assert before["max_nonorthogonality"] >= 65 > after["max_nonorthogonality"]
    else:
        assert audit["paired_root_faces"] == 0 and not data["mirrored"]
    mem = runpy.run_path(str(HERE / "check_m6_memory.py"))
    assert mem["main"](["--recorded", "--" + skin.replace("_", "-")]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["wall_treatment"] == "wall_function"
    parts = report["skin_estimate"]
    assert parts["built_cells"] == count
    assert count + parts["estimated_exterior_cells"] + parts["estimated_closure_cells"] == expected
    assert report["screen"]["required_cells"] == expected
    assert report["screen"]["flow_authorized"] is False


def test_check_rejects_wrong_or_replaced_skin(tmp_path):
    for skin in ("both_wings", "main_skin"):
        (tmp_path / (skin + ".msh")).write_bytes(b"replaced")
        with pytest.raises(ValueError, match="differs"):
            CHECK["main"]([str(tmp_path), "--" + skin.replace("_", "-"), "--native"])
    with pytest.raises(ValueError):
        CHECK["manifest"](True, skin="both_wings")
    with pytest.raises(SystemExit):
        CHECK["main"]([str(tmp_path), "--both-wings", "--main-skin"])


def test_stops_before_native_import_if_no_ram(monkeypatch, tmp_path):
    # Exercise the guest and host branches independently of a live WSL session.
    path = tmp_path / "a.msh"
    path.write_bytes(b"mesh")
    fake = dict(profile=lambda *a, **k: dict(bytes_per_cell=1742, fixed_bytes=100),
                GIB=2**30, DATA=tmp_path, PROFILE_SHA256="test",
                windows=lambda: dict(available=8 * 2**30 + 1),
                guest=lambda: dict(available=64 * 2**30, cgroup_available=1))
    monkeypatch.setattr(CHECK["runpy"], "run_path", lambda path: fake)
    with pytest.raises(ValueError, match="needs"):
        CHECK["capacity"](tmp_path, {"a.msh": (dict(hexes=1), b"")})


def test_openfoam_pair_matches_windows_export_and_vtk():
    from hashlib import sha256
    path = CHECK["manifest"](False, skin="both_wings")
    raw = path.with_name("both-wings-native.json").read_bytes()
    assert sha256(raw).hexdigest() == "3e630a817a169c52de801b1a805f645c0f5f0639238e880aadfc7e7de78eb710"
    native = json.loads(raw)
    for key, source in (("controls", path), ("checker", HERE / "check_m6_sectors.py"),
                        ("importer", HERE / "check_m6_wall_patches.py"), ("stage", HERE / "m6_stage_study.py")):
        assert native[key+"_sha256"] == sha256(source.read_bytes()).hexdigest()
    for key in ("source_sha256", "runtime_sha256"):
        assert native[key] == CHECK["PINS"][key]
    name = "both_wings.msh"
    expected = json.loads(path.read_bytes())["cases"]["both_wings"]
    vtk = json.loads(path.with_name("both-wings-vtk.json").read_bytes())
    assert native["agrees"] and CHECK["agrees"]({name: (expected, b"")}, native["cases"])
    result = native["cases"][name]
    metrics = result["extended_metrics"]
    assert result["native_count"] == result["predicted_count"] == 0
    assert metrics["cells"] == vtk["cells"]
    assert metrics["minimum_cell_measure_m3"] == pytest.approx(vtk["min_volume"], abs=0, rel=1e-10)
    assert metrics["measure_m3"] == pytest.approx(vtk["volume"], rel=1e-10)
    assert native["child_peak_rss_kib"] > 0


def test_represented_wall_ends_before_rounded_tips():
    audit = json.loads((M["DATA"] / "both-wings-vtk.json").read_bytes())
    assert audit["wall_nodes"] == 865*609 and audit["root_nodes"] == 609
    assert audit["verified_ten_row_columns"] == audit["wall_quads"] == 525312
    assert audit["mean_corner_first_mm"] == pytest.approx([1.2, 2.4])
    assert not audit["complete_wing_census"]
    bins = audit["represented_columns"]
    assert len(bins) == 8 and all(b["negative"] == b["positive"] for b in bins)
    assert sum(b["positive"]*2 for b in bins) == audit["wall_quads"]
    assert .96 < audit["maximum_semispan_fraction"] < .99
    assert bins[-1] == {"span": [.99, 1], "positive": 0, "negative": 0}


def test_export_reviewer_rejects_a_broken_column():
    (nodes, cells, patches), row = M["assemble"](*M["mirror"](*half()))
    wall = patches[0][:row["ten_row_columns"] // 2]
    A["wall_layers"](nodes, wall, cells)
    cells[len(wall), 0] = cells[len(wall), 1]
    with pytest.raises(ValueError, match="Broken ten-layer"):
        A["wall_layers"](nodes, wall, cells)
