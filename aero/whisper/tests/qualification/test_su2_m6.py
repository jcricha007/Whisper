"""SU2 half-wing pilot guardrails and interpolation checks."""
import pytest
from whisper.qualification import su2_m6 as m6


def test_intersects_edges_with_point_pressure():
    np = pytest.importorskip("numpy")
    # Extruded diamond, unit chord. Endpoints belong to both branches.
    ring = [(0, 0), (.25, .05), (.5, .1), (1, 0), (.5, -.1), (.25, -.05)]
    xyz = np.array([[x, y, z] for y in (0, 1) for x, z in ring])
    edges = np.array([[i, i+6] for i in range(6)])
    cp = xyz[:, 1] + 10 * xyz[:, 2]
    curves = m6._section(xyz, edges, cp, .25)
    assert curves["upper"] == [(0, .25), (.25, .75), (.5, 1.25), (1, .25)]
    assert curves["lower"] == [(0, .25), (.25, -.25), (.5, -.75), (1, .25)]
    with pytest.raises(ValueError, match="Incomplete"):
        m6._section(xyz, edges, cp, 2)


def test_no_extrapolation():
    score = m6._compare([(.1, 0), (.5, 0), (.9, 0)], [(i/10, 0) for i in range(11)])
    assert score["coverage"] == pytest.approx(.8)
    assert score["samples"] == 9 and not score["passed"]


def test_peak_can_fail_with_small_rms():
    ref = [(i/10, 0) for i in range(11)]
    assert m6._compare(ref, ref)["passed"]
    score = m6._compare([(0, .31)] + ref[1:], ref)
    assert score["rmse"] < .15 and not score["passed"]


def test_pinned_inputs_before_launch(tmp_path):
    (tmp_path / m6.CFG).write_text("SOLVER= EULER")
    with pytest.raises(ValueError, match="Unexpected benchmark input"):
        m6.check_inputs(tmp_path)


def test_changed_capture_rejected_before_analysis(tmp_path):
    p = tmp_path / "solver.log"
    p.write_text("initial")
    m6.seal(tmp_path, m6.KIND)
    p.write_text("changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        m6.review(tmp_path)


def test_two_neighbor_cells_share_refined_faces_and_preserve_boundary():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from whisper.qualification.m6_refine import edge_groups, split, validate

    points = np.array([(x,y,z) for x in range(3) for y in range(2) for z in range(2)], float)
    cells = np.array([[0,4,6,2,1,5,7,3], [4,8,10,6,5,9,11,7]])
    faces = np.array([[0,1,2,3],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]])
    outer = np.concatenate([cells[0, np.delete(faces, 3, axis=0)],
                            cells[1, np.delete(faces, 5, axis=0)]])
    edges, groups = edge_groups(cells)
    assert len(set(groups)) == 4
    for subset in (edges, edges[groups == groups[0]]):
        xyz, volume, boundary = split(points, cells, {"skin": outer}, subset)
        assert validate(xyz, volume, boundary) > 0
        if len(subset) == len(edges):
            assert len(xyz) == 45 and len(volume) == 16 and len(boundary["skin"]) == 40
        with pytest.raises(ValueError, match="Exterior"):
            validate(xyz, volume, {"skin": boundary["skin"][1:]})


def test_replacement_mesh_hash_blocks_launch(tmp_path, monkeypatch):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for name in m6.PINS:
        path = inputs / name
        path.write_bytes(b"fixture")
        monkeypatch.setitem(m6.PINS, name, m6.digest(path))
    exe = tmp_path / "SU2_CFD.exe"
    exe.touch()
    mesh = tmp_path / "arbitrary.su2"
    mesh.write_bytes(b"unreviewed")
    monkeypatch.setattr(m6, "run_process", lambda **kw: pytest.fail("unexpected launch"))
    with pytest.raises(ValueError, match="Unreviewed"):
        m6.run(inputs, tmp_path / "capture", exe, mesh=mesh)


def test_wall_grading_preserves_faces_and_interpolates_from_inner_end():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from whisper.qualification.m6_refine import _grade_sheet, flagged_corners, validate

    xyz = np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],
                    [0,0,1],[1,0,1],[1,1,1],[0,1,1]], float)
    cells = np.arange(8).reshape(1, 8)
    markers = {"wing": cells[:, :4], "outer": cells[:, 4:],
               "sides": np.array([[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]])}
    links = cells.reshape(2, 4).T.copy()
    links[1] = links[1, ::-1]
    points, volume, boundary = _grade_sheet(xyz, cells, markers, links, markers["outer"], (.055, .545))
    np.testing.assert_array_equal(boundary["wing"], markers["wing"])
    np.testing.assert_array_equal(boundary["outer"], markers["outer"])
    np.testing.assert_allclose(np.unique(points[:, 2]), [0, .055, .545, 1])
    assert len(volume) == 3 and validate(points, volume, boundary) == pytest.approx(.055)
    assert flagged_corners(points, volume) == 0
    xyz[6, 2] = -.1
    assert validate(xyz, cells, markers) > 0 and flagged_corners(xyz, cells) == 1
    with pytest.raises(ValueError, match="orientation"):
        _grade_sheet(xyz, cells, markers, links, cells, (.5,))


def test_wake_map_fixed_boundaries_and_monotone():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from whisper.qualification.m6_refine import spread_wake

    z = np.linspace(-.1, .1, 10001)
    xyz = np.column_stack((np.full_like(z, 5), np.ones_like(z), z))
    moved = spread_wake(xyz)
    assert (np.diff(moved[:, 2]) > 0).all()
    assert moved[5001, 2] > 10*z[5001]
    np.testing.assert_allclose(moved[:, 2], -moved[::-1, 2], atol=1e-14)
    np.testing.assert_array_equal(moved[[0,-1]], xyz[[0,-1]])
    xyz[:, 0] = 1.2
    np.testing.assert_array_equal(spread_wake(xyz), xyz)


@pytest.mark.parametrize("triangles", [True, False])
def test_oriented_dual_areas(triangles):
    np = pytest.importorskip("numpy")
    from whisper.qualification.m6_surface import dual_normals

    points = np.array([[0,0,1],[1,0,1],[1,1,1],[0,1,1]], float)
    faces = np.array([[0,1,2],[0,2,3]] if triangles else [[0,1,2,3]])
    normals = dual_normals(points, faces)
    np.testing.assert_allclose(normals.sum(0), [0,0,1])
    np.testing.assert_allclose(normals[:, 2], [1/3,1/6,1/3,1/6] if triangles else [.25]*4)
    with pytest.raises(ValueError, match="reversed"):
        dual_normals(points, faces[:, ::-1])


def test_pressure_and_friction_in_wind_axes_and_body_moments():
    from types import SimpleNamespace
    np = pytest.importorskip("numpy")
    from whisper.qualification.m6_surface import surface_loads

    points = np.array([[.75,.5,1],[.75,.5,-1]])
    normals = np.array([[0,0,1],[0,0,-1]], float)
    cp = np.array([-1., 0.])
    cf = np.array([[.1,0,0],[.1,0,0]])
    a = np.deg2rad(3.06)
    h = SimpleNamespace(lifts=[np.cos(a)-.2*np.sin(a)], drags=[np.sin(a)+.2*np.cos(a)],
                        side_forces=[0], rolling_moments=[.5/.64607],
                        pitching_moments=[-.5/.64607], yawing_moments=[-.1/.64607])
    loads = surface_loads(points, normals, cp, cf, 1., h)
    assert loads["max_absolute_difference"] < 1e-14
    assert loads["friction"]["CD"] == pytest.approx(.2*np.cos(a))
    h.lifts[0] += .1
    assert surface_loads(points, normals, cp, cf, 1., h)["max_absolute_difference"] == pytest.approx(.1)
    with pytest.raises(ValueError, match="area"):
        surface_loads(points, normals, cp, cf, .9, h)
    cf[0, 1] = np.nan
    with pytest.raises(ValueError, match="friction"):
        surface_loads(points, normals, cp, cf, 1., h)


def test_yplus_area_weighting_and_span_boundaries():
    np = pytest.importorskip("numpy")
    from whisper.qualification.m6_surface import SEMISPAN, wall_coverage

    xyz = np.zeros((9, 3))
    xyz[:, 1] = SEMISPAN*np.array([-3e-11, .2, .44, .65, .8, .9, .96, .99, 1.015])
    weights = np.ones(9)
    weights[-1] = 2
    y = np.ones(9)
    y[-1] = 3
    w = wall_coverage(xyz, weights, y)
    assert w["fraction_le_one"] == pytest.approx(.8)
    assert w["mean"] == pytest.approx(1.4)
    assert w["intervals"][-1]["fraction_le_one"] == pytest.approx(1/3)
    assert sum(row["nodes"] for row in w["intervals"]) == 9
    y[0] = -1
    with pytest.raises(ValueError, match="station"):
        wall_coverage(xyz, weights, y)


def test_boundary_balance_checks_orientation_marker_coverage_and_outflow():
    np = pytest.importorskip("numpy")
    from whisper.qualification.m6_surface import boundary_balance

    xyz = np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],
                    [0,0,1],[1,0,1],[1,1,1],[0,1,1]], float)
    faces = np.array([[0,3,2,1],[4,5,6,7],[0,1,5,4],[2,3,7,6],[1,2,6,5],[3,0,4,7]])
    markers = {"WING": faces[:2], "SYMMETRY": faces[2:4], "FARFIELD": faces[4:]}
    centers = np.full((6, 3), .5)
    momentum = np.zeros_like(xyz)
    momentum[:, 0] = 1
    assert boundary_balance(xyz, momentum, faces, centers, markers)["imbalance_fraction"] == 0
    momentum[xyz[:, 0] == 1, 0] = 1.1
    balance = boundary_balance(xyz, momentum, faces, centers, markers)
    assert balance["imbalance_fraction"] == pytest.approx(.1)
    assert balance["markers"]["FARFIELD"]["outgoing_fraction"] == pytest.approx(1.1)
    with pytest.raises(ValueError, match="orientation"):
        boundary_balance(xyz, momentum, faces[:, ::-1], centers, markers)
    with pytest.raises(ValueError, match="duplicate"):
        boundary_balance(xyz, momentum, faces, centers, dict(markers, WING=faces[:3]))
    with pytest.raises(ValueError, match="Incomplete"):
        boundary_balance(xyz, momentum, faces, centers, dict(markers, WING=faces[:1]))
    with pytest.raises(ValueError, match="inflow"):
        boundary_balance(xyz, 0*momentum, faces, centers, markers)


def test_volume_cross_check_rejects_mixed_fields_and_reordered_points():
    np = pytest.importorskip("numpy")
    from whisper.qualification.m6_surface import check_wall_fields

    wing = np.array([[3, 0, 2]])
    xyz = np.arange(12).reshape(4, 3) / 7
    surface = xyz[[0, 2, 3]].astype(np.float32)
    fields = {"Y_Plus": np.arange(4)}
    values = {"Y_Plus": np.array([0, 2, 3])}
    check_wall_fields(wing, xyz, fields, surface, values)
    with pytest.raises(ValueError, match="coordinates"):
        check_wall_fields(wing, xyz, fields, surface[::-1], values)
    with pytest.raises(ValueError, match="Y_Plus"):
        check_wall_fields(wing, xyz, fields, surface, {"Y_Plus": np.array([0, 1, 3])})
