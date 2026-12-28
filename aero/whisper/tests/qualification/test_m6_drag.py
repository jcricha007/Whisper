"""Controlled CAD domain and pressure attribution checks."""
import pytest

np = pytest.importorskip("numpy")
from whisper.qualification import m6_drag as drag
from whisper.qualification import m6_mixed as mixed
from whisper.qualification import su2_m6 as m6


def test_matched_schedule_changes_only_budget_and_start():
    original = b"ITER= 999999\nCONV_STARTITER= 10\nCONV_CAUCHY_EPS= 1E-6\n"
    expected = b"ITER= 1800\nCONV_STARTITER= 1200\nCONV_CAUCHY_EPS= 1E-6\n"
    assert m6.reporting_config(original, False, matched=True) == expected + m6.WHISPER_HISTORY_OVERRIDE
    with pytest.raises(ValueError, match="Choose one"):
        m6.reporting_config(original, True, matched=True)
    with pytest.raises(ValueError, match="serial"):
        m6.run(None, None, None, mesh="grid", matched=True, threads=6)


def test_nested_shells_keep_points_and_share_all_inner_interfaces():
    # Half octahedron, with alternating input orientations.
    x = np.array([[1, 0, 0], [0, 0, 1], [-1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    origin = [.5733, 0., 0.]
    x += origin
    skin = np.array([[0, 1, 4], [2, 1, 4], [2, 3, 4], [0, 3, 4]])
    a, p, q, end = mixed.shell_geometry(x, skin, 7)
    b, r, s, outer = mixed.shell_geometry(x, skin, 14)
    np.testing.assert_array_equal(a[:len(x)], x)
    np.testing.assert_array_equal(b[:len(a)], a)
    np.testing.assert_array_equal(r[:len(p)], p)
    np.testing.assert_array_equal(s[:len(q)], q)
    np.testing.assert_array_equal(r[len(p):len(p)+len(skin), :3], end)
    np.testing.assert_allclose(b[outer]-origin, 2*(a[end]-origin))
    assert (b[s, 1] == 0).all()
    assert mixed.prism_minimum(b[r]).min() > 0
    x[2, 1] = .05
    with pytest.raises(ValueError, match="symmetry"):
        mixed.shell_geometry(x, skin, 7)


def test_sensitivity_rejects_mismatched_inputs_and_marks_unequal_budgets():
    section = dict(eta=.5, side="upper", taps=[[.1, .2, .3]]*272)
    base = dict(matched=True, threads=1, execution=dict(sha256="same"), rows=1201,
                variant="cad-refined", cl=.27, cd=.02, sections=[section],
                surface_loads=dict(reference_area_m2=.76, pressure=dict(CD=.015), friction=dict(CD=.005)))
    other = dict(base, rows=1300, cd=.021, sections=[dict(section, taps=[[.1, .2, .4]]*272)])
    result = drag.sensitivity(base, other)
    assert not result["equal_budget"]
    assert result["tap_rms_change"] == pytest.approx(.1)
    assert result["delta_cd_pct"] == pytest.approx(5)
    with pytest.raises(ValueError, match="executable"):
        drag.sensitivity(base, dict(other, execution=dict(sha256="changed")))
    with pytest.raises(ValueError, match="support"):
        drag.sensitivity(base, dict(other, sections=[dict(section, side="lower")]))


def test_partial_triangles_are_clipped_not_assigned_by_centroid():
    d = np.array([[-1, 1, 1], [-1, -1, 1], [-1, 0, 1], [1, 1, 1], [-1, -1, 0]])
    np.testing.assert_allclose(drag.below_plane(d), [.25, .75, .5, 0., 1.])


def test_dual_partition_sums_and_detects_incorrect_expected_drag():
    xyz = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
    faces = [np.array([[0, 1, 2, 3]])]
    cuts = [dict(plane=y, leading=0., trailing=1.) for y in (.1, .9)]
    expected = -drag.SIN
    rows = list(drag.pressure_regions(xyz, faces, np.ones(4), 1., expected, cuts))
    chord = [r for r in rows if r["partition"] == "chord"]
    assert sum(r["pressure_cd"] for r in chord) == pytest.approx(expected)
    assert chord[0]["pressure_cd"] == pytest.approx(.02*expected)
    pitch = .25/.64607
    rows = list(drag.pressure_regions(xyz, faces, np.ones(4), 1., expected, cuts, expected_pitch=pitch))
    for axis in ("span", "chord"):
        assert sum(r["pressure_cmy"] for r in rows if r["partition"] == axis) == pytest.approx(pitch)
    assert rows[len(drag.SPAN_LIMITS)]["pressure_cmy"] == pytest.approx(-.02*pitch)
    with pytest.raises(ValueError, match="nodal pitch"):
        list(drag.pressure_regions(xyz, faces, np.ones(4), 1., expected, cuts, expected_pitch=0.))
    with pytest.raises(ValueError, match="disagrees"):
        list(drag.pressure_regions(xyz, faces, np.ones(4), 1., 0., cuts))


def test_pressure_force_and_lever_terms():
    def case(fz, arm):
        moment = -fz*arm/.64607
        p = dict(CL=fz/drag.COS, CD=0., CMy=moment)
        return dict(variant="trial", receipt_sha256="test", cd=0., cmy=moment,
                    surface_loads=dict(pressure=p, friction=dict(CD=0., CMy=0.)))
    a, b = case(.2, .3), case(.3, .2)
    first, second = drag.pitch_budget([a,b])
    assert first["effective_x_m"] == pytest.approx(.55)
    assert second["delta_force_cmy"] == pytest.approx(-.025/.64607)
    assert second["delta_arm_cmy"] == pytest.approx(.025/.64607)
    with pytest.raises(ValueError, match="lever"):
        list(drag.pitch_budget([case(0., .1)]))


def test_section_field_shape_split_is_additive_and_symmetric():
    x = np.array([0., .3, .8, 1., .6, .2])
    z = np.array([0., .1, .07, 0., -.08, -.07])
    cp = np.array([1., -1., -.2, .1, .05, .2])
    a = drag.profile(x, z, cp, .5)
    b = drag.profile(x*1.02, z*1.1, cp*.8, .5)
    for u, v in zip(drag.section_drag(a, b), drag.section_drag(b, a), strict=True):
        assert u["section_cd"] - u["reference_cd"] == pytest.approx(u["cp_term"] + u["shape_term"])
        for key in ("cp_term", "shape_term"):
            assert u[key] == pytest.approx(-v[key])
    for row in drag.section_drag(a, drag.profile(x, z, cp*2, .5)):
        assert row["shape_term"] == pytest.approx(0)
        assert row["cp_term"] == pytest.approx(row["reference_cd"])


def test_optional_matched_native_replay():
    """The on-disk matrix keeps the raw SU2 captures outside the repository."""
    import os
    from pathlib import Path
    from whisper.qualification.m6_references import finest_forces

    raw = os.environ.get("WHISPER_M6_CAD_REPLAY")
    if not raw:
        pytest.skip("Set WHISPER_M6_CAD_REPLAY to the matched study directory.")
    root = Path(raw)
    assert len(finest_forces(root / "tmr-surface")) == 5
    base = m6.review(root / "study-refined")
    points, cells, markers = mixed.read_grid(root / "study-refined" / m6.MESH)
    for case in ("refined", "deep", "fine", "edges", "far2", "far4"):
        folder = root / ("study-" + case)
        result = base if case == "refined" else m6.review(folder)
        assert result["variant"] == "cad-" + case and not result["qualified"]
        assert result["matched"] and result["threads"] is None
        assert result["drag_converged"] and result["preliminary_history_passed"]
        assert not any("distorted" in line.lower() for line in result["warnings"])
        assert result["rows"] == m6.MATCHED_START + 1
        assert drag.sensitivity(base, result)["equal_budget"]
        layers = result["wall"]["prism_stacks"]
        assert len(layers) == 8 and {row["layers"] for row in layers} == {21}
        assert sum(row["faces"] for row in layers) == m6.VARIANTS["cad-"+case][1][1]
        if case in ("deep", "refined"):
            original = root / ("cad-" + case + "-run") / "history.csv"
            assert (folder / "history.csv").read_bytes().startswith(original.read_bytes())
        if case in ("far2", "far4"):
            expanded, extended, groups = mixed.read_grid(folder / m6.MESH)
            np.testing.assert_array_equal(expanded[:len(points)], points)
            np.testing.assert_array_equal(extended[10], cells[10])
            np.testing.assert_array_equal(extended[13][:len(cells[13])], cells[13])
            np.testing.assert_array_equal(groups["WING"][5], markers["WING"][5])
            assert result["surface_loads"]["reference_area_m2"] == base["surface_loads"]["reference_area_m2"]
            points, cells = expanded, extended
