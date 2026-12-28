"""Checks for the local ONERA recovery, shock and wedge experiments."""
import os
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
from whisper.qualification import m6_drag as drag, m6_mixed as mesh, m6_registration as reg


def test_interface_limiter_is_local_and_rejects_collapsed_core():
    points = np.vstack([np.zeros(3), np.eye(3), [2., 2., 2.]])
    tets = np.array([[0, 1, 2, 3]])
    nodes = np.array([3, 4])
    move = np.array([[0., 0., -1.1], [0., .1, 0.]])
    offset, info = mesh.limit_interface(points, tets, nodes, move)
    assert offset[0, 2] == pytest.approx(-.88)
    assert info["shortened_stacks"] == 1
    assert info["minimum_tet_ratio"] == pytest.approx(.12)
    np.testing.assert_array_equal(offset[1], move[1])
    with pytest.raises(ValueError, match="Invalid original"):
        mesh.limit_interface(points, tets[:, [1, 0, 2, 3]], nodes, move)
    with pytest.raises(ValueError, match="Cannot preserve"):
        mesh.limit_interface(points, tets, nodes, move*100)


def test_wedge_support_and_parent_pin(tmp_path):
    pytest.importorskip("scipy")
    eta = np.array([.44, .44, .44, .44, .99])
    y = eta*reg.SEMISPAN
    chord = .810492 - .29642*y
    x = .57735*y + np.array([.50, .99, 1.4, .99, .99])*chord
    z = np.array([.02, .001, .001, .15, .001])*chord
    expected = [1., 1/.91, 1., 1., 1.]
    for sign in (-1, 1):
        assert mesh.aft_scale(x, y, sign*z) == pytest.approx(expected)
    source = tmp_path/"wrong.su2"
    source.write_bytes(b"unknown")
    with pytest.raises(ValueError, match="parent"):
        mesh.closure_grid(source, tmp_path/"trial.su2")


def test_wedge_pressure_split_and_order_check():
    a = np.array([[0., 0., 1.], [1., 0., 1.], [0., 1., 1.]])
    b = a.copy()
    b[1, 2] += .2
    face = np.array([[0, 1, 2]])
    pa, pb = np.ones(3), 2*np.ones(3)
    ca, cb = -.5*drag.SIN, .2*drag.COS-drag.SIN
    data = (a, face, pa, 1., ca)
    diff = drag.wedge_effect(data, (b, face, pb, 1., cb))
    assert diff["shape_counts"] == pytest.approx(1500*drag.COS)
    assert diff["field_counts"] + diff["shape_counts"] == pytest.approx(1e4*(cb-ca))
    with pytest.raises(ValueError, match="correspondence"):
        drag.wedge_effect(data, (b, face[:, ::-1], pb, 1., cb))
    with pytest.raises(ValueError, match="Inconsistent"):
        drag.wedge_effect(data, (b, face, pb, 1., 0.))


def test_nearest_band_keeps_original_tap_and_clips_to_support():
    # Nonmonotone pressure with two crossings and a flat segment.
    curve = np.array([[0., 1.], [.25, 0.], [.50, 0.], [1., 1.]])
    assert reg.nearest_band_x(curve, .1, .5) == pytest.approx(.12)
    assert reg.nearest_band_x(curve, .55, .5) == pytest.approx(.74)
    assert reg.nearest_band_x(curve, .33, 0.) == .33
    assert reg.nearest_band_x(curve, .5, 2.) is None
    with pytest.raises(ValueError):
        reg.nearest_band_x(curve, -.1, 0.)
    with pytest.raises(ValueError):
        reg.nearest_band_x(curve[::-1], .1, 0.)


def test_display_grid_and_pressure_offsets_respect_support():
    curve = np.array([[0., 0., .5], [.2, .04, -.5], [1., 0., 0.]])
    section = dict(plane=.99*reg.SEMISPAN, leading=.7, trailing=1.16, upper=curve)
    root = dict(section, plane=.20*reg.SEMISPAN)
    assert not list(reg.recovery("test", [root], {}))
    rise, = reg.recovery("test", [root], {}, inboard=True)
    assert .49 <= rise["midpoint"] <= .74
    assert len(list(reg.upper_windows("test", [root], {}, inboard=True))) == 121
    refs = {"sample": {(.99, "upper"): np.array([[.14, .1], [.23, .1]])}}
    data = list(reg.upper_windows("test", [section], refs))
    assert data[0]["x"] == .14 and data[-1]["x"] == .23
    assert all(d["sample"] == .1 for d in data)
    obs = [dict(eta=.99, tap=36, x=.18, cp2308=-.5)]
    su2, published = reg.port_offsets("test", [section], refs, obs)
    assert su2["nominal"] == pytest.approx(-.4)
    assert su2["dx_on_mesh_mm"] == pytest.approx(.016*460)
    assert published["nearest_x"] is None and published["dx_over_c"] is None
    assert obs[0]["x"] == .18


def test_replay_shock_study():
    path = os.environ.get("WHISPER_M6_SHOCK_REPLAY")
    if not path:
        pytest.skip("Set WHISPER_M6_SHOCK_REPLAY to the sealed M6 study directory")
    from whisper.qualification import m6_flux, su2_m6
    root = Path(path)
    sections = reg.nasa_sections(root/"registration-inputs")
    assert sections["airfoil.txt"][-1, 1] == .0007052
    assert sections["foilmod.txt"][-1, 1] == 0.
    sha = m6_flux.digest(root/"observer"/"SU2_CFD.exe")
    for case, variant in [("mid", "outer-recovery-trailing-wake-mid"),
                          ("shock", "outer-cap-shock-ports"), ("edge", "closure"),
                          ("tight", "outer-cap-shock-ports-tight")]:
        capture = root/f"phase-{case}-run"
        run = su2_m6.review(capture)
        assert run["variant"] == "cad-"+variant
        assert run["matched"] and run["drag_converged"] and run["preliminary_history_passed"]
        assert run["jst_fourth"] == .02 and not run["qualified"]
        assert not any("distorted" in s.lower() for s in run["warnings"])
        assert len(run["sections"]) == 14 and sum(s["samples"] for s in run["sections"]) == 272
        assert {(s["eta"], s["side"]) for s in run["sections"] if not s["passed"]} == {
            (.90, "upper"), (.99, "upper")}
        assert max(s["rmse"] for s in run["sections"]) < .15
        summary, history = m6_flux.audit(capture, root/"flux-replays"/capture.name, sha)
        assert len(history) == 20 and summary["mass_passed"]
