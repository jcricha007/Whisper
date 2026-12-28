"""Local M6 registration checks must not change the reported measurements."""
import os
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from whisper.qualification import m6_drag, m6_registration as reg, su2_m6 as m6


def test_geometric_projection_independent_of_pressure_and_bounded():
    curve = np.array([[0, 0, .7], [.01, .01, .3], [.03, .01, -.4]])
    point, distance = reg.nearest_surface(curve, .002, .006)
    assert point == pytest.approx([.004, .004, .54])
    assert distance == pytest.approx(np.sqrt(8e-6))
    curve[:, 2] = [30, 9, 3]
    updated, _ = reg.nearest_surface(curve, .002, .006)
    assert updated[:2] == pytest.approx(point[:2])
    with pytest.raises(ValueError):
        reg.nearest_surface(curve, .1, .02)
    with pytest.raises(ValueError):
        reg.nearest_surface(curve[::-1], .004, .003)


def test_pressure_substitution_preserves_support_and_normalization():
    surface = np.array([[0, 0, 1.], [.23, .023, 1.46], [1., .1, 3.]])
    ref = np.array([[.01, 1], [.37, 1], [.99, 1]])
    rows = list(reg.pressure_substitution(surface, ref, 1))
    assert rows[0]["covered_start"] == .01 and rows[-1]["covered_stop"] == .99
    expected = (.1*m6_drag.COS-m6_drag.SIN)*(.99**2-.01**2)
    assert sum(r["delta_cd"] for r in rows) == pytest.approx(expected)
    assert all(r["delta_cd"] == pytest.approx(r["section_cd"]-r["substituted_cd"]) for r in rows)
    identical = list(reg.pressure_substitution(surface, surface[:, [0, 2]], -1))
    assert all(r["delta_cd"] == 0 for r in identical)
    with pytest.raises(ValueError, match="No common"):
        list(reg.pressure_substitution(surface, ref+1, -1))


def test_tap_pair_order_and_missing_observation():
    rows = [dict(eta=eta, tap=i, x=.001*i, z=.002*i, cp2308=float(i), cp2565=-i)
            for eta in (.90, .96, .99) for i in (44, 45)]
    assert [row["delta2308"] for row in reg.pair_check(rows[::-1])] == [1., 1., 1.]
    for invalid in (rows[:-1], rows + [rows[0]]):
        with pytest.raises(ValueError):
            list(reg.pair_check(invalid))


def test_common_area_and_no_double_counting():
    data = []
    for name, area, value in [("a", .8, .01), ("b", 1., .008)]:
        for axis, limits in [("span", reg.SPAN_LIMITS), ("chord", reg.CHORD_LIMITS)]:
            for start, stop in zip(limits, (*limits[1:], None)):
                data.append(dict(variant=name, partition=axis, start=start, stop=stop, area_m2=area,
                                 pressure_cd=value*((stop or 1.)-start)))
    base, other = reg.pressure_budget(data)
    assert base["gap_counts"] == 0
    assert other["gap_counts"] == pytest.approx(-20)
    assert other["common_gap_counts"] == pytest.approx(0)
    assert other["span_20_80"] == pytest.approx(-12)
    assert other["chord_60_80"] == pytest.approx(-4)
    with pytest.raises(ValueError, match="Incomplete"):
        list(reg.pressure_budget(data[:-1]))
    data[-1]["pressure_cd"] = 0
    with pytest.raises(ValueError, match="Unbalanced"):
        list(reg.pressure_budget(data))


def test_stalled_jst_diagnostic_is_distinct():
    cfg = b"ITER= 999999\nCONV_STARTITER= 10\nJST_SENSOR_COEFF= ( 0.5, 0.02 )\n"
    default = m6.reporting_config(cfg, False, matched=True, mass=True)
    trial = m6.reporting_config(cfg, False, matched=True, mass=True, half_fourth=True)
    assert trial == default.replace(b"0.5, 0.02", b"0.5, 0.01")
    with pytest.raises(ValueError, match="JST"):
        m6.reporting_config(cfg, False, half_fourth=True)
    with pytest.raises(ValueError, match="identical JST"):
        m6_drag.sensitivity({"jst_fourth": .01}, {"jst_fourth": .02})


def test_rise_captures_left_and_right_knots_without_extrapolating():
    curve = np.array([[.1, -1.], [.15, -1.], [.17, -.2], [.2, -.2], [.4, -.3]])
    rise = reg.strongest_rise(curve, .11, .35)
    assert rise["midpoint"] == pytest.approx(.16)
    assert rise["rise"] == pytest.approx(.8)
    with pytest.raises(ValueError, match="window"):
        reg.strongest_rise(curve, .09, .35)


def test_native_tables_and_outer_runs():
    folder = os.environ.get("WHISPER_M6_OUTER_REPLAY")
    if not folder:
        pytest.skip("Set WHISPER_M6_OUTER_REPLAY to replay local measurements and CFD captures.")
    root = Path(folder)
    rows = reg.experiments(root/"inputs"/m6.TAPS, root/"registration-inputs")
    pairs = list(reg.pair_check(rows))
    assert pairs[0]["delta2308"] == pytest.approx(-.00145)
    assert pairs[0]["delta2565"] == pytest.approx(.00068)
    assert all(p["delta2308"] > .38 for p in pairs[1:])
    from whisper.qualification.m6_flux import audit, digest
    sha = digest(root/"observer"/"SU2_CFD.exe")
    for case, name in (("outer", "outer"), ("blend", "outer-recovery-trailing-wake")):
        parent = root/f"phase-{case}-run"
        run = m6.review(parent)
        assert run["variant"] == "cad-"+name and run["jst_fourth"] == .02
        assert not run["qualified"] and run["matched"] and run["drag_converged"]
        assert run["preliminary_history_passed"] and run["marker_mass"]["units"] == "kg/s"
        assert len(run["sections"]) == 14 and sum(s["samples"] for s in run["sections"]) == 272
        assert not any("distorted" in s.lower() for s in run["warnings"])
        summary, series = audit(parent, root/"flux-replays"/parent.name, sha)
        assert len(series) == 20 and summary["mass_passed"]
