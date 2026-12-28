"""Pressure diagnostics do not select different taps or relax any gate."""
import csv
import json
from pathlib import Path

import pytest

from whisper.qualification.capture import verify
from whisper.qualification.m6_decision import MAX_PEAK, POLICY
from whisper.qualification.m6_ports import nose_bounds, shock_bracket

ROOT = Path(__file__).parents[2] / "validation" / "su2_m6"


def read(name):
    with (ROOT/name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_all_printed_test_pairs_and_partial_scan():
    rows = read("tip/station5-matrix.csv")
    assert [int(row["pdf_page"]) for row in rows] == list(range(334, 364))
    assert [row["table"] for row in rows] == [f"B1-{n}" for n in range(2, 32)]
    index = {row["test"]: row for row in rows}
    assert len(index) == 30
    for prior in read("refinement/station5-sweep.csv"):
        for key, value in index[prior["test"]].items():
            if key != "note":
                assert prior[key] == value
    assert [r["test"] for r in rows if not r["s5_cp45"]] == ["2311"]
    for row in rows:
        assert float(row["s6_cp45"]) - float(row["s6_cp44"]) > .30
    gaps = [abs(float(r["s5_cp45"]) - float(r["s5_cp44"])) for r in rows if r["s5_cp45"]]
    assert max(gaps) == pytest.approx(.007)
    assert sum(g <= .002001 for g in gaps) == 27


def sample_rows():
    return [dict(variant="case", tap=tap, x=(i+1)/100, cp=cp, measured=measured)
            for i, (tap, cp, measured) in enumerate([
                (1, .5, .72), (45, .30, -.18), (2, .55, .55), (44, -.16, -.17),
                *((tap, -.6, -.6) for tap in range(3, 44))])]


def test_no_reuse_of_pressure_readings_or_change_of_scores():
    rows = sample_rows()
    original = [dict(s) for s in rows]
    bound = nose_bounds(rows[::-1], MAX_PEAK)
    assert rows == original
    assert bound["eligible_local_readings"] == 2
    assert bound["ruled_out_station_wide_by_bound"]
    assert bound["minimum_required_dx_over_c"] is None
    assert bound["best_peak_within_first_tenth"] == pytest.approx(.47)
    assert bound["swap_45_44_error"] == pytest.approx(.47)
    rows[-1]["measured"] = .01
    # Only the second receiver can use the third eligible reading.
    assert nose_bounds(rows, MAX_PEAK)["minimum_required_dx_over_c"] == pytest.approx(.43)
    for invalid in (rows[:-1], [*rows[:-1], rows[0]], [*rows[:-1], dict(rows[-1], cp=float("nan"))],
                    [*rows[:-1], dict(rows[-1], variant="other")]):
        with pytest.raises(ValueError):
            nose_bounds(invalid, MAX_PEAK)


def test_bracket_intervals_use_original_taps():
    rows = [dict(variant="case", code="test", eta=.99, x=x, tap=tap, observed=a, nominal=b)
            for x, tap, a, b in [(.14, 37, -.9, -.9), (.18, 36, -.8, -.5), (.22, 35, -.3, -.3)]]
    bracket, = shock_bracket(rows[::-1])
    assert bracket["observed_rise"] == pytest.approx(.6)
    assert bracket["observed_fraction_by_36"] == pytest.approx(1/6)
    assert bracket["nominal_fraction_by_36"] == pytest.approx(2/3)
    for invalid in (rows[:-1], rows + [rows[1]], [*rows[:2], dict(rows[-1], nominal=-1)]):
        with pytest.raises(ValueError):
            list(shock_bracket(invalid))


def test_archived_tip_hold_and_recomputed_brackets():
    root = ROOT/"tip"
    verify(root/"decision", POLICY)
    decision = json.loads((root/"decision/decision.json").read_text(encoding="utf-8"))
    assert not decision["qualified"] and not decision["anvil_eligible"]
    assert set(decision["blockers"]) == {"mass", "pressure", "grid", "domain"}
    pressure = decision["gates"]["pressure"]
    assert (pressure["passed"], pressure["branch_samples"]) == (12, 272)
    assert [r["eta"] for r in pressure["misses"]] == [.90, .99]
    summary = read("tip/summary.csv")
    assert [row["rows"] for row in summary] == ["1201", "1201"]
    assert summary[1]["receipt_sha256"] == decision["candidate"]["receipt_sha256"]
    taps = read("tip/taps.csv")
    for run, check in zip(summary, read("tip/registration/nose-bounds.csv"), strict=True):
        rows = [r for r in taps if r["variant"] == run["variant"]]
        assert len(rows) == 272
        nose = [dict(variant=r["variant"], x=float(r["x_over_c"]), tap=int(r["tap"]),
                     measured=float(r["experiment"]), cp=float(r["su2"])) for r in rows if r["eta"] == "0.9"]
        bound = nose_bounds(nose, MAX_PEAK)
        assert bound["best_peak_within_first_tenth"] > MAX_PEAK
        assert bound["minimum_required_dx_over_c"] == pytest.approx(.81753)
        assert bound["tap45_error"] == pytest.approx(float(check["tap45_error"]), abs=1e-7)
        bracket, = shock_bracket([dict(variant=r["variant"], code="SU2", eta=.99, tap=int(r["tap"]),
                                       x=float(r["x_over_c"]), observed=float(r["experiment"]),
                                       nominal=float(r["su2"])) for r in rows
                                  if r["eta"] == "0.99" and r["side"] == "upper"])
        assert .62 < bracket["nominal_fraction_by_36"] < .63
        assert .19 < bracket["observed_fraction_by_36"] < .20
