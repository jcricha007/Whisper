"""Recompute the fixed-wall comparison, scanner contrasts and local qualification record."""
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path

import pytest

from whisper.qualification.capture import verify
from whisper.qualification.m6_decision import MAX_PEAK, POLICY
from whisper.qualification.m6_interior import TIP, TIP_CORE
from whisper.qualification.m6_ports import nose_bounds, shock_bracket

spec = importlib.util.spec_from_file_location("audit_m6_scanner", Path(__file__).parents[2]/"scripts/audit_m6_scanner.py")
scanner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scanner)
ROOT = scanner.BASE/"tip-core"


def rows(name):
    return scanner.read(ROOT/name)


def test_port_controls_are_paired_by_test_and_exclude_indistinct_readings():
    data = list(scanner.printed())
    expected = list(scanner.statistics(data))
    assert [(r["readable"], r["le_002"]) for r in expected] == [
        (29, 27), (28, 26), (28, 26), (30, 0), (30, 0), (28, 0)]
    assert min(row["minimum"] for row in expected[3:]) > .30
    assert [{k: str(v) for k, v in r.items()} for r in expected] == rows("scanner-splits.csv")
    sections = rows("scanner-fields.csv")
    assert len(sections) == 6
    for r in sections:
        a, b = int(r["first"]), int(r["second"])
        key = f"s{r['section']}_cp"
        for test in ("2308", "2565"):
            record, = [sample for sample in data if sample["test"] == test]
            delta = float(record[key+str(a)])-float(record[key+str(b)])
            assert abs(delta-float(r["tunnel_"+test])) < .001001
    assert float(sections[0]["tunnel_2308"]) == pytest.approx(-.00145)
    assert float(sections[0]["tunnel_2565"]) == pytest.approx(.00068)


@pytest.mark.skipif(not os.getenv("WHISPER_M6_TIP_CORE_RUNS"), reason="Pinned TMR and NASA sources")
def test_original_digital_tables_and_independent_fields():
    root = Path(os.environ["WHISPER_M6_TIP_CORE_RUNS"])
    refs = scanner.read_surfaces(root/"tmr-surface")
    original = scanner.experiments(root/"inputs"/scanner.TAPS, root/"registration-inputs")
    assert [(r["eta"], r["tap"]) for r in original if r["z"] == 0] == [(.8, 1)]
    actual = list(scanner.comparisons(list(scanner.printed()), original, refs, rows("taps.csv")))
    for expected, row in zip(rows("scanner-fields.csv"), actual, strict=True):
        for key, value in row.items():
            if isinstance(value, str):
                assert expected[key] == value
            else:
                assert float(expected[key]) == pytest.approx(value, abs=1e-12)


def test_fixed_surface_load_balance_and_sampling():
    mesh = json.loads((ROOT/"mesh.json").read_bytes())
    assert mesh["after"]["median_mm"] < mesh["before"]["median_mm"]
    assert mesh["after"]["p95_mm"] < mesh["before"]["p95_mm"]
    a, b = rows("summary.csv")
    assert a == scanner.read(scanner.BASE/"tip"/"summary.csv")[-1]
    assert (a["mesh_sha256"], b["mesh_sha256"]) == (mesh["parent"], mesh["sha256"])
    report = json.loads((ROOT/"wall-review.json").read_bytes())
    assert report["source_sha256"] == b["mesh_sha256"] and report["receipt_sha256"] == b["receipt_sha256"]
    wing = report["coverage"]["markers"]["WING"]
    assert wing["requested_faces"] == mesh["wing_faces"]
    assert wing["requested_area"] == wing["y_plus_area"] == 1.
    assert wing["peak_y_plus"] == float(b["yplus_max"])
    assert wing["depth"] == [dict(layers=23, faces=mesh["wing_faces"], area=1.)]
    assert a["rows"] == b["rows"] == "1201"
    assert b["drag_converged"] == b["preliminary_history_passed"] == "True"
    assert b["fraction_le_one"] == "1.0" and float(b["yplus_max"]) < 1
    regions = rows("load-change.csv")
    assert [r["region"] for r in regions] == ["target", "other_tip", "inboard"]
    assert sum(int(r["nodes"]) for r in regions) == mesh["wing_nodes"]
    assert sum(float(r["pressure_counts"]) for r in regions) == pytest.approx(
        1e4*(float(b["pressure_CD"])-float(a["pressure_CD"])), abs=1e-8)
    first, last = rows("pitch.csv")
    assert sum(float(r["pressure_cmy"]) for r in regions) == pytest.approx(
        float(last["pressure_cmy"])-float(first["pressure_cmy"]), abs=1e-11)
    spacing = rows("registration/spacing.csv")
    by_mesh = [[dict(r, variant="") for r in spacing if r["variant"] == v+"-matched"] for v in (TIP, TIP_CORE)]
    assert by_mesh[0] and by_mesh[0] == by_mesh[1]


def test_sealed_hold_and_taps():
    verify(ROOT/"decision", POLICY)
    d = json.loads((ROOT/"decision"/"decision.json").read_bytes())
    summary = rows("summary.csv")
    assert not d["qualified"] and not d["anvil_eligible"]
    assert d["candidate"]["receipt_sha256"] == summary[-1]["receipt_sha256"]
    assert d["candidate"]["variant"] == TIP_CORE
    assert set(d["blockers"]) == {"pressure", "grid", "domain"}
    mass = d["gates"]["mass"]
    assert mass["status"] == "passed" and mass["parent_receipt"] == d["candidate"]["receipt_sha256"]
    history = rows("flux-history.csv")
    assert [int(r["iteration"]) for r in history] == list(range(20))
    assert max(float(r["imbalance"]) for r in history) == mass["max_imbalance"]
    samples = rows("taps.csv")
    identity = []
    for run in summary:
        trial = [r for r in samples if r["variant"] == run["variant"]]
        assert len(trial) == 272
        counts = Counter((r["eta"], r["tap"]) for r in trial)
        assert len(counts) == 271 and counts["0.8", "1"] == 2
        identity.append([(r["eta"], r["tap"], r["side"], r["x_over_c"], r["experiment"]) for r in trial])
        nose = [dict(variant=r["variant"], tap=int(r["tap"]), x=float(r["x_over_c"]),
                     measured=float(r["experiment"]), cp=float(r["su2"])) for r in trial if r["eta"] == "0.9"]
        assert nose_bounds(nose, MAX_PEAK)["best_peak_within_first_tenth"] > MAX_PEAK
        shock, = shock_bracket([dict(variant=r["variant"], code="SU2", eta=.99, tap=int(r["tap"]),
                                     x=float(r["x_over_c"]), observed=float(r["experiment"]), nominal=float(r["su2"]))
                               for r in trial if r["eta"] == "0.99" and r["side"] == "upper"])
        stored, = [r for r in rows("registration/shock-bracket.csv")
                   if r["variant"] == run["variant"] and r["code"] == "SU2"]
        assert shock["nominal_fraction_by_36"] == pytest.approx(float(stored["nominal_fraction_by_36"]))
    assert identity[0] == identity[1]
    x = [r for r in scanner.read(scanner.BASE/"refinement"/"taps.csv")
         if r["variant"] == "cad-series-x-matched" and r["eta"] == "0.99" and r["side"] == "upper"]
    assert [(r["tap"], r["x_over_c"], r["experiment"]) for r in x] == [
        (r["tap"], r["x_over_c"], r["experiment"]) for r in trial
        if r["eta"] == "0.99" and r["side"] == "upper"]
    cp = {int(r["tap"]): float(r["su2"]) for r in x}
    assert (cp[36]-cp[37])/(cp[35]-cp[37]) == pytest.approx(.2227841)
    errors = [r for r in rows("sections.csv") if r["variant"] == summary[-1]["variant"] and r["passed"] == "False"]
    pressure = d["gates"]["pressure"]
    assert pressure["passed"] == 14-len(errors) == 13
    assert len(errors) == 1 and errors[0]["eta"] == "0.9" and errors[0]["side"] == "upper"
    tip = [float(r["peak_abs_error"]) for r in rows("sections.csv")
           if r["eta"] == "0.99" and r["side"] == "upper"]
    assert tip[1] < MAX_PEAK < tip[0]
    assert [(r["eta"], r["side"]) for r in pressure["misses"]] == [(float(r["eta"]), r["side"]) for r in errors]
