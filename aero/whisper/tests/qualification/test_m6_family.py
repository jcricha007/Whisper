"""Systematic grid admission and station 5 pressure bookkeeping."""
import csv
import os
from pathlib import Path

import numpy as np
import pytest

from whisper.qualification import m6_family as family, m6_ports as ports, m6_registration as reg
from whisper.qualification import su2_m6 as m6
from whisper.qualification.capture import verify
from whisper.qualification.m6_mixed import shell_geometry


def test_series_heights_and_extent():
    assert family.INBOARD not in family.LEVELS and family.INBOARD not in family.EXTENSIONS
    assert family.COUNTS[family.INBOARD] == family.COUNTS["cad-series-f"]
    assert family.CORES[family.INBOARD] != family.CORES["cad-series-f"]
    assert set(family.COUNTS) == {k for k in m6.VARIANTS if k.startswith("cad-series-")}
    for level, (_, _, n, first, shells) in family.LEVELS.items():
        h = family.heights(n, first)
        assert h[0] == pytest.approx(first*1e-6)
        assert h[-1] == pytest.approx(.00284)
        assert np.all(np.diff(h) > 0)
        assert family.COUNTS[level] == shells
    assert [family.COUNTS["cad-series-f"+s] for s in ("", "2", "4")] == [9, 18, 27]
    with pytest.raises(ValueError):
        family.heights(1, 1.)


def test_inboard_comparison_keeps_every_tap_and_equal_budgets():
    root = Path(__file__).parents[2]/"validation/su2_m6/inboard"
    with (root/"summary.csv").open(newline="") as stream:
        baseline, local, fine = csv.DictReader(stream)
    with (root/"taps.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3*272
    assert local["mesh_sha256"] == m6.VARIANTS[family.INBOARD][0]
    assert local["variant"] == family.INBOARD+"-matched"
    support = []
    for result in (baseline, local, fine):
        assert int(result["rows"]) == 1201
        taps = [r for r in rows if r["variant"] == result["variant"]]
        assert len(taps) == 272
        assert max(float(t["abs_cut_delta"]) for t in taps) < 1e-7
        support.append([(t["eta"], t["side"], t["tap"], t["x_over_c"], t["experiment"]) for t in taps])
    assert support[0] == support[1] == support[2]


def test_shell_prefix_and_scaling():
    # Half octahedron with rim on y=0.
    center = np.array([.5733, 0., 0.])
    points = center + np.array([[0.,1.,0.], [1.,0.,0.], [0.,0.,1.], [-1.,0.,0.], [0.,0.,-1.]])
    faces = np.array([[0,1,2], [0,2,3], [0,3,4], [0,4,1]])
    previous = None
    for n in (9, 18, 27):
        xyz, prisms, sides, far = shell_geometry(points, faces, n, per_doubling=9)
        assert np.linalg.norm(xyz[far]-center, axis=2) == pytest.approx(np.full((4,3), 2**(n//9)))
        if previous:
            for a, b in zip(previous, (xyz, prisms, sides), strict=True):
                np.testing.assert_array_equal(a, b[:len(a)])
        previous = xyz, prisms, sides


def test_wrong_core_or_extension(tmp_path):
    path = tmp_path/"mesh.su2"
    path.write_text("unreviewed")
    with pytest.raises(ValueError, match="core"):
        family.assemble(path, tmp_path, "cad-series-m")
    with pytest.raises(ValueError, match="ordered"):
        family.check_extensions([path]*3)


def test_adjacent_pairs_use_both_tests_and_same_side():
    rows = [dict(eta=.9, z=z, x=x, tap=tap, cp2308=cp1, cp2565=cp2)
            for tap, x, z, cp1, cp2 in [(1,0,1,.2,.3), (2,.01,-1,.2,.3),
                                        (44,.02,1,.1,.11), (45,.01,1,.1,.1)]]
    first, other = ports.adjacent_pairs(rows)
    assert (first["first"], first["second"]) == (45,44)
    assert first["largest_split"] == pytest.approx(.01)
    assert other["largest_split"] == pytest.approx(.2)
    with pytest.raises(ValueError):
        list(ports.station_five(rows))
    with pytest.raises(ValueError):
        ports.adjacent_pairs(rows+rows)


@pytest.mark.skipif(not os.getenv("WHISPER_M6_SERIES_REPLAY"), reason="M6 source tables")
def test_station_keys_and_coordinates():
    root = Path(os.environ["WHISPER_M6_SERIES_REPLAY"])
    rows = reg.experiments(root/"inputs"/m6.TAPS, root/"registration-inputs")
    result = list(ports.station_five(rows))
    assert len(result) == 45 and sum(r["side"] == "upper" for r in result) == 31
    assert [r["tap"] for r in result if r["delta_x_over_c"]] == [33]
    pairs = ports.adjacent_pairs(rows)
    assert len(pairs) == 258
    assert [(p["first"], p["second"]) for p in pairs[:3]] == [(4,5), (45,44), (10,11)]
    record, = [r for r in rows if r["eta"] == .9 and r["tap"] == 45]
    record["nasa_x"] = .00626
    with pytest.raises(ValueError, match="tap 45"):
        list(ports.station_five(rows))


def sweep():
    path = Path(__file__).parents[2]/"validation/su2_m6/refinement/station5-sweep.csv"
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_printed_pairs_across_incidence_and_mach():
    rows = sweep()
    assert [int(row["pdf_page"]) for row in rows] == [338, *range(342, 350), 353, 360]
    for row in rows:
        assert int(row["pdf_page"]) == 332 + int(row["table"].split("-")[1])
        pair = [float(row["s5_cp"+tap]) for tap in ("1", "45", "44", "43")]
        assert abs(pair[1]-pair[2]) <= .002001
        assert min(pair[0]-pair[1], pair[2]-pair[3]) > .34
        assert float(row["s6_cp45"])-float(row["s6_cp44"]) > .33


@pytest.mark.skipif(not os.getenv("WHISPER_M6_SERIES_REPLAY"), reason="M6 source tables")
def test_printed_pairs_against_both_digital_runs():
    root = Path(os.environ["WHISPER_M6_SERIES_REPLAY"])
    rows = reg.experiments(root/"inputs"/m6.TAPS, root/"registration-inputs")
    for test in ("2308", "2565"):
        printed, = [r for r in sweep() if r["test"] == test]
        for station, eta, taps in [(5, .90, (1,45,44,43)), (6, .96, (45,44))]:
            for tap in taps:
                record, = [r for r in rows if r["eta"] == eta and r["tap"] == tap]
                assert float(printed[f"s{station}_cp{tap}"]) == pytest.approx(record["cp"+test], abs=.0005001)


@pytest.mark.skipif(not os.getenv("WHISPER_M6_SERIES_RUNS"), reason="Native M6 family")
def test_common_interior():
    root = Path(os.environ["WHISPER_M6_SERIES_RUNS"])
    runs = [root/f"series-{k}-run" for k in ("f", "f2", "f4")]
    for run in runs:
        verify(run, m6.MASS)
    pairs = family.check_extensions([run/m6.MESH for run in runs])
    assert [p["shared_cells"] for p in pairs] == [2552724, 2567628]
    assert all(p["added_prisms"] == 14904 for p in pairs)
