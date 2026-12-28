from types import SimpleNamespace
import csv
from pathlib import Path

import pytest

pytest.importorskip("numpy")
from whisper.qualification import m6_continue as study


def test_restart_changes_only_initialization_and_budget():
    source = b"LINEAR_SOLVER_ITER= 10\r\nITER= 1800\r\nRESTART_SOL= NO\r\nCONV_STARTITER= 1200\r\n"
    expected = source.replace(b"ITER= 1800", b"ITER= 599").replace(b"NO", b"YES")
    assert study.restart_config(source) == expected
    for bad in (source*2, expected, source.replace(b"1200", b"100")):
        with pytest.raises(ValueError, match="controls"):
            study.restart_config(bad)


def history(count):
    return SimpleNamespace(iterations=list(range(count)), drags=[.02]*count,
                           lifts=[.27]*count, pitching_moments=[-.09]*count)


def test_drift_sign_and_local_windows():
    first, second = history(study.BASE), history(study.EXTRA)
    second.pitching_moments[-1] -= 1e-7
    rows = study.windows(first, second)
    assert len(rows) == 12
    pitch = next(r for r in rows if r["segment"] == "continued" and r["quantity"] == "CMy"
                 and r["samples"] == 100)
    assert pitch["drift"] == pytest.approx(-1e-7)
    assert pitch["span"] == pytest.approx(1e-7)
    assert pitch["mean_abs_step"] == pytest.approx(1e-7/99)
    assert all(r["span"] == 0 for r in rows if r["segment"] == "original")
    second.drags[0] = .01
    with pytest.raises(ValueError, match="Discontinuous"):
        study.windows(first, second)
    with pytest.raises(ValueError, match="contiguous"):
        study.windows(first, history(study.EXTRA-1))


def test_refuses_unknown_solver_before_staging(tmp_path):
    path = tmp_path/"SU2_CFD.exe"
    path.write_bytes(b"unmatched")
    with pytest.raises(ValueError, match="matched Windows"):
        study.run(tmp_path, tmp_path/"stage", path)
    assert not (tmp_path/"stage").exists()


def test_retained_continuations_match_their_own_mesh_and_stop():
    folder = Path(__file__).resolve().parents[2]/"validation/su2_m6/volume-spacing"

    def rows(name):
        with (folder/(name+".csv")).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    original = {r["variant"].removesuffix("-matched"): r for r in rows("summary")}
    end = rows("continuations")
    assert [r["variant"] for r in end] == [study.CONTROL, study.VARIANT, study.FINER]
    assert len({r["config_sha256"] for r in end}) == 1
    assert len({r["restart_sha256"] for r in end}) == 3
    for run in end:
        name = run["variant"]
        parent = original[name]
        assert run["parent"] == parent["receipt_sha256"]
        assert run["solver_sha256"] == study.STOCK
        assert int(parent["rows"]) + int(run["added_rows"]) == study.TARGET == 1800
        assert float(run["max_load_delta"]) <= 1e-5
        for key in ("CD", "CMy", "CL"):
            assert abs(float(run["restart_"+key])) < 1e-5
            windows = [w for w in rows("tail-windows") if w["variant"] == name
                       and w["quantity"] == key and int(w["samples"]) == 100]
            assert [float(w["final"]) for w in windows] == [float(parent[key]), float(run[key])]
            if key != "CL":
                assert float(windows[1]["span"]) < float(windows[0]["span"])
        assert float(run["delta_counts"]) == pytest.approx(1e4*(float(run["CD"])-float(parent["CD"])))
        sections = [s for s in rows("extended-sections") if s["variant"] == name]
        assert len(sections) == 14 and sum(int(s["samples"]) for s in sections) == 272
        assert sum(s["passed"] == "True" for s in sections) == int(run["passed_sections"]) == 12
        assert {(float(s["eta"]), s["side"]) for s in sections if s["passed"] == "False"} == {
            (.9, "upper"), (.99, "upper")}
