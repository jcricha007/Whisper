"""Regression tests for the serial M6 restart observer."""
import os
from pathlib import Path

import pytest

from whisper.qualification import m6_flux as flux


def test_replay_controls():
    cfg = (b"% SURFACE_MASSFLOW\nRESTART_SOL= NO\r\nITER= 1800\nCONV_STARTITER= 1200\n"
           b"LINEAR_SOLVER_ITER= 10\nHISTORY_OUTPUT= (ITER, RMS_RES, AERO_COEFF)\n")
    result = flux.replay_config(cfg)
    assert b"RESTART_SOL= YES\r\n" in result
    assert f"\nITER= {flux.STEPS}\n".encode() in result
    assert b"LINEAR_SOLVER_ITER= 10" in result
    assert result.count(b"MARKER_ANALYZE=") == 1
    assert flux.replay_config(result.split(b"OUTPUT_FILES=")[0]).count(b"MARKER_ANALYZE=") == 1
    with pytest.raises(ValueError):
        flux.replay_config(cfg+b"ITER= 12\n")


def test_marker_integral(tmp_path):
    path = tmp_path/"history.csv"
    header = ("Inner_Iter,Avg_Massflow,Avg_Massflow(FARFIELD),"
              "Avg_Massflow(WING),Avg_Massflow(SYMMETRY)\n")
    data = "".join(f"{i},1,4,-1,-2\n" for i in range(flux.STEPS))
    path.write_text(header+data)
    summary = flux.marker_history(path, flux.STEPS)
    assert summary["max_abs_tail_kg_s"] == 1
    assert summary["final"]["farfield"] == 4
    with pytest.raises(ValueError, match="Incomplete"):
        flux.marker_history(path, flux.STEPS+1)
    for invalid in [data.replace("4,-1", "3,-1"), data.replace("4,-1", "nan,-1"), data+data]:
        path.write_text(header+invalid)
        with pytest.raises(ValueError):
            flux.marker_history(path, flux.STEPS)


def series():
    log = "".join(f"M6_BOUNDARY,{i},12,10,10.0001,0,324.5866\n"
                  f"M6_CONTINUITY,{i},88,0.0001,0.003,1e-4\n" for i in range(flux.STEPS))
    history = [{"rms[Rho]": -4., "CD": .02, "CL": .27} for _ in range(flux.STEPS)]
    return log, history


def test_flux_reduces_to_continuity():
    rows = flux.flux_rows(*series(), 88, 12)
    assert len(rows) == flux.STEPS
    assert rows[0]["imbalance"] == pytest.approx(1e-5)
    assert rows[0]["net_out_kg_s"] == pytest.approx(.03245866)
    assert rows[0]["closure"] < 1e-14


@pytest.mark.parametrize("before,after", [
    ("M6_BOUNDARY,0,", ""), ("M6_CONTINUITY,0,", "M6_CONTINUITY,1,"),
    (",12,", ",11,"), (",88,", ",90,"), (",10,", ",nan,"),
    ("0.0001,0.003", "-0.0001,0.003"), ("1e-4", "1e-5"),
    ("0,324.5866", "1,324.5866"), ("324.5866", "1.0"),
])
def test_rejects_invalid_reductions(before, after):
    log, history = series()
    with pytest.raises(ValueError):
        flux.flux_rows(log.replace(before, after, 1), history, 88, 12)


def test_optional_native_replay():
    location = os.environ.get("WHISPER_M6_FLUX_REPLAY")
    if not location:
        pytest.skip("Set WHISPER_M6_FLUX_REPLAY to the M6 capture directory")
    base = Path(location)
    sha = flux.digest(base/"observer"/"SU2_CFD.exe")
    for parent in ("clean-run", "study-edges", "phase-aft-run", "phase-te4-run", "phase-wake-run"):
        root = base/"flux-replays"/parent
        summary, rows = flux.audit(base/parent, root, sha)
        assert len(rows) == flux.STEPS and summary["mass_passed"]
        assert not any(p.suffix in (".su2", ".dat", ".vtu") for p in root.rglob("*"))
