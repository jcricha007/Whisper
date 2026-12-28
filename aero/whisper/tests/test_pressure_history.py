"""Check SU2 pressure and force history."""
import pytest

from whisper.pressure_history import _totals


def _config():
    return dict(SOLVER="EULER", SYSTEM_MEASUREMENTS="SI", REF_DIMENSIONALIZATION="DIMENSIONAL",
                TIME_DOMAIN="NO", RESTART_SOL="NO", CONV_FILENAME="history", HISTORY_WRT_FREQ_INNER="1",
                MARKER_MONITORING="( air )", MARKER_EULER="( air )", REF_LENGTH="2",
                REF_ORIGIN_MOMENT_X="3", REF_ORIGIN_MOMENT_Y="0", REF_ORIGIN_MOMENT_Z="-1",
                FREESTREAM_PRESSURE="10")


CSV = (b' "Inner_Iter"   , "Outer_Iter", "Time_Iter", "RefForce"   ,CFx,CFy,CFz,CMx,CMy,CMz\n'
       b'0,0,0,20,0,0,0,0,0,0\n1,0,0,20,.1,-.2,.3,.4,.5,-.6\n')


def test_final_cartesian_coefficients_use_reference_length_for_moments_only():
    totals, evidence = _totals(_config(), CSV, "air", 10)
    assert totals["solver_pressure_force_n"] == pytest.approx([2, -4, 6])
    assert totals["solver_pressure_moment_nm"] == pytest.approx([16, 20, -24])
    assert totals["solver_origin_m"] == [3, 0, -1]
    assert evidence["inner_iteration"] == 1


@pytest.mark.parametrize("overrides", [
    {"SOLVER": "RANS"}, {"RESTART_SOL": "YES"}, {"SYSTEM_MEASUREMENTS": "US"},
    {"MARKER_EULER": "( air, tail )"}, {"MARKER_MONITORING": "( tail )"},
    {"REF_LENGTH": "nan"}, {"FREESTREAM_PRESSURE": "20"}, {"TIME_DOMAIN": "YES"},
])
def test_different_basis_or_scope_rejected(overrides):
    with pytest.raises(ValueError):
        _totals(_config() | overrides, CSV, "air", 10)


@pytest.mark.parametrize("bad", [CSV.replace(b"CFx", b"CFz"), CSV + b"0,0,0,20,0,0,0,0,0,0",
                                 CSV.replace(b".1", b"inf"), CSV.replace(b"20,.1", b"10,.1"), CSV + b"2,0"])
def test_invalid_history_blocked(bad):
    with pytest.raises(ValueError):
        _totals(_config(), bad, "air", 10)
