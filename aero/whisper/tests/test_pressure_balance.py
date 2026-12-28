import numpy as np
import pytest

from test_capsule_pressure import source, export
from whisper.pressure_balance import pressure_balance, _resultants


def test_gradient_pressure_moment_uses_second_order_quadrature():
    packet = dict(points_m=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], triangles=[[0, 1, 2]],
                  absolute_pressure_pa=[10, 16, 10], reference_pressure_pa=10)
    f, m = _resultants(packet, np.zeros(3))
    assert f == pytest.approx([0, 0, -1])
    assert m == pytest.approx([-.25, .5, 0])


def test_replayed_pressure_only_and_common_origin(tmp_path):
    directory = tmp_path / "packet"
    export(source(tmp_path), directory)
    result = pressure_balance(directory, origin_m=[1, 0, 0], solver_pressure_force_n=[0, 0, -500],
                              solver_pressure_moment_nm=[-500/3, 500/3, 0], solver_origin_m=[0, 0, 0])
    assert result["force_n"] == pytest.approx([0, 0, -500])
    assert result["moment_nm"] == pytest.approx([-500/3, -1000/3, 0])
    assert result["solver_comparison"]["moment_difference_nm"] == pytest.approx([0, 0, 0])
    assert result["load_scope"] == "pressure_only" and result["shear_force_n"] is None
    with pytest.raises(ValueError, match="Pinned"):
        pressure_balance(directory, origin_m=[0, 0, 0], expected_sha256="0" * 64)
    with pytest.raises(ValueError, match="together"):
        pressure_balance(directory, origin_m=[0, 0, 0], solver_pressure_force_n=[1, 2, 3])
    (directory / "source/native_case/history.csv").write_text("changed")
    with pytest.raises(ValueError):
        pressure_balance(directory, origin_m=[0, 0, 0], expected_sha256=result["pressure_sha256"])
