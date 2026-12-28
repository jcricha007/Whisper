"""Numerical verification is independent of the wind-tunnel comparison."""
import numpy as np
import pytest

from tools.naca0012_lift_check import operator, section


def test_linear_harmonic_field_and_integrated_normal_flux():
    # Unit square with one off-center interior vertex. The exact solution of
    # Laplace's equation for linear boundary values is the same linear field.
    xy = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.], [.33, .6]])
    cells = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    a = operator(xy, cells)
    np.testing.assert_allclose(a.toarray(), a.toarray().T, atol=1e-14)
    np.testing.assert_allclose(a @ np.ones(5), np.zeros(5), atol=1e-14)
    np.testing.assert_allclose(a @ xy[:, 0], [-.5, .5, .5, -.5, 0.], atol=1e-14)
    np.testing.assert_allclose(a @ xy[:, 1], [-.5, -.5, .5, .5, 0.], atol=1e-14)
    np.testing.assert_allclose(operator(xy, cells[:, ::-1]).toarray(), a.toarray(), atol=1e-14)
    with pytest.raises(ValueError, match="Degenerate"):
        operator(xy, np.array([[1, 1, 4]]))


def test_reference_section_geometry():
    points = np.array(section())
    x, y = points.T
    assert min(x) == pytest.approx(0)
    assert max(x) == pytest.approx(1)
    assert np.ptp(y) == pytest.approx(.11894, abs=5e-5)
    np.testing.assert_allclose(y[x == max(x)], 0, atol=1e-12)
    assert max(y) == pytest.approx(-min(y))
