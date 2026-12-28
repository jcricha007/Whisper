"""Signed-volume checks shared by mesh correction and qualification."""
from itertools import product

import numpy as np


def prism_minimum(p):
    """Exact minimum Jacobian for linear wedges over the full reference prism.

    At fixed height the determinant is affine over the triangle. Along each
    of its three vertices it is quadratic in height. Include interior minima.
    """
    delta = p[:, 3:] - p[:, :3]

    def jac(t):
        q = p[:, :3] + t*delta
        n = np.cross(q[:, 1]-q[:, 0], q[:, 2]-q[:, 0])
        return np.einsum("ij,ikj->ik", n, delta)

    start, mid, end = jac(0), jac(.5), jac(1)
    a = 2*(start + end - 2*mid)
    b = end - start - a
    t = np.clip(np.divide(-b, 2*a, out=np.zeros_like(a), where=a > 0), 0, 1)
    return np.minimum(np.minimum(start, end), start + t*(b + a*t)).min(axis=1)


def hex_jacobian_bound(p):
    """Lower bound from the tensor Bernstein coefficients, in floating point.

    The trilinear mapping has a determinant quadratic in each coordinate.
    Convert the 27 samples at endpoints and midpoints to Bernstein form.
    A positive bound suffices. A nonpositive bound requires further review.
    """
    signs = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                      [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])
    coefficients = np.empty((3, 3, 3, len(p)))
    for index in product(range(3), repeat=3):
        position = np.array(index) - 1
        weights = 1 + position*signs
        derivatives = np.stack([signs[:, i] * np.prod(np.delete(weights, i, axis=1), axis=1)
                                for i in range(3)], axis=1) / 4
        coefficients[index] = np.linalg.det(p.transpose(0, 2, 1) @ derivatives)
    for axis in range(3):
        b = np.moveaxis(coefficients, axis, 0)
        b[1] = 2*b[1] - .5*(b[0] + b[2])
    return coefficients.min(axis=(0,1,2))
