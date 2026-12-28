"""Low-angle NACA 0012 lift check on WHISPER's native two-dimensional SU2 mesh.

This is an independent streamfunction finite-element calculation, not a call
to an external solver. See the accompanying guide for method and limitations.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from whisper.workbench.cfd_mesh import MeshSettings, generate_mesh, parse_airfoil_text

# NASA TM 4074, 80-grit, tripped Re_c = 6e6, M = 0.15. First six stations.
# https://github.com/TMBWG/turbmodels/blob/main/NACA0012_validation/CLCD_Ladson_expdata.dat
STATIONS = ((-4.04, -.4417), (-2.14, -.2385), (-.05, -.0126),
            (2.05, .2125), (4.04, .4316), (6.09, .6546))
MACH = .15
STEPS = (.016, .008, .004)
MAX_LIFT_ERROR = .05
MAX_GRID_CHANGE = .005


def section():
    # TMR closed trailing edge, unit chord. Evaluate the published polynomial
    # at its extended zero, then scale both coordinates back to unit chord.
    end = 1.008930411365
    x = (1 + np.cos(np.linspace(0, np.pi, 161))) / 2
    z = x * end
    y = .6 * (.2969*np.sqrt(z) - .126*z - .3516*z**2 + .2843*z**3 - .1015*z**4) / end
    y[0] = 0.
    points = np.column_stack([np.r_[x, x[-2::-1]], np.r_[y, -y[-2::-1]]])
    rows = ["NACA 0012 closed"] + [f"{a:.15g} {b:.15g}" for a, b in points]
    return parse_airfoil_text("\n".join(rows)).points_m


def mesh_arrays(file):
    """Read only the linear triangles and boundary edges generated for this check."""
    lines = iter(file.read_text(encoding="ascii").splitlines())
    markers = {}
    points = triangles = None
    for line in lines:
        name, _, value = line.partition("=")
        key = name.strip()
        if key == "NELEM":
            cells = [next(lines).split() for _ in range(int(value))]
            if any(row[0] != "5" for row in cells):
                raise ValueError("Expected a linear triangle mesh")
            triangles = np.array([r[1:4] for r in cells], dtype=int)
        elif key == "NPOIN":
            n = int(value.split()[0])
            rows = [next(lines).split() for _ in range(n)]
            if any(len(r) > 2 and int(r[2]) != i for i, r in enumerate(rows)):
                raise ValueError("Unexpected Gmsh point numbering")
            points = np.array([r[:2] for r in rows], dtype=float)
        elif key == "MARKER_TAG":
            n = int(next(lines).split("=")[1])
            edges = [next(lines).split() for _ in range(n)]
            if not edges or any(r[0] != "3" for r in edges):
                raise ValueError("Expected linear boundary edges")
            markers[value.strip()] = np.unique(np.array([r[1:3] for r in edges], dtype=int))
    if points is None or triangles is None or set(markers) != {"airfoil", "farfield"}:
        raise ValueError("Incomplete WHISPER mesh")
    return points, triangles, markers["airfoil"], markers["farfield"]


def operator(points, cells):
    """Linear triangle stiffness matrix for the Laplace equation."""
    q = points[cells]
    edge = np.roll(q, -1, axis=1) - np.roll(q, 1, axis=1)
    double_area = np.abs(edge[:, 0, 0]*edge[:, 1, 1] - edge[:, 1, 0]*edge[:, 0, 1])
    if not np.all(double_area > 0):
        raise ValueError("Degenerate triangle")
    local = (edge @ edge.transpose(0, 2, 1)) / (2 * double_area[:, None, None])
    indexes = (np.repeat(cells, 3, axis=1).ravel(), np.tile(cells, (1, 3)).ravel())
    return coo_matrix((local.ravel(), indexes), shape=(len(points), len(points))).tocsr()


def lift_basis(points, triangles, wall, far):
    """Solve two unit inflows and one constant-wall mode using a shared factorization."""
    a = operator(points, triangles)
    free = np.setdiff1d(np.arange(len(points)), np.r_[wall, far])
    psi = np.zeros((len(points), 3))
    psi[far, 0], psi[far, 1] = points[far, 1], -points[far, 0]
    psi[wall, 2] = 1.
    psi[free] = splu(a[free][:, free].tocsc()).solve(-(a @ psi)[free])
    flux = a @ psi
    tip = wall[np.argmax(points[wall, 0])]
    if np.linalg.norm(points[tip] - (1, 0)) > 1e-6 or abs(flux[tip, 2]) < 1e-12:
        raise ValueError("A distinct sharp trailing edge is required")
    # Select the wall streamfunction for zero net tip-node flux (discrete Kutta condition).
    balance = flux[:, :2] - flux[:, 2:3] * (flux[tip, :2] / flux[tip, 2])
    residual = float(np.max(abs(balance[free])))
    circulation = balance[wall].sum(axis=0)
    # Unit speed and chord, counterclockwise circulation positive. Low-Mach correction.
    return -2 * circulation / np.sqrt(1 - MACH**2), residual


def run(output, sensitivity=False):
    angles, measured = np.array(STATIONS).T
    alpha = np.deg2rad(angles)
    levels = []
    settings_list = [(step, 20.) for step in STEPS]
    if sensitivity:
        settings_list.extend([(.002, 20.), (.004, 40.), (.002, 40.)])
    for step, radius in settings_list:
        file = output / f"section-{step}-{radius}.su2"
        settings = MeshSettings(airfoil_size_fraction=step, distance_min_chords=.025,
                                farfield_radius_chords=radius, farfield_size_fraction=1.)
        generate_mesh(section(), file, settings=settings, show_gui=False)
        mesh = mesh_arrays(file)
        basis, residual = lift_basis(*mesh)
        cl = np.column_stack((np.cos(alpha), np.sin(alpha))) @ basis
        levels.append(dict(h=step, radius=radius, nodes=len(mesh[0]), triangles=len(mesh[1]), surface_nodes=len(mesh[2]),
                           residual=residual, cl_zero=float(basis[0]), cl=cl.tolist()))
    primary = levels[len(STEPS) - 1]
    cl = np.array(primary["cl"])
    error = cl - measured
    grid_delta = float(np.max(abs(cl - levels[len(STEPS) - 2]["cl"])))
    maximum = float(np.max(abs(error)))
    checks = dict(lift=maximum <= MAX_LIFT_ERROR, refinement=grid_delta <= MAX_GRID_CHANGE,
                  symmetry=abs(primary["cl_zero"]) <= .005,
                  residual=all(level["residual"] < 1e-9 for level in levels))
    if sensitivity:
        checks["sensitivity"] = all(np.max(abs(cl - level["cl"])) <= MAX_GRID_CHANGE
                                     for level in levels[len(STEPS):])
    return dict(primary_h=STEPS[-1], alpha_deg=angles.tolist(), experimental_cl=measured.tolist(), grids=levels,
                error=error.tolist(), rms=float(np.sqrt(np.mean(error**2))),
                max_abs=maximum, last_grid_change=grid_delta, checks=checks)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--sensitivity", action="store_true", help="Also refine to h/c = .002 and double the domain")
    opts = cli.parse_args()
    with tempfile.TemporaryDirectory(prefix="whisper-lift-") as tmp:
        result = run(Path(tmp), opts.sensitivity)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if all(result["checks"].values()) else 1)
