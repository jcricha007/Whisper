"""Reconcile a replayed WHISPER pressure packet with same-marker SI pressure totals."""
import argparse
import json
from pathlib import Path

import numpy as np

from .captured_project_setup import _no_link_path, _read
from .pressure_exchange import digest, inspect_pressure


def _vector(values):
    v = np.asarray(values, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError("Supply three finite components in packet coordinates.")
    return v


def _resultants(packet, origin, *, vertex=False):
    # Mid-edge quadrature integrates the quadratic moment of linearly varying
    # pressure exactly. Do not lump pressure at the triangle centroid.
    points = np.asarray(packet["points_m"], dtype=float)
    gauge = np.asarray(packet["absolute_pressure_pa"], dtype=float) - packet["reference_pressure_pa"]
    force, moment = np.zeros(3), np.zeros(3)
    triangles = packet["triangles"]
    for start in range(0, len(triangles), 8192):
        tri = np.asarray(triangles[start:start + 8192])
        x = points[tri]
        area = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]) / 2
        # A second, diagnostic rule puts one third of the oriented area at
        # each vertex to reproduce nodal force accumulation in the solver.
        pairs = ((0, 0), (1, 1), (2, 2)) if vertex else ((0, 1), (1, 2), (2, 0))
        for a, b in pairs:
            df = -area * ((gauge[tri[:, a]] + gauge[tri[:, b]]) / 6)[:, None]
            force += df.sum(axis=0)
            moment += np.cross((x[:, a] + x[:, b]) / 2 - origin, df).sum(axis=0)
    return _vector(force), _vector(moment)


def pressure_balance(directory, *, origin_m, expected_sha256=None, solver_pressure_force_n=None,
                     solver_pressure_moment_nm=None, solver_origin_m=None, from_history=False):
    """Replay all evidence before use. Optional solver vectors refer to pressure alone."""
    origin = _vector(origin_m)
    supplied = (solver_pressure_force_n, solver_pressure_moment_nm, solver_origin_m)
    if any(v is not None for v in supplied) and any(v is None for v in supplied):
        raise ValueError("Supply pressure force, pressure moment and solver origin together.")
    directory = Path(directory)
    _no_link_path(directory)
    pin = (digest(_read(directory / "pressure.json", 64 * 1024**2))
           if expected_sha256 is None else expected_sha256)
    packet = inspect_pressure(directory, expected_sha256=pin)
    evidence = None
    if from_history:
        if any(v is not None for v in supplied):
            raise ValueError("Choose history or declared vectors separately.")
        from .pressure_history import solver_totals
        totals, evidence = solver_totals(directory, packet)
        supplied = (totals["solver_pressure_force_n"], totals["solver_pressure_moment_nm"],
                    totals["solver_origin_m"])
    force, moment = _resultants(packet, origin)
    comparison = None
    if supplied[0] is not None:
        f, m, solver_origin = map(_vector, supplied)
        common_moment = _vector(m + np.cross(solver_origin - origin, f))
        comparison = dict(solver_origin_m=solver_origin.tolist(), solver_pressure_force_n=f.tolist(),
                          solver_pressure_moment_nm=m.tolist(), solver_moment_at_origin_nm=common_moment.tolist(),
                          force_difference_n=_vector(force - f).tolist(),
                          moment_difference_nm=_vector(moment - common_moment).tolist())
        if from_history:
            vf, vm = _resultants(packet, origin, vertex=True)
            comparison["vertex_quadrature"] = dict(
                force_n=vf.tolist(), moment_nm=vm.tolist(),
                force_difference_n=_vector(vf - f).tolist(),
                moment_difference_nm=_vector(vm - common_moment).tolist(),
                integration_difference_nm=_vector(moment - vm).tolist())
    return dict(kind="whisper-pressure-balance-v1", pressure_sha256=pin,
                source_run_id=packet["source_run_id"], marker=packet["marker"], frame=packet["frame"],
                reference_pressure_pa=packet["reference_pressure_pa"], origin_m=origin.tolist(),
                force_n=force.tolist(), moment_nm=moment.tolist(), solver_comparison=comparison,
                load_scope="pressure_only", shear_force_n=None, shear_moment_nm=None,
                history_evidence=evidence,
                scope=("Steady Euler pressure totals from the final SU2 history row. Differences are diagnostic."
                       if from_history else "Source surface only. Solver vectors are analyst declarations. No structural solve or mapping approval."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--origin-m", nargs=3, type=float, required=True)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--from-history", action="store_true", help="Compare against recorded SI Euler forces and moments.")
    parser.add_argument("--solver-pressure-force-n", nargs=3, type=float)
    parser.add_argument("--solver-pressure-moment-nm", nargs=3, type=float)
    parser.add_argument("--solver-origin-m", nargs=3, type=float)
    options = vars(parser.parse_args())
    try:
        result = pressure_balance(options.pop("bundle"), **options)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
