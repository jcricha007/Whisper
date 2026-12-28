"""Diagnostic comparison to the three TMR M6 SA-neg L1 surface solutions."""
import re

import numpy as np

from .capture import digest

FORCE_FILE = "combined_forces_pitchmom_maxmut.dat"
FORCE_SHA = "054428ae6363abebae6c395f71b51f4e326e85c4139d11bcce7fe506ed04427a"


def finest_forces(folder):
    """Keep one highest-N record per published TMR zone, with its own normalization."""
    path = folder / FORCE_FILE
    if digest(path) != FORCE_SHA:
        raise ValueError("Unexpected TMR force data")
    groups = {}
    for line in path.read_text(encoding="ascii").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.lower().startswith("variables"):
            continue
        if line.lower().startswith("zone"):
            code = line.split('"')[1]
            groups[code] = []
            continue
        n, _, _, cl, cd, pressure, friction, _, _ = map(float, line.split())
        groups[code].append(dict(code=code, n=int(n), cl=cl, cd=cd,
                                 pressure_cd=pressure, friction_cd=friction))
    if len(groups) != 5 or not all(groups.values()):
        raise ValueError("Incomplete TMR force table")
    return [max(rows, key=lambda row: row["n"]) for rows in groups.values()]


SURFACES = {
    "CFL3D": ("CFL3D_OM6_A3p06_CPCF.dat",
              "d918ca18f0d9d6fc4b3f6cb74fadf278fc8d530bad9ce57ebc2c347c5f0f71de"),
    "FUN3D": ("FUN3D_OM6_A3p06_CPCF.dat",
              "57796a17b6764dc367b7cd6b2573611f02e868692f136f6067b03b2437e1392f"),
    "USM3D": ("USM3D_OM6_A3p06_CP.dat",
              "f654e515597a39c646499c1bf6915551d77215f43cabdca3e688a59269bcf906"),
}


def read_surfaces(folder):
    references = {}
    for code, (name, sha) in SURFACES.items():
        path = folder / name
        if digest(path) != sha:
            raise ValueError(f"Unexpected {code} surface data")
        lines = path.read_text(encoding="ascii").splitlines()
        zones = [i for i, line in enumerate(lines) if line.startswith("ZONE")] + [len(lines)]
        curves = {}
        for i, j in zip(zones, zones[1:]):
            if not re.search(r"\bL1\b", lines[i]):
                continue
            eta = float(lines[i].split("eta=")[1].rstrip('"'))
            data = np.loadtxt(lines[i+1:j])
            for side, sign in [("upper", 1), ("lower", -1)]:
                # Last column is the supplied x/c. USM3D repeats identical points.
                curve = np.unique(data[sign * data[:, 2] >= 0][:, [-1, 3]], axis=0)
                if (len(curve) < 2 or not np.isfinite(curve).all()
                        or np.any(np.diff(curve[:, 0]) <= 0) or (eta, side) in curves):
                    raise ValueError(f"Ambiguous {code} reference curve")
                curves[eta, side] = curve
        if len(curves) != 14:
            raise ValueError(f"Incomplete {code} reference")
        references[code] = curves
    return references


def compare_sections(label, sections, references):
    """Use only jointly supported taps. Never change experimental decisions."""
    for section in sections:
        eta, side = section["eta"], section["side"]
        x, obs, su2 = np.array(section["taps"], dtype=float).T
        for code, curves in references.items():
            chord, cp = curves[eta, side].T
            ref = np.interp(x, chord, cp, left=np.nan, right=np.nan)
            keep = np.isfinite(ref) & np.isfinite(su2) & np.isfinite(obs)
            if not keep.any():
                raise ValueError("No joint support")
            delta = (su2 - ref)[keep]
            error = (ref - obs)[keep]
            peak = np.argmax(abs(error))
            # A code's worst tap can differ from SU2's. Keep both locations on
            # common support so an outboard SU2 peak is compared at its own x/c.
            solver_peak = np.argmax(abs((su2 - obs)[keep]))
            yield dict(variant=label, code=code, eta=eta, side=side, samples=len(x),
                       supported=int(keep.sum()), su2_vs_code_rmse=np.sqrt(np.mean(delta**2)),
                       su2_vs_code_peak=max(abs(delta)), code_vs_tunnel_rmse=np.sqrt(np.mean(error**2)),
                       code_vs_tunnel_peak=abs(error[peak]), peak_x_over_c=x[keep][peak],
                       experiment_at_peak=obs[keep][peak], code_at_peak=ref[keep][peak],
                       su2_at_peak=su2[keep][peak],
                       su2_peak_x_over_c=x[keep][solver_peak],
                       experiment_at_su2_peak=obs[keep][solver_peak],
                       code_at_su2_peak=ref[keep][solver_peak],
                       su2_at_su2_peak=su2[keep][solver_peak])
