"""Steady axisymmetric potential flow with an imposed annular fan pressure rise."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def _positive(x, limit):
    if type(x) not in (float, int) or not 0 < x <= limit:
        raise ValueError("Expected a bounded positive value in SI units.")
    return x


def profile(data):
    if (data.get("schema") != "willow-annulus-1" or
            not re.fullmatch(r"sha256:[0-9a-f]{64}", data["revision"])):
        raise ValueError("Expected a WILLOW annular passage with a design revision.")
    hub = _positive(data["hub_m"], 1)
    tip = _positive(data["tip_m"], 1)
    if type(data["blade_count"]) is not int or not 4 <= data["blade_count"] <= 32:
        raise ValueError("Check rotor blade count.")
    stations = data["stations_m"]
    if not 4 <= len(stations) <= 12:
        raise ValueError("Check passage station count.")
    last = math.inf
    for z, radius in stations:
        if (type(z) not in (int,float) or not -5 < z < 5 or last-z < 1e-6
                or _positive(radius, 1)-hub < 1e-5):
            raise ValueError("Require open annuli ordered from intake to outlet.")
        last = z
    rear, front = data["rotor_z_m"]
    zones = [(a,b) for a,b in zip(stations, stations[1:]) if a[0] == front and b[0] == rear]
    if (len(zones) != 1 or not stations[-1][0] < rear < front < stations[0][0]
            or not hub < tip <= min(p[1] for p in zones[0])):
        raise ValueError("Rotor boundaries must match interior stations and clear the casing.")
    return hub, stations, rear, front


def grid(data, radial):
    hub, stations, rear, front = profile(data)
    if type(radial) is not int or not 3 <= radial <= 48:
        raise ValueError("Use 3 to 48 cells across the gap.")
    h = min(r-hub for _,r in stations)/radial
    rows = [stations[0]]
    for a,b in zip(stations, stations[1:]):
        count = max(2, math.ceil(math.dist(a,b)/h))
        if (len(rows)+count)*(radial+1) > 50000:
            raise ValueError("Annulus exceeds 50000 nodes. Reduce resolution or review the gap.")
        rows.extend(np.linspace(a,b,count+1)[1:])
    z, wall = np.asarray(rows).T
    r = np.linspace(hub, wall, radial+1).T
    points = np.column_stack((r.ravel(), np.repeat(z, radial+1)))
    ids = np.arange(len(points)).reshape(r.shape)
    a,b,c,d = (x.ravel() for x in (ids[:-1,:-1], ids[1:,:-1], ids[1:,1:], ids[:-1,1:]))
    triangles = np.vstack((np.column_stack((a,b,c)), np.column_stack((a,c,d))))
    return points, triangles, ids


def solve(data, *, flow, rise, rpm, density, radial=12):
    """Prescribe measured volume flow and total pressure rise, with zero net swirl."""
    for value, limit in ((flow,100), (rise,1e6), (rpm,1e6), (density,100)):
        _positive(value, limit)
    points, elements, ids = grid(data, radial)
    coords = points[elements]
    centroids = coords.mean(axis=1)
    # Linear triangle functions. Centroid integration of cylindrical r is exact.
    matrix = np.concatenate((np.ones((*coords.shape[:2],1)), coords), axis=2)
    volume = np.linalg.det(matrix)*np.pi*centroids[:,0]
    if not np.all(volume > 0):
        raise ValueError("Degenerate passage mesh.")
    grad = np.linalg.inv(matrix)[:,1:,:]
    local = (grad.transpose(0,2,1) @ grad)*volume[:,None,None]
    i = np.repeat(elements,3,axis=1).ravel()
    j = np.tile(elements,(1,3)).ravel()
    stiffness = coo_matrix((local.ravel(),(i,j)),shape=(len(points),)*2).tocsr()
    # Uniform inlet flux, slip walls and constant outlet potential.
    rhs = np.zeros(len(points))
    inlet = ids[0]
    r = points[inlet,0]
    speed = flow/(np.pi*(r[-1]**2-r[0]**2))
    weight = -2*np.pi*speed*np.diff(r)/6
    rhs[inlet[:-1]] += weight*(2*r[:-1]+r[1:])
    rhs[inlet[1:]] += weight*(r[:-1]+2*r[1:])
    phi = np.zeros(len(points))
    free = ids[:-1].ravel()
    phi[free] = spsolve(stiffness[free][:,free], rhs[free])
    flux = stiffness @ phi
    imbalance = abs(flux[ids[-1]].sum()-flow)/flow
    residual = np.max(np.abs(flux[free]-rhs[free]))/flow
    if not np.isfinite(phi).all() or max(imbalance,residual) > 1.e-7:
        raise ValueError("Passage solution failed flux or residual checks.")
    velocity = np.einsum("ijk,ik->ij", grad, phi[elements])
    rear, front = data["rotor_z_m"]
    r, z = centroids.T
    progress = np.clip((front-z)/(front-rear), 0, 1)
    rotating = (rear < z) & (z < front)
    omega = rpm*np.pi/30
    relative = np.where(rotating, -omega*r, 0.)
    v2 = np.sum(velocity**2,axis=1)
    fields = dict(radial_m_s=velocity[:,0], axial_m_s=velocity[:,1],
                  rotor_zone=rotating.astype(int), relative_tangential_m_s=relative,
                  static_pa_relative_to_inlet_total=rise*progress-.5*density*v2,
                  total_pa_relative_to_inlet=rise*progress)
    report = dict(revision=data["revision"], nodes=len(points), cells=len(elements),
                  flow_m3_s=flow, total_rise_pa=rise, density_kg_m3=density, rpm=rpm,
                  mass_flow_kg_s=density*flow, ideal_air_power_w=flow*rise,
                  ideal_torque_nm=flow*rise/omega, blade_passing_hz=data["blade_count"]*rpm/60,
                  tip_speed_m_s=omega*data["tip_m"], maximum_meridional_m_s=float(np.sqrt(v2.max())),
                  flux_error_relative=float(imbalance), weak_residual_relative=float(residual),
                  volume_m3=float(volume.sum()), radial_cells=radial,
                  scope="Imposed operating point, incompressible slip walls, no swirl, ideal pressure ramp.")
    return report, points, elements, fields


def run(source, output, **settings):
    import meshio
    source, output = Path(source), Path(output)
    if output.exists() or not source.is_file() or source.stat().st_size > 16384:
        raise ValueError("Choose a new output directory and a small WILLOW passage JSON.")
    raw = source.read_bytes()
    data = json.loads(raw)
    report, points, cells, fields = solve(data, **settings)
    report["passage_sha256"] = sha256(raw).hexdigest()
    with TemporaryDirectory(dir=output.parent) as base:
        stage = Path(base)/"case"
        stage.mkdir()
        xyz = np.column_stack((points[:,0], np.zeros(len(points)), points[:,1]))
        meshio.write_points_cells(stage/"passage.vtu", xyz, [("triangle", cells)],
                                  cell_data={key:[values] for key,values in fields.items()})
        (stage/"passage.json").write_bytes(raw)
        (stage/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        stage.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--flow", type=float, required=True, help="m3/s")
    parser.add_argument("--rise", type=float, required=True, help="Total pressure rise in Pa")
    parser.add_argument("--rpm", type=float, required=True)
    parser.add_argument("--density", type=float, required=True, help="kg/m3")
    parser.add_argument("--radial", type=int, default=12)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
