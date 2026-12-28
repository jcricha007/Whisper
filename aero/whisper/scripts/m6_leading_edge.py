"""Connect the M6 upper and lower skins at the leading edge. Diagnostic mesh only."""
import argparse
import json
from pathlib import Path
import runpy

import numpy as np

R = runpy.run_path(str(Path(__file__).with_name("review_m6_wall_function_spacing.py")))
W, S, P, DATA = R["WF"], R["S"], R["P"], R["DATA"]
SHAPE = (560, 8)
DEPTH, TRANSITIONS = W["DEPTH"], W["TRANSITIONS"]
BOUNDS = (.005, .995)
PITCH = .0015


def join_halves(parts):
    """Both charts must agree at the common edge before assigning shared IDs."""
    lower, upper = parts
    if (lower.shape != upper.shape or not np.isfinite(parts).all()
            or not np.allclose(lower[:, -1], upper[:, 0], rtol=0, atol=1e-10)):
        raise ValueError("Leading-edge mismatch.")
    return np.concatenate([lower[:, :-1], upper], axis=1)


def wall(model, upper, u, pitch):
    # Pin the other skin by a point on its interior and require a common CAD edge.
    lower, = [t for d, t in model.getEntities(2) if np.allclose(
        model.getValue(d, t, [.5, .5]), (.810032, .738009, -.036172), rtol=0, atol=1e-6)]
    edge, = set(model.getBoundary([(2, upper)], oriented=False)) & set(
        model.getBoundary([(2, lower)], oriented=False))
    shared = model.getValue(*edge, u).reshape(-1, 3)
    xyz, normals = [], []
    for t, steps in ((lower, np.arange(4, -1, -1)), (upper, np.arange(5))):
        start = np.column_stack([u, np.zeros_like(u)])
        dv = model.getDerivative(2, t, start.ravel()).reshape(-1, 2, 3)[:, 1]
        v = pitch * steps / np.linalg.norm(dv, axis=1)[:, None]
        uv = np.stack([np.broadcast_to(u[:, None], v.shape), v], axis=-1).ravel()
        if model.isInside(2, t, uv, parametric=True) != v.size:
            raise ValueError("Band leaves a trimmed STEP face.")
        xyz.append(model.getValue(2, t, uv).reshape(len(u), 5, 3))
        normals.append(model.getNormal(t, uv).reshape(len(u), 5, 3))
    points, directions = join_halves(xyz), join_halves(normals)
    if (not np.allclose(points[:, 4], shared, rtol=0, atol=1e-7)
            or not np.allclose(np.linalg.norm(directions, axis=2), 1, rtol=0, atol=1e-10)):
        raise ValueError("Incorrect CAD edge or surface normals.")
    return points, directions, [lower, upper], edge[1]


def mesh(points, directions, first):
    shape = tuple(s - 1 for s in first.shape)
    index, cells = S["topology"](DEPTH, True, shape=shape, transitions=TRANSITIONS)
    mask, a, b, boundary = S["census"](index, cells, DEPTH, True, shape=shape, transitions=TRANSITIONS)
    joins = W["SEC"]["connectivity"](index, cells, (a, b), boundary[0], shape=shape,
                                     cuts=((1, 4), (0, shape[0] // 2)))
    i, j, k = index.T
    nodes = points[i, j] + directions[i, j] * W["offsets"](first)[i, j, k, None]
    metrics = S["metrics"](nodes, cells, mask, a, b)
    for face in nodes[boundary[0]]:
        S["_geometry"](face)
    area = np.linalg.norm(S["QUAD"](nodes[boundary[0]])[1], axis=1).sum()
    return (nodes, cells, boundary), dict(**metrics, **joins, wall_area_m2=float(area),
                                          coarsened=True, outer_faces=len(boundary[1]),
                                          min_first_m=float(first.min()), max_first_m=float(first.max()),
                                          passes_local=W["SEC"]["acceptable"](metrics))


def build(gmsh, source, points, target, slope, output):
    model = gmsh.model
    upper = S["skin"](model, source)
    controls = []
    for pitch in (.0022, PITCH):
        xyz, n, _, _ = wall(model, upper, np.linspace(.994, .966, 17), pitch)
        _, sample = mesh(xyz, n, np.full(xyz.shape[:2], W["MAXIMUM"]))
        controls.append(dict(sample, pitch_m=pitch))
    u = np.linspace(BOUNDS[1], BOUNDS[0], SHAPE[0] + 1)
    xyz, n, faces, edge = wall(model, upper, u, PITCH)
    heights = R["interpolate"](points, target, xyz.reshape(-1, 3), slope=slope).reshape(xyz.shape[:2])
    # The archived fit can saturate. Exercise the full range separately in both directions.
    phase = np.linspace(0., 6 * np.pi, len(u))[:, None] + np.linspace(-.09, .09, 9)
    stress = R["LOW"] + .5 * (R["HIGH"] - R["LOW"]) * (1 - np.cos(phase))
    cases = {}
    name = model.getCurrent()
    for key, first in (("leading_edge", heights), ("edge_stress", stress)):
        band, row = mesh(xyz, n, first)
        if not row["passes_local"]:
            raise ValueError(f"Rejected {key} mesh {row}")
        row["export"] = S["export"](gmsh, output / (key + ".msh"), *band)
        cases[key] = row
        model.remove()
        model.setCurrent(name)
    return dict(surfaces=faces, shared_edge=edge, shape=list(SHAPE), span_bounds=list(BOUNDS),
                pitch_m=PITCH, tip_controls=controls, cases=cases)


def run(root, output, *, generator=build,
        scope="Leading edge only. No root or tip closure, exterior or solved y+."):
    import gmsh

    if gmsh.isInitialized() or gmsh.__version__ != "4.15.2":
        raise ValueError("Use isolated Gmsh 4.15.2.")
    output = S["fresh"](output)
    pin, source, wall_data, points, k = R["samples"](root)
    study = DATA / "wall-function-spacing.json"
    recorded = json.loads(study.read_bytes())
    if (recorded["source_receipt_sha256"] != pin or recorded["step_sha256"] != P["STEP_SHA256"]
            or recorded["measured_faces"] != len(points)
            or recorded["unsupported_faces"] != len(wall_data["geometry_issues"])):
        raise ValueError("Spacing and historical inputs differ.")
    fit = recorded["selected"]
    target = np.clip(fit["target"] * k, R["LOW"], R["HIGH"])
    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.option.setString("Geometry.OCCTargetUnit", "M")
        result = generator(gmsh, source, points, target, fit["slope"], output)
    finally:
        gmsh.finalize()
    P["verify"](root, P["KIND"])
    if P["digest"](root / "receipt.json") != pin:
        raise ValueError("Historical archive changed.")
    result.update(scope=scope,
                  source_receipt_sha256=pin, step_sha256=P["STEP_SHA256"], gmsh=gmsh.__version__,
                  spacing_sha256=P["digest"](study), wall_treatment="wall_function",
                  full_wing_admitted=False, flow_started=False)
    with (output / "manifest.json").open("x", encoding="utf8", newline="\n") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
        stream.write("\n")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    print(run(args.archive, args.output)["cases"])
