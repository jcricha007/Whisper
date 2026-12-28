"""Exterior-only Gmsh control for the pinned joined M6. No native admission or solve."""
import argparse
from itertools import product
import json
import math
from pathlib import Path
import runpy

import numpy as np

from whisper.qualification.capture import digest, fresh

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent / "validation/m6_recovery"
WING = runpy.run_path(str(HERE / "m6_joined_wing.py"))
FACES = np.array(WING["TET_FACES"])
LIMIT = 0.001


def quality(points, external):
    return WING["_quality"](WING["_areas"](points[:, FACES]), external)


def adjust(nodes, tets, external, failed, fixed, plane):
    """Improve the worst incident tet while preserving positive signed volumes."""
    directions = np.array(list(product((-1., 0., 1.), repeat=3)))
    moves = []
    for i in failed:
        for _ in range(6):
            best = None
            for v in tets[i]:
                if fixed[v]:
                    continue
                incident = np.flatnonzero((tets == v).any(axis=1))
                local = tets[incident]
                old = nodes[local]
                distances = np.linalg.norm(old - nodes[v], axis=2)
                scale = distances[distances > 0].min()
                allowed = directions[directions[:, 1] == 0] if plane[v] else directions
                steps = scale * np.array([0, .04, .1, .2, .35, .5])
                delta = (steps[:, None, None] * allowed).reshape(-1, 3)
                trial = old[None] + (local == v)[None, :, :, None] * delta[:, None, None, :]
                score = quality(trial.reshape(-1, 4, 3), np.tile(external[incident], (len(delta), 1)))
                score = score.reshape(len(delta), -1).min(axis=1)
                volume6 = np.linalg.det(trial[:, :, 1:] - trial[:, :, :1])
                if np.any(volume6[0] <= 0):
                    raise ValueError("Invalid input tetrahedron.")
                score[(volume6 < .4 * volume6[0]).any(axis=1)] = -1
                j = int(np.argmax(score))
                if score[j] > score[0] and (best is None or best[0] < score[j]):
                    best = score[j], v, delta[j]
            if best is None:
                break
            value, v, move = best
            nodes[v] += move
            moves.append(int(v))
            if value > 1.5 * LIMIT:
                break
    return np.unique(np.asarray(moves, dtype=int))


def split(parents, first):
    """Insert one centroid per parent, keeping all four original faces."""
    children = np.repeat(parents[:, None, :], 4, axis=1)
    for i in range(4):
        children[:, i, i] = first + np.arange(len(parents))
    return children.reshape(-1, 4)


def repair(model, reference):
    mesh = model.mesh
    groups = {model.getPhysicalName(d, t): model.getEntitiesForPhysicalGroup(d, t)
              for d, t in model.getPhysicalGroups()}

    def surface(name):
        return np.concatenate([mesh.getElementsByType(2, tag)[1] for tag in groups[name]]).reshape(-1, 3)

    tags, xyz, _ = mesh.getNodes()
    nodes = np.full((int(tags.max()) + 1, 3), np.nan)
    nodes[tags] = xyz.reshape(-1, 3)
    wedges = mesh.getElementsByType(6)[1].reshape(-1, reference["prism_layers"], 6)
    far, symmetry = surface("farfield"), surface("symmetry")
    volumes = [t for t in groups["fluid"] if len(mesh.getElementsByType(4, t)[0])]
    volume, = volumes
    ids, cell_nodes = mesh.getElementsByType(4, volume)
    tets = cell_nodes.reshape(-1, 4)
    external = WING["interface"](tets, wedges[:, -1, 3:], np.vstack((far, symmetry)))
    values = np.concatenate([quality(nodes[c], e) for c, e in
                             zip(np.array_split(tets, 8), np.array_split(external, 8))])
    failed = values < LIMIT
    edge = external.sum(axis=1) > 1
    expected = reference["determinant_estimate"]
    if (int(failed.sum()) != expected["tets_below"] or np.any(edge & ~failed)
            or int(edge.sum()) != expected["tets_with_fewer_than_three_internal_faces"]):
        raise ValueError("The exterior no longer matches the reviewed control.")

    fixed, plane = np.zeros((2, len(nodes)), dtype=bool)
    fixed[wedges] = fixed[far] = True
    plane[symmetry] = True
    before = nodes.copy()
    changed = adjust(nodes, tets, external, np.flatnonzero(failed & ~edge), fixed, plane)
    if not np.array_equal(before[fixed], nodes[fixed]) or np.any(nodes[plane, 1]):
        raise ValueError("Moved a protected node or left the symmetry plane.")
    for tag in changed:
        mesh.setNode(int(tag), nodes[tag], [])
    parents = tets[edge]
    first = len(nodes)
    centres = nodes[parents].mean(axis=1)
    children = split(parents, first)
    mesh.removeElements(3, volume, ids[edge])
    mesh.addNodes(3, volume, np.arange(first, first + len(parents)), centres.ravel())
    mesh.addElementsByType(volume, 4, [], children.ravel())
    return dict(split_tets=len(parents), inserted_nodes=len(centres), adjusted_nodes=len(changed),
                adjusted_on_symmetry=int(plane[changed].sum()),
                max_displacement=float(np.linalg.norm(nodes[changed] - before[changed], axis=1).max(initial=0)))


def verify_control(reference, result, edits):
    for key in ("wall", "prisms", "prism_layers", "boundary_faces", "interface_triangles",
                "projected_symmetry_quads", "first_edge_range", "wing_volume"):
        if reference[key] != result[key]:
            raise ValueError("Changed joined control: " + key)
    if (not math.isclose(result["fluid_volume"], reference["fluid_volume"], rel_tol=0, abs_tol=1e-8)
            or result["tetrahedra"] != reference["tetrahedra"] + 3 * edits["split_tets"]):
        raise ValueError("Unexpected exterior volume or count.")
    old, new = (r["determinant_estimate"] for r in (reference, result))
    if old["prisms_below_by_layer"] != new["prisms_below_by_layer"]:
        raise ValueError("The prism row counts changed.")
    if new["tets_below"] or new["tet_min"] < LIMIT:
        raise ValueError("Unresolved exterior determinant failures.")


def run(source, output):
    import gmsh

    reference = json.loads((EVIDENCE / "joined-wing.json").read_bytes())
    if source.is_symlink() or digest(source) != reference["msh_sha256"]:
        raise ValueError("Expected the original joined MSH.")
    if gmsh.isInitialized() or gmsh.__version__ != "4.15.2":
        raise RuntimeError("Run in an isolated process with Gmsh 4.15.2.")
    path = fresh(output) / "exterior.msh"
    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.open(str(source))
        edits = repair(gmsh.model, reference)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.option.setNumber("Mesh.Binary", 0)
        gmsh.write(str(path))
        gmsh.clear()
        gmsh.open(str(path))
        result = WING["review"](gmsh.model, reference["prism_layers"])
        verify_control(reference, result, edits)
        if digest(source) != reference["msh_sha256"]:
            raise ValueError("Original mesh changed during generation.")
        report = dict(scope="Diagnostic exterior control only. No native check, admission or flow.",
                      gmsh=gmsh.__version__, source_msh_sha256=reference["msh_sha256"],
                      msh_sha256=digest(path), edits=edits, **result)
        (path.parent / "summary.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n",
                                                  encoding="utf8", newline="\n")
        return report
    finally:
        gmsh.finalize()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, help="Original joined.msh")
    cli.add_argument("output", type=Path, help="Fresh diagnostic directory")
    args = cli.parse_args()
    print(json.dumps(run(args.source, args.output), allow_nan=False, indent=2))
