"""Gmsh-only M6 prism/tetrahedron experiment. Never authorizes a flow solve."""
import argparse
import json
import math
from pathlib import Path
import runpy

import numpy as np

from whisper.qualification.capture import digest, fresh
from whisper.qualification.catalog import catalog
from whisper.qualification.openfoam_walls import _geometry
from whisper.qualification.wing_case import FULL_SEMISPAN, ROOT_CHORD_M, STEP_SHA256

PATCH = runpy.run_path(str(Path(__file__).with_name("m6_wall_patch.py")))
BOX = dict(VIn=0.025, VOut=0.55, XMin=-0.10, XMax=1.55, YMin=0, YMax=1.65,
           ZMin=-0.10, ZMax=0.10, Thickness=2.1)
TET_FACES = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]
PRISM_SIDES = [[0, 1, 4, 3], [1, 2, 5, 4], [2, 0, 3, 5]]


def _domain(model, outer):
    """Join the top of the Gmsh extrusion to the original rectangular domain."""
    geo = model.geo
    rim = geo.addCurveLoop([t for _, t in model.getBoundary(outer)], reorient=True)
    points = [geo.addPoint(x, y, z, BOX["VOut"]) for y in (0, 5)
              for x, z in ((-5, -5), (7, -5), (7, 5), (-5, 5))]
    segments = {}

    def side(a, b):
        if (a, b) not in segments:
            tag = geo.addLine(points[a], points[b])
            segments[a, b], segments[b, a] = tag, -tag
        return segments[a, b]

    def plane(indices, holes=()):
        lines = [side(i, j) for i, j in zip(indices, indices[1:] + indices[:1])]
        return geo.addPlaneSurface([geo.addCurveLoop(lines), *holes])

    symmetry = plane([0, 1, 2, 3], [rim])
    farfield = [plane([4, 7, 6, 5])]
    for a in range(4):
        b = (a+1) % 4
        farfield.append(plane([a, a+4, b+4, b]))
    shell = geo.addSurfaceLoop([symmetry, *farfield, *[t for _, t in outer]])
    volume = geo.addVolume([shell])
    geo.synchronize()
    return symmetry, farfield, volume


def generate(gmsh, source, path, heights):
    model = gmsh.model
    occ, mesh = model.occ, model.mesh
    gmsh.option.setString("Geometry.OCCTargetUnit", "M")
    occ.importShapes(str(source))
    occ.synchronize()
    solid, = model.getEntities(3)
    occ.dilate([solid], 0, 0, 0, *([1 / ROOT_CHORD_M] * 3))
    occ.synchronize()
    volume = occ.getMass(*solid)
    root, = [s for s in model.getEntities(2)
             if max(abs(model.getBoundingBox(*s)[i]) for i in (1, 4)) < 1e-6]
    occ.remove([solid, root], recursive=False)
    occ.synchronize()
    near = set(model.getEntities())
    skin = model.getEntities(2)
    if len(skin) != 10:
        raise ValueError("Expected the ten pinned exterior CAD faces.")
    gmsh.option.setNumber("Geometry.ExtrudeReturnLateralEntities", 0)
    extrusion = model.geo.extrudeBoundaryLayer(skin, [1]*len(heights), np.cumsum(heights), True)
    model.geo.synchronize()
    layers = [p for p in extrusion if p[0] == 3]
    outer = [p for p in extrusion if p[0] == 2]
    root_faces = set(model.getBoundary(layers, oriented=False)) - set(outer) - set(skin)
    if len(root_faces) != 4 or len(layers) != len(skin) or len(outer) != len(skin):
        raise ValueError("Unexpected layer termination at the symmetry plane.")
    sym, far, air = _domain(model, outer)
    model.addPhysicalGroup(2, [t for _, t in skin], name="wing")
    model.addPhysicalGroup(2, [t for _, t in root_faces] + [sym], name="symmetry")
    model.addPhysicalGroup(2, far, name="farfield")
    model.addPhysicalGroup(3, [t for _, t in layers] + [air], name="fluid")
    gmsh.option.setNumber("Mesh.MeshSizeMin", 0.008)
    gmsh.option.setNumber("Mesh.MeshSizeMax", BOX["VOut"])
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 30)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.Algorithm3D", 1)
    mesh.setSizeCallback(lambda d, t, x, y, z, size: min(size, 0.018) if (d, t) in near else size)
    field = mesh.field.add("Box")
    for key, value in BOX.items():
        mesh.field.setNumber(field, key, value)
    mesh.field.setAsBackgroundMesh(field)
    mesh.generate(3)
    mesh.removeSizeCallback()
    # Normal extrusion can move the root off y=0. Include the entire
    # surrounding symmetry face and all its edges when imposing the plane.
    entities = list(root_faces) + [(2, sym)]
    curves = set(model.getBoundary(entities, combined=False, oriented=False))
    points = set(model.getBoundary(list(curves), combined=False, oriented=False))
    project = [*entities, *curves, *points]
    moved = np.concatenate([mesh.getNodes(d, t)[1][1::3] for d, t in project])
    excursion = float(np.max(np.abs(moved)))
    if not math.isfinite(excursion) or excursion > math.fsum(heights):
        raise ValueError("Unexpected symmetry displacement.")
    mesh.affineTransform([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0], project)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.option.setNumber("Mesh.Binary", 0)
    gmsh.write(str(path))
    return dict(cad_volume=volume, max_symmetry_correction=excursion)


def _same_faces(a, b):
    def canonical(rows):
        ids = np.sort(rows, axis=1)
        return ids[np.lexsort(ids.T)]
    return a.shape == b.shape and np.array_equal(canonical(a), canonical(b))


def columns(wall, prisms, root_quads, depth):
    """Require shared node IDs through every seam and every row, including the tip."""
    if len(prisms) != depth * len(wall) or not len(wall):
        raise ValueError("Incomplete prism count.")
    stacks = prisms.reshape(len(wall), depth, 6)
    if (not np.array_equal(stacks[:, 0, :3], wall)
            or not np.array_equal(stacks[:, 1:, :3], stacks[:, :-1, 3:])):
        raise ValueError("Disconnected wall or layer interface.")
    # Every incident wall triangle must use the same full node path for
    # each vertex. A different path creates a crack, a reused node a collapse.
    paths = np.concatenate((wall[:, None, :], stacks[:, :, 3:]), axis=1)
    paths = paths.transpose(0, 2, 1).reshape(-1, depth+1)
    _, first, inverse = np.unique(paths[:, 0], return_index=True, return_inverse=True)
    unique = paths[first]
    if not np.array_equal(paths, unique[inverse]) or np.unique(unique).size != unique.size:
        raise ValueError("Split or collapsed layer paths.")
    directed = wall[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    _, inv, counts = np.unique(np.sort(directed), axis=0, return_inverse=True, return_counts=True)
    if counts.max() > 2 or len(np.unique(directed, axis=0)) != len(directed):
        raise ValueError("Non-manifold or inconsistently oriented skin.")
    boundary = counts[inv].reshape(-1, 3) == 1
    i, j = np.where(boundary)
    sides = stacks[i[:, None], :, np.array(PRISM_SIDES)[j]].transpose(0, 2, 1).reshape(-1, 4)
    if not _same_faces(sides, root_quads):
        raise ValueError("Exposed prism face outside the symmetry boundary.")
    return stacks, boundary


def interface(tets, top, exterior):
    """Cross-check the entire tet boundary against the layer tops and outer box."""
    faces = tets[:, TET_FACES].reshape(-1, 3)
    unique, inv, counts = np.unique(np.sort(faces), axis=0, return_inverse=True, return_counts=True)
    if counts.max() > 2 or not _same_faces(unique[counts == 1], np.vstack((top, exterior))):
        raise ValueError("Unmatched tetrahedral boundary.")
    # A face seen once in the tetrahedra can be shared with a prism.
    # Only symmetry and farfield triangles are external to the fluid.
    _, occurrences = np.unique(np.vstack((unique, np.sort(exterior))), axis=0, return_counts=True)
    return occurrences[inv].reshape(-1, 4) == 2


def _areas(points):
    return np.cross(points[..., 1, :] - points[..., 0, :],
                    points[..., 2, :] - points[..., 0, :]) / 2


def _quality(vectors, external):
    # Same face-area diagnostic as the small hex controls. All three
    # exterior groups are uncoupled. This cannot replace native checkMesh.
    vectors[external] = 0
    count = (~external).sum(axis=-1)
    mean = np.linalg.norm(vectors, axis=-1).sum(axis=-1) / np.maximum(count, 1)
    mean[count == 0] = 1
    scaled = vectors / mean[..., None, None]
    values = np.abs(np.linalg.det(scaled.swapaxes(-1, -2) @ scaled)) / 8
    # Fewer than three vectors cannot span 3D, even if floating point
    # cancellation leaves a tiny residual in the tensor determinant.
    values[count < 3] = 0
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite face area estimate.")
    return values


def estimate(nodes, stacks, sides, tets, external):
    layers = []
    for i, row in enumerate(stacks.transpose(1, 0, 2)):
        points = nodes[row]
        bottom, top = _areas(points[:, :3]), _areas(points[:, 3:])
        q = points[:, PRISM_SIDES]
        lateral = np.cross(q[:, :, 2] - q[:, :, 0], q[:, :, 3] - q[:, :, 1]) / 2
        vectors = np.concatenate((bottom[:, None], top[:, None], lateral), axis=1)
        mask = np.zeros(vectors.shape[:2], dtype=bool)
        mask[:, 0], mask[:, 2:] = i == 0, sides
        layers.append(_quality(vectors, mask))
    prism = np.asarray(layers)
    tet = np.concatenate([_quality(_areas(nodes[batch[:, TET_FACES]]), mask)
                          for batch, mask in zip(np.array_split(tets, 8), np.array_split(external, 8))])
    return dict(threshold=0.001, prism_min=float(prism.min()), tet_min=float(tet.min()),
                prisms_below=int((prism < 0.001).sum()), tets_below=int((tet < 0.001).sum()),
                tets_with_fewer_than_three_internal_faces=int((external.sum(axis=1) > 1).sum()),
                prisms_below_by_layer=(prism < 0.001).sum(axis=1).tolist())


def measure_wall(points):
    bins = catalog("tmr-onera-m6-2308")["wall_bins"]
    rows = [_geometry(face) for face in points]
    area = np.array([row[0] for row in rows])
    span = np.array([row[1][1] / FULL_SEMISPAN for row in rows])
    if span.min() < 0 or span.max() > 1:
        raise ValueError("Wall outside the reference semispan.")
    counts = np.histogram(span, bins=bins)[0]
    areas = np.histogram(span, bins=bins, weights=area)[0]
    if counts.sum() != len(rows) or counts.min() == 0 or areas.min() <= 0:
        raise ValueError("Incomplete span accounting.")
    return dict(faces=len(rows), measured_area=float(area.sum()), span_bins=bins,
                faces_by_bin=counts.tolist(), area_by_bin=areas.tolist())


def review(model, depth):
    mesh = model.mesh
    groups = {model.getPhysicalName(d, t): model.getEntitiesForPhysicalGroup(d, t).tolist()
              for d, t in model.getPhysicalGroups()}
    if (set(groups) != {"wing", "farfield", "symmetry", "fluid"}
            or set(mesh.getElementTypes(3)) != {4, 6} or set(mesh.getElementTypes(2)) != {2, 3}):
        raise ValueError("Unexpected MSH groups or element types.")
    tags, coords, _ = mesh.getNodes()
    nodes = np.full((int(tags.max()) + 1, 3), np.nan)
    nodes[tags] = coords.reshape(-1, 3)
    if not np.isfinite(coords).all():
        raise ValueError("Nonfinite mesh coordinates.")

    def surface(name, kind=2):
        return np.concatenate([mesh.getElementsByType(kind, t)[1]
                               for t in groups[name]]).reshape(-1, kind+1)

    wall, far, sym, root = surface("wing"), surface("farfield"), surface("symmetry"), surface("symmetry", 3)
    if (np.any(nodes[root, 1]) or np.any(nodes[sym, 1]) or len(mesh.getElementsByType(3)[0]) != len(root)
            or len(mesh.getElementsByType(2)[0]) != len(wall) + len(far) + len(sym)):
        raise ValueError("Off-plane symmetry or unaccounted surface elements.")
    prisms, wedge = mesh.getElementsByType(6)
    tetrahedra, tetra = mesh.getElementsByType(4)
    tets = tetra.reshape(-1, 4)
    stacks, sides = columns(wall, wedge.reshape(-1, 6), root, depth)
    external = interface(tets, stacks[:, -1, 3:], np.vstack((far, sym)))
    minimum = float(np.min([mesh.getElementQualities(ids, "minDetJac").min() for ids in (prisms, tetrahedra)]))
    volume = sum(float(mesh.getElementQualities(ids, "volume").sum()) for ids in (prisms, tetrahedra))
    a, b, c = nodes[wall].transpose(1, 0, 2)
    wing = float(np.einsum("ij,ij->", a, np.cross(b, c))) / 6
    if not (math.isfinite(minimum) and minimum > 0 and 0 < wing < 1
            and math.isclose(volume + wing, 600, rel_tol=0, abs_tol=1e-8)):
        raise ValueError("Invalid signed Jacobian or unmatched domain volume.")
    first = np.linalg.norm(nodes[stacks[:, 0, 3:]] - nodes[wall], axis=2)
    if not np.isfinite(first).all() or first.min() <= 0:
        raise ValueError("Invalid first edge.")
    return dict(wall=measure_wall(nodes[wall]), prism_layers=depth, prisms=len(prisms),
                boundary_faces=dict(wing=len(wall), symmetry=len(sym)+len(root), farfield=len(far)),
                tetrahedra=len(tetrahedra), total_cells=len(prisms)+len(tetrahedra),
                min_jacobian=minimum, wing_volume=wing, fluid_volume=volume,
                projected_symmetry_quads=len(root), interface_triangles=len(stacks),
                first_edge_range=[float(first.min()), float(first.max())],
                determinant_estimate=estimate(nodes, stacks, sides, tets, external))


def run(source, output):
    import gmsh

    if digest(source) != STEP_SHA256:
        raise ValueError("Expected the pinned M6 STEP.")
    if gmsh.isInitialized() or gmsh.__version__ != "4.15.2":
        raise RuntimeError("Run with Gmsh 4.15.2 in an isolated process.")
    recipe, heights = PATCH["recipe"]()
    path = fresh(output) / "joined.msh"
    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        geometry = generate(gmsh, source, path, heights)
        gmsh.clear()
        gmsh.open(str(path))
        result = review(gmsh.model, len(heights))
        if digest(source) != STEP_SHA256:
            raise ValueError("STEP changed during meshing.")
        report = dict(scope="Diagnostic Gmsh control only. No native screening, flow or admission.",
                      gmsh=gmsh.__version__, step_sha256=STEP_SHA256, msh_sha256=digest(path),
                      reference_recipe_sha256=recipe, first_height=float(heights[0]),
                      requested_thickness=math.fsum(heights), **geometry, **result)
        (path.parent / "summary.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n",
                                                   encoding="utf8", newline="\n")
        return report
    finally:
        gmsh.finalize()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", type=Path)
    cli.add_argument("output", type=Path, help="Fresh directory for the MSH and diagnostic report")
    args = cli.parse_args()
    print(json.dumps(run(args.step, args.output), allow_nan=False, indent=2))
