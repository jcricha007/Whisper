"""Bounded M6 strips with a conformal 4-to-2 transition after ten wall rows."""
import argparse
import json
import math
from pathlib import Path
import runpy

import numpy as np

from whisper.qualification.capture import digest, fresh
from whisper.qualification.openfoam_walls import _geometry
from whisper.qualification.wing_case import ROOT_CHORD_M, STEP_SHA256

HERE = Path(__file__).resolve().parent
PATCH = runpy.run_path(str(HERE / "m6_wall_patch.py"))
QUAD = runpy.run_path(str(HERE / "m6_prism_spacing.py"))["_quad"]
NX, NY = 32, 16
FACES = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4],
                  [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])


def schedule():
    """Preserve first ten heights, total envelope and a maximum growth of 1.3."""
    pin, original = PATCH["recipe"]()
    transition = original[10] * 2 ** (np.arange(12) / 4)
    start = np.r_[original[:10], transition]
    remaining = math.fsum(original) - math.fsum(start)
    count = 1
    while start[-1] * sum(1.3 ** i for i in range(1, count + 1)) < remaining:
        count += 1
    powers = np.arange(1, count + 1)
    lo, hi = 1., 1.3
    for _ in range(60):
        ratio = (lo + hi) / 2
        if np.sum(start[-1] * ratio ** powers) < remaining:
            lo = ratio
        else:
            hi = ratio
    heights = np.r_[start, start[-1] * lo ** powers]
    if (not np.isclose(heights.sum(), original.sum(), rtol=1e-12, atol=0)
            or np.any(np.diff(heights) < 0) or np.any(heights[1:] > 1.30000001 * heights[:-1])):
        raise ValueError("Invalid wall schedule.")
    return pin, np.r_[heights, heights[-1]]  # one external cap row


def topology(depth, coarsen, *, shape=(NX, NY), transitions=6, start=10):
    """Integer node indices avoid tolerance-based matching at block seams."""
    nx, ny = shape
    if nx < 1 or ny < 1 or (coarsen and (start < 1 or transitions < 1 or start + 2 * transitions > depth)):
        raise ValueError("Invalid strip dimensions or transition count.")
    nodes, cells = {}, []

    def point(i, j, k):
        return nodes.setdefault((i, j, k), len(nodes))

    dx = dy = 1
    k = 0
    while k < depth:
        if coarsen and start <= k < start + 2 * transitions:
            # Six quadrilaterals span four fine edges, two coarse edges
            # and a full-height edge on either side. Alternate directions.
            along_x = (k - start) % 4 == 0
            width, stride, span, step = (nx, dx, ny, dy) if along_x else (ny, dy, nx, dx)
            if width % (4 * stride) or span % step or k + 2 > depth:
                raise ValueError("Incomplete transition block.")
            for x in range(0, width, 4 * stride):
                bottom = [(x + i * stride, k) for i in range(5)]
                a, b, c, d, e = bottom
                p, q, r = [(x + i * stride, k + 1) for i in (1, 2, 3)]
                h, g, f = [(x + i * stride, k + 2) for i in (0, 2, 4)]
                for face in ((a, b, p, h), (b, c, q, p), (c, d, r, q),
                             (d, e, f, r), (h, p, q, g), (q, r, f, g)):
                    for y in range(0, span, step):
                        ends = (y + step, y) if along_x else (y, y + step)
                        cells.append([point(u, v, z) if along_x else point(v, u, z)
                                      for v in ends for u, z in face])
            if along_x:
                dx *= 2
            else:
                dy *= 2
            k += 2
        else:
            for i in range(0, nx, dx):
                for j in range(0, ny, dy):
                    cells.append([point(x, y, z) for z in (k, k + 1)
                                  for x, y in ((i, j), (i+dx, j), (i+dx, j+dy), (i, j+dy))])
            k += 1
    return np.array(list(nodes)), np.array(cells)


def tile_axes(nx=16, ny=8, edge_x=10, edge_y=11, repeats=2):
    """Repeat a footprint of 432 by 192 millionths of the root chord."""
    def axis(count, length, edge):
        if count <= 2 or repeats < 1 or not 0 < 2 * edge < length:
            raise ValueError("Invalid tile dimensions.")
        interior = np.full(count - 2, (length - 2 * edge) / (count - 2))
        pitch = np.tile(np.r_[edge, interior, edge], repeats) * 1e-6
        values = np.r_[0., np.cumsum(pitch)]
        return values - values[-1] / 2

    return axis(nx, 432, edge_x), axis(ny, 192, edge_y)


def tile_census(index, cells, paired, coarsen):
    """Check the two internal seams and ten straight cells above each wall face."""
    n = NX * NY * 10
    rows = cells[:n].reshape(10, NX, NY, 8)
    k, i, j = np.indices(rows.shape[:3])
    origin = np.stack((i, j, k), axis=-1)
    offsets = np.array([[u, v, w] for w in (0, 1) for u, v in ((0, 0), (1, 0), (1, 1), (0, 1))])
    if not np.array_equal(index[rows], origin[..., None, :] + offsets):
        raise ValueError("Interrupted tile column in the first ten rows.")
    # census() has verified opposite winding. Count one face from each pair.
    faces = cells[:, FACES].reshape(-1, 4)[paired]
    seams = []
    for axis, cut in enumerate((NX // 2, NY // 2)):
        coords = index[:, axis]
        vertices = coords[cells]
        if np.any((vertices.min(axis=1) < cut) & (vertices.max(axis=1) > cut)):
            raise ValueError("Cell crosses a tile seam.")
        seams.append(int((coords[faces] == cut).all(axis=1).sum()))
    if seams != ([252, 480] if coarsen else [528, 1056]):
        raise ValueError("Incomplete tile seam.")
    return dict(seam_faces=seams, ten_row_columns=NX * NY)


def coordinates(model, surface, site, index, heights, *, tiled=False, pitch_scale=1.):
    uv = np.asarray(PATCH["SITES"][site])
    du, dv = model.getDerivative(2, surface, uv).reshape(2, 3)
    u = np.array([1., -np.dot(du, dv) / np.dot(dv, dv)])
    norm = model.getNormal(surface, uv)
    u *= np.sign(np.dot(np.cross(du, dv), norm)) / np.linalg.norm(u[0] * du + u[1] * dv)
    v = np.array([0., 1. / np.linalg.norm(dv)])
    if tiled:
        x, y = tile_axes()
        if not math.isfinite(pitch_scale) or pitch_scale <= 0:
            raise ValueError("Invalid tile scale.")
        x *= pitch_scale
        y *= pitch_scale
    else:
        # Vary spacing along the strip. The two topologies share every wall node.
        pitch = 13.5e-6 - 1.5e-6 * np.cos(2 * np.pi * (np.arange(NX) + .5) / NX)
        x = np.r_[0., np.cumsum(pitch)]
        x -= x[-1] / 2
        y = (np.arange(NY + 1) - NY/2) * 12e-6
    ij, inverse = np.unique(index[:, :2], axis=0, return_inverse=True)
    params = (uv + x[ij[:, 0], None]*u + y[ij[:, 1], None]*v).ravel()
    if model.isInside(2, surface, params, parametric=True) != len(ij):
        raise ValueError("Footprint leaves the original M6 surface.")
    xyz = model.getValue(2, surface, params).reshape(-1, 3)
    normals = model.getNormal(surface, params).reshape(-1, 3)
    if not np.allclose(np.linalg.norm(normals, axis=1), 1.) or (normals @ norm <= 0).any():
        raise ValueError("Invalid strip normals.")
    return xyz[inverse] + normals[inverse] * np.r_[0., np.cumsum(heights)][index[:, 2], None]


def census(index, cells, depth, coarsen, *, shape=(NX, NY), transitions=6):
    nx, ny = shape
    if (cells.min() < 0 or cells.max() >= len(index) or np.unique(cells).size != len(index)
            or np.any(np.diff(np.sort(cells, axis=1), axis=1) == 0)):
        raise ValueError("Invalid strip connectivity.")
    faces = cells[:, FACES].reshape(-1, 4)
    _, first, inv, count = np.unique(np.sort(faces, axis=1), axis=0, return_index=True,
                                    return_inverse=True, return_counts=True)
    if count.max() > 2 or len(np.unique(index, axis=0)) != len(index):
        raise ValueError("Non-manifold strip.")
    internal = count[inv] == 2
    a, b = np.argsort(inv)[np.repeat(count == 2, count)].reshape(-1, 2).T
    reverse = faces[b, ::-1]
    if not np.logical_or.reduce([np.all(faces[a] == np.roll(reverse, i, axis=1), axis=1)
                                 for i in range(4)]).all():
        raise ValueError("Internal face orientation mismatch.")
    boundary = faces[first[count == 1]]
    coords = index[boundary]
    base = (coords[:, :, 2] == 0).all(axis=1)
    top = (coords[:, :, 2] == depth).all(axis=1)
    side = np.logical_or.reduce([(coords[:, :, axis] == edge).all(axis=1)
                                 for axis, limit in enumerate(shape) for edge in (0, limit)])
    if (not np.all(base.astype(int) + top + side == 1) or base.sum() != nx * ny
            or top.sum() != (nx * ny // 2**transitions if coarsen else nx * ny)):
        raise ValueError("Unexpected external face or broken strip interface.")
    return internal.reshape(-1, 6), a, b, (boundary[base], boundary[top], boundary[side])


def interface_quality(owner, neighbour, centre, area):
    delta = neighbour - owner
    proj = (delta * area).sum(axis=1)
    if not np.isfinite(proj).all() or (proj <= 0).any():
        raise ValueError("Folded interface.")
    alpha = ((centre - owner) * area).sum(axis=1) / proj
    cosine = proj / (np.linalg.norm(area, axis=1) * np.linalg.norm(delta, axis=1))
    return float(np.minimum(alpha, 1-alpha).min()), float(np.degrees(np.arccos(cosine.min())))


def metrics(nodes, cells, internal, a, b, *, with_geometry=False):
    centre, normal = QUAD(nodes[cells[:, FACES].reshape(-1, 4)])
    fc, n = centre.reshape(-1, 6, 3), normal.reshape(-1, 6, 3)
    ref = fc.mean(axis=1)
    vol3 = ((fc - ref[:, None]) * n).sum(axis=2)
    if not np.isfinite(vol3).all() or np.any(vol3 <= 0):
        raise ValueError("Inverted strip face pyramid.")
    volume = vol3.sum(axis=1) / 3
    cc = ((.75 * fc + .25 * ref[:, None]) * vol3[:, :, None]).sum(axis=1) / vol3.sum(axis=1)[:, None]
    weight, angle = interface_quality(cc[a // 6], cc[b // 6], centre[a], normal[a])
    vec = np.where(internal[:, :, None], n, 0.)
    mean = np.linalg.norm(vec, axis=2).sum(axis=1) / internal.sum(axis=1)
    scaled = vec / mean[:, None, None]
    determinant = np.linalg.det(scaled.swapaxes(1, 2) @ scaled) / 8
    if not np.isfinite(determinant).all() or np.any(determinant <= 0):
        raise ValueError("Invalid strip determinant.")
    result = dict(hexes=len(cells), min_det=float(determinant.min()),
                  failed=int((determinant < .001).sum()), volume=float(volume.sum()),
                  min_volume=float(volume.min()), min_weight=weight, max_nonorthogonality=angle)
    return (result, cc, centre, normal) if with_geometry else result




def skin(model, source):
    occ = model.occ
    occ.importShapes(str(source))
    occ.synchronize()
    solid, = model.getEntities(3)
    occ.dilate([solid], 0, 0, 0, *([1 / ROOT_CHORD_M] * 3))
    occ.synchronize()
    surface, = [tag for dim, tag in model.getEntities(2)
                if np.allclose(model.getValue(dim, tag, [.5, .5]),
                               (.810032, .738009, .036172), rtol=0, atol=1e-6)]
    return surface


def export(gmsh, path, nodes, cells, boundary):
    # One physical and elementary group for each surface and the fluid.
    # Write 17 significant digits so the normal offsets round-trip exactly.
    groups = [*boundary, cells]
    with path.open("x", encoding="ascii", newline="\n") as out:
        out.write('$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n4\n'
                  '2 1 "wing"\n2 2 "outer"\n2 3 "sides"\n3 4 "fluid"\n$EndPhysicalNames\n')
        out.write(f"$Nodes\n{len(nodes)}\n")
        for i, (x, y, z) in enumerate(nodes, 1):
            out.write(f"{i} {x:.17g} {y:.17g} {z:.17g}\n")
        out.write(f"$EndNodes\n$Elements\n{sum(map(len, groups))}\n")
        i = 0
        for tag, faces in enumerate(groups, 1):
            kind = 5 if tag == 4 else 3
            for start in range(0, len(faces), 32768):
                for face in (faces[start:start+32768] + 1).tolist():
                    i += 1
                    out.write(f"{i} {kind} 2 {tag} {tag} " + " ".join(map(str, face)) + "\n")
        out.write("$EndElements\n")
    gmsh.open(str(path))
    model = gmsh.model
    mesh = model.mesh
    tags, xyz, _ = mesh.getNodes()
    if (len(tags) != len(nodes) or not np.array_equal(np.sort(tags), np.arange(1, len(nodes)+1))
            or not np.array_equal(nodes[tags-1], xyz.reshape(-1, 3))):
        raise ValueError("Node coordinates changed during MSH round trip.")
    for tag, (rows, name) in enumerate(zip(groups, ("wing", "outer", "sides", "fluid")), 1):
        dim, kind = (3, 5) if tag == 4 else (2, 3)
        ids, conn = mesh.getElementsByType(kind, tag)
        if (model.getPhysicalName(dim, tag) != name or list(model.getEntitiesForPhysicalGroup(dim, tag)) != [tag]
                or not np.array_equal(conn.reshape(rows.shape), rows + 1)):
            raise ValueError("Unexpected Gmsh connectivity or group.")
    jac = mesh.getElementQualities(ids, "minDetJac")
    if not np.isfinite(jac).all() or jac.min() <= 0:
        raise ValueError("Nonpositive Gmsh Jacobian.")
    return dict(file=path.name, sha256=digest(path), min_jacobian=float(jac.min()))


def run(source, output, *, tiled=False):
    import gmsh

    if digest(source) != STEP_SHA256:
        raise ValueError("Expected the pinned M6 STEP.")
    if gmsh.isInitialized() or gmsh.__version__ != "4.15.2":
        raise RuntimeError("Use isolated Gmsh 4.15.2.")
    output = fresh(output)
    pin, heights = schedule()
    report = dict(scope="Isolated wall strips. No wing admission or flow.", gmsh=gmsh.__version__,
                  step_sha256=STEP_SHA256, recipe_sha256=pin, heights_including_cap=heights.tolist(),
                  wall_shape=[NX, NY], cases={})
    if tiled:
        report.update(tile_shape=[16, 8], repeats=[2, 2], edge_pitch=[10e-6, 11e-6],
                      scope="Four adjoining wall tiles in one STEP chart. No wing admission or flow.")
    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.option.setString("Geometry.OCCTargetUnit", "M")
        surface = skin(gmsh.model, source)
        original = gmsh.model.getCurrent()
        for coarsen in (False, True):
            index, cells = topology(len(heights), coarsen)
            internal, a, b, boundary = census(index, cells, len(heights), coarsen)
            details = tile_census(index, cells, a, coarsen) if tiled else {}
            for site in (PATCH["SITES"] if coarsen else ["mid"]):
                gmsh.model.setCurrent(original)
                nodes = coordinates(gmsh.model, surface, site, index, heights, tiled=tiled)
                for quad in nodes[boundary[0]]:
                    _geometry(quad)
                name = ("transition_" if coarsen else "straight_") + site
                if tiled:
                    name = "tiled_" + name
                stats = metrics(nodes, cells, internal, a, b)
                # The curved straight control must remain a negative control.
                expected = 0 if coarsen else len(boundary[1])
                count_ok = stats["failed"] > 0 if tiled and not coarsen else stats["failed"] == expected
                if not (stats["min_weight"] >= .05 and stats["max_nonorthogonality"] < 65
                        and count_ok):
                    raise ValueError(f"Unexpected strip estimate for {name}: {stats}")
                path = output / (name + ".msh")
                info = export(gmsh, path, nodes, cells, boundary)
                gmsh.model.remove()
                report["cases"][name] = dict(site=site, coarsened=coarsen, wall_faces=len(boundary[0]),
                                             outer_faces=len(boundary[1]), export=info, **details, **stats)
                print(name, stats["hexes"], "cells, predicted failures", stats["failed"], flush=True)
        if digest(source) != STEP_SHA256:
            raise ValueError("M6 input changed during generation.")
        (output / "manifest.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n",
                                              encoding="utf8", newline="\n")
        return report
    finally:
        gmsh.finalize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", type=Path)
    parser.add_argument("output", type=Path, help="Fresh output directory")
    parser.add_argument("--tiled", action="store_true", help="Generate four shared 16 by 8 footprints per site")
    args = parser.parse_args()
    run(args.step, args.output, tiled=args.tiled)
