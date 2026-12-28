"""Diagnostic ONERA M6 wall columns. No flow, mesh admission or campaign writes."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import runpy

import numpy as np

from whisper.qualification.capture import digest, read_json, verify
from whisper.qualification.mesh_stream import MeshSources, mesh_list
from whisper.qualification.native_wing import KIND, inspect_wing
from whisper.qualification.openfoam_walls import _geometry
from whisper.qualification.wing_case import ROOT_CHORD_M, STEP_SHA256, case_files

STAGE = runpy.run_path(str(Path(__file__).with_name("m6_stage_study.py")))
THRESHOLD = 0.001
N = 6
# Parameters on the main upper skin, clear of seams. The tip cap and the
# sharp trailing edge itself need separate treatment on a joined mesh.
SITES = {"mid": (0.5, 0.5), "root_side": (0.01, 0.5), "tip_side": (0.99, 0.5),
         "aft": (0.5, 0.99), "nose": (0.5, 0.01)}
PITCHES = {"graded": 0.025, "level5": 0.015625, "level6": 0.0078125,
           "fine": 0.000030, "edge_control": 0.000012}


def recipe():
    text = case_files(level=5, layer_shrinker="displacement_laplacian")[STAGE["DICT"]]
    if any(text.count(key) != 1 for key in (
        "relativeSizes false;", "nSurfaceLayers 28;", "expansionRatio 1.3;",
        "firstLayerThickness 1e-06;", "addLayers true;",
    )):
        raise ValueError("Reassess the wall patch against the changed M6 recipe.")
    return sha256(text.encode("ascii")).hexdigest(), 1e-6 * 1.3 ** np.arange(28)


def level_tail(heights):
    """A Gmsh control with the same first 23 rows and overall thickness."""
    # At pitch 0.000012 the last five rows are taller than 30 pitches.
    # Spread that same distance evenly over 11 rows (28.6 pitches each).
    return np.r_[heights[:23], np.full(11, math.fsum(heights[23:]) / 11)]


def _aspect_bounds(counts):
    # Both very thin and very tall cells can fail. Bracket one crossing
    # on either side of a unit cube, for the two connectivity cases here.
    def meets(height):
        return STAGE["_box_determinant"]((1, 1, height), counts) >= THRESHOLD

    def crossing(bad):
        good = 1.0
        for _ in range(70):
            mid = (bad + good) / 2
            if meets(mid):
                good = mid
            else:
                bad = mid
        return good

    return crossing(1e-6), crossing(1e4)


def pitch_window(heights, area):
    """Constant square footprint away from edges, internal top interface."""
    if not (len(heights) and np.isfinite(heights).all() and np.min(heights) > 0
            and math.isfinite(area) and area > 0):
        raise ValueError("Expected finite positive heights and area.")
    wall, inner = _aspect_bounds((2, 2, 1)), _aspect_bounds((2, 2, 2))
    windows = [(float(h / hi), float(h / lo)) for h, (lo, hi) in
               zip(heights, [wall] + [inner] * (len(heights) - 1))]
    lower, upper = zip(*windows)
    small, large = max(lower), min(upper)
    return dict(min_pitch=small, min_limited_by_layer=lower.index(small) + 1,
                max_pitch=large, max_limited_by_layer=upper.index(large) + 1,
                columns_for_99pct_measured_area=math.ceil(0.99 * area / large**2)
                if small <= large else None)


def wall_history(root):
    """Join supported faces to native failed owners from the very same solve."""
    reference = Path(__file__).resolve().parents[1] / "validation/m6_recovery/achieved-wall.json"
    pin = read_json(reference)["source_receipt_sha256"]
    if digest(root / "receipt.json") != pin:
        raise ValueError("Expected the historical level 4 solve receipt.")
    report = inspect_wing(root)
    wall, case = report["wall"], root / "case"
    with MeshSources(case) as sources:
        owners = mesh_list(sources.tokens("owner", "labelList"), "labels")
        sources.verify()
    log = (case / "log.checkMesh.full").read_text(errors="replace")
    count, = re.findall(r"Cells with small determinant \(< 0\.001\) found, number of cells:\s*(\d+)", log)
    failed = STAGE["_cell_set"](case, "cellDeterminant", report["mesh"]["cells"], int(count))
    groups = {}
    for n in sorted({r["layer_count"] for r in wall["rows"]}):
        rows = [r for r in wall["rows"] if r["layer_count"] == n]
        bad = [owners[r["face_id"]] for r in rows if owners[r["face_id"]] in failed]
        groups[str(n)] = dict(faces=len(rows), faces_with_failed_owner=len(bad),
                              distinct_failed_owners=len(set(bad)),
                              min_owner_distance=min(r["first_cell_height_m"] for r in rows),
                              min_y_plus=min(r["y_plus"] for r in rows),
                              max_y_plus=max(r["y_plus"] for r in rows))
    verify(root, KIND)
    if digest(root / "receipt.json") != pin:
        raise ValueError("Historical receipt changed during replay.")
    return dict(receipt_sha256=pin, unsupported=len(wall["geometry_issues"]),
                native_faces=wall["native_wall_faces"], failed_cells=len(failed),
                measured_area=math.fsum(r["area_m2"] for r in wall["rows"]), by_layers=groups)


def _surface(model, source, site, pitch):
    """Use the same OCC import and scale as wing_geometry.triangulate."""
    occ = model.occ
    occ.importShapes(str(source))
    occ.synchronize()
    solid, = model.getEntities(3)
    occ.dilate([solid], 0, 0, 0, *([1 / ROOT_CHORD_M] * 3))
    occ.synchronize()
    skin, = [tag for dim, tag in model.getEntities(2)
             if np.allclose(model.getValue(dim, tag, [0.5, 0.5]),
                            (0.810032, 0.738009, 0.036172), atol=1e-6, rtol=0)]
    uv = np.asarray(SITES[site])
    normal = model.getNormal(skin, uv)
    # Locally orthogonal directions in parameter space. Gmsh trims the
    # original surface and generates the transfinite quads and normal layers.
    du, dv = model.getDerivative(2, skin, uv).reshape(2, 3)
    skew = -np.dot(du, dv) / np.dot(dv, dv)
    half = pitch * N / 2
    a = np.array([1, skew]) * half / np.linalg.norm(du + skew * dv)
    b = np.array([0, half / np.linalg.norm(dv)])
    corners = np.array([uv-a-b, uv-a+b, uv+a+b, uv+a-b])
    if model.isInside(2, skin, corners.ravel(), parametric=True) != 4 or normal[2] <= 0:
        raise ValueError("Patch leaves the pinned upper skin.")
    points = [occ.addPoint(*xy, 0) for xy in corners]
    lines = [occ.addLine(p, q) for p, q in zip(points, points[1:] + points[:1])]
    patch = occ.addTrimmedSurface(skin, [occ.addWire(lines)])
    occ.remove([solid], recursive=True)
    occ.remove([(1, line) for line in lines], recursive=True)
    occ.synchronize()
    for _, edge in model.getBoundary([(2, patch)], oriented=False):
        model.mesh.setTransfiniteCurve(edge, N + 1)
    model.mesh.setTransfiniteSurface(patch)
    model.mesh.setRecombine(2, patch)
    sign = np.sign(np.dot(model.getNormal(patch, uv), normal))
    return patch, sign, normal


def _columns(wall, hexes, depth):
    """Trace complete face connectivity from Gmsh wall quads to the outer cap."""
    if wall.shape != (N*N, 4) or hexes.shape != (depth*N*N, 8):
        raise ValueError("Unexpected wall or volume census.")
    starts = {tuple(sorted(h[:4])): i for i, h in enumerate(hexes)}
    current = wall
    order = []
    for _ in range(depth):
        indices = [starts.pop(tuple(sorted(face)), None) for face in current]
        if None in indices:
            raise ValueError("Broken or duplicated layer interface.")
        order.append(indices)
        current = hexes[indices, 4:]
    if starts:
        raise ValueError("Unvisited volume cells.")
    return hexes[np.asarray(order)]


def _determinants(columns, coords):
    """Predict from internal quadrilateral area vectors, including perimeter cells."""
    sides = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4],
                      [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])
    faces = columns[:, :, sides]
    _, inverse, counts = np.unique(np.sort(faces.reshape(-1, 4)), axis=0,
                                   return_inverse=True, return_counts=True)
    if counts.max() > 2:
        raise ValueError("Non-manifold face.")
    shared = counts[inverse].reshape(faces.shape[:-1]) == 2
    lateral = shared[:, :, 2:].sum(axis=2)
    if (shared[0, :, 0].any() or shared[-1, :, 1].any() or not shared[1:, :, 0].all()
            or not shared[:-1, :, 1].all() or not (lateral == lateral[0]).all()
            or np.bincount(lateral[0]).tolist() != [0, 0, 4, 4*(N-2), (N-2)**2]):
        raise ValueError("Patch connectivity differs from a single structured block.")
    q = coords[faces]
    vectors = np.cross(q[..., 2, :] - q[..., 0, :], q[..., 3, :] - q[..., 1, :]) / 2
    vectors[~shared] = 0
    mean = np.linalg.norm(vectors, axis=-1).sum(axis=-1) / shared.sum(axis=-1)
    scaled = vectors / mean[..., None, None]
    result = np.linalg.det(scaled.swapaxes(-1, -2) @ scaled) / 8
    if not np.isfinite(result).all() or (result < 0).any():
        raise ValueError("Invalid area tensor.")
    return result, lateral[0] == 4


def _group_corners(model):
    tags, xyz, _ = model.mesh.getNodes()
    coords = np.full((int(tags.max()) + 1, 3), np.nan)
    coords[tags] = xyz.reshape(-1, 3)
    groups = {}
    for dim, group in model.getPhysicalGroups():
        entities = model.getEntitiesForPhysicalGroup(dim, group)
        kind = 5 if dim == 3 else 3
        groups[model.getPhysicalName(dim, group)] = np.vstack([
            coords[model.mesh.getElementsByType(kind, entity)[1]] for entity in entities])
    return groups


def _export(gmsh, path, patch, extrusion, depth):
    model = gmsh.model
    (_, top), (dim, volume) = extrusion[:2]
    sides = [s for _, s in model.getBoundary([(dim, volume)], oriented=False) if s not in (top, patch)]
    model.addPhysicalGroup(2, [patch], name="wing")
    model.addPhysicalGroup(2, [top], name="outer")
    model.addPhysicalGroup(2, sides, name="sides")
    model.addPhysicalGroup(3, [volume], name="fluid")
    expected = _group_corners(model)
    if {k: len(v) for k, v in expected.items()} != {
        "wing": 4*N*N, "outer": 4*N*N, "sides": 16*N*depth, "fluid": 8*N*N*depth,
    }:
        raise ValueError("Missing patch boundary or fluid elements.")
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.option.setNumber("Mesh.Binary", 0)
    gmsh.write(str(path))
    gmsh.clear()
    gmsh.open(str(path))
    actual = _group_corners(model)
    # MSH can renumber nodes. Compare ordered element corners within each group.
    if expected.keys() != actual.keys() or any(
            v.shape != actual[k].shape or not np.allclose(v, actual[k], rtol=0, atol=2e-15)
            for k, v in expected.items()):
        raise ValueError("Patch changed on MSH round trip.")
    return dict(file=path.name, sha256=digest(path))


def patch_report(source, site, pitch, heights, output=None):
    import gmsh

    if digest(source) != STEP_SHA256:
        raise ValueError("Unexpected ONERA STEP.")
    if gmsh.isInitialized():
        raise RuntimeError("Run in an isolated Gmsh process.")
    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.option.setString("Geometry.OCCTargetUnit", "M")
        model = gmsh.model
        patch, sign, normal = _surface(model, source, site, pitch)
        # One extra row makes the last requested layer's top face internal.
        stack = np.append(heights, heights[-1])
        extrusion = model.geo.extrudeBoundaryLayer([(2, patch)], [1] * len(stack),
                                                   sign * np.cumsum(stack), recombine=True)
        model.geo.synchronize()
        mesh = model.mesh
        mesh.generate(3)
        if list(mesh.getElementTypes(3)) != [5] or list(mesh.getElementTypes(2, patch)) != [3]:
            raise ValueError("Expected first-order hexes on a quadrilateral wall.")
        ids, conn = mesh.getElementsByType(5)
        wall = mesh.getElementsByType(3, patch)[1].reshape(-1, 4)
        tags, xyz, _ = mesh.getNodes()
        coords = np.full((int(tags.max()) + 1, 3), np.nan)
        coords[tags] = xyz.reshape(-1, 3)
        columns = _columns(wall, conn.reshape(-1, 8), len(stack))
        jac = mesh.getElementQualities(ids, "minDetJac")
        if not (np.isfinite(jac).all() and jac.min() > 0):
            raise ValueError("Nonpositive Gmsh Jacobian.")
        offsets = coords[columns[:, :, 4:]] - coords[columns[:, :, :4]]
        lengths = np.linalg.norm(offsets, axis=-1)
        if not np.allclose(lengths, stack[:, None, None], rtol=1e-6, atol=0) or (offsets @ normal <= 0).any():
            raise ValueError("Unexpected extrusion direction or layer spacing.")
        for face in coords[wall]:
            _geometry(face)
        values, interior = _determinants(columns, coords)
        bad = values < THRESHOLD
        interior_bad = bad[:-1, interior]
        exported = _export(gmsh, output, patch, extrusion, len(stack)) if output else None
        return dict(site=site, pitch=pitch, wall_quads=len(wall), hexes=len(ids), export=exported,
                    min_jacobian=float(jac.min()), min_det=float(values[:-1].min()),
                    min_cap_det=float(values[-1].min()),
                    min_interior_det=float(values[:-1, interior].min()),
                    interior_layers_with_failures=(np.flatnonzero(interior_bad.any(axis=1)) + 1).tolist(),
                    failed_interior=int(interior_bad.sum()), failed_perimeter=int(bad[:-1, ~interior].sum()),
                    failed_cap=int(bad[-1].sum()))
    finally:
        gmsh.finalize()


def run(root, export=None):
    import gmsh

    if export is not None:
        if export.resolve().is_relative_to(root.resolve()):
            raise ValueError("Choose a new directory outside the sealed capture.")
        export.mkdir(exist_ok=False)
    pin, heights = recipe()
    history = wall_history(root)

    def matrix(profile, rows):
        cases = {}
        for label, pitch in PITCHES.items():
            for site in (SITES if label == "edge_control" else ("mid",)):
                name = label + "_" + site
                path = export / f"{profile}_{name}.msh" if export else None
                cases[name] = patch_report(root / "geometry.stp", site, pitch, rows, path)
        return cases

    tail = level_tail(heights)
    return dict(scope="Diagnostic only. Isolated upper skin patches. No native checkMesh or flow on patches.",
                recipe_sha256=pin, step_sha256=STEP_SHA256, gmsh=gmsh.__version__,
                native_level4=history, threshold=THRESHOLD, layers=len(heights),
                first_height=float(heights[0]), growth=1.3, cap_height=float(heights[-1]),
                total_height=math.fsum(heights),
                ideal_square_windows={str(n): pitch_window(heights[:n], history["measured_area"])
                                      for n in (10, len(heights))},
                patches=matrix("original", heights),
                level_tail=dict(layers=len(tail), unchanged_rows=23, final_height=float(tail[-1]),
                                total_height=math.fsum(tail), patches=matrix("level_tail", tail)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level4_solve", type=Path)
    parser.add_argument("--export", type=Path, help="Write verified MSH 2.2 controls to a new directory")
    args = parser.parse_args()
    result = json.dumps(run(args.level4_solve.absolute(), args.export), indent=2, allow_nan=False)
    if args.export is not None:
        (args.export / "manifest.json").write_text(result + "\n", encoding="utf8", newline="\n")
    print(result)
