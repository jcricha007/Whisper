"""Self-contained SALOME job copied into an export folder by salome_job.

SALOME owns the geometry and mesh; NETGEN generates the volume mesh.
Concentric planar annuli can use checked triangles on existing boundary nodes.
Run with SALOME's Python.
"""
import contextlib
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import platform
import time
import traceback


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024 * 1024):
            value.update(block)
    return value.hexdigest()


def thin_ring_plan(faces, spacing_m, max_segments):
    """Match closed-edge counts across narrow bands; never edit CAD topology.

    The 1 mm width indicator and coupled-ring strategy follow WHISPER's
    accepted Gmsh Vulcan preset. This is not a material-thickness certificate.
    """
    groups, seams, selected = [], {}, []
    for face in faces:
        edges = face["edges"]
        rings = {e["id"]: e["length_m"] for e in edges if e["closed"]}
        other = [e for e in edges if not e["closed"]]
        perimeter = sum(e["length_m"] for e in edges)
        if len(rings) != 2 or len(other) > 1 or perimeter <= 0:
            continue
        width = 2 * face["area_m2"] / perimeter
        if not 0 < width < 0.001 or any(e["length_m"] >= 0.001 for e in other):
            continue
        selected.append(dict(face_id=face["id"], width_indicator_m=width,
                             ring_edge_ids=sorted(rings),
                             seam_edge_ids=sorted(e["id"] for e in other)))
        linked = [g for g in groups if set(g) & set(rings)]
        for group in linked:
            rings.update(group)
            groups.remove(group)
        groups.append(rings)
        for edge in other:
            seams[edge["id"]] = max(1, math.ceil(edge["length_m"] / spacing_m))
    counts = {}
    for group in groups:
        count = max(3, math.ceil(max(group.values()) / spacing_m))
        counts.update({key: count for key in group})
    if set(counts) & set(seams):
        raise ValueError("A thin-feature edge was classified as both ring and seam.")
    counts.update(seams)
    if sum(counts.values()) > max_segments:
        raise ValueError("Thin-ring edge discretization exceeds the requested node budget.")
    return dict(faces=selected, edge_segments=counts, seam_ids=sorted(seams),
                ring_groups=[sorted(g) for g in groups])


def configure_thin_rings(geom, fluid, walls, mesh, params, spacing_m, max_nodes,
                         smesh_builder):
    """Use explicit Regular_1D submeshes, which NETGEN consumes as boundaries."""
    inventory, shapes = [], {}
    for face in walls:
        edges = geom.ExtractShapes(face, geom.ShapeType["EDGE"], True)
        if len(edges) not in (2, 3):
            continue
        row = dict(id=geom.GetSubShapeID(fluid, face),
                   area_m2=geom.BasicProperties(face)[1], edges=[])
        for edge in edges:
            key = geom.GetSubShapeID(fluid, edge)
            shapes[key] = edge
            row["edges"].append(dict(id=key, length_m=geom.BasicProperties(edge)[0],
                closed=len(geom.ExtractShapes(edge, geom.ShapeType["VERTEX"], True)) == 1))
        inventory.append(row)
    plan = thin_ring_plan(inventory, spacing_m, max_nodes)
    wall_shapes = {geom.GetSubShapeID(fluid, face): face for face in walls}
    # Define surface hypotheses before computing edges.
    for row in plan["faces"]:
        face = wall_shapes[row["face_id"]]
        if row["seam_edge_ids"]:
            # A periodic band has four oriented sides: the seam occurs twice.
            row["surface_algorithm"] = "Quadrangle_2D"
            mesh.Quadrangle(algo=smesh_builder.QUADRANGLE, geom=face)
        else:
            if str(geom.KindOfShape(face)[0]) != "PLANAR":
                raise ValueError("Explicit ring triangulation requires a planar CAD face")
            row["surface_algorithm"] = "ConcentricAnnulus_ExistingNodes"
            mesh.UseExistingFaces(geom=face)
    submeshes = {}
    for key, count in plan["edge_segments"].items():
        edge = shapes[key]
        name = f"thin_ring_edge_{key}"
        geom.addToStudyInFather(fluid, edge, name)
        mesh.Segment(geom=edge).NumberOfSegments(count)
        params.SetLocalSizeOnShape(edge, spacing_m)
        submeshes[key] = mesh.GetSubMesh(edge, name)
    actual = {}
    for key, count in plan["edge_segments"].items():
        if not mesh.Compute(shapes[key]):
            raise RuntimeError(f"Thin-ring edge {key} failed: {mesh.GetComputeErrors()}")
        actual[key] = len(submeshes[key].GetElementsId())
        if actual[key] != count:
            raise RuntimeError(f"Thin-ring edge {key}: requested {count}, got {actual[key]} segments")
    plan["computed_edge_segments"] = actual
    print(f"Thin-ring submeshes: {len(plan['faces'])} faces; "
          f"{len(actual)} edges; {len(plan['seam_ids'])} short seams", flush=True)
    return plan, submeshes


def mesh_record(mesh, elements):
    """Capture exact connectivity and coordinates without rounding thin gaps."""
    connectivity = {int(key): list(mesh.GetElemNodes(key)) for key in sorted(elements)}
    nodes = {node for values in connectivity.values() for node in values}
    coordinates = {key: list(mesh.GetNodeXYZ(key)) for key in sorted(nodes)}
    return dict(elements=connectivity, nodes=coordinates)


def vector_sub(a, b):
    return [x-y for x, y in zip(a, b)]


def vector_dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def vector_cross(a, b):
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]


def closed_ring_nodes(segments):
    adjacency, seen = {}, set()
    for pair in segments:
        if len(pair) != 2 or pair[0] == pair[1] or tuple(sorted(pair)) in seen:
            raise ValueError("Annulus boundary has collapsed or duplicate segments")
        seen.add(tuple(sorted(pair)))
        a, b = pair
        adjacency.setdefault(a, []).append(b)
        adjacency.setdefault(b, []).append(a)
    if len(adjacency) < 3 or any(len(v) != 2 for v in adjacency.values()):
        raise ValueError("Annulus boundary is not a closed simple ring")
    ordered, visited = [min(adjacency)], {min(adjacency)}
    previous, current = None, ordered[0]
    while True:
        following = next(n for n in sorted(adjacency[current]) if n != previous)
        if following == ordered[0]:
            break
        if following in visited:
            raise ValueError("Annulus boundary revisits a node")
        ordered.append(following)
        visited.add(following)
        previous, current = current, following
    if visited != set(adjacency):
        raise ValueError("Annulus boundary contains disconnected rings")
    return ordered


def triangulate_concentric_annulus(nodes, rings, normal):
    """Join two nested circular polygons without changing or adding any nodes.

    Reject unsupported geometry before producing elements. Circle tolerances
    classify the input; they never merge nodes or alter their coordinates.
    """
    if len(rings) != 2:
        raise ValueError("Annulus requires exactly two rings")
    loops = [closed_ring_nodes(segments) for segments in rings]
    if set(loops[0]) & set(loops[1]):
        raise ValueError("Annulus rings share nodes: finite width is required")
    if len(normal) != 3 or not all(math.isfinite(x) for x in normal):
        raise ValueError("Invalid CAD face normal")
    normal_length = math.sqrt(vector_dot(normal, normal))
    if normal_length == 0:
        raise ValueError("Invalid CAD face normal")
    normal = [x/normal_length for x in normal]
    for loop in loops:
        if any(len(nodes[key]) != 3 or not all(math.isfinite(x) for x in nodes[key]) for key in loop):
            raise ValueError("Annulus boundary has invalid coordinates")
    fitted = []
    for loop in loops:
        a, b, c = [nodes[loop[i]] for i in (0, len(loop)//3, 2*len(loop)//3)]
        u, v = vector_sub(b, a), vector_sub(c, a)
        w = vector_cross(u, v)
        denominator = 2 * vector_dot(w, w)
        if denominator == 0:
            raise ValueError("Annulus boundary cannot define a circle")
        first, second = vector_cross(v, w), vector_cross(w, u)
        center = [a[i] + (first[i]*vector_dot(u, u) + second[i]*vector_dot(v, v))/denominator
                  for i in range(3)]
        radius = math.dist(a, center)
        fitted.append((radius, center, loop))
    fitted.sort(key=lambda item: item[0])
    inner_radius, inner_center, inner = fitted[0]
    outer_radius, center, outer = fitted[1]
    tolerance = max(1e-10, outer_radius*1e-7)
    width = outer_radius-inner_radius
    if width <= 100*tolerance:
        raise ValueError("Annulus width is zero or too small for the classification tolerance")
    if math.dist(center, inner_center) > tolerance:
        raise ValueError("Annulus boundaries are not concentric")
    for radius, _, loop in fitted:
        for key in loop:
            delta = vector_sub(nodes[key], center)
            if abs(vector_dot(delta, normal)) > tolerance:
                raise ValueError("Annulus boundaries are not coplanar with the CAD normal")
            if abs(math.sqrt(vector_dot(delta, delta))-radius) > tolerance:
                raise ValueError("Annulus boundary is not circular")
    axis = [x/outer_radius for x in vector_sub(nodes[outer[0]], center)]
    tangent = vector_cross(normal, axis)
    angle = lambda key: math.atan2(vector_dot(vector_sub(nodes[key], center), tangent),
                                  vector_dot(vector_sub(nodes[key], center), axis)) % math.tau
    outer, inner = sorted(outer, key=angle), sorted(inner, key=angle)
    # Angular order must preserve every existing edge, not replace a star polygon.
    for loop in (outer, inner):
        expected = {tuple(sorted(pair)) for segments in rings for pair in segments}
        if any(tuple(sorted((loop[i], loop[(i+1)%len(loop)]))) not in expected for i in range(len(loop))):
            raise ValueError("Annulus segments do not follow circular order")
    # Entire inner circle must lie within the outer chord polygon. Otherwise
    # independently phased coarse ring meshes can intersect despite valid CAD.
    def chord_distance(a, b):
        cross = vector_cross(vector_sub(nodes[a], center), vector_sub(nodes[b], center))
        return math.sqrt(vector_dot(cross, cross)) / math.dist(nodes[a], nodes[b])
    clearance = min(chord_distance(a, b) for a, b in zip(outer, outer[1:]+outer[:1])) - inner_radius
    if clearance <= tolerance:
        raise ValueError("Annulus boundary chords overlap; finer ring spacing is required")
    anchor = angle(outer[0])
    delta = lambda key: (angle(key)-anchor+math.pi) % math.tau - math.pi
    index = min(range(len(inner)), key=lambda i: abs(delta(inner[i])))
    inner = inner[index:]+inner[:index]
    first_angle = angle(inner[0])
    outside = [(angle(key)-anchor) % math.tau for key in outer]
    inside = [delta(inner[0]) + (angle(key)-first_angle) % math.tau for key in inner]
    outside.append(outside[0]+math.tau)
    inside.append(inside[0]+math.tau)
    triangles, i, j = [], 0, 0
    while i < len(outer) or j < len(inner):
        a, b = outer[i % len(outer)], inner[j % len(inner)]
        if j == len(inner) or (i < len(outer) and outside[i+1] <= inside[j+1]):
            triangles.append([a, outer[(i+1) % len(outer)], b])
            i += 1
        else:
            triangles.append([a, inner[(j+1) % len(inner)], b])
            j += 1
    signed_areas = [vector_dot(vector_cross(vector_sub(nodes[b], nodes[a]),
                    vector_sub(nodes[c], nodes[a])), normal)/2 for a, b, c in triangles]
    if any(area <= outer_radius**2*1e-15 for area in signed_areas):
        raise ValueError("Annulus triangulation folds or collapses a triangle")
    def polygon_area(loop):
        return math.fsum(vector_dot(vector_cross(vector_sub(nodes[a], center),
                         vector_sub(nodes[b], center)), normal)/2
                         for a, b in zip(loop, loop[1:]+loop[:1]))
    expected_area = polygon_area(outer)-polygon_area(inner)
    if not math.isclose(math.fsum(signed_areas), expected_area, rel_tol=1e-8, abs_tol=1e-18):
        raise ValueError("Annulus triangles do not cover the polygonal band")
    audit_ring_surface(dict(nodes=nodes, elements=dict(enumerate(triangles))),
                       [pair for segments in rings for pair in segments], [])
    return triangles, dict(inner_radius_m=inner_radius, outer_radius_m=outer_radius,
                           radial_width_m=width, chord_clearance_m=clearance,
                           classification_tolerance_m=tolerance,
                           polygon_area_m2=expected_area, triangles=len(triangles))


def mesh_planar_annulus(geom, face, mesh, row, edge_submeshes):
    rings = [[mesh.GetElemNodes(element) for element in edge_submeshes[key].GetElementsId()]
             for key in row["ring_edge_ids"]]
    nodes = {key: mesh.GetNodeXYZ(key) for ring in rings for pair in ring for key in pair}
    normal = geom.VectorCoordinates(geom.GetNormal(face))
    triangles, report = triangulate_concentric_annulus(nodes, rings, normal)
    for triangle in triangles:
        key = mesh.AddFace(triangle)
        if key <= 0 or not mesh.SetMeshElementOnShape(key, face):
            raise RuntimeError("Could not bind annulus triangle to its original CAD face")
    return report


def audit_ring_surface(data, boundary_edges, seam_edges):
    """Check a triangular band; this is not a full geometric-intersection audit."""
    seen, incidence, areas = set(), Counter(), []
    for values in data["elements"].values():
        if len(values) != 3 or len(set(values)) != 3:
            raise ValueError("Thin-ring surface contains a non-triangle or collapsed element")
        key = tuple(sorted(values))
        if key in seen:
            raise ValueError("Thin-ring surface contains duplicate triangles")
        seen.add(key)
        points = [data["nodes"][n] for n in values]
        if any(len(p) != 3 or not all(math.isfinite(v) for v in p) for p in points):
            raise ValueError("Thin-ring surface has invalid coordinates")
        a, b, c = points
        u, v = [b[i]-a[i] for i in range(3)], [c[i]-a[i] for i in range(3)]
        cross = [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]]
        twice_area = math.sqrt(sum(x*x for x in cross))
        scale2 = max(sum((p[i]-q[i])**2 for i in range(3))
                     for p, q in ((a, b), (b, c), (c, a)))
        if not math.isfinite(twice_area) or twice_area <= 1e-15 * scale2:
            raise ValueError("Thin-ring surface contains a zero-area triangle")
        areas.append(twice_area / 2)
        incidence.update(tuple(sorted(pair)) for pair in
                         ((values[0], values[1]), (values[1], values[2]), (values[2], values[0])))
    if not areas or any(count > 2 for count in incidence.values()):
        raise ValueError("Thin-ring surface is empty or has multiply used edges")
    expected = {tuple(sorted(pair)) for pair in boundary_edges}
    if {pair for pair, count in incidence.items() if count == 1} != expected:
        raise ValueError("Thin-ring surface has an open edge or lost a ring boundary")
    if any(incidence[tuple(sorted(pair))] != 2 for pair in seam_edges):
        raise ValueError("Thin-ring periodic seam is not shared by two triangles")
    return dict(triangles=len(areas), minimum_triangle_area_m2=min(areas),
                total_triangle_area_m2=sum(areas), boundary_segments=len(expected),
                mesh_sha256=hashlib.sha256(json.dumps(data, sort_keys=True,
                    allow_nan=False).encode("utf-8")).hexdigest())


def ring_surface_reports(mesh, plan, surface_submeshes, edge_submeshes):
    reports = {}
    for row in plan["faces"]:
        def segments(keys):
            return [mesh.GetElemNodes(element) for key in keys
                    for element in edge_submeshes[key].GetElementsId()]
        key = row["face_id"]
        data = mesh_record(mesh, surface_submeshes[key].GetElementsId())
        reports[key] = audit_ring_surface(data, segments(row["ring_edge_ids"]),
                                         segments(row["seam_edge_ids"]))
    return reports


def compute_thin_ring_surfaces(geom, fluid, walls, mesh, plan, edge_submeshes, root):
    """Map narrow bands, triangulate them, and preserve precomputed boundaries."""
    faces = {geom.GetSubShapeID(fluid, face): face for face in walls}
    submeshes = {row["face_id"]: mesh.GetSubMesh(faces[row["face_id"]],
                 f"thin_ring_face_{row['face_id']}") for row in plan["faces"]}
    edge_elements = [element for sm in edge_submeshes.values() for element in sm.GetElementsId()]
    before = mesh_record(mesh, edge_elements)
    receipt = dict(status="started", stage="mapped_faces", completed_face_ids=[])
    path = root / "surface-discretization.json"
    def save():
        path.write_text(json.dumps(receipt, indent=2, allow_nan=False), encoding="utf-8")
    save()
    try:
        for row in plan["faces"]:
            key = row["face_id"]
            receipt["active_face_id"] = key
            receipt["algorithm"] = row["surface_algorithm"]
            save()
            print(f"Mapping thin-ring face {key}: {row['surface_algorithm']}", flush=True)
            # Activate UseExistingFaces before adding its elements. This stub
            # marks the submesh computed so later meshing preserves the edits.
            if not mesh.Compute(faces[key]):
                raise RuntimeError(f"Thin-ring face {key} failed: {mesh.GetComputeErrors()}")
            if row["surface_algorithm"] == "ConcentricAnnulus_ExistingNodes":
                receipt.setdefault("annuli", {})[key] = mesh_planar_annulus(
                    geom, faces[key], mesh, row, edge_submeshes)
                save()
            receipt["completed_face_ids"].append(key)
            save()
        receipt["stage"] = "split_quadrangles"
        save()
        for key, submesh in submeshes.items():
            if any(row["face_id"] == key and not row["seam_edge_ids"] for row in plan["faces"]):
                continue  # Annuli already contain triangles on existing nodes.
            if not mesh.SplitQuadObject(submesh, Diag13=True):
                raise RuntimeError(f"Could not triangulate thin-ring face {key}")
        receipt["stage"] = "surface_audit"
        save()
        after_ids = [element for sm in edge_submeshes.values() for element in sm.GetElementsId()]
        if before != mesh_record(mesh, after_ids):
            raise ValueError("Mapped surfaces changed constrained boundary nodes or segments")
        receipt["faces"] = ring_surface_reports(mesh, plan, submeshes, edge_submeshes)
        receipt.update(status="surface_checked", boundary_mesh_unchanged=True)
        save()
        print(f"Thin-ring surfaces checked: {len(submeshes)} faces; boundary nodes unchanged", flush=True)
    except Exception as exc:
        receipt.update(status="failed", error=str(exc))
        save()
        raise
    return receipt, submeshes


def check_mesh_counts(root, mesh, settings):
    """Retain actual counts even when a post-compute limit rejects the mesh."""
    nodes, cells = mesh.NbNodes(), mesh.NbVolumes()
    limits = dict(nodes=settings["max_nodes"], cells=settings["max_cells"])
    empty = nodes <= 0 or cells <= 0
    exceeded = [key for key, value in (("nodes", nodes), ("cells", cells)) if value > limits[key]]
    status = "empty_mesh" if empty else "limit_exceeded" if exceeded else "count_limits_passed"
    record = dict(status=status, nodes=nodes, cells=cells, limits=limits,
                  exceeded=exceeded, qualification="not_assessed")
    (root / "mesh-counts.json").write_text(
        json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    detail = f"nodes={nodes:,} (limit {limits['nodes']:,}); cells={cells:,} (limit {limits['cells']:,})"
    print("Post-compute counts: " + detail, flush=True)
    if empty:
        raise ValueError("Mesh is empty: " + detail)
    if exceeded:
        raise ValueError("Mesh exceeded post-compute limits for " + ", ".join(exceeded) + ": " + detail)
    return nodes, cells


def build_mesh(root, request):
    import salome
    salome.salome_init_without_session()
    import SMESH
    import GEOM
    from salome.geom import geomBuilder
    from salome.smesh import smeshBuilder

    settings = request["settings"]
    geom = geomBuilder.New()
    print("Importing STEP with declared units converted to metres", flush=True)
    imported = geom.ImportSTEP(str(root / "geometry.step"), False)
    body = imported[0] if isinstance(imported, (list, tuple)) else imported
    # ExtractShapes explicitly excludes the main shape. A simple sphere or
    # single-solid STEP therefore needs to include the main solid itself.
    solids = ([body] if body.GetShapeType() == GEOM.SOLID else
              geom.ExtractShapes(body, geom.ShapeType["SOLID"], True))
    if not solids:
        raise ValueError("STEP has no closed solids. No automatic CAD repair was attempted.")
    # SALOME BoundingBox uses xmin,xmax,ymin,ymax,zmin,zmax ordering.
    box = geom.BoundingBox(body)
    if len(box) != 6 or not all(math.isfinite(v) for v in box):
        raise ValueError("Invalid imported bounds.")
    length = max(box[1]-box[0], box[3]-box[2], box[5]-box[4])
    if length <= 0:
        raise ValueError("STEP has no measurable extent.")
    bounds = (box[0]-settings["upstream_lengths"]*length,
              box[1]+settings["downstream_lengths"]*length,
              box[2]-settings["lateral_lengths"]*length,
              box[3]+settings["lateral_lengths"]*length,
              box[4]-settings["vertical_lengths"]*length,
              box[5]+settings["vertical_lengths"]*length)
    print("Subtracting aircraft from the external flow domain", flush=True)
    outer = geom.MakeBox(bounds[0], bounds[2], bounds[4], bounds[1], bounds[3], bounds[5])
    fluid = geom.MakeCutList(outer, solids, True)
    fluid_solids = ([fluid] if fluid.GetShapeType() == GEOM.SOLID else
                    geom.ExtractShapes(fluid, geom.ShapeType["SOLID"], True))
    if len(fluid_solids) != 1:
        raise ValueError("Expected one connected external fluid solid; review cavities and CAD topology.")
    geom.addToStudy(fluid, "WHISPER external fluid")
    farfield, walls = [], []
    tolerance = max(1e-7, length*1e-7)
    for face in geom.ExtractShapes(fluid, geom.ShapeType["FACE"], True):
        fb = geom.BoundingBox(face)
        is_outer = any(abs(fb[2*a]-plane) <= tolerance and abs(fb[2*a+1]-plane) <= tolerance
                       for a in range(3) for plane in bounds[2*a:2*a+2])
        (farfield if is_outer else walls).append(face)
    if len(farfield) != 6 or not walls:
        raise ValueError("Could not identify all six farfield faces and the aircraft walls.")
    builder = smeshBuilder.New()
    mesh = builder.Mesh(fluid, "WHISPER NETGEN volume")
    algorithm = mesh.Tetrahedron(smeshBuilder.NETGEN_1D2D3D)
    params = algorithm.Parameters()
    params.SetMaxSize(settings["farfield_size_mm"] / 1000.0)
    params.SetMinSize(settings["minimum_size_mm"] / 1000.0)
    params.SetSecondOrder(0)
    params.SetOptimize(1)
    params.SetFineness(5)  # User-defined growth parameters.
    params.SetGrowthRate(settings["growth_rate"])
    # Older captured requests omit this optional control. Keep their sizing.
    chordal_error = settings.get("chordal_error_mm", 0.0)
    if chordal_error > 0:
        params.SetUseSurfaceCurvature(True)
        params.SetChordalError(chordal_error / 1000.0)
        # Parameters() returns the hypothesis: its setter alone does not enable
        # this criterion (the algorithm convenience setter performs both calls).
        params.SetChordalErrorEnabled(True)
        print(f"NETGEN chordal error: {chordal_error:g} mm; "
              f"minimum size: {settings['minimum_size_mm']:g} mm", flush=True)
    for index, face in enumerate(walls, start=1):
        # NETGEN resolves local-size geometry through published study entries.
        geom.addToStudyInFather(fluid, face, f"{settings['wall_marker']}_face_{index}")
        params.SetLocalSizeOnShape(face, settings["body_size_mm"] / 1000.0)
    ring_plan, ring_submeshes = None, {}
    surface_receipt, surface_submeshes = None, {}
    if settings.get("thin_ring_size_mm", 0.0) > 0:
        ring_plan, ring_submeshes = configure_thin_rings(
            geom, fluid, walls, mesh, params, settings["thin_ring_size_mm"] / 1000.0,
            settings["max_nodes"], smeshBuilder)
        (root / "edge-discretization.json").write_text(
            json.dumps(ring_plan, indent=2, allow_nan=False), encoding="utf-8")
        surface_receipt, surface_submeshes = compute_thin_ring_surfaces(
            geom, fluid, walls, mesh, ring_plan, ring_submeshes, root)
    groups = {}
    for name, faces in ((settings["wall_marker"], walls), (settings["farfield_marker"], farfield)):
        group = geom.CreateGroup(fluid, geom.ShapeType["FACE"])
        geom.UnionIDs(group, [geom.GetSubShapeID(fluid, face) for face in faces])
        geom.addToStudyInFather(fluid, group, name)
        groups[name] = mesh.GroupOnGeom(group, name, SMESH.FACE)
    print("Computing NETGEN surface and tetrahedral volume mesh", flush=True)
    if not mesh.Compute():
        raise RuntimeError("SMESH Compute failed: " + str(mesh.GetComputeErrors()))
    for key, submesh in ring_submeshes.items():
        if len(submesh.GetElementsId()) != ring_plan["edge_segments"][key]:
            raise RuntimeError(f"NETGEN changed the constrained segment count on edge {key}")
    if surface_receipt is not None:
        if surface_receipt["faces"] != ring_surface_reports(
                mesh, ring_plan, surface_submeshes, ring_submeshes):
            raise RuntimeError("NETGEN changed the checked thin-ring surface mesh")
        surface_receipt["preserved_after_volume_compute"] = True
        (root / "surface-discretization.json").write_text(
            json.dumps(surface_receipt, indent=2, allow_nan=False), encoding="utf-8")
    nodes, cells = check_mesh_counts(root, mesh, settings)
    if mesh.NbTetras() != cells:
        raise ValueError("Only linear tetrahedra are supported by this job profile.")
    counts = {name: group.Size() for name, group in groups.items()}
    if any(count <= 0 for count in counts.values()):
        raise ValueError("An exported boundary group is empty.")
    print("Exporting MED and UNV with named boundaries", flush=True)
    mesh.ExportMED(str(root / "mesh.med"), auto_groups=0, overwrite=0)
    mesh.ExportUNV(str(root / "mesh.unv"))
    return dict(status="completed", nodes=nodes, cells=cells, boundary_faces=counts,
                body_bounds_m=box, domain_bounds_m=bounds, reference_length_m=length,
                coordinate_units="m", backend="SALOME/SMESH NETGEN", python_version=platform.python_version(),
                salome_version=str(getattr(salome, "__version__", "not_reported")),
                qualification="not_assessed", boundary_layers=False,
                thin_ring_refinement=ring_plan,
                thin_ring_surfaces=surface_receipt,
                files={name: digest(root / name) for name in ("mesh.med", "mesh.unv")})


def main(directory=None):
    root = Path(directory) if directory is not None else Path(__file__).resolve().parent
    # Never overwrite an earlier attempt, including a partial/failed one.
    if any((root / name).exists() for name in ("result.json", "mesher.log", "mesh.med", "mesh.unv")):
        raise FileExistsError("Job already attempted. Export a new job folder from WHISPER.")
    request = json.loads((root / "request.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    started = time.monotonic()
    result = dict(job_id=request["job_id"], request_sha256=digest(root / "request.json"))
    with (root / "mesher.log").open("x", encoding="utf-8") as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                if manifest.get("job_id") != request["job_id"] or set(manifest.get("files", {})) != {"geometry.step", "mesh_job.py", "request.json"}:
                    raise ValueError("Captured job identity is invalid.")
                for name, pin in manifest["files"].items():
                    if digest(root / name) != pin:
                        raise ValueError("Captured job file changed: " + name)
                result.update(build_mesh(root, request))
                for name, pin in manifest["files"].items():
                    if digest(root / name) != pin:
                        raise ValueError("Captured job changed during generation: " + name)
            except Exception as exc:
                traceback.print_exc()
                result.update(status="failed", reason=str(exc))
    result["seconds"] = time.monotonic()-started
    (root / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print("WHISPER SALOME job:", result["status"], "—", root / "mesher.log")
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    # Return failures to batch callers, but do not exit SALOME on success.
    if main():
        raise RuntimeError("SALOME meshing failed; inspect mesher.log and result.json.")
