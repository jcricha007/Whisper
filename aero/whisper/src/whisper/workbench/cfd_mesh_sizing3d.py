"""Local CAD refinement using Gmsh Distance, Threshold and Min size fields."""
import math


FEATURE_DEFAULTS = dict(minimum_size_mm=.1, refine_edges=False, edge_size_mm=1.,
    refine_narrow_features=False, narrow_feature_width_mm=1., narrow_feature_size_mm=.2,
    feature_transition_mm=10.)


def configure_feature_sizing(gmsh, walls, settings, background):
    body = settings.body_size_mm / 1000
    curves = {abs(int(tag)) for dim, tag in gmsh.model.getBoundary(
        [(2, surface) for surface in walls], combined=False, oriented=False) if dim == 1}
    points = {abs(int(tag)) for dim, tag in gmsh.model.getBoundary(
        [(1, curve) for curve in curves], combined=False, oriented=False) if dim == 0}
    entities = {(2, tag) for tag in walls} | {(1, tag) for tag in curves} | {(0, tag) for tag in points}
    edge = settings.edge_size_mm / 1000 if settings.refine_edges else body
    def surface_target(dim, tag, x, y, z, lc):
        if (dim, tag) not in entities:
            return lc
        target = edge if settings.refine_edges and dim < 2 else body
        return min(lc, target)
    # Surface distance sampling is approximate. Apply the requested body/edge
    # targets directly to CAD entities, while allowing finer local fields.
    gmsh.model.mesh.setSizeCallback(surface_target)
    fields = [background]
    groups = []
    bands = []
    seams = {}
    if settings.refine_narrow_features:
        limit = settings.narrow_feature_width_mm / 1000
        for surface in walls:
            boundary = {abs(int(tag)) for dim, tag in gmsh.model.getBoundary([(2,surface)], oriented=False) if dim == 1}
            if len(boundary) != 2 or any(gmsh.model.getBoundary([(1,c)], oriented=False) for c in boundary):
                continue
            lengths = {c: gmsh.model.occ.getMass(1,c) for c in boundary}
            perimeter = sum(lengths.values())
            width = 2*gmsh.model.occ.getMass(2,surface)/perimeter if perimeter else float("inf")
            if width >= limit:
                continue
            bands.append(surface)
            # The combined boundary cancels a periodic face's seam. Constrain
            # it explicitly too: Gmsh can insert a midpoint on a tiny seam and
            # form a collinear triangle across the two end vertices.
            oriented = gmsh.model.getBoundary([(2, surface)], combined=False, oriented=True)
            signed = [int(tag) for dim, tag in oriented if dim == 1]
            for curve in boundary | {abs(tag) for tag in signed}:
                if curve in signed and -curve in signed:
                    count = max(2, math.ceil(gmsh.model.occ.getMass(1, curve) /
                                            (settings.narrow_feature_size_mm / 1000)) + 1)
                    gmsh.model.mesh.setTransfiniteCurve(curve, count)
                    seams[str(curve)] = count
            group = dict(curves=set(boundary), lengths=lengths)
            for previous in [g for g in groups if g["curves"] & boundary]:
                group["curves"].update(previous["curves"])
                group["lengths"].update(previous["lengths"])
                groups.remove(previous)
            groups.append(group)
    def local_field(selected, size, sampling):
        distance = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(distance, "CurvesList", sorted(selected))
        gmsh.model.mesh.field.setNumber(distance, "Sampling", sampling)
        threshold = gmsh.model.mesh.field.add("Threshold")
        for key, value in (("InField", distance), ("SizeMin", size), ("SizeMax", body),
                           ("DistMin", 2*size), ("DistMax", 2*size + settings.feature_transition_mm/1000),
                           ("StopAtDistMax", 1)):
            gmsh.model.mesh.field.setNumber(threshold, key, value)
        fields.append(threshold)
    if settings.refine_edges and curves:
        length = max(gmsh.model.occ.getMass(1,c) for c in curves)
        sampling = max(settings.distance_sampling, math.ceil(length/(settings.feature_transition_mm/4000))+1)
        local_field(curves, edge, sampling)
    for group in groups:
        size = settings.narrow_feature_size_mm/1000
        count = max(3, math.ceil(max(group["lengths"].values())/size)+1)
        # Coupled circular boundaries need matching subdivisions. Otherwise
        # polygon chords can cross a thin annulus despite valid CAD curves.
        for curve in group["curves"]:
            gmsh.model.mesh.setTransfiniteCurve(curve, count)
        local_field(group["curves"], size, max(count, settings.distance_sampling))
    if len(fields) > 1:
        combined = gmsh.model.mesh.field.add("Min")
        gmsh.model.mesh.field.setNumbers(combined, "FieldsList", fields)
        gmsh.model.mesh.field.setAsBackgroundMesh(combined)
    return dict(minimum_size_mm=settings.minimum_size_mm,
        refined_edges=len(curves) if settings.refine_edges else 0,
        narrow_band_faces=bands, seam_node_counts=seams, feature_fields=fields[1:])
