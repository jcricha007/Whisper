"""Reintegrate the supplied SU2 surface export and recover its volume-grid boundaries."""


import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree
from vtkmodules.vtkFiltersGeometry import vtkDataSetSurfaceFilter


def reference_surface(path, conditions):
    """Integrate pressure and wall shear on a closed, consistently oriented solid wall."""
    wall = pv.read(path)
    if not isinstance(wall, pv.UnstructuredGrid) or set(wall.cells_dict) != {5}:
        raise ValueError("Expected an unstructured wall export containing only linear triangles.")
    triangles = wall.cells_dict[5]
    points = np.asarray(wall.points, dtype=float)
    p = np.asarray(wall.point_data["Pressure"], dtype=float).ravel()
    cf = np.asarray(wall.point_data["Skin_Friction_Coefficient"], dtype=float)
    if wall.n_cells != len(triangles) or wall.n_cells == 0:
        raise ValueError("Expected a nonempty wall made entirely of triangles.")
    if p.shape != (len(points),) or not np.isfinite(points).all():
        raise ValueError("Expected finite 3D points and one pressure per point.")
    a, b, c = (points[triangles[:, i]] for i in range(3))
    area_vectors = np.cross(b - a, c - a) * 0.5
    volume = np.einsum("ij,ij->", a, area_vectors) / 3
    if volume == 0 or not np.allclose(area_vectors.sum(axis=0), 0, atol=1e-9):
        raise ValueError("The reference wall is not closed.")
    if not np.isfinite(p).all() or not np.isfinite(cf).all() or cf.shape != points.shape:
        raise ValueError("Expected finite static pressure and three skin-friction components per point.")
    # Count undirected edges and ensure each has one traversal in each direction.
    edges = np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
    ordered = np.sort(edges, axis=1)
    _, group, counts = np.unique(ordered, axis=0, return_inverse=True, return_counts=True)
    winding = np.bincount(group.ravel(), weights=np.where(edges[:, 0] < edges[:, 1], 1, -1))
    if np.any(counts != 2) or np.any(winding):
        raise ValueError("Wall triangles must form a closed, consistently wound surface.")
    area_vectors *= np.sign(volume)
    areas = np.linalg.norm(area_vectors, axis=1)
    pressure = (p[triangles].mean(axis=1) - conditions["pressure_pa"])
    dynamic_pressure = 0.5 * conditions["gamma"] * conditions["pressure_pa"] * conditions["mach"] ** 2
    pressure_force = -(pressure[:, None] * area_vectors).sum(axis=0)
    friction_force = dynamic_pressure * (areas[:, None] * cf[triangles].mean(axis=1)).sum(axis=0)
    forces = pressure_force + friction_force
    if not np.isfinite(forces).all():
        raise ValueError("The wall export produced non-finite loads.")
    return points, triangles, {
        "points": len(points), "triangles": len(triangles),
        "area_m2": float(areas.sum()),
        "pressure_force_xyz_n": pressure_force.tolist(),
        "skin_friction_force_xyz_n": friction_force.tolist(),
        "total_force_xyz_n": forces.tolist(),
    }


def recovered_mesh(path, output, wall_points, wall_triangles, conditions):
    """Keep every volume cell. Identify the aircraft by coordinates AND triangle connectivity."""
    grid = pv.read(path)
    if not isinstance(grid, pv.UnstructuredGrid):
        raise ValueError("Expected an unstructured volume dataset.")
    volume_cells = grid.cells_dict
    if not volume_cells or set(volume_cells) - {10, 12, 13, 14}:
        raise ValueError("Expected linear tetrahedra, hexahedra, wedges or pyramids.")
    if sum(len(rows) for rows in volume_cells.values()) != grid.n_cells:
        raise ValueError("Volume-cell inventory mismatch.")

    boundary = vtkDataSetSurfaceFilter()
    boundary.SetInputData(grid)
    boundary.PassThroughPointIdsOn()
    boundary.Update()
    skin = pv.wrap(boundary.GetOutput())
    ids = np.asarray(skin.point_data["vtkOriginalPointIds"], dtype=np.int64)
    distance, local = cKDTree(skin.points).query(wall_points)
    mapped = ids[local]
    # Allow for rounded ASCII surface coordinates, in metres.
    if distance.max() > 2e-6 or len(np.unique(mapped)) != len(mapped):
        raise ValueError("The volume does not contain the reference wall points in metres.")
    expected = {tuple(sorted(face)) for face in mapped[wall_triangles]}
    if len(expected) != len(wall_triangles):
        raise ValueError("Duplicate triangles in the reference wall.")
    wall_nodes = set(mapped.tolist())
    boundary_faces = {"aircraft": [], "farfield": []}
    faces = skin.faces
    offset = 0
    while offset < len(faces):
        size = int(faces[offset])
        if size not in (3, 4):
            raise ValueError("Unsupported exterior face.")
        face = ids[faces[offset + 1:offset + 1 + size]]
        key = tuple(sorted(face))
        if key in expected:
            expected.remove(key)
            role = "aircraft"
        elif wall_nodes.isdisjoint(face):
            role = "farfield"
        else:
            raise ValueError("Unmatched exterior face touches the aircraft.")
        boundary_faces[role].append((5 if size == 3 else 9, *face.tolist()))
        offset += size + 1
    if expected or not boundary_faces["farfield"]:
        raise ValueError("The reference wall or the exterior boundary is incomplete.")

    # A separate closed obstacle would otherwise be classified as freestream.
    exterior_faces = boundary_faces["farfield"]
    parent = {}
    def representative(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for _, *nodes in exterior_faces:
        for node in nodes:
            parent.setdefault(node, node)
        root = representative(nodes[0])
        for node in nodes[1:]:
            parent[representative(node)] = root
    if len({representative(i) for i in parent}) != 1:
        raise ValueError("Expected one connected outer farfield boundary.")
    far_ids = np.fromiter(parent, dtype=np.int64)
    farfield = {}
    for field in ("Mach", "Pressure", "Temperature"):
        farfield[field] = float(np.median(np.asarray(grid.point_data[field])[far_ids]))
    target = [conditions["mach"], conditions["pressure_pa"], conditions["temperature_k"]]
    velocity = np.asarray(grid.point_data["Velocity"])[far_ids]
    direction = np.median(velocity, axis=0)
    if (not np.isfinite(direction).all() or direction[0] <= 0 or
            np.linalg.norm(direction[1:]) > 0.01 * direction[0]):
        raise ValueError("This comparison expects freestream along positive X.")
    if not np.allclose(list(farfield.values()), target, rtol=0.015):
        raise ValueError(f"Volume farfield differs from the intended operating point: {farfield}")

    with output.open("x", encoding="ascii", newline="\n") as stream:
        stream.write(f"NDIME= 3\nNELEM= {grid.n_cells}\n")
        for kind, rows in volume_cells.items():
            np.savetxt(stream, rows, fmt=" ".join([str(kind)] + ["%d"] * rows.shape[1]))
        stream.write(f"NPOIN= {grid.n_points}\n")
        np.savetxt(stream, grid.points, fmt="%.17g")
        stream.write("NMARK= 2\n")
        for name, rows in boundary_faces.items():
            stream.write(f"MARKER_TAG= {name}\nMARKER_ELEMS= {len(rows)}\n")
            stream.writelines(" ".join(map(str, row)) + "\n" for row in rows)
    return {
        "volume_nodes": grid.n_points, "volume_cells": grid.n_cells,
        "volume_cell_types": {str(k): len(v) for k, v in volume_cells.items()},
        "boundary_faces": {k: len(v) for k, v in boundary_faces.items()},
        "max_wall_mapping_distance_m": float(distance.max()), "outer_boundary_medians": farfield,
    }
