"""Airfoil coordinate parsing and Gmsh generation for the CFD workspace."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
from typing import Callable, Sequence


Point = tuple[float, float]


@dataclass(frozen=True)
class ParsedAirfoil:
    points_m: tuple[Point, ...]
    name: str
    source_format: str


@dataclass(frozen=True)
class MeshSettings:
    airfoil_size_fraction: float = 0.002
    farfield_radius_chords: float = 20.0
    farfield_size_fraction: float = 2.0
    distance_sampling: int = 200
    distance_min_chords: float = 0.05
    distance_max_chords: float = 3.0
    curvature_points: int = 30
    mesh_algorithm: int = 6
    element_order: int = 1
    extend_size_from_boundary: bool = False
    size_from_points: bool = False
    farfield_shape: str = "circle"
    upstream_chords: float = 10.0
    downstream_chords: float = 20.0
    top_chords: float = 15.0
    bottom_chords: float = 15.0
    boundary_layer_enabled: bool = False
    boundary_layer_first_height_fraction: float = 0.0001
    boundary_layer_growth_ratio: float = 1.2
    boundary_layer_extent_mode: str = "layer count"
    boundary_layer_layers: int = 20
    boundary_layer_thickness_fraction: float = 0.02
    boundary_layer_quads: bool = True
    airfoil_marker: str = "airfoil"
    farfield_marker: str = "farfield"
    fluid_marker: str = "fluid"


def validate_settings(settings: MeshSettings) -> None:
    positive_values = {
        "Airfoil element size fraction": settings.airfoil_size_fraction,
        "Farfield element size fraction": settings.farfield_size_fraction,
        "Distance sampling": settings.distance_sampling,
        "Distance minimum": settings.distance_min_chords,
        "Distance maximum": settings.distance_max_chords,
        "Curvature resolution": settings.curvature_points,
    }
    for label, value in positive_values.items():
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{label} must be a positive number.")
    if settings.distance_max_chords <= settings.distance_min_chords:
        raise ValueError("Distance maximum must be greater than distance minimum.")
    if settings.farfield_shape not in {"circle", "rectangle"}:
        raise ValueError("Farfield shape must be either 'circle' or 'rectangle'.")
    if settings.farfield_shape == "circle":
        if not math.isfinite(settings.farfield_radius_chords) or settings.farfield_radius_chords <= 0:
            raise ValueError("Farfield radius must be a positive number.")
    else:
        rectangle_values = {
            "Upstream distance": settings.upstream_chords,
            "Downstream distance": settings.downstream_chords,
            "Top distance": settings.top_chords,
            "Bottom distance": settings.bottom_chords,
        }
        for label, value in rectangle_values.items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{label} must be a positive number.")
    if settings.element_order not in {1, 2}:
        raise ValueError("Element order must be either 1 (linear) or 2 (quadratic).")
    if settings.mesh_algorithm <= 0:
        raise ValueError("Gmsh mesh algorithm must be a positive integer.")
    marker_names = (settings.airfoil_marker, settings.farfield_marker, settings.fluid_marker)
    if not all(name.strip() for name in marker_names):
        raise ValueError("Physical marker names cannot be empty.")
    if len(set(marker_names)) != len(marker_names):
        raise ValueError("Physical marker names must be unique.")
    if settings.boundary_layer_enabled:
        boundary_values = {
            "Boundary-layer first-cell height": settings.boundary_layer_first_height_fraction,
            "Boundary-layer growth ratio": settings.boundary_layer_growth_ratio,
        }
        for label, value in boundary_values.items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{label} must be a positive number.")
        if settings.boundary_layer_growth_ratio < 1:
            raise ValueError("Boundary-layer growth ratio must be at least 1.")
        if settings.boundary_layer_extent_mode == "layer count":
            if settings.boundary_layer_layers <= 0:
                raise ValueError("Boundary-layer layer count must be a positive integer.")
        elif settings.boundary_layer_extent_mode == "total thickness":
            thickness = settings.boundary_layer_thickness_fraction
            if not math.isfinite(thickness) or thickness <= 0:
                raise ValueError("Boundary-layer total thickness must be a positive number.")
        else:
            raise ValueError("Boundary-layer extent mode is not recognized.")


def _numeric_row(line: str) -> list[float] | None:
    fields = re.sub(r"\bmm\b", " ", line, flags=re.IGNORECASE).replace(",", " ").split()
    if len(fields) < 2:
        return None
    try:
        values = [float(field) for field in fields]
    except ValueError:
        return None
    return values if all(math.isfinite(value) for value in values) else None


def _same_point(first: Point, second: Point, tolerance: float = 1e-12) -> bool:
    return math.isclose(first[0], second[0], abs_tol=tolerance) and math.isclose(
        first[1], second[1], abs_tol=tolerance
    )


def _clean_points(points: Sequence[Point]) -> list[Point]:
    cleaned: list[Point] = []
    for point in points:
        if not cleaned or not _same_point(cleaned[-1], point):
            cleaned.append(point)
    if len(cleaned) > 1 and _same_point(cleaned[0], cleaned[-1]):
        cleaned.pop()
    return cleaned


def _validate_points(points: Sequence[Point]) -> None:
    if len(points) < 3 or len({(round(x, 12), round(y, 12)) for x, y in points}) < 3:
        raise ValueError("The coordinate file must contain at least three distinct points.")
    x_values = [point[0] for point in points]
    if math.isclose(max(x_values), min(x_values), abs_tol=1e-12):
        raise ValueError("The airfoil has no chordwise extent.")


def parse_airfoil_text(text: str, *, chord_m: float = 1.0) -> ParsedAirfoil:
    """Parse Lednicer, Selig/UIUC, or legacy XYZ-millimetre coordinates."""
    if not math.isfinite(chord_m) or chord_m <= 0:
        raise ValueError("Chord must be a positive finite value in metres.")
    name = "airfoil"
    rows: list[list[float]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("#", "!", ";")):
            continue
        numeric = _numeric_row(line)
        if numeric is None:
            if not rows and name == "airfoil":
                name = line
            continue
        rows.append(numeric)
    if not rows:
        raise ValueError("No numeric coordinates were found in the input file.")

    first = rows[0]
    is_lednicer = len(first) == 2 and all(value >= 2 and value.is_integer() for value in first)
    if is_lednicer:
        upper_count, lower_count = int(first[0]), int(first[1])
        required = upper_count + lower_count
        coordinate_rows = rows[1:]
        if len(coordinate_rows) < required:
            raise ValueError(
                f"Lednicer header declares {required} coordinates, but only "
                f"{len(coordinate_rows)} were found."
            )
        upper = [(row[0], row[1]) for row in coordinate_rows[:upper_count]]
        lower = [(row[0], row[1]) for row in coordinate_rows[upper_count:required]]
        dimensionless = list(reversed(upper))
        dimensionless.extend(lower[1:] if _same_point(dimensionless[-1], lower[0]) else lower)
        points = [(x * chord_m, y * chord_m) for x, y in dimensionless]
        source_format = "lednicer"
    elif all(len(row) >= 3 for row in rows):
        points = [(row[0] / 1000.0, row[2] / 1000.0) for row in rows]
        source_format = "xyz-mm"
    elif all(len(row) >= 2 for row in rows):
        points = [(row[0] * chord_m, row[1] * chord_m) for row in rows]
        source_format = "selig"
    else:
        raise ValueError("Coordinate rows must consistently contain x/y or x/y/z values.")
    cleaned = _clean_points(points)
    _validate_points(cleaned)
    return ParsedAirfoil(tuple(cleaned), name, source_format)


def read_airfoil_file(filepath: str | os.PathLike[str], *, chord_m: float = 1.0) -> ParsedAirfoil:
    return parse_airfoil_text(Path(filepath).read_text(encoding="utf-8-sig"), chord_m=chord_m)


def _cavity_corners(coords: Sequence[Point]) -> list[int]:
    """Preserve a cavity's upper lip wherever it lies along the chord."""
    x_le = min(x for x, _ in coords)
    chord = max(x for x, _ in coords) - x_le
    return [index for index in range(1, len(coords) - 1)
            if coords[index][0] > max(coords[index - 1][0], coords[index + 1][0]) + 1e-12 * chord]


def _trailing_edge_contour(points: Sequence[Point]) -> tuple[list[Point], bool]:
    """Start at the trailing edge, placing a blunt edge at the loop closure.

    Coordinates are chord-aligned. A short, predominantly normal segment at
    the aftmost point is the finite trailing-edge face, rather than part of
    either airfoil skin. Retain both endpoints and their original coordinates.
    """
    coords = _clean_points(points)
    _validate_points(coords)
    chord = max(x for x, _ in coords) - min(x for x, _ in coords)
    aft = max(range(len(coords)), key=lambda index: coords[index][0])
    rotated = coords[aft:] + coords[:aft]
    if _cavity_corners(rotated):
        return rotated, False
    x_aft, y_aft = coords[aft]
    blunt = False
    for neighbor in ((aft - 1) % len(coords), (aft + 1) % len(coords)):
        x, y = coords[neighbor]
        dx, dy = abs(x - x_aft), abs(y - y_aft)
        if dx <= abs(dy) and math.hypot(dx, dy) <= 0.05 * chord:
            blunt = True
            # The edge must close the contour, in either input orientation.
            if neighbor == (aft + 1) % len(coords):
                aft = neighbor
            break
    return coords[aft:] + coords[:aft], blunt


def generate_mesh(
    coordinates_m: Sequence[Point],
    output_path: str | os.PathLike[str],
    *,
    settings: MeshSettings = MeshSettings(),
    show_gui: bool = True,
    progress: Callable[[str], None] | None = None,
) -> None:
    """Generate a two-dimensional external-flow mesh and write an SU2 file."""
    report = progress or (lambda stage: None)
    report("Loading Gmsh")
    try:
        import gmsh
    except ImportError as exc:
        raise RuntimeError(
            "Gmsh is required to generate a mesh. From aero/whisper, run "
            "pip install -e \".[cfd]\" using the same Python environment as the application."
        ) from exc

    coords, blunt_trailing_edge = _trailing_edge_contour(coordinates_m)
    validate_settings(settings)
    chord = max(x for x, _ in coords) - min(x for x, _ in coords)

    # Study orchestration runs meshing in a worker thread. Python signal handlers
    # can only be installed by the main thread.
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 1)
        report("Building airfoil and farfield geometry")
        gmsh.model.add("airfoil_from_coordinates")
        gmsh.option.setNumber("Mesh.Algorithm", settings.mesh_algorithm)
        gmsh.option.setNumber("Mesh.ElementOrder", settings.element_order)
        gmsh.option.setNumber("Geometry.NumSubEdges", 200)

        lc_airfoil = chord * settings.airfoil_size_fraction
        airfoil_points = [gmsh.model.occ.addPoint(x, y, 0, lc_airfoil) for x, y in coords]
        # A periodic C2 spline rounds across the trailing edge. Its boundary
        # layer can self-intersect at finer levels (Gmsh's edge 444444). Make
        # trailing-edge corners actual curve endpoints so fans can join layers.
        if blunt_trailing_edge:
            airfoil_curves = [
                gmsh.model.occ.addSpline(airfoil_points),
                gmsh.model.occ.addLine(airfoil_points[-1], airfoil_points[0]),
            ]
            fan_points = [airfoil_points[0], airfoil_points[-1]]
        else:
            le_index = min(range(len(coords)), key=lambda index: coords[index][0])
            cavity_corners = _cavity_corners(coords)
            breaks = sorted({0, le_index, *cavity_corners})
            airfoil_curves = []
            for start, end in zip(breaks, breaks[1:] + [len(coords)]):
                section = airfoil_points[start:end + 1] if end < len(coords) else airfoil_points[start:] + [airfoil_points[0]]
                airfoil_curves.append(gmsh.model.occ.addSpline(section))
            # Preserve both cavity lips as actual corners; a single spline
            # fitted through the upper lip can smooth away the recess.
            fan_points = [airfoil_points[index] for index in (0, *cavity_corners)]
        airfoil_loop = gmsh.model.occ.addCurveLoop(airfoil_curves)

        lc_farfield = chord * settings.farfield_size_fraction
        x_le = min(x for x, _ in coords)
        if settings.farfield_shape == "circle":
            farfield_curves = [
                gmsh.model.occ.addCircle(
                    x_le + chord / 2, 0, 0, settings.farfield_radius_chords * chord
                )
            ]
            farfield_points: list[int] = []
        else:
            x_min = x_le - settings.upstream_chords * chord
            x_max = x_le + settings.downstream_chords * chord
            y_min = -settings.bottom_chords * chord
            y_max = settings.top_chords * chord
            farfield_points = [
                gmsh.model.occ.addPoint(x_min, y_min, 0, lc_farfield),
                gmsh.model.occ.addPoint(x_max, y_min, 0, lc_farfield),
                gmsh.model.occ.addPoint(x_max, y_max, 0, lc_farfield),
                gmsh.model.occ.addPoint(x_min, y_max, 0, lc_farfield),
            ]
            farfield_curves = [
                gmsh.model.occ.addLine(farfield_points[index], farfield_points[(index + 1) % 4])
                for index in range(4)
            ]
        farfield_loop = gmsh.model.occ.addCurveLoop(farfield_curves)
        surface = gmsh.model.occ.addPlaneSurface([farfield_loop, airfoil_loop])
        gmsh.model.occ.synchronize()
        gmsh.model.mesh.setSize([(0, point) for point in airfoil_points], lc_airfoil)
        if farfield_points:
            gmsh.model.mesh.setSize([(0, point) for point in farfield_points], lc_farfield)
        else:
            boundary_points = gmsh.model.getBoundary([(1, farfield_curves[0])], recursive=True)
            gmsh.model.mesh.setSize(boundary_points, lc_farfield)

        report("Configuring mesh sizing and boundary layers")
        distance = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(distance, "CurvesList", airfoil_curves)
        gmsh.model.mesh.field.setNumber(distance, "Sampling", settings.distance_sampling)
        threshold = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(threshold, "InField", distance)
        gmsh.model.mesh.field.setNumber(threshold, "SizeMin", lc_airfoil)
        gmsh.model.mesh.field.setNumber(threshold, "SizeMax", lc_farfield)
        gmsh.model.mesh.field.setNumber(threshold, "DistMin", chord * settings.distance_min_chords)
        gmsh.model.mesh.field.setNumber(threshold, "DistMax", chord * settings.distance_max_chords)
        gmsh.model.mesh.field.setAsBackgroundMesh(threshold)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", settings.curvature_points)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", int(settings.extend_size_from_boundary))
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", int(settings.size_from_points))

        if settings.boundary_layer_enabled:
            if settings.boundary_layer_extent_mode == "layer count":
                first_height = chord * settings.boundary_layer_first_height_fraction
                ratio = settings.boundary_layer_growth_ratio
                if math.isclose(ratio, 1.0):
                    layer_thickness = first_height * settings.boundary_layer_layers
                else:
                    layer_thickness = first_height * (
                        ratio**settings.boundary_layer_layers - 1
                    ) / (ratio - 1)
            else:
                layer_thickness = chord * settings.boundary_layer_thickness_fraction
            layer = gmsh.model.mesh.field.add("BoundaryLayer")
            gmsh.model.mesh.field.setNumbers(layer, "CurvesList", airfoil_curves)
            gmsh.model.mesh.field.setNumbers(layer, "FanPointsList", fan_points)
            gmsh.model.mesh.field.setNumber(
                layer, "hwall_n", chord * settings.boundary_layer_first_height_fraction
            )
            gmsh.model.mesh.field.setNumber(layer, "ratio", settings.boundary_layer_growth_ratio)
            gmsh.model.mesh.field.setNumber(layer, "thickness", layer_thickness)
            gmsh.model.mesh.field.setNumber(layer, "Quads", int(settings.boundary_layer_quads))
            gmsh.model.mesh.field.setAsBoundaryLayer(layer)

        gmsh.model.addPhysicalGroup(1, airfoil_curves, name=settings.airfoil_marker)
        gmsh.model.addPhysicalGroup(1, farfield_curves, name=settings.farfield_marker)
        gmsh.model.addPhysicalGroup(2, [surface], name=settings.fluid_marker)
        report("Generating surface and boundary-layer cells")
        gmsh.model.mesh.generate(2)
        report("Writing SU2 mesh")
        gmsh.write(os.fspath(output_path))
        if show_gui:
            report("Mesh generated; close the Gmsh viewer to finish")
            gmsh.fltk.run()
        report("Mesh generation complete")
    finally:
        gmsh.finalize()
