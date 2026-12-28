"""STEP solids to a single external-fluid tetrahedral SU2 mesh.

The UI launches this module in a separate process. Gmsh global state never
shares the application process, and cancellation can terminate the worker.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
import sys
import time

from ..capacity import MAX_NODES, MAX_CELLS, MAX_SECONDS, MAX_THREADS

from .cfd_transfer import _finite, digest, inspect_3d_mesh
from .cfd_layers3d import su2_cell_counts
from .cfd_mesh_sizing3d import configure_feature_sizing

STEP_TARGET_UNIT = "M"
MILLIMETRES_TO_METRES = 0.001


@dataclass(frozen=True)
class Mesh3dSettings:
    """Mesh lengths are mm; domain padding is in body lengths. Geometry/SU2 use SI."""
    upstream_lengths: float = 3.0
    downstream_lengths: float = 6.0
    lateral_lengths: float = 3.0
    vertical_lengths: float = 3.0
    body_size_mm: float = 30.0
    minimum_size_mm: float = .1
    farfield_size_mm: float = 600.0
    refinement_distance_mm: float = 1000.0
    curvature_points: int = 60
    distance_sampling: int = 20
    refine_edges: bool = False
    edge_size_mm: float = 1.0
    refine_narrow_features: bool = False
    narrow_feature_width_mm: float = 1.0
    narrow_feature_size_mm: float = .2
    feature_transition_mm: float = 10.0
    algorithm_3d: int = 1
    threads: int = 1
    optimize: bool = True
    max_nodes: int = MAX_NODES
    max_cells: int = MAX_CELLS
    max_seconds: float = float(MAX_SECONDS)
    minimum_quality: float = 0.01
    wall_marker: str = "aircraft"
    farfield_marker: str = "farfield"
    fluid_marker: str = "fluid"
    layer_mode: str = "tetrahedra"
    layer_wall_surfaces: str = "all"
    first_layer_height_mm: float = 0.01
    layer_count: int = 10
    layer_growth: float = 1.2
    layer_total_thickness_mm: float = 0.25958682112
    minimum_prism_scaled_jacobian: float = 0.05
    layer_geometry_policy: str = "gmsh"  # Read older sessions; no eligibility policy is applied.


def validate_settings(settings: Mesh3dSettings) -> None:
    for key in ("upstream_lengths", "downstream_lengths", "lateral_lengths", "vertical_lengths",
                "body_size_mm", "minimum_size_mm", "farfield_size_mm", "refinement_distance_mm", "max_seconds"):
        _finite(getattr(settings, key), key, positive=True)
    if settings.farfield_size_mm < settings.body_size_mm:
        raise ValueError("Farfield spacing must be at least the body spacing.")
    if settings.minimum_size_mm > settings.body_size_mm:
        raise ValueError("Minimum local spacing must not exceed the body spacing.")
    for key in ("refine_edges", "refine_narrow_features"):
        if type(getattr(settings, key)) is not bool:
            raise ValueError(f"{key} must be on or off.")
    if settings.refine_edges:
        _finite(settings.edge_size_mm, "Edge spacing (mm)", positive=True)
        if settings.edge_size_mm < settings.minimum_size_mm:
            raise ValueError("Edge spacing must be at least the minimum local spacing.")
    if settings.refine_narrow_features:
        _finite(settings.narrow_feature_width_mm, "Narrow feature width (mm)", positive=True)
        _finite(settings.narrow_feature_size_mm, "Narrow feature spacing (mm)", positive=True)
        if settings.narrow_feature_size_mm < settings.minimum_size_mm:
            raise ValueError("Narrow feature spacing must be at least the minimum local spacing.")
    if settings.refine_edges or settings.refine_narrow_features:
        _finite(settings.feature_transition_mm, "Feature transition (mm)", positive=True)
    for key in ("curvature_points", "distance_sampling", "threads", "max_nodes", "max_cells"):
        value = getattr(settings, key)
        if isinstance(value, bool) or int(value) != value or value <= 0:
            raise ValueError(f"{key} must be a positive integer.")
    for key, ceiling in (('max_nodes', MAX_NODES), ('max_cells', MAX_CELLS), ('threads', MAX_THREADS), ('max_seconds', MAX_SECONDS)):
        if getattr(settings, key) > ceiling:
            raise ValueError(f'{key} exceeds the supported ceiling of {ceiling:,}.')
    if settings.algorithm_3d not in {1, 10}:
        raise ValueError("Choose Delaunay (1) or HXT (10) tetrahedral meshing.")
    quality = _finite(settings.minimum_quality, "minimum_quality")
    if not 0 <= quality <= 1:
        raise ValueError("Minimum quality warning level must be between zero and one.")
    markers = (settings.wall_marker, settings.farfield_marker, settings.fluid_marker)
    if len(set(markers)) != 3 or any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]*", name) or name == "NONE" for name in markers):
        raise ValueError("Choose distinct safe wall, farfield and fluid marker names.")
    if settings.layer_mode != "tetrahedra":
        raise ValueError("Whisper requires external Gmsh tetrahedral meshing; custom prism construction is not admitted. Import an externally generated boundary-layer mesh for 3D RANS.")


LEGACY_SIZE_FIELDS = {"body_size_fraction": "body_size_mm", "farfield_size_fraction": "farfield_size_mm",
                      "refinement_distance_lengths": "refinement_distance_mm"}
LEGACY_LAYER_FIELDS = {"first_layer_height_m": "first_layer_height_mm",
                       "layer_total_thickness_m": "layer_total_thickness_mm"}


def settings_values_in_mm(values, reference_length_m=None, *, preserve_drafts=False):
    """Upgrade older stored settings without reinterpreting fractions as mm."""
    values = dict(values)
    if "layer_geometry_policy" in values:
        values["layer_geometry_policy"] = "gmsh"
    def scaled(value, factor):
        try:
            return float(value)*factor
        except (TypeError, ValueError):
            if preserve_drafts and isinstance(value, str):
                return value
            raise
    for old, new in LEGACY_SIZE_FIELDS.items():
        if old not in values:
            continue
        if new in values:
            raise ValueError(f"Ambiguous mesh sizing: both {old} and {new} are present.")
        length = _finite(reference_length_m, "Legacy mesh reference length", positive=True)
        values[new] = scaled(values.pop(old), length*1000)
    for old, new in LEGACY_LAYER_FIELDS.items():
        if old not in values:
            continue
        if new in values:
            raise ValueError(f"Ambiguous layer sizing: both {old} and {new} are present.")
        values[new] = scaled(values.pop(old), 1000)
    return values


def step_reference_length(source: Path, *, read_config_files=True) -> float:
    """Read the legacy scale in the isolated worker, with STEP units respected."""
    if type(read_config_files) is not bool:
        raise ValueError('Gmsh configuration policy must be boolean.')
    import gmsh
    if gmsh.isInitialized():
        raise RuntimeError("STEP measurement requires its own Gmsh worker process.")
    if read_config_files:
        gmsh.initialize(interruptible=False)
    else:
        gmsh.initialize([], readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setString("Geometry.OCCTargetUnit", STEP_TARGET_UNIT)
        bodies = gmsh.model.occ.importShapes(str(source.resolve()), highestDimOnly=True)
        gmsh.model.occ.synchronize()
        boxes = [gmsh.model.getBoundingBox(*body) for body in bodies]
        bounds = tuple(min(b[i] for b in boxes) if i < 3 else max(b[i] for b in boxes) for i in range(6))
        return domain_bounds(bounds, Mesh3dSettings())[1]
    finally:
        gmsh.finalize()


def domain_bounds(bounds, settings: Mesh3dSettings):
    if len(bounds) != 6 or not all(math.isfinite(value) for value in bounds):
        raise ValueError("Invalid solid geometry bounding box.")
    spans = [bounds[index + 3] - bounds[index] for index in range(3)]
    if min(spans) < 0 or max(spans) <= 0:
        raise ValueError("Imported STEP has no measurable bounding box.")
    length = max(spans)
    return (bounds[0] - settings.upstream_lengths * length,
            bounds[1] - settings.lateral_lengths * length,
            bounds[2] - settings.vertical_lengths * length,
            bounds[3] + settings.downstream_lengths * length,
            bounds[4] + settings.lateral_lengths * length,
            bounds[5] + settings.vertical_lengths * length), length


def is_farfield_surface(surface_bounds, box_bounds, tolerance):
    """A box face is planar at one of the six outer-domain coordinates."""
    return any(abs(surface_bounds[axis] - plane) <= tolerance and
               abs(surface_bounds[axis + 3] - plane) <= tolerance
               for axis in range(3) for plane in (box_bounds[axis], box_bounds[axis + 3]))


def tetrahedral_quality(gmsh, tags, threshold, warnings):
    """Record the distribution and CAD-space location of the worst native cells."""
    if not len(tags):
        return None
    import numpy as np
    try:
        values = np.asarray(gmsh.model.mesh.getElementQualities(tags, 'minSICN'), dtype=float)
        if len(values) != len(tags) or not np.isfinite(values).all():
            warnings.append('Gmsh returned incomplete or nonfinite tetrahedral quality.')
            return None
        minimum_index = int(values.argmin())
        worst_tag = int(tags[minimum_index])
        report = dict(metric='minSICN', cells=len(tags), minimum=float(values[minimum_index]),
                      p01=float(np.quantile(values,.01)), median=float(np.median(values)),
                      warning_threshold=threshold, below_warning=int((values<threshold).sum()),
                      nonpositive=int((values<=0).sum()), worst_element=worst_tag, center_m=None)
        try:
            _, nodes, _, _ = gmsh.model.mesh.getElement(worst_tag)
            coords = [gmsh.model.mesh.getNode(int(node))[0] for node in nodes]
            report['center_m'] = np.mean(coords,axis=0).tolist()
        except Exception as exc:
            warnings.append(f'Gmsh could not locate tetrahedron {worst_tag}: {exc}')
        return report
    except Exception as exc:
        warnings.append(f'Gmsh tetrahedral quality is unavailable: {exc}')
        return None


def require_meshed_surfaces(gmsh, surfaces):
    """Gmsh can return normally after leaving boundary faces unmeshed."""
    missing = [tag for tag in surfaces
               if not any(len(tags) for tags in gmsh.model.mesh.getElements(2, tag)[1])]
    if missing:
        raise RuntimeError(
            f"Surface meshing failed: no elements on CAD face(s) {missing}. "
            "Check Progress / logs for intersecting curves; review local spacing and "
            "thin-ring refinement. Volume meshing was not attempted. "
            "The source STEP is unchanged.")


def generate_step_mesh(source: Path, directory: Path, settings: Mesh3dSettings,
                       *, job_id: str, emit=lambda event: None, read_config_files=True) -> dict:
    return _generate_step_mesh(source, directory, settings, job_id=job_id, emit=emit,
                               read_config_files=read_config_files, half_wing=False)


def _generate_step_mesh(source, directory, settings, *, job_id, emit, read_config_files, half_wing,
                        half_wing_sizing=None):
    """Shared STEP pipeline. The qualification pilot alone uses the y=0 root plane."""
    if type(read_config_files) is not bool:
        raise ValueError('Gmsh configuration policy must be boolean.')
    validate_settings(settings)
    source = source.resolve()
    if source.suffix.lower() not in {".step", ".stp"} or not source.is_file():
        raise ValueError("Choose an existing solid STEP (.step or .stp) file.")
    directory = directory.resolve()
    output = directory / "mesh.su2"
    if output.exists() or (directory / "mesh_metadata.json").exists():
        raise ValueError("Mesh output already exists; choose a fresh generation folder.")
    directory.mkdir(parents=True, exist_ok=True)
    try:
        import gmsh
    except ImportError as exc:
        raise RuntimeError('Gmsh is required; use the existing CFD-enabled Python environment (the package extra is .[cfd]).') from exc
    if gmsh.isInitialized():
        raise RuntimeError("3D mesh generation requires its own Gmsh worker process.")
    started = time.monotonic()
    source_hash = digest(source)
    def stage(name):
        if time.monotonic() - started > settings.max_seconds:
            raise RuntimeError("3D meshing time budget exceeded.")
        emit({"stage": name, "seconds": time.monotonic() - started})
    if read_config_files:
        gmsh.initialize(interruptible=False)
    else:
        gmsh.initialize([], readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 1)
        gmsh.option.setNumber("General.Verbosity", 5)
        gmsh.option.setNumber("General.NumThreads", settings.threads)
        gmsh.option.setString("Geometry.OCCTargetUnit", STEP_TARGET_UNIT)
        gmsh.model.add("whisper_external_3d")
        stage("Importing STEP solids (declared units converted to metres)")
        imported = gmsh.model.occ.importShapes(str(source), highestDimOnly=True)
        bodies = [entity for entity in imported if entity[0] == 3]
        if not bodies:
            raise ValueError("STEP contains no closed solids. Repair/close the geometry in an external CAD tool; Whisper does not silently sew surfaces.")
        gmsh.model.occ.synchronize()
        boxes = [gmsh.model.getBoundingBox(*entity) for entity in bodies]
        bounds = tuple(min(box[index] for box in boxes) if index < 3 else max(box[index] for box in boxes) for index in range(6))
        box_bounds, length = domain_bounds(bounds, settings)
        if half_wing:
            if abs(bounds[1]) > 1e-6 or bounds[4] <= 0:
                raise ValueError("Half-wing must start at y=0 and extend along +y.")
            box_bounds = (*box_bounds[:1], 0.0, *box_bounds[2:])
        stage("Building external farfield and subtracting body solids")
        box = gmsh.model.occ.addBox(*box_bounds[:3], *(box_bounds[index + 3] - box_bounds[index] for index in range(3)))
        fluid, _ = gmsh.model.occ.cut([(3, box)], bodies, removeObject=True, removeTool=True)
        fluid = [entity for entity in fluid if entity[0] == 3]
        if not fluid:
            raise ValueError("Gmsh CAD subtraction returned no fluid volumes.")
        if len(fluid) != 1:
            volumes = sorted(gmsh.model.occ.getMass(*entity) for entity in fluid)
            smallest = ", ".join(f"{volume:.7g}" for volume in volumes[:4])
            raise ValueError(
                f"External-flow subtraction returned disconnected fluid regions ({len(fluid)}). "
                f"Smallest volumes in m^3: {smallest}. "
                "Check the STEP for sealed cavities or provide a qualified external mesh. "
                "No region was discarded.")
        gmsh.model.occ.synchronize()
        fluid_cad_volume = sum(gmsh.model.occ.getMass(3, tag) for _, tag in fluid)
        boundary = gmsh.model.getBoundary(fluid, combined=True, oriented=False)
        tolerance = max(1e-6 * length, 1e-6)
        farfield = [tag for dim, tag in boundary if dim == 2 and is_farfield_surface(gmsh.model.getBoundingBox(dim, tag), box_bounds, tolerance)]
        walls = [tag for dim, tag in boundary if dim == 2 and tag not in farfield]
        symmetry = []
        if half_wing:
            symmetry = [tag for tag in farfield
                        if max(abs(v) for v in gmsh.model.getBoundingBox(2, tag)[1::3]) <= tolerance]
            if len(symmetry) != 1:
                raise ValueError("Expected one fluid symmetry surface at the root.")
            farfield.remove(symmetry[0])
            group = gmsh.model.addPhysicalGroup(2, symmetry)
            gmsh.model.setPhysicalName(2, group, "SYMMETRY")
        if not farfield or not walls:
            raise ValueError("Gmsh's fluid boundary has no identifiable farfield or body wall markers.")
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.option.setNumber("Mesh.Algorithm3D", settings.algorithm_3d)
        gmsh.option.setNumber("Mesh.ElementOrder", 1)
        gmsh.option.setNumber("Mesh.RecombineAll", 0)
        gmsh.option.setNumber("Mesh.Binary", 0)
        gmsh.option.setNumber("Mesh.SaveAll", 0)
        gmsh.option.setNumber("Mesh.MeshSizeMin", settings.minimum_size_mm * MILLIMETRES_TO_METRES)
        gmsh.option.setNumber("Mesh.MeshSizeMax", settings.farfield_size_mm * MILLIMETRES_TO_METRES)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", settings.curvature_points)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        # Gmsh otherwise optimizes inside generate(3), after which the explicit
        # reviewed optimization below repeats the full operation. Keep one
        # controlled pass so optimize=False is also honored.
        gmsh.option.setNumber("Mesh.Optimize", 0)
        distance = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(distance, "SurfacesList", walls)
        gmsh.model.mesh.field.setNumber(distance, "Sampling", settings.distance_sampling)
        threshold = gmsh.model.mesh.field.add("Threshold")
        for key, value in (("InField", distance), ("SizeMin", settings.body_size_mm * MILLIMETRES_TO_METRES),
                           ("SizeMax", settings.farfield_size_mm * MILLIMETRES_TO_METRES), ("DistMin", 0),
                           ("DistMax", settings.refinement_distance_mm * MILLIMETRES_TO_METRES)):
            gmsh.model.mesh.field.setNumber(threshold, key, value)
        gmsh.model.mesh.field.setAsBackgroundMesh(threshold)
        refinement = configure_feature_sizing(gmsh, walls, settings, threshold)
        if half_wing and half_wing_sizing is not None:
            refinement["half_wing"] = half_wing_sizing(gmsh.model.mesh.field, threshold)
        layer_audit = None
        prism_volumes = []
        volume_tags = [tag for _, tag in fluid]
        cores = list(volume_tags)
        warnings = []
        for dim, tags, name in ((3, volume_tags, settings.fluid_marker),
                                (2, walls, settings.wall_marker), (2, farfield, settings.farfield_marker)):
            physical = gmsh.model.addPhysicalGroup(dim, tags)
            gmsh.model.setPhysicalName(dim, physical, name)
        stage("Meshing body and farfield surfaces")
        gmsh.model.mesh.generate(2)
        require_meshed_surfaces(gmsh, walls + farfield + symmetry)
        if len(gmsh.model.mesh.getNodes()[0]) > settings.max_nodes:
            raise RuntimeError("Surface mesh exceeded node budget; reduce refinement before volume generation.")
        stage("Filling air core around automatically adjusted prism layers" if prism_volumes else "Generating tetrahedral fluid volume")
        gmsh.model.mesh.generate(3)
        early_types, early_tags, _ = gmsh.model.mesh.getElements(3)
        if sum(len(tags) for tags in early_tags) > settings.max_cells or len(gmsh.model.mesh.getNodes()[0]) > settings.max_nodes:
            raise RuntimeError("Volume mesh exceeded node/cell budget before optimization.")
        if settings.optimize:
            stage("Optimizing tetrahedra")
            try:
                gmsh.model.mesh.optimize()
            except Exception as exc:
                warnings.append(f"Gmsh optimization failed after meshing; mesh retained. {exc}")
        stage("Reading Gmsh cell counts and quality reports")
        element_types, element_tags, _ = gmsh.model.mesh.getElements(3)
        by_type = {int(typ): tags for typ, tags in zip(element_types, element_tags)}
        cells = sum(map(len, element_tags))
        nodes = len(gmsh.model.mesh.getNodes()[0])
        region_cells = {str(tag): sum(len(tags) for tags in gmsh.model.mesh.getElements(3, tag)[1])
                        for tag in volume_tags}
        empty_cores = [tag for tag in cores if not region_cells[str(tag)]]
        empty_layers = [tag for tag in prism_volumes if not region_cells[str(tag)] and
                        tag not in layer_audit['adaptation']['fully_terminated_volumes']]
        incomplete = bool(empty_cores or empty_layers)
        reason = ""
        if incomplete:
            reason = (f"Gmsh left fluid core volume(s) {empty_cores} and boundary-layer volume(s) "
                      f"{empty_layers} unmeshed. This is a partial mesh, not the complete air region.")
            warnings.append(reason)
        if not cells:
            raise RuntimeError("Gmsh produced no volume elements; see its meshing log.")
        if cells > settings.max_cells or nodes > settings.max_nodes:
            raise RuntimeError(f"Configured mesh count limit exceeded: {nodes} nodes, {cells} cells.")
        quality = tetrahedral_quality(gmsh, by_type.get(4, []), settings.minimum_quality, warnings)
        minimum_quality = quality['minimum'] if quality is not None else None
        if minimum_quality is None or minimum_quality <= 0:
            incomplete = True
            reason = "Gmsh did not establish positive signed tetrahedral quality for the complete fluid mesh."
            warnings.append(reason)
        if minimum_quality is not None and minimum_quality < settings.minimum_quality:
            warnings.append(f"Gmsh minimum tetrahedral quality {minimum_quality:g} is below the warning level {settings.minimum_quality:g}.")
        stage("Writing Gmsh SU2 mesh and checking file integrity")
        gmsh.write(str(output))
        topology = inspect_3d_mesh(output)
        exported_counts = su2_cell_counts(output)
        vtk_types = {4: 10, 5: 12, 6: 13, 7: 14}
        expected_counts = {vtk_types[typ]: len(tags) for typ, tags in by_type.items() if typ in vtk_types and len(tags)}
        if exported_counts != expected_counts or sum(exported_counts.values()) != cells:
            raise ValueError("SU2 element counts differ from the Gmsh volume mesh; export is incomplete or unsupported.")
        expected_markers = {settings.wall_marker, settings.farfield_marker}
        if half_wing:
            expected_markers.add("SYMMETRY")
        if set(topology["markers"]) != expected_markers:
            raise ValueError("SU2 boundary markers do not match the configured walls and farfield.")
        if digest(source) != source_hash:
            raise ValueError("Source STEP changed during meshing; generate again from a stable file.")
        result = {"status": "incomplete" if incomplete else "completed", "reason": reason,
                  "job_id": job_id, "mesh_path": str(output), "mesh_sha256": digest(output),
                  "source": {"path": str(source), "sha256": source_hash, "units": "STEP metadata â†’ metres"},
                  "settings": asdict(settings), "body_bounds_m": bounds, "domain_bounds_m": box_bounds,
                  "reference_length_m": length, "minimum_signed_quality": minimum_quality,
                  "tetrahedral_quality": quality,
                  "fluid_cad_volume_m3": fluid_cad_volume, "core_volumes": cores, "region_cells": region_cells,
                  "feature_refinement": refinement,
                  "topology": topology, "gmsh_version": gmsh.__version__, "seconds": time.monotonic() - started,
                  "cell_types": {"tetrahedra": len(by_type.get(4, [])), "prisms": len(by_type.get(6, [])),
                                 "hexahedra": len(by_type.get(5, [])), "pyramids": len(by_type.get(7, []))},
                  "boundary_layers": layer_audit,
                  "warnings": warnings}
        (directory / "mesh_metadata.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        return result
    finally:
        gmsh.finalize()


def worker_command(request_path: Path) -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, "--mesh3d-worker", str(request_path)]
    return [sys.executable, "-B", "-m", "whisper.workbench.cfd_mesh3d", str(request_path)]


def validate_mesh_result(result: dict, *, expected_job_id: str | None = None,
                         allow_incomplete=False) -> tuple[Path, Mesh3dSettings, dict]:
    """Validate a completed worker snapshot before changing any Run inputs."""
    if isinstance(result, dict) and result.get("status") == "incomplete" and not allow_incomplete:
        raise ValueError(result.get("reason") or "The surrounding air core is not meshed.")
    if not isinstance(result, dict) or result.get("status") not in ({"completed", "incomplete"} if allow_incomplete else {"completed"}):
        raise ValueError("Only a completed 3D mesh can be loaded into Run.")
    if expected_job_id is not None and result.get("job_id") != expected_job_id:
        raise ValueError("Mesh result belongs to a different generation job.")
    settings = Mesh3dSettings(**settings_values_in_mm(result["settings"], result.get("reference_length_m")))
    validate_settings(settings)
    path = Path(result["mesh_path"]).resolve()
    if not path.is_file() or digest(path) != result.get("mesh_sha256"):
        raise ValueError("Generated mesh is missing or changed since generation.")
    topology = inspect_3d_mesh(path)
    if set(topology["markers"]) != {settings.wall_marker, settings.farfield_marker}:
        raise ValueError("Generated mesh does not have the expected wall/farfield markers.")
    if topology != result.get("topology"):
        raise ValueError("Generated mesh topology differs from the completed result.")
    return path, settings, topology


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Whisper isolated 3D mesh worker")
    parser.add_argument("request", type=Path)
    args = parser.parse_args(argv)
    request_path = args.request.resolve()
    directory = request_path.parent
    try:
        request = json.loads(request_path.read_text(encoding="utf-8"))
        if request.get("operation") == "reference_length":
            result = {"status": "completed", "reference_length_m": step_reference_length(Path(request["source"]))}
            (directory / "result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
            return 0
        values = request["settings"]
        length = step_reference_length(Path(request["source"])) if any(k in values for k in LEGACY_SIZE_FIELDS) else None
        settings = Mesh3dSettings(**settings_values_in_mm(values, length))
        def emit(event):
            with (directory / "events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event) + "\n")
        result = generate_step_mesh(Path(request["source"]), directory, settings, job_id=request["job_id"], emit=emit)
        code = 0 if result["status"] == "completed" else 2
    except Exception as exc:
        result = {"status": "failed", "reason": str(exc)}
        code = 1
    (directory / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
