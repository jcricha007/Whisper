"""Complete native wall census and external VTK section interpolation for M6."""

import itertools
import math
from pathlib import Path
import re

from .capture import local
from .mesh_stream import MeshSources, mesh_list, cell_census
from .openfoam_walls import (
    MAX_FILE_BYTES,
    Tokens,
    _entry,
    _face,
    _geometry,
    _list,
    _point,
    _signed_scalars,
    _vectors,
)
from .reference_compare import (
    CP_STATIONS,
    ReferenceObservation,
    _interpolate,
    _reference_rows,
)
from .wing_case import DYNAMIC_PRESSURE, FULL_SEMISPAN, PRESSURE, REFERENCE_SEMISPAN


def native_bytes(case, name):
    path = local(case, name)
    if not path.is_file() or path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError("Missing or oversized native wing evidence: " + name)
    with path.open("rb") as stream:
        data = stream.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise ValueError("Native wing field exceeded its byte bound.")
    return data


def mesh_overrides(case):
    """Identify alternate geometry or topology, including compressed files."""
    result = []
    for folder in Path(case).iterdir():
        if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", folder.name):
            continue
        directory = local(case, folder.name + "/polyMesh")
        if directory.is_dir():
            for member in directory.iterdir():
                if member.name.removesuffix(".gz") in {"points", "faces", "owner", "neighbour", "boundary"}:
                    result.append(member.relative_to(Path(case).absolute()).as_posix())
    return sorted(result)


def mesh_data(case):
    with MeshSources(case) as sources:
        result = _mesh_data(case, sources)
        sources.verify()
        return result


def _mesh_data(case, sources):
    tokens = sources.tokens
    points = mesh_list(tokens("points", "vectorField"), "points")
    faces = mesh_list(tokens("faces", "faceList"), "faces")
    owners = mesh_list(tokens("owner", "labelList"), "labels")
    neighbors = mesh_list(tokens("neighbour", "labelList"), "labels")
    if any(i >= len(points) for face in faces for i in face):
        raise ValueError("Native wing mesh labels/counts disagree.")
    cells = cell_census(owners, neighbors, len(faces))
    t = tokens("boundary", "polyBoundaryMesh")
    count = t.integer()
    t.expect("(")
    patches = {}
    start = len(neighbors)
    for _ in range(count):
        name = t.pop()
        data = t.dictionary()
        n = int(_entry(data, "nFaces"))
        offset = int(_entry(data, "startFace"))
        if name in patches or offset != start or n < 0 or offset + n > len(faces):
            raise ValueError("Native patches must partition every boundary face.")
        patches[name] = (_entry(data, "type"), offset, n)
        start += n
    t.expect(")")
    t.done()
    if (
        start != len(faces)
        or set(patches) != {"symmetry", "farfield", "wing"}
        or patches["wing"][0] != "wall"
    ):
        raise ValueError(
            "ONERA mesh must retain exactly the frozen wall/open/symmetry patches."
        )
    if mesh_overrides(case):
        raise ValueError("Time-dependent wing mesh overrides are not admitted.")
    return points, faces, owners, cells, patches


def scalar_field(
    case, name, cells, patches, *, dimensions=None, pressure_owners=None, surface=False
):
    t = Tokens(native_bytes(case, name)).header(
        Path(name).name, ["surfaceScalarField" if surface else "volScalarField"]
    )
    t.items.insert(t.i, "{")
    t.items.append("}")
    data = t.dictionary()
    t.done()
    if dimensions is not None and data.get("dimensions") != dimensions.split():
        raise ValueError("Native field dimensions differ: " + name)
    internal = _signed_scalars(data["internalField"], cells)
    boundary = data["boundaryField"]
    if set(boundary) != set(patches):
        raise ValueError("Native field patch census differs: " + name)
    result = {}
    for patch, (kind, _, n) in patches.items():
        d = boundary[patch]
        if "value" in d:
            result[patch] = _signed_scalars(d["value"], n)
        elif (
            pressure_owners is not None
            and Path(name).name == "p"
            and d.get("type") == ["zeroGradient"]
        ):
            # Native zeroGradient pressure patch has exactly its adjacent cell value.
            result[patch] = [
                internal[pressure_owners[i]]
                for i in range(patches[patch][1], patches[patch][1] + n)
            ]
        elif kind == "symmetryPlane" and d.get("type") == ["symmetryPlane"]:
            result[patch] = None
        else:
            raise ValueError(
                "Missing explicit native patch values: " + name + "/" + patch
            )
    return internal, result


def cell_centres(case, time, cells, patches):
    t = Tokens(native_bytes(case, time + "/C")).header("C", ["volVectorField"])
    t.items.insert(t.i, "{")
    t.items.append("}")
    data = t.dictionary()
    t.done()
    if data["dimensions"] != ["[", "0", "1", "0", "0", "0", "0", "0", "]"] or set(
        data["boundaryField"]
    ) != set(patches):
        raise ValueError("Native cell-centre field dimensions or patches differ.")
    return _vectors(data["internalField"], cells)


def wall_evidence(case, *, time=None, treatment="wall_resolved"):
    case = Path(case)
    return _wall_evidence(case, mesh_data(case), time=time, treatment=treatment)


def _wall_evidence(case, mesh, *, time=None, treatment="wall_resolved"):
    points, faces, owners, cells, patches = mesh
    _, layer_fields = scalar_field(
        case, "0/nSurfaceLayers", cells, patches, dimensions="[ 0 0 0 0 0 0 0 ]"
    )
    layers = layer_fields["wing"]
    if any(v < 0 or v != int(v) for v in layers):
        raise ValueError("Native layer counts must be nonnegative integers.")
    ys = centres = None
    if time is not None:
        _, yp = scalar_field(
            case, time + "/yPlus", cells, patches, dimensions="[ 0 0 0 0 0 0 0 ]"
        )
        ys = yp["wing"]
        if any(v < 0 for v in ys):
            raise ValueError("Negative native wall yPlus.")
        centres = cell_centres(case, time, cells, patches)
    _, start, count = patches["wing"]
    rows = []
    issues = []
    for offset in range(count):
        index = start + offset
        try:
            area, center, warp, normal = _geometry([points[v] for v in faces[index]])
        except ValueError as exc:
            issues.append({"face_id": index, "reason": str(exc)})
            continue
        eta = center[1] / FULL_SEMISPAN
        if not 0 <= eta <= 1:
            raise ValueError("Wall face lies outside the complete physical semispan.")
        height = (
            None
            if centres is None
            else abs(
                sum(
                    (a - b) * n
                    for a, b, n in zip(centres[owners[index]], center, normal)
                )
            )
        )
        if height is not None and (not math.isfinite(height) or height <= 0):
            raise ValueError("Invalid native owner-centre wall distance.")
        rows.append(
            {
                "face_id": index,
                "area_m2": area,
                "eta": eta,
                "relative_face_warp": warp,
                "layer_count": int(layers[offset]),
                "y_plus": None if ys is None else ys[offset],
                "first_cell_height_m": height,
            }
        )
    low, high = (0, 1) if treatment == "wall_resolved" else (30, 300)
    from .catalog import catalog

    bins = catalog("tmr-onera-m6-2308")["wall_bins"]
    regions = []
    for lo, hi in [(0, 1), *itertools.pairwise(bins)]:
        selected = [r for r in rows if lo <= r["eta"] < hi or hi == 1 and r["eta"] == 1]
        area = sum(r["area_m2"] for r in selected)
        layer_area = sum(r["area_m2"] for r in selected if r["layer_count"] >= 10)
        good = sum(
            r["area_m2"]
            for r in selected
            if r["layer_count"] >= 10
            and r["y_plus"] is not None
            and low <= r["y_plus"] <= high
        )
        regions.append(
            {
                "span_bounds": [lo, hi],
                "faces": len(selected),
                "area_m2": area,
                "layer_area_fraction": layer_area / area if area else 0,
                "wall_compliant_area_fraction": good / area if area else 0,
                "passed": not issues and area > 0 and good / area >= 0.99,
            }
        )
    return {
        "native_wall_faces": count,
        "measured_wall_faces": len(rows),
        "geometry_issues": issues,
        "coverage_complete": not issues and len(rows) == count,
        "layer_field": "0/nSurfaceLayers (actual snappyHexMesh layer count)",
        "minimum_layers": 10,
        "minimum_area_fraction": 0.99,
        "wall_treatment": treatment,
        "y_plus_band": [low, high],
        "full_physical_semispan_m": FULL_SEMISPAN,
        "cp_reference_semispan_m": REFERENCE_SEMISPAN,
        "first_cell_height_convention": "normal projection from wall face area centroid to native owner C; unsupported faces explicitly block qualification",
        "regions": regions,
        "passed": all(r["passed"] for r in regions),
        "rows": rows,
    }


def cp_sections(case, time, benchmark, geometry_stl):
    """VTK owns cell-to-point interpolation and plane cutting; no extrapolation."""
    import numpy as np
    import pyvista as pv

    points, faces, owners, cells, patches = mesh_data(Path(case))
    _, values = scalar_field(
        Path(case),
        time + "/p",
        cells,
        patches,
        dimensions="[ 1 -1 -2 0 0 0 0 ]",
        pressure_owners=owners,
    )
    _, start, count = patches["wing"]
    connectivity = [
        v for face in faces[start : start + count] for v in (len(face), *face)
    ]
    wall = pv.PolyData(np.asarray(points), np.asarray(connectivity))
    wall.cell_data["p"] = np.asarray(values["wing"])
    wall = wall.cell_data_to_point_data(pass_cell_data=True)
    geometry = pv.read(geometry_stl)
    reference = native_bytes(
        Path(benchmark), "references/Onerawingnumerics_val/case_2308.dat"
    )
    result = []
    for eta, section in CP_STATIONS.items():
        y = float(eta) * REFERENCE_SEMISPAN
        cut = wall.slice(normal=(0, 1, 0), origin=(0, y, 0)).clean(
            tolerance=0, absolute=True
        )
        cad = geometry.slice(normal=(0, 1, 0), origin=(0, y, 0))
        if cad.n_points < 3 or cut.n_points < 6:
            raise ValueError("Insufficient native M6 section intersection.")
        x0 = float(cad.points[:, 0].min())
        x1 = float(cad.points[:, 0].max())
        if x1 <= x0:
            raise ValueError("Degenerate CAD section chord.")
        for side in ("upper", "lower"):
            obs = ReferenceObservation(
                name="cp",
                quantity="cp",
                native_table="cp",
                reference_asset="Onerawingnumerics_val/case_2308.dat",
                reference_zone=f"Section {section}",
                normalization_scale=1,
                maximum_normalized_rmse=0.15,
                maximum_absolute_error=0.3,
            )
            ref = _reference_rows(
                reference,
                obs,
                {
                    "coordinate_column": 2,
                    "value_column": 4,
                    "branch_column": 3,
                    "surface_side": side,
                    "reference_coordinate": "x_over_l",
                },
            )
            selected = sorted(
                (
                    (float(p[0]) - x0) / (x1 - x0),
                    (float(v) - PRESSURE) / DYNAMIC_PRESSURE,
                )
                for p, v in zip(cut.points, cut["p"])
                if (p[2] >= 0 if side == "upper" else p[2] <= 0)
            )
            curve = []
            for x, cp in selected:
                if not all(math.isfinite(v) for v in (x, cp)):
                    raise ValueError("Nonfinite native Cp.")
                if curve and abs(x - curve[-1][0]) < 1e-12:
                    if abs(cp - curve[-1][1]) > 1e-6:
                        raise ValueError(
                            "Ambiguous coincident native section pressure."
                        )
                    continue
                curve.append((x, cp))
            if len(curve) < 3:
                raise ValueError("Missing native upper/lower Cp section.")
            supported = [(x, v) for x, v in ref if curve[0][0] <= x <= curve[-1][0]]
            coverage = (min(curve[-1][0], ref[-1][0]) - max(curve[0][0], ref[0][0])) / (
                ref[-1][0] - ref[0][0]
            )
            errors = [_interpolate(curve, x) - v for x, v in supported]
            maximum = max(map(abs, errors), default=None)
            rmse = (
                math.sqrt(sum(e * e for e in errors) / len(errors)) if errors else None
            )
            result.append(
                {
                    "eta": float(eta),
                    "side": side,
                    "plane_y_m": y,
                    "cad_le_x_m": x0,
                    "cad_chord_m": x1 - x0,
                    "native": [list(p) for p in curve],
                    "reference": [list(p) for p in ref],
                    "samples": len(errors),
                    "coverage_fraction": coverage,
                    "maximum_absolute_error": maximum,
                    "rmse": rmse,
                    "comparison_passed": len(errors) >= 3
                    and coverage >= 0.9
                    and maximum <= 0.3
                    and rmse <= 0.15,
                }
            )
    return {
        "sections": result,
        "interpolation": "PyVista "
        + pv.__version__
        + " / VTK "
        + pv.vtk_version_info.__str__()
        + " cell_data_to_point_data then slice; native cell pressure retained",
        "reference_semispan_m": REFERENCE_SEMISPAN,
        "maximum_absolute_error_limit": 0.3,
        "rmse_limit": 0.15,
        "minimum_coverage_fraction": 0.9,
        "passed": all(s["comparison_passed"] for s in result),
        "interpretation": "Diagnostic Cp comparison; cannot promote failed mesh, layer, conservation or iteration gates.",
    }


def boundary_flux(case, time):
    """Independently check final native phi on every open and closed boundary."""
    case = Path(case)
    _, faces, _, _, patches = mesh_data(case)
    internal_faces = len(faces) - sum(n for _, _, n in patches.values())
    _, fields = scalar_field(
        case,
        time + "/phi",
        internal_faces,
        patches,
        dimensions="[ 1 0 -1 0 0 0 0 ]",
        surface=True,
    )
    open_values = fields["farfield"]
    incoming = -math.fsum(min(v, 0) for v in open_values)
    outgoing = math.fsum(max(v, 0) for v in open_values)
    closed = math.fsum(
        abs(v) for name in ("wing", "symmetry") for v in (fields[name] or [])
    )
    if incoming <= 0:
        raise ValueError("Final native phi has no incoming boundary mass flow.")
    return {
        "incoming_kg_s": incoming,
        "outgoing_kg_s": outgoing,
        "closed_absolute_kg_s": closed,
        "closed_relative_transport": closed / incoming,
        "mass_imbalance_fraction": abs(outgoing - incoming) / incoming,
        "passed": closed / incoming <= 1e-12
        and abs(outgoing - incoming) / incoming <= 0.001,
        "symmetry_zero_source": "native symmetryPlane constraint when no explicit value is written",
    }
