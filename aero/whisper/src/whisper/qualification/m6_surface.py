"""Independent nodal force and wall diagnostics for the pinned SU2 half-wing."""
import numpy as np

SEMISPAN = 1.196300000084
SPAN_LIMITS = (0, .2, .44, .65, .8, .9, .96, .99)


def face_pieces(points, faces):
    """Oriented nodal area vectors from face centers and edge midpoints."""
    vertices = points[faces]
    across = np.roll(vertices, -1, axis=1) - np.roll(vertices, 1, axis=1)
    to_center = vertices.mean(axis=1, keepdims=True) - vertices
    return .25 * np.cross(across, to_center)


def dual_normals(points, faces):
    """Accumulate oriented area vectors on the wing."""
    normals = np.zeros_like(points, dtype=float)
    for block in _blocks(faces):
        np.add.at(normals, block, face_pieces(points, block))
    # The missing symmetry cap lies in y=0 and contributes zero signed volume.
    if (not np.isfinite(normals).all() or np.any(np.linalg.norm(normals, axis=1) <= 0)
            or np.sum(points * normals) <= 0):
        raise ValueError("Degenerate or reversed M6 surface")
    return normals


def _blocks(rows):
    return rows if isinstance(rows, list) else [rows]


def boundary_balance(points, momentum, faces, owners, markers):
    """Integrate outward point momentum. Report ratios, never dimensional mass rates."""
    if momentum.shape != points.shape or not np.isfinite(momentum).all():
        raise ValueError("Invalid M6 point momentum")
    fluxes, by_face = [], {}
    area = np.zeros(3)
    for block, centers in zip(_blocks(faces), _blocks(owners), strict=True):
        pieces = face_pieces(points, block)
        vectors = pieces.sum(axis=1)
        direction = points[block].mean(axis=1) - centers
        if not (np.sum(direction * vectors, axis=1) > 0).all():
            raise ValueError("Inconsistent M6 exterior orientation")
        area += vectors.sum(axis=0)
        values = (momentum[block] * pieces).sum(axis=(1, 2))
        fluxes.append(values)
        by_face.update((tuple(row), v) for row, v in zip(np.sort(block, axis=1), values, strict=True))
    flux = np.concatenate(fluxes)
    if np.linalg.norm(area) > 1e-8:
        raise ValueError("Inconsistent M6 exterior closure")
    if len(by_face) != len(flux) or set(markers) != {"WING", "SYMMETRY", "FARFIELD"}:
        raise ValueError("Unexpected M6 exterior or markers")
    totals = {}
    for tag, blocks in markers.items():
        try:
            values = np.array([by_face.pop(tuple(row)) for block in _blocks(blocks)
                               for row in np.sort(block, axis=1)])
        except KeyError as exc:
            raise ValueError("Unmatched or duplicate M6 boundary face") from exc
        totals[tag] = (float(-values[values < 0].sum()), float(values[values > 0].sum()))
    inlet = totals["FARFIELD"][0]
    if by_face or inlet <= 0 or not np.isfinite(flux).all():
        raise ValueError("Incomplete M6 boundary or no farfield inflow")
    return dict(scope="Point momentum estimate normalized by farfield inflow. Separate from solver fluxes.",
                incoming_nd=inlet, signed_nd=float(flux.sum()),
                imbalance_fraction=float(abs(flux.sum()) / inlet),
                markers={tag: dict(incoming_fraction=a/inlet, outgoing_fraction=b/inlet)
                         for tag, (a, b) in totals.items()})


def check_wall_fields(wing, points, fields, surface_points, surface_fields):
    """SU2 8.5 writes the wing in ascending volume node order in both VTUs."""
    ids = np.unique(wing)
    if not np.array_equal(points[ids].astype(np.float32), surface_points):
        raise ValueError("Surface and volume wing coordinates disagree")
    for name, values in surface_fields.items():
        if name not in fields or not np.array_equal(fields[name][ids], values):
            raise ValueError("Surface and volume disagree on " + name)


def prism_stacks(points, wing, prisms, limits=SPAN_LIMITS):
    """Trace the layer-major STEP export from every original triangle, in mesh precision."""
    if not len(prisms) or len(prisms) % len(wing):
        raise ValueError("Incomplete STEP prism layer")
    stack = prisms.reshape(-1, len(wing), 6)
    if (not np.array_equal(stack[0, :, :3], wing)
            or not np.array_equal(stack[1:, :, :3], stack[:-1, :, 3:])):
        raise ValueError("Discontinuous STEP prism layers")
    a, b, c = points[wing].transpose(1, 0, 2)
    normal = np.cross(b-a, c-a)
    area = np.linalg.norm(normal, axis=1) / 2
    normal /= 2*area[:, None]

    def projected_height(row):
        displacement = points[row[:, 3:]] - points[wing]
        return np.einsum("ijk,ik->ij", displacement, normal).mean(axis=1)

    first = projected_height(stack[0])
    total = projected_height(stack[-1])
    if not ((first > 0) & (total >= first) & np.isfinite(total)).all():
        raise ValueError("Invalid STEP prism heights")
    span = points[wing, 1].mean(axis=1)
    bins = np.searchsorted(np.array(limits)*SEMISPAN, np.maximum(0, span), side="right") - 1
    regions = []
    for i, start in enumerate(limits):
        mask = bins == i
        if not mask.any():
            raise ValueError("Empty STEP layer interval")
        regions.append(dict(eta_start=start, faces=int(mask.sum()), area_m2=float(area[mask].sum()),
                            layers=len(stack), first_min_m=float(first[mask].min()),
                            first_mean_m=float(np.average(first[mask], weights=area[mask])),
                            first_max_m=float(first[mask].max()), total_min_m=float(total[mask].min()),
                            total_max_m=float(total[mask].max())))
    return regions


def volume_balance(mesh, volume, surface_faces, surface_points, surface_fields, *, shells=0):
    """Match every VTU exterior face to the pinned SU2 mesh, including symmetry."""
    from vtkmodules.vtkFiltersGeometry import vtkDataSetSurfaceFilter
    from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from .m6_mixed import read_grid, WIDTH

    reader = vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(volume))
    reader.Update()
    grid = reader.GetOutput()
    points, expected, groups = read_grid(mesh)
    cells, nodes = sum(map(len, expected.values())), len(points)
    markers = {name: list(group.values()) for name, group in groups.items()}
    if (grid.GetNumberOfPoints() != nodes or grid.GetNumberOfCells() != cells
            or not np.array_equal(vtk_to_numpy(grid.GetPoints().GetData()), points.astype(np.float32))):
        raise ValueError("M6 volume and pinned mesh disagree")
    field = grid.GetPointData().GetArray("Momentum")
    if field is None or field.GetNumberOfComponents() != 3:
        raise ValueError("Missing M6 point momentum")
    fields = {}
    for name in surface_fields:
        array = grid.GetPointData().GetArray(name)
        if array is None or array.GetNumberOfTuples() != nodes:
            raise ValueError("Missing M6 volume field " + name)
        fields[name] = vtk_to_numpy(array)
    wing = np.unique(np.concatenate([b.ravel() for b in markers["WING"]]))
    check_wall_fields(wing, points, fields, surface_points, surface_fields)
    for block in surface_faces:
        raw = groups["WING"][{3: 5, 4: 9}[block.shape[1]]]
        if not np.array_equal(np.unique(np.sort(wing[block], axis=1), axis=0),
                              np.unique(np.sort(raw, axis=1), axis=0)):
            raise ValueError("Inconsistent wing surface connectivity")
    kinds = np.fromiter((grid.GetCellType(i) for i in range(cells)), int)
    if set(kinds) != set(expected):
        raise ValueError("Unexpected M6 volume cell type")
    conn = vtk_to_numpy(grid.GetCells().GetConnectivityArray())
    offsets = vtk_to_numpy(grid.GetCells().GetOffsetsArray())
    centers = np.empty((cells, 3))
    for kind, rows in expected.items():
        indices = np.flatnonzero(kinds == kind)
        width = WIDTH[kind]
        if (np.diff(offsets)[indices] != width).any():
            raise ValueError("Invalid M6 cell width")
        actual = conn[offsets[indices, None] + np.arange(width)]
        # Native SU2 8.5 changes the orientation of each exported prism.
        reference = rows[:, [1,0,2,4,3,5]] if kind == 13 else rows
        if not np.array_equal(actual, reference):
            raise ValueError("Invalid M6 volume connectivity")
        centers[indices] = points[actual].mean(axis=1)
    exterior = vtkDataSetSurfaceFilter()
    exterior.SetInputData(grid)
    exterior.PassThroughPointIdsOn()
    exterior.PassThroughCellIdsOn()
    exterior.Update()
    skin = exterior.GetOutput()
    ids = vtk_to_numpy(skin.GetPointData().GetArray("vtkOriginalPointIds"))
    indices = vtk_to_numpy(skin.GetPolys().GetConnectivityArray())
    starts = vtk_to_numpy(skin.GetPolys().GetOffsetsArray())
    parents = vtk_to_numpy(skin.GetCellData().GetArray("vtkOriginalCellIds"))
    faces, owners = [], []
    for width in np.unique(np.diff(starts)):
        if width not in (3, 4):
            raise ValueError("Unexpected exterior face")
        selected = np.flatnonzero(np.diff(starts) == width)
        faces.append(ids[indices[starts[selected, None] + np.arange(width)]])
        owners.append(centers[parents[selected]])
    balance = boundary_balance(points, vtk_to_numpy(field).astype(float), faces, owners, markers)
    balance["volume_nodes"] = nodes
    balance["volume_cells"] = cells
    balance["bounds_m"] = [*points.min(axis=0).tolist(), *points.max(axis=0).tolist()]
    balance["farfield_nodes"] = len(np.unique(np.concatenate([b.ravel() for b in markers["FARFIELD"]])))
    stacks = None
    if set(expected) == {10, 13}:
        layers = expected[13]
        if shells:
            far = groups["FARFIELD"][5]
            stop = len(layers) - shells * len(far)
            outer = layers[stop:].reshape(shells, len(far), 6)
            if (stop <= 0 or not np.array_equal(outer[-1, :, 3:], far)
                    or not np.array_equal(outer[:-1, :, 3:], outer[1:, :, :3])):
                raise ValueError("Discontinuous farfield shells")
            layers = layers[:stop]
        stacks = prism_stacks(points, groups["WING"][5], layers)
    return balance, stacks


def wall_coverage(points, weights, yplus):
    """Bin whole nodal dual areas by span. Include the rounded tip beyond eta=1."""
    limits = SPAN_LIMITS
    # STEP root nodes can be about 3e-11 m across the symmetry plane.
    if np.min(points[:, 1]) < -1e-9 or not np.isfinite(yplus).all() or np.min(yplus) < 0:
        raise ValueError("Invalid M6 wall station or y+")
    span = np.maximum(points[:, 1], 0)

    def summarize(mask):
        w, y = weights[mask], yplus[mask]
        if not len(w) or w.sum() <= 0:
            raise ValueError("Empty M6 span interval")
        return dict(nodes=len(w), area_m2=float(w.sum()), mean=float(np.average(y, weights=w)),
                    maximum=float(y.max()), fraction_le_one=float(w[y <= 1].sum() / w.sum()))

    bins = np.searchsorted(np.array(limits) * SEMISPAN, span, side="right") - 1
    return dict(**summarize(np.ones(len(span), dtype=bool)),
                intervals=[dict(eta_start=a, **summarize(bins == i)) for i, a in enumerate(limits)])


def surface_loads(points, normals, cp, friction, area, history):
    """Integrate Cp and vector Cf in the pinned body frame, then rotate to lift/drag."""
    projected = float(np.abs(normals[:, 2]).sum() / 2)
    if not np.isfinite(area) or area <= 0 or abs(projected - area) > 1e-5:
        raise ValueError("Inconsistent projected M6 area")
    if friction.shape != points.shape or not np.isfinite(friction).all():
        raise ValueError("Invalid M6 skin friction vector")
    alpha = np.deg2rad(3.06)
    s, c = np.sin(alpha), np.cos(alpha)

    def integrate(load):
        force = load / area
        fx, fy, fz = force.sum(axis=0)
        moment = np.cross(points - [.25, 0, 0], force).sum(axis=0) / .64607
        return np.array([fz*c - fx*s, fx*c + fz*s, fy, *moment])

    pressure = integrate(-cp[:, None] * normals)
    viscous = integrate(friction * np.linalg.norm(normals, axis=1, keepdims=True))
    total = pressure + viscous
    series = [history.lifts, history.drags, history.side_forces, history.rolling_moments,
              history.pitching_moments, history.yawing_moments]
    if not all(series):
        raise ValueError("Expected all six M6 load histories")
    native = np.array([values[-1] for values in series])
    if not np.isfinite([pressure, viscous, total, native]).all():
        raise ValueError("Nonfinite M6 load")
    names = ("CL", "CD", "CSF", "CMx", "CMy", "CMz")
    return dict(reference_area_m2=area, projected_area_m2=projected,
                pressure=dict(zip(names, pressure.tolist())), friction=dict(zip(names, viscous.tolist())),
                total=dict(zip(names, total.tolist())), history=dict(zip(names, native.tolist())),
                max_absolute_difference=float(np.max(abs(total - native))))
