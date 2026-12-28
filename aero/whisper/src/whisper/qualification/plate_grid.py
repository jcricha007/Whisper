"""Pinned TMR plate grids, explicit SU2 boundary markers and mesh diagnostics."""

import hashlib
import math
from urllib.request import urlopen

from .catalog import BASE
from .capture import local
from .structured_wall import MAX_BYTES, TMR_35_SHA, _parse_grid

# Filename, file hash, streamwise nodes, normal nodes and first viscous node.
GRIDS = {
    "coarse": ("flatplate_clust2_4levelsdown_35x25.p2dfmt", TMR_35_SHA, 35, 25, 6),
    "medium": (
        "flatplate_clust2_3levelsdown_69x49.p2dfmt",
        "18c1d1c82cf91bdad89b2c2963129fc992fcd8b98fda4b3e79b7397ee52ba223",
        69,
        49,
        12,
    ),
    "fine": (
        "flatplate_clust2_2levelsdown_137x97.p2dfmt",
        "55ae965f2151e5644e3c7c1b6fecea7ce0a16cf4c34eae6997f27683a4e2ac44",
        137,
        97,
        24,
    ),
}


def grid_bytes(level, sources=None):
    filename, expected, *_ = GRIDS[level]
    relative = "FlatPlate/Grids/" + filename
    stream = local(sources, relative).open("rb") if sources else urlopen(BASE + relative, timeout=30)
    with stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES or hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("TMR grid size or digest differs from pin: " + filename)
    return raw


def study_grid(raw, level, family, expanded=False):
    """Apply the same normal coordinate map to every level. Retain source bytes separately."""
    if level not in GRIDS or hashlib.sha256(raw).hexdigest() != GRIDS[level][1]:
        raise ValueError("Expected the exact published grid for this level.")
    if family not in ("published", "wall-focused") or (expanded and level != "medium"):
        raise ValueError("Unsupported plate grid family or domain variant.")
    if family == "published" and not expanded:
        return raw
    ni, nj, points = _parse_grid(raw)
    if family == "wall-focused":
        points = [[(x, 0.15 * y + 0.85 * y * y) for x, y in row] for row in points]
    if expanded:
        for height in (1.25, 1.5):
            points.append([(x, height) for x, _ in points[-1]])
    values = [format(point[k], ".17g") for k in (0, 1) for row in points for point in row]
    return (f"1\n{ni} {len(points)}\n" + "\n".join(values) + "\n").encode("ascii")


def mesh_and_metrics(raw, level):
    ni, nj, points = _parse_grid(raw)
    first = GRIDS[level][4]
    xs = [p[0] for p in points[0]]
    ys = [row[0][1] for row in points]
    if (
        len(xs) != GRIDS[level][2]
        or xs[first] != 0
        or xs[-1] != 2
        or any(
            math.dist(p, (xs[i], ys[j])) > 1e-10
            for j, row in enumerate(points)
            for i, p in enumerate(row)
        )
    ):
        raise ValueError("Expected the declared orthogonal TMR plate grid and wall mapping.")
    dx = [b - a for a, b in zip(xs, xs[1:])]
    dy = [b - a for a, b in zip(ys, ys[1:])]
    if min(dx) <= 0 or min(dy) <= 0:
        raise ValueError("The grid contains a nonpositive cell extent.")
    lines = ["NDIME= 2", f"NELEM= {(ni - 1) * (nj - 1)}"]
    for j in range(nj - 1):
        for i in range(ni - 1):
            a = j * ni + i
            lines.append(f"9 {a} {a + 1} {a + ni + 1} {a + ni}")
    lines.append(f"NPOIN= {ni * nj}")
    lines.extend(f"{p[0]:.17g} {p[1]:.17g}" for row in points for p in row)
    top = (nj - 1) * ni
    boundaries = {
        "symmetry": [(i, i + 1) for i in range(first)],
        "viscous_solid": [(i, i + 1) for i in range(first, ni - 1)],
        "outlet": [(j * ni + ni - 1, (j + 1) * ni + ni - 1) for j in range(nj - 1)],
        "top": [(top + i + 1, top + i) for i in range(ni - 1)],
        "inlet": [((j + 1) * ni, j * ni) for j in range(nj - 1)],
    }
    lines.append(f"NMARK= {len(boundaries)}")
    for patch, edges in boundaries.items():
        lines.extend((f"MARKER_TAG= {patch}", f"MARKER_ELEMS= {len(edges)}"))
        lines.extend(f"3 {a} {b}" for a, b in edges)
    metrics, diagnostics = quality(points)
    diagnostics.update(
        dimensions=[ni, nj],
        plate_faces=ni - 1 - first,
        wall_normal_rows=nj - 1,
        first_off_wall_node_m=dy[0],
        bounds=[xs[0], xs[-1], ys[0], ys[-1], 0.0, 1.0],
    )
    return ("\n".join(lines) + "\n").encode("ascii"), metrics, diagnostics


def quality(points):
    """Measure signed quad areas and internal face alignment in SI coordinates."""
    areas, aspects, centers = [], [], {}
    for j in range(len(points) - 1):
        for i in range(len(points[0]) - 1):
            corners = (points[j][i], points[j][i + 1], points[j + 1][i + 1], points[j + 1][i])
            edges = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(corners, corners[1:] + corners[:1])]
            if any(a[0] * b[1] - a[1] * b[0] <= 0 for a, b in zip(edges, edges[1:] + edges[:1])):
                raise ValueError(f"Invalid structured cell at i={i}, j={j}.")
            area = 0.5 * math.fsum(
                a[0] * b[1] - b[0] * a[1] for a, b in zip(corners, corners[1:] + corners[:1])
            )
            lengths = [math.hypot(*v) for v in edges]
            centers[i, j] = tuple(math.fsum(p[k] for p in corners) / 4 for k in (0, 1))
            areas.append((area, i, j))
            aspects.append((max(lengths) / min(lengths), i, j))
    angle, skew = 0.0, 0.0
    for (i, j), center in centers.items():
        for neighbor, a, b in (
            ((i + 1, j), points[j][i + 1], points[j + 1][i + 1]),
            ((i, j + 1), points[j + 1][i], points[j + 1][i + 1]),
        ):
            if neighbor not in centers:
                continue
            delta = tuple(v - u for u, v in zip(center, centers[neighbor]))
            edge = (b[0] - a[0], b[1] - a[1])
            dot = delta[0] * edge[0] + delta[1] * edge[1]
            cross = delta[0] * edge[1] - delta[1] * edge[0]
            if cross == 0:
                raise ValueError("Centroid line is parallel to a shared grid face.")
            angle = max(angle, math.degrees(math.atan2(abs(dot), abs(cross))))
            # Fraction across the face where the line joining cell centers intersects.
            frac = ((a[0] - center[0]) * delta[1] - (a[1] - center[1]) * delta[0]) / cross
            skew = max(skew, abs(frac - 0.5))
    minimum, i, j = min(areas)
    maximum, ai, aj = max(aspects)
    metrics = dict(
        dimension=2,
        cells=len(areas),
        measure=math.fsum(a for a, _, _ in areas),
        minimum_cell_measure=minimum,
        maximum_nonorthogonality_deg=angle,
        maximum_skewness=skew,
    )
    ordered = sorted(a for a, _, _ in aspects)
    diagnostics = dict(
        minimum_area_cell_ij=[i, j],
        minimum_area_cell_center_m=list(centers[i, j]),
        max_aspect_ratio=maximum,
        worst_aspect_cell_ij=[ai, aj],
        worst_aspect_cell_center_m=list(centers[ai, aj]),
        aspect_ratio_p95=ordered[math.ceil(0.95 * len(ordered)) - 1],
        skewness_definition="internal face midpoint offset / face length",
    )
    return metrics, diagnostics


def config_text(iterations, recipe="legacy-farfield"):
    if recipe not in {"legacy-farfield", "pressure-outlet", "pressure-outlet-first-order-sa"}:
        raise ValueError("Unknown versioned plate boundary/numerics recipe.")
    text = f"""SOLVER= RANS
KIND_TURB_MODEL= SA
MATH_PROBLEM= DIRECT
MACH_NUMBER= 0.2
AOA= 0.0
REYNOLDS_NUMBER= 5000000
REYNOLDS_LENGTH= 1.0
FREESTREAM_TEMPERATURE= 300.0
FREESTREAM_TURB2LAMVISCRATIO= 3.0
FLUID_MODEL= STANDARD_AIR
GAMMA_VALUE= 1.4
GAS_CONSTANT= 287.058
VISCOSITY_MODEL= SUTHERLAND
REF_DIMENSIONALIZATION= FREESTREAM_VEL_EQ_ONE
REF_LENGTH= 2.0
REF_AREA= 2.0
MARKER_FAR= ( inlet, top, outlet )
MARKER_SYM= ( symmetry )
MARKER_HEATFLUX= ( viscous_solid, 0.0 )
MARKER_MONITORING= ( viscous_solid )
MARKER_PLOTTING= ( viscous_solid )
MARKER_ANALYZE= ( inlet, top, outlet )
NUM_METHOD_GRAD= WEIGHTED_LEAST_SQUARES
CFL_NUMBER= 20.0
ITER= {iterations}
CONV_RESIDUAL_MINVAL= -12
CONV_FIELD= RMS_DENSITY
CONV_STARTITER= 50
LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_PREC= ILU
LINEAR_SOLVER_ERROR= 1E-6
LINEAR_SOLVER_ITER= 15
CONV_NUM_METHOD_FLOW= ROE
MUSCL_FLOW= YES
SLOPE_LIMITER_FLOW= NONE
CONV_NUM_METHOD_TURB= SCALAR_UPWIND
MUSCL_TURB= YES
SLOPE_LIMITER_TURB= NONE
TIME_DISCRE_FLOW= EULER_IMPLICIT
TIME_DISCRE_TURB= EULER_IMPLICIT
MESH_FILENAME= mesh.su2
MESH_FORMAT= SU2
TABULAR_FORMAT= CSV
CONV_FILENAME= history
VOLUME_FILENAME= field
SURFACE_FILENAME= wall
OUTPUT_PRECISION= 15
OUTPUT_FILES= ( PARAVIEW_ASCII, SURFACE_PARAVIEW_ASCII )
OUTPUT_WRT_FREQ= {iterations}
VOLUME_OUTPUT= ( COORDINATES, SOLUTION, PRIMITIVE )
HISTORY_OUTPUT= ( ITER, RMS_RES, AERO_COEFF, FLOW_COEFF_SURF )
SCREEN_OUTPUT= ( INNER_ITER, RMS_DENSITY, RMS_NU_TILDE, DRAG )
"""
    if recipe != "legacy-farfield":
        # Match SU2's Reynolds-based free-stream pressure, not its unrelated
        # default pressure input. Keep the full physical wall and domain.
        mu = 1.716e-5 * (300 / 273.15) ** 1.5 * (273.15 + 110.4) / (300 + 110.4)
        pressure = 5e6 * mu / (.2 * math.sqrt(1.4 * 287.058 * 300)) * 287.058 * 300
        text = text.replace(
            "MARKER_FAR= ( inlet, top, outlet )",
            f"MARKER_FAR= ( inlet, top )\nMARKER_OUTLET= ( outlet, {pressure:.17g} )",
        )
        text += "MU_REF= 1.716e-5\nMU_T_REF= 273.15\nSUTHERLAND_CONSTANT= 110.4\n"
    if recipe == "pressure-outlet-first-order-sa":
        text = text.replace("MUSCL_TURB= YES", "MUSCL_TURB= NO")
    return text
