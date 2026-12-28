"""Pinned M6 mesh studies with conforming prism, tetrahedron and hexahedron blocks."""
from pathlib import Path

import numpy as np

from whisper.mesh_jacobians import hex_jacobian_bound, prism_minimum

from .capture import digest

CAD_CORE = "e110af6e76503a23ff9c56880de150d14e0f0261b336b23dbc1d6ab7b169cb9d"
REFINED_CORE = "191884477bd9621c929da45fc7fb1c4bba4f261898bfa10aa4f92e9efb2a358b"
REFINED_GRID = "c64cdf470eaba9b7235518ee69026f185bcf974c508ddd7adccae5fc11329886"
SHELLS = {"cad-far2": 7, "cad-far4": 14}
FINE_CORE = "80cfd28bb55916ede4804bc3a65b62009911f4ce0d5b8f0f316ddc93df7e9d4d"
EDGES_CORE = "5a3d4b169ac5c591778feee288825cdbfbcb81225f9b459795c9165b605fe9ba"
PHASE_CORES = {
    "outer-cap-shock-ports-tight": "2e43e99fa3657a9a224400a02ee8ae872a1ee538f4dc703aaecbd17532744fd8",
    "outer-recovery-trailing-wake-mid": "9ddfd6c6e7e5384dd3f577b41e1d4d41e2e8d99e8010b698bc2ffc33c7ebbdce",
    "outer-cap-shock-ports": "678f61f2c95bb0d3fab110e4c05048460928fb655a0f94d4d5d542a8bf4d2a63",
    "outer-cap": "fb6854806428afc4f371952de32297d6b3b9d884841bb2b52a93a8b47753f5dd",
    "outer-recovery-trailing-wake": "23db952892480334b214ba868c9ebf213565264ed36f73f50a27b749f3751489",
    "outer": "f0a50726301e2e28a278b9df0a4bf46bed547bb55972a5352f946b8b630009a7",
    "aft": "d8fe9c70cd538459558a4904e17f4dec8bd29e9fbe14033856955dbdce949b26",
    "trailing": "cd178e7e01b33d6067c64b866ef30a717fc48b0877aad930301ee0df0fb6f5d9",
    "wake": "8a99f58e8a2d84b925bdc82aa104b8113079c1aa9e9ecf0198d7c4fb21fe19fa",
}
TIP_CORE = "382e59dfd8333dc243e3e839afb1f3b481b40630393c1be35915dd1139b79aaf"
WALL_GRID = "9708b5db82e2a1441d0ead92c9e04f54b743f8baa13dea08c72492cbf7d35016"
FACES = {
    10: (((0,2,1), (0,1,3), (1,2,3), (2,0,3)),),
    12: (((0,3,2,1), (4,5,6,7), (0,1,5,4), (1,2,6,5), (2,3,7,6), (3,0,4,7)),),
    13: (((0,2,1), (3,4,5)), ((0,1,4,3), (1,2,5,4), (2,0,3,5))),
}
WIDTH = {5: 3, 9: 4, 10: 4, 12: 8, 13: 6}


def read_grid(path):
    """Read the homogeneous blocks in a previously hash-checked study grid."""
    with Path(path).open() as stream:
        def header(key):
            name, value = next(stream).split("=")
            if name.strip() != key:
                raise ValueError("Unexpected grid header")
            return value.strip()

        def blocks(count):
            rows = {}
            for _ in range(count):
                fields = next(stream).split()
                kind = int(fields[0])
                rows.setdefault(kind, []).append(fields[1:1+WIDTH[kind]])
            return {kind: np.asarray(block, dtype=int) for kind, block in rows.items()}

        if header("NDIME") != "3":
            raise ValueError("Expected a three-dimensional mesh")
        cells = blocks(int(header("NELEM")))
        points = np.loadtxt(stream, max_rows=int(header("NPOIN").split()[0]), usecols=range(3))
        markers = {}
        for _ in range(int(header("NMARK"))):
            name = header("MARKER_TAG")
            markers[name] = blocks(int(header("MARKER_ELEMS")))
    return points, cells, markers


def write_grid(target, points, cells, markers):
    with target.open("x", newline="\n") as f:
        f.write(f"NDIME= 3\nNELEM= {sum(map(len, cells.values()))}\n")
        offset = 0
        for kind, rows in cells.items():
            ids = offset + np.arange(len(rows))
            np.savetxt(f, np.c_[rows, ids], fmt=f"{kind} " + " ".join(["%d"]*(WIDTH[kind]+1)))
            offset += len(rows)
        f.write(f"NPOIN= {len(points)}\n")
        np.savetxt(f, np.c_[points, np.arange(len(points))], fmt="%.16e %.16e %.16e %d")
        f.write(f"NMARK= {len(markers)}\n")
        for name, blocks in markers.items():
            f.write(f"MARKER_TAG= {name}\nMARKER_ELEMS= {sum(map(len, blocks.values()))}\n")
            for kind, rows in blocks.items():
                np.savetxt(f, rows, fmt=f"{kind} " + " ".join(["%d"]*WIDTH[kind]))


def validate_grid(points, cells, markers):
    from .m6_refine import flagged_corners

    if not np.isfinite(points).all() or set(markers) != {"WING", "FARFIELD", "SYMMETRY"}:
        raise ValueError("Invalid M6 mesh or markers")
    faces = {3: [], 4: []}
    info = dict(nodes=len(points), cells=sum(map(len, cells.values())))
    for kind, rows in cells.items():
        if (rows.min() < 0 or rows.max() >= len(points) or rows.shape[1] != WIDTH[kind]
                or (np.diff(np.sort(rows, axis=1), axis=1) == 0).any()):
            raise ValueError("Invalid cell connectivity")
        if kind == 10:
            det = np.linalg.det(points[rows[:, 1:]] - points[rows[:, 0, None]])
        elif kind == 13:
            det = prism_minimum(points[rows])
        else:
            info["cells_with_nonpositive_corner"] = flagged_corners(points, rows)
            if info["cells_with_nonpositive_corner"]:
                raise ValueError("Nonpositive hexahedron corner")
            det = hex_jacobian_bound(points[rows])
            info["hex_bernstein_lower_bound"] = float(det.min())
        if not np.isfinite(det).all() or det.min() <= 0:
            raise ValueError(f"Invalid type {kind} Jacobian in {sum(det <= 0)} cells")
        if kind != 12:
            info[f"type_{kind}_minimum_jacobian"] = float(det.min())
        info[f"type_{kind}_cells"] = len(rows)
        for template in FACES[kind]:
            width = len(template[0])
            faces[width].append(rows[:, template].reshape(-1, width))
    for kind, width in ((5,3), (9,4)):
        blocks = [group[kind] for group in markers.values() if kind in group]
        if not faces[width] and not blocks:
            continue
        skin = np.vstack(blocks) if blocks else np.empty((0, width), int)
        volume = np.vstack(faces[width]) if faces[width] else np.empty((0, width), int)
        unique, counts = np.unique(np.sort(volume, axis=1), axis=0, return_counts=True)
        exterior = unique[counts == 1]
        if (np.any(counts > 2) or len(skin) != len(exterior)
                or not np.array_equal(np.unique(np.sort(skin, axis=1), axis=0), exterior)):
            raise ValueError(f"Nonconforming exterior for {width}-node faces")
    return info


def tip_sizing(field, background):
    """Limit spacing around the outboard forward chord on both sides, in metres."""
    settings = dict(XMin=.53, XMax=.855, YMin=1.015, YMax=1.23, ZMin=-.035, ZMax=.035,
                    VIn=.0065, VOut=.6, Thickness=.10)
    box = field.add("Box")
    for key, value in settings.items():
        field.setNumber(box, key, value)
    combined = field.add("Min")
    field.setNumbers(combined, "FieldsList", [background, box])
    field.setAsBackgroundMesh(combined)
    return settings


def edge_sizing(field, background, *, zones=(), scale=1.):
    """Swept leading and trailing edge bands for the pinned sharp-TE half wing in metres."""
    # The forward band spans x - x_LE = -10 to +50 mm. Fall back to the
    # existing size field outside the bands and beyond the rounded tip.
    front = "0.0045+0.55*Max(0,Abs(x-0.57735*y-0.020)-0.030,Abs(z)-0.023,y-1.22)"
    rear = "0.006+0.55*Max(0,Abs(x-0.810492-0.28093*y+0.012)-0.021,Abs(z)-0.010,y-1.22)"
    sizing = field.add("MathEval")
    # The sharp-edge root chord and sweep come from this STEP solid, in metres.
    # x/c in [0.60, 0.80] is centred on x_LE + 0.7 c(y).
    aft = ("0.008+0.55*Max(0,Abs(x-0.57735*y-0.7*(0.810492-0.29642*y))"
           "-0.1*(0.810492-0.29642*y),Abs(z)-0.032,y-1.22)")
    trailing = "0.004+0.55*Max(0,Abs(x-0.810492-0.28093*y+0.010)-0.016,Abs(z)-0.006,y-1.22)"
    # Keep the new field inactive on the wing. Grow downstream along the
    # freestream direction, with a transition beyond x_TE + 0.45 m.
    d = "(x-0.810492-0.28093*y)"
    wake = (f"0.008+0.035*Max(0,{d})+0.55*Max(0,0.033-{d},{d}-0.45,"
            f"Abs(z-0.05346*{d})-0.017,y-1.22)")
    # Follow the outer upper surface across the pressure recovery at x/c ~0.18.
    # Keep the leading edge and the pressure side on their existing size fields.
    outer = ("0.00225+0.45*Max(0,Abs(x-0.57735*y-0.18*(0.810492-0.29642*y))"
             "-0.08*(0.810492-0.29642*y),1.055-y,y-1.22,0.013-z,z-0.029)")
    # Midspan suction-side shock/recovery corridor. Express z bounds as
    # fractions of the nominal chord to cover the tapered upper surface.
    recovery = ("0.005+0.5*Max(0,Abs(x-0.57735*y-0.65*(0.810492-0.29642*y))"
                "-0.14*(0.810492-0.29642*y),0.225-y,y-0.86,"
                "0.015*(0.810492-0.29642*y)-z,z-0.059*(0.810492-0.29642*y))")
    # Follow the front of the rounded tip around both surfaces, including
    # the outer core. The 99% station is measured from the last full section.
    cap = ("0.002+0.35*Max(0,1.158-y,y-1.224,Abs(z)-0.026,"
           "Abs(x-0.57735*y-0.155*(0.810492-0.29642*y))-0.175*(0.810492-0.29642*y))")
    # Concentrate extra resolution across the outboard recovery, and
    # independently sample both sides of the leading edge at station five.
    shock = ("0.00115+0.35*Max(0,1.156-y,y-1.210,0.015-z,z-0.028,"
             "Abs(x-0.57735*y-0.18*(0.810492-0.29642*y))-0.065*(0.810492-0.29642*y))")
    ports = "0.0011+0.35*Max(0,Abs(y-1.07667)-0.018,Abs(x-0.57735*y-0.004)-0.009,Abs(z)-0.009)"
    tight = ("0.00065+0.35*Max(0,1.166-y,y-1.203,0.016-z,z-0.024,"
             "Abs(x-0.57735*y-0.18*(0.810492-0.29642*y))-0.04*(0.810492-0.29642*y))")
    # The strongest 2%-chord pressure rise at 44% span was at .517 on
    # the combined grid and .548 on the published sharp-edge cuts.
    mid = ("0.00325+0.4*Max(0,Abs(x-0.57735*y-0.545*(0.810492-0.29642*y))"
           "-0.075*(0.810492-0.29642*y),0.255-y,y-0.84,"
           "0.027*(0.810492-0.29642*y)-z,z-0.06*(0.810492-0.29642*y))")
    # Upper inboard recovery, eta .16-.24 and x/c .55-.68. Include the
    # .60029 pressure tap and the strongest rises on F, X and TMR.
    inboard = ("0.002+0.4*Max(0,Abs(x-0.57735*y-0.615*(0.810492-0.29642*y))"
               "-0.065*(0.810492-0.29642*y),0.191408-y,y-0.287112,"
               "0.018*(0.810492-0.29642*y)-z,z-0.06*(0.810492-0.29642*y))")
    fields = {"inboard": inboard, "aft": aft, "trailing": trailing, "wake": wake, "outer": outer, "recovery": recovery,
              "cap": cap, "shock": shock, "ports": ports, "mid": mid, "tight": tight}
    expression = "Min(" + ",".join([front, rear, *(fields[z] for z in zones)]) + ")"
    if scale != 1.:
        expression = f"{scale}*({expression})"
    field.setString(sizing, "F", expression)
    combined = field.add("Min")
    field.setNumbers(combined, "FieldsList", [background, sizing])
    field.setAsBackgroundMesh(combined)
    return dict(expression=expression)


def limit_interface(points, tets, nodes, offset):
    """Shorten only stacks incident to a collapsing core tet, before extrusion."""
    def determinants(x):
        return np.linalg.det(x[tets[:, 1:]] - x[tets[:, 0, None]])

    original = determinants(points)
    if not np.isfinite(original).all() or np.any(original <= 0):
        raise ValueError("Invalid original core")
    trial = points.copy()
    scale = np.ones(len(nodes))
    for _ in range(9):
        trial[nodes] = points[nodes] + offset*scale[:, None]
        ratio = determinants(trial)/original
        if not np.isfinite(ratio).all():
            raise ValueError("Invalid interface displacement")
        bad = ratio < .05
        if not bad.any():
            return offset*scale[:, None], dict(shortened_stacks=int((scale < 1).sum()),
                                               minimum_scale=float(scale.min()),
                                               minimum_tet_ratio=float(ratio.min()))
        scale[np.isin(nodes, tets[bad])] *= .8
    raise ValueError("Cannot preserve the core at the prism interface")


def layer_mesh(core, target, *, deep=False):
    """Retain the STEP surface and displace the original tetrahedral interface."""
    core_hash = digest(core)
    if core_hash not in (CAD_CORE, REFINED_CORE, TIP_CORE, FINE_CORE, EDGES_CORE, *PHASE_CORES.values()):
        raise ValueError("Unexpected STEP core")
    heights = (np.cumsum(1.1e-6 * 1.39**np.arange(21)) if deep
               else np.cumsum(1.1e-6 * 1.55**np.arange(12)))
    adapt = core_hash in (PHASE_CORES["outer-recovery-trailing-wake-mid"],
                          PHASE_CORES["outer-cap-shock-ports-tight"])
    xyz, cells, markers, info = extrude_core(core, heights, .55 if deep else .15, adapt)
    info.update(validate_grid(xyz, cells, markers))
    write_grid(target, xyz, cells, markers)
    return dict(info, core_sha256=core_hash)


def extrude_core(core, heights, limit, adapt):
    """Build conforming wall layers on a checked tetrahedral STEP core."""
    x, blocks, markers = read_grid(core)
    wing = markers["WING"][5]
    nodes = np.unique(wing)
    root = np.intersect1d(nodes, markers["SYMMETRY"][5])
    edges = x[np.roll(wing, -1, axis=1)] - x[wing]
    length = np.linalg.norm(edges, axis=2)
    edges /= length[:, :, None]
    normals = np.cross(edges[:, 0], edges[:, 1])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    angle = np.arccos(np.clip(-(edges * np.roll(edges, 1, axis=1)).sum(2), -1, 1))
    direction = np.zeros_like(x)
    np.add.at(direction, wing, normals[:, None]*angle[:, :, None])
    direction[root, 1] = 0
    direction[nodes] /= np.linalg.norm(direction[nodes], axis=1)[:, None]
    if not ((direction[wing]*normals[:, None]).sum(2) > 0).all():
        raise ValueError("Invalid prism direction")
    links = np.sort(np.stack((wing, np.roll(wing, -1, axis=1)), axis=-1).reshape(-1, 2))
    unique, counts = np.unique(links, axis=0, return_counts=True)
    rim = unique[counts == 1]
    if (counts > 2).any() or not np.array_equal(np.unique(rim), root):
        raise ValueError("Expected a single root opening on the symmetry plane")
    # Limit displacement near the sharp trailing edge and the tip.
    spacing = np.full(len(x), np.inf)
    np.minimum.at(spacing, wing, np.minimum(length, np.roll(length, 1, axis=1)))
    offset = direction[nodes] * np.minimum(limit*spacing[nodes], heights[-1])[:, None]
    adjustment = {}
    if adapt:
        offset, adjustment = limit_interface(x, blocks[10], nodes, offset)
    points = [x]
    prisms, sides = [], []
    last = np.arange(len(x))
    for i, height in enumerate(heights):
        points.append(x[nodes] + offset * (height/heights[-1]))
        current = np.arange(len(x))
        current[nodes] = len(x) + i*len(nodes) + np.arange(len(nodes))
        prisms.append(np.c_[last[wing], current[wing]])
        sides.append(np.c_[last[rim], current[rim[:, ::-1]]])
        last = current
    cells = {10: last[blocks[10]], 13: np.vstack(prisms)}
    markers["SYMMETRY"] = {5: last[markers["SYMMETRY"][5]], 9: np.vstack(sides)}
    xyz = np.vstack(points)
    info = dict(**adjustment, layers=len(heights), wing_faces=len(wing),
                first_edge_m=[float(np.linalg.norm(offset, axis=1).min()*heights[0]/heights[-1]),
                              float(heights[0])])
    return xyz, cells, markers, info


def aft_scale(x, y, z):
    """Diagnostic wedge perturbation based on the repaired grid at 44% span."""
    from scipy.interpolate import PchipInterpolator
    from .m6_surface import SEMISPAN

    def fade(t):
        s = np.clip(t, 0., 1.)
        return 1 - s*s*(3 - 2*s)

    chord = np.maximum(.4, .810492 - .29642*y)
    xc = (x - .57735*y)/chord
    # Rounded STEP / repaired thickness ratios, blended into the unchanged forebody.
    ratio = PchipInterpolator([.65, .70, .80, .85, .90, .93, .95, .97, .98, .99, .995, 1.],
                              [1., .984, .977, .969, .954, .943, .933, .921, .916, .910, .909, .909])
    weight = (fade((y/SEMISPAN - .90)/.07) * fade((np.abs(z)/chord - .04)/.10)
              * fade((xc - 1.)/.32))
    return 1 + weight*(1/ratio(np.clip(xc, .65, 1.)) - 1)


def closure_grid(source, target):
    """Vary aft thickness at fixed connectivity. Never qualify this as the STEP solid."""
    from .su2_m6 import VARIANTS

    parent = VARIANTS["cad-outer-recovery-trailing-wake"][0]
    if digest(source) != parent:
        raise ValueError("Unexpected wedge study parent")
    points, cells, markers = read_grid(source)
    scale = aft_scale(*points.T)
    points[:, 2] *= scale
    info = validate_grid(points, cells, markers)
    write_grid(target, points, cells, markers)
    return dict(info, parent=parent, maximum_scale=float(scale.max()))


def shell_geometry(x, far, count, *, per_doubling=7):
    """Append similar half boxes, sharing the entire inner triangular interface."""
    center = np.array([.5733, 0., 0.])
    a, b, c = x[far].transpose(1, 0, 2)
    signed = np.einsum("ij,ij->i", np.cross(b-a, c-a), a-center)
    if np.any(signed == 0):
        raise ValueError("Farfield face is radial")
    triangles = far.copy()
    triangles[signed < 0] = triangles[signed < 0, ::-1]
    nodes, index = np.unique(triangles.ravel(), return_inverse=True)
    local = index.reshape(-1, 3)
    edges = np.stack((local, np.roll(local, -1, axis=1)), axis=2).reshape(-1, 2)
    _, first, uses = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
    rim = edges[first[uses == 1]]
    if not len(rim) or np.any(uses > 2) or np.max(abs(x[nodes[rim], 1])) > 1e-10:
        raise ValueError("Expected the half box to open only at symmetry")
    layers, prisms, sides = [x], [], []
    previous = nodes
    for j in range(count):
        # The first doubling is identical for all extensions of this interior.
        layers.append(center + 2**((j+1)/per_doubling) * (x[nodes]-center))
        current = len(x) + j*len(nodes) + np.arange(len(nodes))
        prisms.append(np.c_[previous[local], current[local]])
        sides.append(np.c_[previous[rim], current[rim[:, ::-1]]])
        previous = current
    return np.vstack(layers), np.vstack(prisms), np.vstack(sides), previous[local]


def expand_farfield(source, target, variant):
    if digest(source) != REFINED_GRID:
        raise ValueError("Unexpected farfield parent")
    points, cells, markers = read_grid(source)
    count = SHELLS[variant]
    xyz, prisms, symmetry, exterior = shell_geometry(points, markers["FARFIELD"][5], count)
    cells[13] = np.vstack([cells[13], prisms])
    markers["SYMMETRY"][9] = np.vstack([markers["SYMMETRY"][9], symmetry])
    markers["FARFIELD"][5] = exterior
    info = validate_grid(xyz, cells, markers)
    write_grid(target, xyz, cells, markers)
    return dict(info, parent_sha256=REFINED_GRID, shells=count, added_prisms=len(prisms),
                minimum_m=xyz.min(axis=0).tolist(), maximum_m=xyz.max(axis=0).tolist())


def _columns(cells):
    """Follow opposite faces, preserving the selected diagonal through each block."""
    from collections import defaultdict
    incident = defaultdict(set)
    for idx, row in enumerate(cells):
        if row[0] >= 0:
            for node in row:
                incident[node].add(idx)
    opposite = {frozenset(f): mask for f, mask in zip(FACES[12][0], (4,4,3,1,3,1))}

    def follow(idx, face):
        while True:
            slots = np.array([list(cells[idx]).index(n) for n in face])
            other = cells[idx, slots ^ opposite[frozenset(slots)]]
            yield idx, [*face, *other]
            neighbor = set.intersection(*(incident[n] for n in other)) - {idx}
            if not neighbor:
                return
            idx, = neighbor
            face = other
    return follow


def _wedges(x, rows):
    out = []
    for tri in ([0,1,2], [0,2,3]):
        g = rows[:, np.r_[tri, np.array(tri)+4]]
        if np.linalg.det(x[g[0,1:4]] - x[g[0,0]]) < 0:
            g = g[:, [0,2,1,3,5,4]]
        out.append(g)
    return np.vstack(out)


def _boundary(cells, original):
    """Recover marker faces from existing node memberships after local surgery."""
    markers = {name: {} for name in original}
    for tag, width in ((5,3), (9,4)):
        faces = np.vstack([rows[:, group].reshape(-1, width) for kind, rows in cells.items()
                           for group in FACES[kind] if len(group[0]) == width])
        _, index, counts = np.unique(np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True)
        skin = faces[index[counts == 1]]
        assigned = np.zeros(len(skin), int)
        for name, old in original.items():
            take = np.isin(skin, old[9]).all(axis=1)
            if take.any():
                markers[name][tag] = skin[take]
            assigned += take
        if not (assigned == 1).all():
            raise ValueError("Ambiguous boundary assignment")
    return markers


def repair_tip(source, target):
    """Retopologize the two collapsed seams on the exact wall-wake grid."""
    if digest(source) != WALL_GRID:
        raise ValueError("Unexpected wall grid")
    xyz, blocks, old = read_grid(source)
    cells = blocks[12]
    # The leading seam has two hexes sharing two faces in each of 29 rows.
    # Remove their common fold, keeping the four outer edges at each end.
    pairs = ([(i, i+15) for i in range(134299, 134304)]
             + [(135598,135604), (135599,135605)]
             + [(i, i+3) for i in range(136135, 142688, 312)])
    for i, j in pairs:
        u, v = cells[i], cells[j]
        if len(np.intersect1d(u, v)) != 6:
            raise ValueError("Expected two shared seam faces")
        cells[i] = [u[3], v[3], u[4], u[0], u[2], v[2], u[5], u[1]]
        cells[j] = -1
    # Open the trailing-edge transition by moving a single interior node 0.15 um.
    if any(143330 in group[9] for group in old.values()):
        raise ValueError("Cannot move a boundary node")
    xyz[143330, 0] += 1.5e-7
    follow = _columns(cells)
    tracks = [list(follow(i, [45036, 95284, side, 143330]))
              for i, side in [(39565,144030), (135299,145416), (39555,144030), (135309,145416)]]
    if [len(t) for t in tracks] != [121,121,12,12]:
        raise ValueError("Unexpected tip column lengths")
    # The two chordwise cuts meet the radial cut at one brick. Six tetrahedra
    # use the same body diagonal and match every incident triangular face.
    joint = cells[134299].copy()
    ring = [0,1,5,6,7,3,0]
    tets = joint[[[2,4,a,b] for a,b in zip(ring, ring[1:])]]
    prisms = [_wedges(xyz, cells[[i for i, _ in pairs[1:]]])]
    cells[[i for i, _ in pairs]] = -1
    for track in tracks:
        prisms.append(_wedges(xyz, np.array([row for idx, row in track if idx != 134299])))
        cells[[i for i, _ in track]] = -1
    blocks = {10: tets, 12: cells[cells[:,0] >= 0], 13: np.vstack(prisms)}
    markers = _boundary(blocks, old)
    used = np.unique(np.concatenate([v.ravel() for v in blocks.values()]))
    missing = np.setdiff1d(np.unique(old["WING"][9]), used)
    if missing.tolist() != [45008]:
        raise ValueError("Unexpected change to the tip skin")
    renumber = np.full(len(xyz), -1, dtype=int)
    renumber[used] = np.arange(len(used))
    blocks = {kind: renumber[rows] for kind, rows in blocks.items()}
    markers = {k: {t: renumber[f] for t, f in group.items()} for k, group in markers.items()}
    info = validate_grid(xyz[used], blocks, markers)
    write_grid(target, xyz[used], blocks, markers)
    return dict(info, removed_wing_node=45008,
                wing={str(k):len(v) for k,v in markers["WING"].items()})
