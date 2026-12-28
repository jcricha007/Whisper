"""Measure connected prism and hexahedron columns on selected SU2 walls."""
from array import array
import hashlib

import numpy as np

from .cfd_layer_sizing import MAX_LAYERS, NODE, correction_factor, wall_stats


def _area(xyz):
    a, b, c = xyz.transpose(1, 0, 2)
    vector = np.cross(b-a, c-a)
    magnitude = np.linalg.norm(vector, axis=1)
    if not np.all(np.isfinite(magnitude) & (magnitude > 0)):
        raise ValueError("Degenerate wall face. Repair the mesh before measuring coverage.")
    return .5*magnitude, vector/magnitude[:, None]


# Opposed faces in matching corner order, for each possible hex entry.
HEX_ENDS = ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (3, 2, 6, 7),
            (0, 3, 7, 4), (1, 2, 6, 5))


def _quad_area(xyz):
    """Four triangles around the face centre. Reject folded or crossed loops."""
    side = np.roll(xyz, -1, axis=1)-xyz
    cross = np.cross(side, np.roll(side, -1, axis=1))
    radial = xyz-xyz.mean(axis=1, keepdims=True)
    fan = np.cross(radial, np.roll(radial, -1, axis=1))
    vector = fan.sum(axis=1)
    area = .5*np.linalg.norm(fan, axis=2).sum(axis=1)
    if not np.all(np.isfinite(area) & (area > 0) &
                  (np.einsum("ijk,ik->ij", cross, vector) > 0).all(axis=1)):
        raise ValueError("Collapsed, concave or folded wall quadrilateral.")
    return area, vector/np.linalg.norm(vector, axis=1)[:, None]


def _links(ends, faces, checkpoint):
    """Join faces by vertex set. Quads must also have the same diagonals."""
    keys = np.concatenate((ends, faces))
    if faces.shape[1] == 4:
        opposite = np.take_along_axis(keys, ((keys.argmin(axis=1)+2)%4)[:, None], axis=1).ravel()
    keys.sort(axis=1)
    if np.any(keys[:, :-1] == keys[:, 1:]):
        raise ValueError("Repeated vertex in a layer face.")
    order = np.lexsort(keys.T)
    keys = keys[order]
    checkpoint()
    paired = (keys[1:] == keys[:-1]).all(axis=1)
    if np.any(paired[1:] & paired[:-1]):
        raise ValueError("Ambiguous layer connection or duplicate wall face.")
    a, b = order[:-1][paired], order[1:][paired]
    if np.any((a >= len(ends)) & (b >= len(ends))):
        raise ValueError("Duplicate wall face.")
    if faces.shape[1] == 4 and not np.array_equal(opposite[a], opposite[b]):
        raise ValueError("Inconsistent quadrilateral face winding.")
    links = np.full(len(order), -1, dtype=np.intp)
    links[a], links[b] = b, a
    return links


def _trace(points, faces, ends, normal, checkpoint, limit=None, visit=None):
    if not len(faces):
        return np.zeros(0, dtype=np.int32), np.zeros(0), np.zeros(0), np.zeros(0)
    links = _links(ends, faces, checkpoint)
    current = links[len(ends):]
    active = np.flatnonzero(current >= 0)
    entry = current[active]
    stride = 2 if faces.shape[1] == 3 else 6
    used = np.zeros(len(ends)//stride, dtype=bool)
    depth = np.zeros(len(faces), dtype=np.int32)
    first, last, total, sign, growth = np.zeros((5, len(depth)))
    level = 0
    while len(active):
        checkpoint()
        cells = entry // stride
        if (np.any(entry >= len(ends)) or used[cells].any() or len(np.unique(cells)) != len(cells)):
            raise ValueError("Layer stacks overlap or cycle. Check wall selection and connectivity.")
        used[cells] = True
        # Opposite faces are paired in matching vertex order.
        opposite = entry ^ 1
        step = points[ends[opposite]] - points[ends[entry]]
        projection = np.einsum("ijk,ik->ij", step, normal[active])
        if level == 0:
            sign[active] = np.sign(projection.mean(axis=1))
        projection *= sign[active, None]
        if not np.all(np.isfinite(projection) & (projection > 0)):
            raise ValueError("Nonpositive cell advance along the wall normal. Inspect folded layers.")
        height = projection.mean(axis=1)
        if level:
            growth[active] = np.maximum(growth[active], height / last[active])
        else:
            first[active] = height
        last[active] = height
        total[active] += height
        level += 1
        depth[active] = level
        if visit is not None:
            visit(level, ends[entry], ends[opposite])
        if level == limit:
            break
        following = links[opposite]
        keep = following >= 0
        active, entry = active[keep], following[keep]
    return depth, first, total, growth


def _range(values, areas):
    if not len(values):
        return None
    return dict(min=float(values.min()), mean=float(np.average(values, weights=areas)), max=float(values.max()))


def _solved(table, points, faces):
    """Require the full unique nodal wall, allowing only exact precision round trips."""
    stats, _ = wall_stats(table)
    columns = [table.column(k, "Coordinate"+k, "Coord"+k) for k in "xyz"]
    message = "Need one unique x, y, z and y+ sample per selected wall vertex in mesh units."
    if None in columns:
        raise ValueError(message)
    xyz = np.column_stack([table.numeric[c] for c in columns])
    vertices = np.unique(faces)
    if xyz.shape != (len(vertices), 3) or len(vertices) != stats.count or not np.isfinite(xyz).all():
        raise ValueError(message)
    rows = np.lexsort(xyz.T)
    target = xyz[rows]
    if np.any((target[1:] == target[:-1]).all(axis=1)):
        raise ValueError("Duplicate wall coordinates. " + message)
    for precision in ("float64", "float32"):
        coords = points[vertices].astype(precision)
        order = np.lexsort(coords.T)
        if np.array_equal(coords[order], target):
            values = np.full(len(points), np.nan)
            values[vertices[order]] = np.asarray(table.numeric[table.y_plus])[rows]
            signature = hashlib.sha256(target.astype("<f8").tobytes())
            signature.update(values[vertices[order]].astype("<f8").tobytes())
            return values, dict(source=table.path.name, match=precision, vertices=len(vertices),
                                samples_sha256=signature.hexdigest(),
                                minimum=stats.minimum, peak=stats.maximum)
    raise ValueError("Wall coordinates differ from the mesh. " + message)


class WallGeometry:
    """Optional streaming sink for the validated SU2 reader. No volume dictionaries."""

    def __init__(self, walls, requested, unit, plan):
        if isinstance(walls, str) or len(set(walls)) != len(walls):
            raise ValueError("Select each wall marker once.")
        if plan is not None:
            if plan.method != NODE or requested not in (None, plan.count):
                raise ValueError("Use the SU2 node plan and its layer count for this mesh.")
            requested = plan.count
        if type(requested) is not int or not 1 <= requested <= MAX_LAYERS:
            raise ValueError(f"Enter a requested depth of 1 to {MAX_LAYERS} layers.")
        if unit not in ("m", "mm"):
            raise ValueError("Choose metres or millimetres for mesh coordinates.")
        self.unit, self.plan, self.requested = unit, plan, requested
        self.xyz, self.prisms, self.hexes = array("d"), array("I"), array("I")
        self.walls = {name: {5: array("I"), 9: array("I")} for name in walls}

    def point(self, xyz):
        self.xyz.extend(xyz)

    def element(self, kind, indices, marker):
        if kind == 13:
            self.prisms.extend(indices)
        elif kind == 12:
            self.hexes.extend(indices)
        elif marker in self.walls:
            self.walls[marker][kind].extend(indices)

    def measure(self, topology, table, checkpoint, *, visit=None):
        unknown = self.walls.keys() - topology["markers"].keys()
        if unknown:
            raise ValueError("Unknown wall marker(s) " + ", ".join(sorted(unknown)))
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            try:
                return self._measure(table, checkpoint, visit)
            except FloatingPointError as exc:
                raise ValueError("Wall geometry outside the numerical range. Check units and quality.") from exc

    def _measure(self, table, checkpoint, visit=None):
        points = np.frombuffer(self.xyz, dtype=np.float64).reshape(-1, 3)
        ends = np.frombuffer(self.prisms, dtype=np.uint32).reshape(-1, 3)

        def faces(kind, width):
            return np.concatenate([np.frombuffer(w[kind], dtype=np.uint32).reshape(-1, width)
                                   for w in self.walls.values()])

        triangles, quads = faces(5, 3), faces(9, 4)
        tri_area, normal = _area(points[triangles])
        quad_area, qnormal = _quad_area(points[quads])
        wedge = _trace(points, triangles, ends, normal, checkpoint, visit=visit)
        hexes = np.frombuffer(self.hexes, dtype=np.uint32).reshape(-1, 8)
        # A structured hex block can span the entire flow domain. Measure
        # only the requested prefix, never claim to infer its physical edge.
        pairs = hexes[:, HEX_ENDS].reshape(-1, 4) if len(quads) else np.empty((0, 4), dtype=np.uint32)
        box = _trace(points, quads, pairs, qnormal, checkpoint, self.requested, visit)
        mm = 1000 if self.unit == "m" else 1
        plan = self.plan
        output = dict(unit=self.unit, requested_layers=self.requested, markers={})
        checks = {}
        if plan:
            output["plan"] = dict(first_mm=plan.first_mm, total_mm=plan.total_mm,
                                  growth=plan.growth, target_y_plus=plan.target)
        solved = None
        if table is not None:
            if not plan:
                raise ValueError("Choose a SU2 target y+ plan for a solved area comparison.")
            try:
                ids = np.concatenate((triangles.ravel(), quads.ravel()))
                solved, output["solved"] = _solved(table, points, ids)
            except ValueError as exc:
                checks["y_plus"] = dict(gate="y_plus", title="Solved wall y+", status="not_assessed",
                                        action=str(exc))

        i = j = 0
        for name, wall in self.walls.items():
            checkpoint()
            t = slice(i, i+len(wall[5])//3)
            q = slice(j, j+len(wall[9])//4)
            i, j = t.stop, q.stop
            area = np.r_[tri_area[t], quad_area[q]]
            # All area, including unsupported faces, stays in the denominator.
            area_sum = area.sum()
            weights = area / area_sum
            n = len(triangles[t])
            levels, first, total, growth = [np.r_[a[t], b[q]] for a, b in zip(wedge, box, strict=True)]
            first *= mm
            total *= mm
            unsupported = np.arange(len(area)) >= n
            unsupported &= levels == 0
            missing = (levels == 0) & ~unsupported
            covered = levels > 0
            short = covered & (levels < self.requested)

            def fraction(mask):
                return float(area[mask].sum() / area_sum)

            result = dict(faces=len(area), area_m2=float(area_sum*(mm/1000)**2),
                          hex_faces=int(covered[n:].sum()), hex_area=float(weights[n:][covered[n:]].sum()),
                          unsupported_quads=int(unsupported.sum()), unsupported_area=fraction(unsupported),
                          missing_faces=int(missing.sum()), missing_area=fraction(missing),
                          short_faces=int(short.sum()), short_area=fraction(short),
                          covered_faces=int(covered.sum()), covered_area=fraction(covered),
                          requested_faces=int((levels >= self.requested).sum()),
                          requested_area=fraction(levels >= self.requested),
                          first_mm=_range(first[covered], area[covered]),
                          total_mm=_range(total[covered], area[covered]),
                          max_growth=float(growth.max()) if np.any(levels > 1) else None,
                          depth=[dict(layers=int(k), faces=int(((levels == k) & ~unsupported).sum()),
                                      area=fraction((levels == k) & ~unsupported))
                                 for k in np.unique(levels[~unsupported])])
            if np.any(short | missing):
                worst = np.argmax(np.where(short | missing, area, -1))
                face = triangles[t][worst] if worst < n else quads[q][worst-n]
                result["example_gap"] = dict(xyz=points[face].mean(axis=0).tolist(),
                                             layers=int(levels[worst]))
            if plan:
                result.update(above_first_area=fraction(first > plan.first_mm*(1+1e-6)),
                              below_total_area=fraction(covered & (total < plan.total_mm*(1-1e-6))),
                              above_growth_area=fraction(growth > plan.growth*(1+1e-6)))
            if solved is not None:
                maxima = np.r_[solved[triangles[t]].max(axis=1), solved[quads[q]].max(axis=1)]
                result.update(y_plus_area=float(area[maxima <= plan.target].sum()/area_sum),
                              peak_y_plus=float(maxima.max()))
            output["markers"][name] = result

        checks["wall_layers"] = _advice(output)
        if solved is not None:
            peak = output["solved"]["peak"]
            status = "passed" if 0 < peak <= plan.target else "warning"
            action = "Confirm this wall and flow match the solve. Recheck convergence and local peaks."
            if peak > plan.target:
                scale = correction_factor(plan, output["solved"]["minimum"], peak)
                action += f" At fixed shear try {scale:.4g} × local first height at the peak, then solve again."
            if peak == 0:
                action = "All y+ values are zero. Verify the viscous solution before sizing."
            checks["y_plus"] = dict(gate="y_plus", title="Wall vertices at target y+", status=status, action=action)
        return output, checks


def _advice(output):
    rows = output["markers"].values()
    actions = []
    if any(r["unsupported_quads"] for r in rows):
        actions.append("Some quadrilaterals have no hexahedral column. Check the unassessed area separately.")
    if any(r["missing_faces"] for r in rows):
        actions.append("Check the wall assignment and enable prism extrusion on missing faces.")
    if any(r["short_faces"] for r in rows):
        actions.append("Inspect early termination at gaps or sharp corners. Refine locally and check clearance.")
    if any(r.get("above_first_area") for r in rows):
        actions.append("Reduce excessive first spacing locally and verify solved y+.")
    if any(r.get("above_growth_area") for r in rows):
        actions.append("Smooth layer transitions where growth exceeds the plan.")
    if any(r.get("below_total_area") for r in rows):
        actions.append("Check compressed stacks. Add layers only where clearance and quality allow.")
    status = "warning" if actions else "passed"
    if any(r["unsupported_quads"] for r in rows):
        status = "not_assessed"
    return dict(gate="wall_layers", title="Layer coverage and sizing", status=status,
                action=" ".join(actions) or "Requested depth reached. Check signed cell quality and solved y+.")
