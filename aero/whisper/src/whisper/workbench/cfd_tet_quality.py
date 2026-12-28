"""Read-only tetrahedron screening on the actual SU2 coordinates."""
import math


MAX_POINTS = 4_000_000  # At most 96 MB of coordinate storage per preflight.
BATCH = 8192


def point_buffer(count):
    if not 0 < count <= MAX_POINTS:
        return None
    try:
        import numpy as np
    except ImportError:
        return None
    return np.empty((count, 3), dtype=float)


def _signed_quality(points, indices):
    """Signed inverse condition number relative to an equilateral tetrahedron."""
    import numpy as np
    ids = np.asarray(indices, dtype=np.int64)
    if ids.min() < 0 or ids.max() >= len(points):
        raise ValueError("Tetrahedron references a nonexistent mesh point")
    a, b, c, d = points[ids].transpose(1, 0, 2)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        # J maps a regular unit tetrahedron onto this cell. Normalize its
        # columns together to avoid squaring dimensional volumes.
        u, v, w = b-a, c-a, d-a
        scale = np.maximum.reduce([abs(x).max(axis=1) for x in (u, v, w)])
        scale[scale == 0] = 1
        u, v, w = (x / scale[:, None] for x in (u, v, w))
        v, w = (2*v-u)/math.sqrt(3), (3*w-v-u)/math.sqrt(6)
        r, s, t = np.cross(v, w), np.cross(w, u), np.cross(u, v)
        denom = np.sqrt((u*u+v*v+w*w).sum(axis=1) * (r*r+s*s+t*t).sum(axis=1))
        return np.divide(3*(u*r).sum(axis=1), denom, out=np.zeros_like(denom), where=denom > 0)


def screen(points, rows, count, threshold, checkpoint):
    """Use all linear tetrahedra. Cell numbers in the report are 1-based rows."""
    if not 0 <= threshold <= 1:
        raise ValueError("Tetrahedron warning level must be between zero and one")
    cells = below = invalid = 0
    worst, minimum = None, math.inf
    for start in range(0, count, BATCH):
        checkpoint()
        ids, numbers = [], []
        for i in range(start, min(count, start+BATCH)):
            row = next(rows).split()
            if int(row[0]) == 10:
                if len(row) not in (5, 6):
                    raise ValueError("Incomplete tetrahedron connectivity")
                ids.append(tuple(map(int, row[1:5])))
                numbers.append(i+1)
        if not ids:
            continue
        cells += len(ids)
        if points is None:
            continue
        scores = _signed_quality(points, ids)
        below += int((scores < threshold).sum())
        invalid += int((scores <= 0).sum())
        index = int(scores.argmin())
        if scores[index] < minimum:
            worst, minimum = numbers[index], float(scores[index])
    if not cells:
        return None, ""
    if points is None:
        return None, (f"Tetrahedral quality unavailable for {cells:,} cells. "
                      f"Screening requires NumPy and at most {MAX_POINTS:,} mesh points.")
    report = dict(metric="minSICN", cells=cells, minimum=minimum, worst_cell_row=worst,
                  warning_threshold=threshold, below_warning=below, nonpositive=invalid)
    warning = ""
    if below or invalid:
        action = (f"{invalid:,} nonpositive. Repair the mesh before solving." if invalid
                  else "Inspect the worst cell and refine or remesh before relying on loads.")
        warning = (f"Mesh quality warning. {below:,} of {cells:,} tetrahedra below {threshold:g}. "
                   f"Minimum minSICN {minimum:.5g} at cell row {worst:,}. {action}")
    return report, warning
