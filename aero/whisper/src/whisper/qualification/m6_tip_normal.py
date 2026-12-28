"""Isolate prism spacing under the M6 tip shock, retaining the entire core."""
import numpy as np

from .capture import digest
from .m6_family import heights
from .m6_fixed import LAYERS
from .m6_interior import TIP_CORE
from .m6_mixed import read_grid, validate_grid, write_grid
from .m6_surface import SEMISPAN, prism_stacks

TIP_NORMAL = "cad-series-tip-normal"


def weight(xyz):
    x, y, z = xyz.T
    xc = (x - .57735*y)/(.810492 - .29642*y)
    eta = y / SEMISPAN
    w = np.clip(np.minimum.reduce([(eta-.965)/.005, (1.-eta)/.0035,
                                  (xc-.12)/.01, (.245-xc)/.01]), 0., 1.)
    return np.where(z > 0, w*w*(3-2*w), 0.)


def wall_response(control, trial):
    """Compare like-for-like wall vertices in the full patch and the taper."""
    xyz, cp, yplus, cf = control
    points, value, y, shear = trial
    n = len(xyz)
    if (not np.array_equal(xyz, points) or len(np.unique(xyz, axis=0)) != n
            or any(a.shape != (n,) for a in (cp, yplus, value, y))
            or any(a.shape != (n, 3) for a in (xyz, cf, shear))
            or not all(np.isfinite(a).all() for a in (*control, *trial))):
        raise ValueError("Expected identical, finite and ordered wall samples")
    weights = weight(xyz)
    full = weights >= 1-1e-12
    for region, mask in (("target", full), ("taper", (weights > 0) & ~full)):
        if not mask.any() or np.any(yplus[mask] <= 0) or np.any(y[mask] <= 0):
            raise ValueError("Need positive y+ throughout the tip patch")
        ratio = y[mask]/yplus[mask]
        delta = np.linalg.norm(shear[mask]-cf[mask], axis=1)
        yield dict(region=region, nodes=int(mask.sum()),
                   peak_abs_cp=float(abs(value[mask]-cp[mask]).max()),
                   median_y_plus=float(np.median(y[mask])), peak_y_plus=float(y[mask].max()),
                   p05_ratio=float(np.quantile(ratio,.05)), median_ratio=float(np.median(ratio)),
                   p95_ratio=float(np.quantile(ratio,.95)),
                   median_cf=float(np.median(np.linalg.norm(shear[mask], axis=1))),
                   median_delta_cf_vector=float(np.median(delta)), max_delta_cf_vector=float(delta.max()))


def redistribute(parent):
    original, cells, markers = parent
    wing = markers["WING"][5]
    wall = cells[13][:LAYERS*len(wing)].reshape(LAYERS, len(wing), 6)
    if (not np.array_equal(wing, wall[0, :, :3])
            or not np.array_equal(wall[1:, :, :3], wall[:-1, :, 3:])):
        raise ValueError("Expected ordered continuous wall columns")
    ids, first, index = np.unique(wing.ravel(), return_index=True, return_inverse=True)
    weights = weight(original[ids])
    active = weights > 0
    full = weights >= 1-1e-12
    if not full.any():
        raise ValueError("No complete shock patch")
    base = original[ids[active]]
    ratios = heights(LAYERS, .425) / heights(LAYERS, .60)
    moved = original.copy()
    mask = np.zeros(len(original), dtype=bool)
    for layer, ratio in zip(wall[:-1], ratios[:-1], strict=True):
        upper = layer[:, 3:].ravel()
        if not np.array_equal(upper, upper[first][index]):
            raise ValueError("Branched column")
        nodes = upper[first][active]
        if mask[nodes].any() or len(np.unique(nodes)) != len(nodes):
            raise ValueError("Overlapping columns")
        mask[nodes] = True
        moved[nodes] += (weights[active]*(ratio-1))[:, None]*(original[nodes]-base)
    fixed = [cells[10], cells[13][len(wing)*LAYERS:], wall[-1, :, 3:],
             *(b for group in markers.values() for b in group.values())]
    if any(mask[block].any() for block in fixed) or np.any(original[mask, 1] <= .96*SEMISPAN):
        raise ValueError("Changed boundary, core or inboard region")
    at_one = wall[0, :, 3:].ravel()[first][full]
    origin = original[ids[full]]
    def first_um(points):
        return np.linalg.norm(points[at_one]-origin, axis=1)*1e6
    old, new = first_um(original), first_um(moved)
    if not np.allclose(new, old*(.425/.60), atol=1e-8, rtol=1e-8):
        raise ValueError("First spacing change failed")
    # At the tip a nonzero taper weight can be too small to change a
    # single stored coordinate. Count only the columns that actually moved.
    changed = np.any(moved != original, axis=1)
    columns = changed[wall[0, :, 3:].ravel()[first]]
    if not columns[full].all() or any(not np.array_equal(
            changed[layer[:, 3:].ravel()[first]], columns) for layer in wall[:-1]):
        raise ValueError("Unexpected partial correction within a column")
    return moved, dict(moved_nodes=int(changed.sum()), full_columns=int(full.sum()),
                       transition_columns=int(columns.sum()-full.sum()),
                       unchanged_taper_columns=int(active.sum()-columns.sum()),
                       median_edge_um_before=float(np.median(old)), median_edge_um_after=float(np.median(new)),
                       first_ratio=.425/.60, minimum_changed_eta=float(original[changed, 1].min()/SEMISPAN))


def check_normal(parent, child):
    expected, evidence = redistribute(parent)
    points, cells, markers = child
    def same(a, b):
        return a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)
    if (not np.array_equal(expected, points) or not same(parent[1], cells)
            or parent[2].keys() != markers.keys() or not all(same(parent[2][k], markers[k]) for k in markers)):
        raise ValueError("Unexpected change outside prescribed prism spacing")
    return evidence


def normal_grid(source, target):
    from .su2_m6 import VARIANTS

    pin = VARIANTS[TIP_CORE][0]
    if digest(source) != pin:
        raise ValueError("Expected pinned first volume trial")
    parent = read_grid(source)
    points, _ = redistribute(parent)
    write_grid(target, points, *parent[1:])
    child = read_grid(target)
    info = check_normal(parent, child)
    points, cells, markers = child
    wing = markers["WING"][5]
    stacks = prism_stacks(points, wing, cells[13][:LAYERS*len(wing)])
    return dict(**validate_grid(*child), **info, variant=TIP_NORMAL, parent=pin,
                sha256=digest(target), layers=LAYERS, stacks=stacks,
                wing_nodes=len(np.unique(wing)), wing_faces=len(wing))
