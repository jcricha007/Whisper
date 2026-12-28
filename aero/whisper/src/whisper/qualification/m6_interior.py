"""Isolate tetrahedral resolution at the inboard recovery or the tip shock."""
import numpy as np

from .capture import digest
from .m6_fixed import LAYERS, TIP, VARIANT as CONTROL, check_fixed
from .m6_mixed import read_grid, validate_grid, write_grid
from .m6_shock import PAIRS, longest_first
from .m6_surface import SEMISPAN, prism_stacks

VARIANT = "cad-series-interior"
FINER = "cad-series-interior2"
TIP_CORE = "cad-series-tip-core"
TIP_FINER = "cad-series-tip-core2"


def distance(xyz, *, tip=False):
    """Signed box offset in metres, aligned with the corresponding surface patch."""
    x, y, z = xyz.T
    chord = .810492 - .29642*y
    if tip:
        return np.maximum.reduce([np.abs(x-.57735*y-.1825*chord)-.0525*chord,
                                  .970*SEMISPAN-y, y-.9965*SEMISPAN,
                                  .018*chord-z, z-.065*chord])
    return np.maximum.reduce([np.abs(x-.57735*y-.615*chord)-.065*chord,
                              .16*SEMISPAN-y, y-.24*SEMISPAN,
                              .018*chord-z, z-.060*chord])


def metrics(points, tets, *, tip=False):
    region = tets[distance(points[tets].mean(axis=1), tip=tip) <= 0]
    if not len(region):
        raise ValueError("Empty recovery region")
    edges = np.unique(np.sort(region[:, PAIRS].reshape(-1, 2)), axis=0)
    length = np.linalg.norm(points[edges[:, 0]]-points[edges[:, 1]], axis=1)
    median, p95 = np.quantile(length*1000, [.5, .95])
    return dict(cells=len(region), edges=len(edges), median_mm=float(median), p95_mm=float(p95))


def pressure_change(control, refined, delta_pitch, *, tip=False):
    """Partition the change on identical nodal dual areas without interpolation."""
    from .m6_drag import COS, SIN
    from .m6_surface import dual_normals

    xyz, faces, cp, area, drag = control
    points, triangles, values, other, trial_drag = refined
    if (not np.array_equal(xyz, points) or not np.array_equal(faces, triangles)
            or not area > 0 or area != other or cp.shape != values.shape or cp.shape != (len(xyz),)):
        raise ValueError("Expected identical surfaces, ordering and references")
    force = -dual_normals(xyz, faces)*(values-cp)[:, None]/area
    cd = force[:, 0]*COS + force[:, 2]*SIN
    pitch = np.cross(xyz-[.25, 0, 0], force)[:, 1]/.64607
    if not np.allclose([cd.sum(), pitch.sum()], [trial_drag-drag, delta_pitch], atol=1e-10, rtol=0):
        raise ValueError("Pressure loads do not close")
    x, y, z = xyz.T
    chord = (x-.57735*y)/(.810492-.29642*y)
    if tip:
        outer = y > .96*SEMISPAN
        patch = ((y >= .970*SEMISPAN) & (y <= .9965*SEMISPAN) & (z > 0)
                 & (chord >= .13) & (chord <= .235))
        regions = (("target", patch), ("other_tip", outer & ~patch), ("inboard", ~outer))
    else:
        inboard = y < .3*SEMISPAN
        patch = ((y >= .16*SEMISPAN) & (y <= .24*SEMISPAN) & (z > 0)
                 & (chord >= .55) & (chord <= .68))
        regions = (("target", patch), ("other_inboard", inboard & ~patch), ("outer", ~inboard))
    for region, mask in regions:
        yield dict(region=region, nodes=int(mask.sum()), peak_abs_cp=float(np.max(np.abs(values[mask]-cp[mask]))),
                   pressure_counts=float(cd[mask].sum()*1e4), pressure_cmy=float(pitch[mask].sum()))


def refine(points, cells, markers, *, threshold=.002, tip=False):
    protected = np.zeros(len(points), dtype=bool)
    protected[cells[13]] = True
    for group in markers.values():
        for faces in group.values():
            protected[faces] = True
    tets = cells[10]
    if tip:
        # Do not split even a remote edge of a tet crossing the protected plane.
        protected[tets[(points[:, 1] <= .96*SEMISPAN)[tets].any(axis=1)]] = True
    edges = np.unique(np.sort(tets[:, PAIRS].reshape(-1, 2)), axis=0)
    # At least one endpoint must be a free interior vertex. This also
    # protects the complete prism/tet interface and all farfield shells.
    edges = edges[~protected[edges].all(axis=1)]
    a, b = points[edges[:, 0]], points[edges[:, 1]]
    length = np.linalg.norm(a-b, axis=1)
    mid = .5*(a+b)
    offset = distance(mid, tip=tip)
    transition = .004 if tip else .008
    selected = np.flatnonzero((offset <= transition) & (length > threshold+.4*np.maximum(0, offset)))
    order = selected[np.argsort(-length[selected], kind="stable")]
    children = longest_first(tets, edges[order], len(points))
    return np.vstack((points, mid[order])), {**cells, 10: children}, markers


def check_interior(parent, child, *, tip=False):
    """Compare serialized grids, including every surface and prism index."""
    old, before, original = parent
    points, after, markers = child
    info = check_fixed(parent, child, tip=tip)
    if (original.keys() != markers.keys() or
            original["WING"].keys() != markers["WING"].keys() or
            not np.array_equal(original["WING"][5], markers["WING"][5])):
        raise ValueError("Wing boundary changed")
    if set(before) != {10, 13} or before.keys() != after.keys() or not np.array_equal(
            before[13], after[13]):
        raise ValueError("Prism connectivity changed")
    if np.any(distance(points[len(old):], tip=tip) > (.004 if tip else .008)):
        raise ValueError("New node beyond transition")
    baseline = metrics(old, before[10], tip=tip)
    refined = metrics(points, after[10], tip=tip)
    if (refined["cells"] <= baseline["cells"] or refined["median_mm"] >= baseline["median_mm"]
            or refined["p95_mm"] >= baseline["p95_mm"]):
        raise ValueError("Insufficient interior refinement")
    return dict(**info, before=baseline, after=refined, unchanged_prisms=len(before[13]))


def interior_grid(source, target, variant=VARIANT):
    from .su2_m6 import VARIANTS
    if variant not in (VARIANT, FINER, TIP_CORE, TIP_FINER):
        raise ValueError("Unknown volume refinement")
    nested = variant in (FINER, TIP_FINER)
    tip = variant in (TIP_CORE, TIP_FINER)
    pin = VARIANTS[{VARIANT: CONTROL, FINER: VARIANT, TIP_CORE: TIP, TIP_FINER: TIP_CORE}[variant]][0]
    if digest(source) != pin:
        raise ValueError("Expected pinned fixed-surface control")
    parent = read_grid(source)
    threshold = {VARIANT: .002, FINER: .0015, TIP_CORE: .00125, TIP_FINER: .001}[variant]
    write_grid(target, *refine(*parent, threshold=threshold, tip=tip))
    result = read_grid(target)
    info = check_interior(parent, result, tip=tip)
    points, cells, markers = result
    wing = markers["WING"][5]
    stacks = prism_stacks(points, wing, cells[13][:LAYERS*len(wing)])
    if nested or tip:
        info.update(threshold_mm=threshold*1000, pass_number=2 if nested else 1)
    if tip:
        info.update(transition_mm=4)
    return dict(**validate_grid(*result), **info, variant=variant, parent=pin,
                sha256=digest(target), layers=LAYERS, stacks=stacks,
                wing_nodes=len(np.unique(wing)), wing_faces=len(wing))
