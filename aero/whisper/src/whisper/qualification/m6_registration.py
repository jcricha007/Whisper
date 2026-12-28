"""M6 tap registration and paired pressure fields. No qualification decisions here."""
import numpy as np

from .capture import digest
from .m6_drag import CHORD_LIMITS, COS, SIN
from .m6_surface import SEMISPAN, SPAN_LIMITS
from .su2_m6 import PINS, ROOT_CHORD, TAPS

TABLES = {
    "case_2565.dat": "6345287f200034492fe258bfa3748920e6b76661727b2eb22f74f1458747f95e",
    "ONERAb114.tec": "1e99e2ba5b70c2988c3a12b3daeaf1d31ebeed5a4241f15a77af5f95d49ba0ea",
    "cp5u.ex": "f8d1910d6cfcfbbf591ce403743467f975f406eb602227a1ae3e03aa7eb79ec0",
}
# TMR sharp-edge geometry, original units converted from mm to m.
TMR_AREA = 1.15315084119231 * ROOT_CHORD**2
TMR_MAC = .801672958512342 * ROOT_CHORD


def flow_controls(reports):
    """Compare three reviewed, matched runs using one area, length and moment origin."""
    from .m6_flux import STOCK
    cases = {r["recipe"]: r for r in reports}
    if len(reports) != 3 or set(cases) != {"tunnel", "negative", "tmr"}:
        raise ValueError("Need exactly one baseline and each SA-neg control")
    baseline = cases["tunnel"]
    if any(not r["matched"] or r["jst_fourth"] != .02 or "marker_mass" not in r
           or r["threads"] != baseline["threads"] or r["execution"]["sha256"] != STOCK
           or not r["drag_converged"] or not r["preliminary_history_passed"]
           or r["mesh_sha256"] != baseline["mesh_sha256"] or r["rows"] != baseline["rows"]
           or r["surface_loads"]["reference_area_m2"] != baseline["surface_loads"]["reference_area_m2"]
           for r in reports):
        raise ValueError("Expected matched, converged stock SU2 runs on one grid")
    previous = None
    for recipe in ("tunnel", "negative", "tmr"):
        report = cases[recipe]
        loads = report["surface_loads"]
        scale = loads["reference_area_m2"]/TMR_AREA
        # Translate from x=0.25 m back to the root leading edge before scaling.
        fz = COS*report["cl"] + SIN*report["cd"]
        pressure = scale*loads["pressure"]["CD"]
        yield dict(recipe=recipe, mesh_sha256=report["mesh_sha256"],
                   receipt_sha256=report["receipt_sha256"], config_sha256=report["configuration_sha256"],
                   area_m2=TMR_AREA, mac_m=TMR_MAC, CL=scale*report["cl"], CD=scale*report["cd"],
                   CMy_origin=scale*(.64607*report["cmy"]-.25*fz)/TMR_MAC,
                   pressure_CD=pressure, friction_CD=scale*loads["friction"]["CD"],
                   pressure_change_counts=0. if previous is None else 1e4*(pressure-previous))
        previous = pressure


def pressure_budget(regions):
    """Reconcile the drag gap two ways. Sum disjoint intervals on one axis at a time."""
    reference = None
    for name in dict.fromkeys(r["variant"] for r in regions):
        rows = [row for row in regions if row["variant"] == name]
        areas = {row["area_m2"] for row in rows}
        if len(areas) != 1 or not 0 < min(areas) < np.inf:
            raise ValueError("Inconsistent pressure reference area")
        area = areas.pop()
        totals = {}
        for axis, limits in [("span", SPAN_LIMITS), ("chord", CHORD_LIMITS)]:
            group = [row for row in rows if row["partition"] == axis]
            if [(r["start"], r["stop"]) for r in group] != list(zip(limits, (*limits[1:], None))):
                raise ValueError("Incomplete pressure partition")
            totals[axis] = np.array([r["pressure_cd"] for r in group])
        span, chord = totals["span"], totals["chord"]
        if not np.isclose(span.sum(), chord.sum(), atol=1e-10, rtol=0):
            raise ValueError("Unbalanced pressure partition")
        if reference is None:
            reference = name, area, span, chord
        baseline, ref_area, ref_span, ref_chord = reference
        ds = 1e4*(span-ref_span)
        dx = 1e4*(chord-ref_chord)
        yield dict(reference=baseline, variant=name, area_m2=area, common_area_m2=TMR_AREA,
                   pressure_cd=span.sum(), common_pressure_cd=span.sum()*area/TMR_AREA,
                   gap_counts=ds.sum(), common_gap_counts=1e4*(span.sum()*area-ref_span.sum()*ref_area)/TMR_AREA,
                   span_0_20=ds[0], span_20_80=ds[1:4].sum(), span_80_tip=ds[4:].sum(),
                   chord_0_60=dx[:6].sum(), chord_60_80=dx[6], chord_80_95=dx[7], chord_95_end=dx[8])


def _read(path, pin, shape):
    if digest(path) != pin:
        raise ValueError(f"Unexpected M6 pressure table {path.name}")
    rows = np.loadtxt([s for s in path.read_text(encoding="ascii").splitlines()
                       if s.strip() and s.strip()[0].isdigit()])
    if rows.shape != shape or not np.isfinite(rows).all():
        raise ValueError(f"Malformed pressure table {path.name}")
    return rows


def experiments(case, directory):
    """Match the NASA and TMR tables by station and tap, never by pressure."""
    original = _read(case, PINS[TAPS], (271, 5))
    high, nasa, plot = [_read(directory/name, pin, (31, 4) if name == "cp5u.ex" else (271, 5))
                        for name, pin in TABLES.items()]
    if (not np.array_equal(high[:, :4], original[:, :4])
            or not np.array_equal(nasa[:, 0], original[:, 1])
            or not np.array_equal(nasa[:, 2], np.array(SPAN_LIMITS)[original[:, 0].astype(int)])
            or len(np.unique(original[:, :2], axis=0)) != len(original)):
        raise ValueError("Station or tap mismatch")
    section = (original[:, 0] == 5) & (original[:, 3] > 0)
    if (not np.allclose(plot[:, 0], nasa[section, 1], atol=1e-7, rtol=0)
            or not np.allclose(plot[:, 1], -nasa[section, 4], atol=1e-6, rtol=0)):
        raise ValueError("NASA section or Cp sign discrepancy")
    output = []
    for i, (station, tap, x, z, cp) in enumerate(original):
        output.append(dict(eta=nasa[i, 2], tap=int(tap), x=x, z=z, cp2308=cp, cp2565=high[i, 4],
                           nasa_x=nasa[i, 1], nasa_z=nasa[i, 3], nasa_cp=nasa[i, 4]))
    return output


def pair_check(rows):
    """Compare taps 45 and 44 across two incidences at each outer station."""
    for eta in (.90, .96, .99):
        a, b = ([r for r in rows if r["eta"] == eta and r["tap"] == i] for i in (45, 44))
        if len(a) != 1 or len(b) != 1:
            raise ValueError("Incomplete or duplicate outer taps")
        a, b = a[0], b[0]
        yield dict(eta=eta, dx_over_c=b["x"]-a["x"], dz_over_c=b["z"]-a["z"],
                   cp45_2308=a["cp2308"], cp44_2308=b["cp2308"], delta2308=a["cp2308"]-b["cp2308"],
                   cp45_2565=a["cp2565"], cp44_2565=b["cp2565"], delta2565=a["cp2565"]-b["cp2565"])


def nearest_surface(curve, x, z):
    """Project onto the closest upper-surface segment in x/c and z/c without looking at Cp."""
    if (curve.ndim != 2 or curve.shape[1] != 3 or len(curve) < 2 or not np.isfinite(curve).all()
            or (np.diff(curve[:, 0]) <= 0).any() or not curve[0, 0] <= x <= curve[-1, 0]
            or not np.isfinite(z)):
        raise ValueError("Invalid projection or missing branch support")
    target = np.array([x, z])
    step = np.diff(curve[:, :2], axis=0)
    t = np.clip(np.sum((target-curve[:-1, :2])*step, axis=1) / np.sum(step*step, axis=1), 0., 1.)
    points = curve[:-1] + t[:, None]*np.diff(curve, axis=0)
    dist = np.linalg.norm(points[:, :2]-target, axis=1)
    k = np.argmin(dist)
    return points[k], dist[k]


def registration(variant, profiles, rows):
    """Retain nominal Cp and a separate geometric sensitivity diagnostic."""
    for profile in profiles:
        eta = round(profile["plane"]/SEMISPAN, 2)
        if eta < .90:
            continue
        chord_mm = 1000*(profile["trailing"]-profile["leading"])
        upper = profile["upper"]
        for r in rows:
            if r["eta"] != eta or r["tap"] not in (1, 45, 44, 37, 36, 35):
                continue
            x, z, obs = r["x"], r["z"], r["cp2308"]
            point, distance = nearest_surface(upper, x, z)
            nominal = np.interp(x, upper[:, 0], upper[:, 2])
            yield dict(variant=variant, eta=eta, tap=r["tap"], x=x, z=z, cp_exp=obs,
                       chord_mm=chord_mm, cp_nominal=nominal, nominal_error=nominal-obs,
                       projected_x=point[0], projected_z=point[1], distance_mm=distance*chord_mm,
                       dx_mm=(point[0]-x)*chord_mm, cp_projected=point[2], projected_error=point[2]-obs)


def nearest_band_x(curve, x, observed, tolerance=.02):
    """Closest supported x/c inside a Cp band. Diagnostic only, never move a tap."""
    u, cp = curve[:, 0], curve[:, -1]
    if (len(u) < 2 or not np.isfinite(curve).all() or not np.isfinite([x, observed, tolerance]).all()
            or tolerance < 0 or (np.diff(u) <= 0).any() or not u[0] <= x <= u[-1]):
        raise ValueError("Invalid tap or pressure curve")
    if abs(np.interp(x, u, cp) - observed) <= tolerance:
        return x
    # Starting outside the band, its nearest point must be a boundary crossing.
    crossings = []
    for level in (observed-tolerance, observed+tolerance):
        mask = ((cp[1:] != cp[:-1]) & (np.minimum(cp[1:], cp[:-1]) <= level)
                & (np.maximum(cp[1:], cp[:-1]) >= level))
        fraction = (level - cp[:-1][mask])/np.diff(cp)[mask]
        crossings.extend(u[:-1][mask] + fraction*np.diff(u)[mask])
    return min(crossings, key=lambda v: abs(v-x), default=None)


def port_offsets(variant, profiles, references, rows):
    """Separate nominal errors from inverse pressure diagnostics for all four solutions."""
    for p in profiles:
        eta = round(p["plane"]/SEMISPAN, 2)
        if eta not in (.90, .96, .99):
            continue
        curves = {"SU2": p["upper"], **{k: v[eta, "upper"] for k, v in references.items()}}
        for r in rows:
            if r["eta"] != eta or r["tap"] not in (45, 44, 37, 36, 35):
                continue
            x, cp = r["x"], r["cp2308"]
            for code, curve in curves.items():
                hit = nearest_band_x(curve, x, cp)
                value = np.interp(x, curve[:, 0], curve[:, -1])
                yield dict(variant=variant, eta=eta, code=code, tap=r["tap"], x=x,
                           observed=cp, nominal=value, error=value-cp, cp_band=.02,
                           nearest_x=hit, dx_over_c=None if hit is None else hit-x,
                           dx_on_mesh_mm=None if hit is None else 1000*(hit-x)*(p["trailing"]-p["leading"]))


def upper_windows(variant, profiles, references, *, inboard=False):
    """Uniform display samples only. Clip to common support and keep scoring independent."""
    windows = {.44: (.43, .82), .90: (.00025, .011), .99: (.12, .26)}
    if inboard:
        windows[.20] = (.48, .75)
    for p in profiles:
        eta = round(p["plane"]/SEMISPAN, 2)
        if eta not in windows:
            continue
        curves = {"SU2": p["upper"], **{k: v[eta, "upper"] for k, v in references.items()}}
        lo, hi = windows[eta]
        lo = max(lo, *(c[0, 0] for c in curves.values()))
        hi = min(hi, *(c[-1, 0] for c in curves.values()))
        if lo >= hi:
            raise ValueError("No overlapping display window")
        for x in np.linspace(lo, hi, 121):
            yield dict(variant=variant, eta=eta, x=x, **{
                code: np.interp(x, c[:, 0], c[:, -1]) for code, c in curves.items()})


def nasa_sections(directory):
    """Normalized symmetric root sections from NASA's M6 validation archive."""
    return {name: _read(directory/name, pin, (72, 2)) for name, pin in (
        ("airfoil.txt", "66b2a7bcd5a0cab274396de1c5c55d0f5cad90911a1e19ddae4e77db16834ab7"),
        ("foilmod.txt", "915dee1b2d97166886a075aef59ac9e928f637965da1fbaf4b8bfb8272f81094"))}


def aft_geometry(variant, profiles, sections):
    """Compare full thickness fractions. The NASA root is a shape reference only."""
    for p in profiles:
        eta = round(p["plane"]/SEMISPAN, 2)
        for x in (.65, .70, .80, .85, .90, .93, .95, .97, .98, .99, .995, 1.):
            def height(curve):
                if not curve[0, 0] <= x <= curve[-1, 0]:
                    raise ValueError("Missing aft geometry")
                return np.interp(x, curve[:, 0], curve[:, 1])

            t = height(p["upper"]) - height(p["lower"])
            chord = p["trailing"] - p["leading"]
            yield dict(variant=variant, eta=eta, x=x, chord_m=chord, thickness_over_c=t,
                       thickness_mm=t*chord*1000, nasa_root_over_c=2*height(sections["airfoil.txt"]),
                       nasa_sharp_over_c=2*height(sections["foilmod.txt"]))


def pressure_substitution(curve, reference, sign):
    """Integrate both piecewise-linear Cp fields on one geometry over their common support."""
    if (sign not in (-1, 1) or any(len(p) < 2 or not np.isfinite(p).all()
            or (np.diff(p[:, 0]) <= 0).any() for p in (curve, reference))):
        raise ValueError("Invalid pressure field")
    lo = max(curve[0, 0], reference[0, 0], 0)
    hi = min(curve[-1, 0], reference[-1, 0], 1)
    if lo >= hi:
        raise ValueError("No common pressure interval")
    knots = np.unique(np.r_[curve[:, 0], reference[:, 0], CHORD_LIMITS, lo, hi])
    x = knots[(knots >= lo) & (knots <= hi)]
    z = np.interp(x, curve[:, 0], curve[:, 1])
    factor = sign*(COS*np.diff(z)-SIN*np.diff(x))

    def integrate(p):
        cp = np.interp(x, p[:, 0], p[:, -1])
        return factor*.5*(cp[1:]+cp[:-1])

    su2, other = integrate(curve), integrate(reference)
    for start, stop in zip(CHORD_LIMITS, (*CHORD_LIMITS[1:], 1.)):
        sel = (x[:-1] >= start) & (x[:-1] < stop)
        if sel.any():
            yield dict(start=start, stop=stop, covered_start=max(start, lo), covered_stop=min(stop, hi),
                       section_cd=su2[sel].sum(), substituted_cd=other[sel].sum(),
                       delta_cd=(su2[sel]-other[sel]).sum())


def compare_fields(variant, profiles, references):
    for profile in profiles:
        eta = round(profile["plane"]/SEMISPAN, 2)
        for side, sign in (("upper", 1), ("lower", -1)):
            for code, curves in references.items():
                for row in pressure_substitution(profile[side], curves[eta, side], sign):
                    yield dict(variant=variant, eta=eta, side=side, code=code, **row)


def strongest_rise(curve, lo, hi, width=.02):
    """Largest increase across a fixed chord window. Use its midpoint as a recovery indicator."""
    x, cp = curve[:, 0], curve[:, -1]
    if (not np.isfinite(curve).all() or len(x) < 2 or (np.diff(x) <= 0).any()
            or not x[0] <= lo < hi <= x[-1] or not 0 < width < hi-lo):
        raise ValueError("Missing recovery window or invalid pressure curve")
    # The difference of two piecewise-linear interpolants has a maximum
    # where either endpoint hits a knot, or at a limit of the search.
    starts = np.unique(np.clip(np.r_[lo, x, x-width, hi-width], lo, hi-width))
    rises = np.interp(starts+width, x, cp) - np.interp(starts, x, cp)
    i = int(np.argmax(rises))
    return dict(start=lo, stop=hi, width=width, midpoint=starts[i]+.5*width, rise=rises[i])


def recovery(variant, profiles, references, *, inboard=False):
    windows = {.44: (.45, .85), .90: (.10, .35), .96: (.10, .35), .99: (.10, .35)}
    if inboard:
        windows[.20] = (.48, .75)
    for profile in profiles:
        eta = round(profile["plane"]/SEMISPAN, 2)
        if eta not in windows:
            continue
        bounds = windows[eta]
        curve = profile["upper"]
        for name, values in [("SU2", curve), *((k, v[eta, "upper"]) for k, v in references.items())]:
            yield dict(variant=variant, eta=eta, code=name, **strongest_rise(values, *bounds))


def local_sizes(points, triangles, *, inboard=False):
    """Face-centroid bins and per-triangle edge samples on the sharp STEP grids."""
    vertices = points[triangles]
    x, y, z = vertices.mean(axis=1).T
    eta = y / SEMISPAN
    chord = (x-.57735*y)/(.810492-.29642*y)
    lengths = np.linalg.norm(vertices-np.roll(vertices, 1, axis=1), axis=2)*1000
    zones = {
        "ports": (.89 < eta) & (eta < .91) & (0 < chord) & (chord < .012),
        "shock": (.97 < eta) & (eta < .99) & (.115 < chord) & (chord < .245) & (z > 0),
        "shock_inner": (.98 < eta) & (eta < .995) & (.14 < chord) & (chord < .22) & (z > 0),
        "mid": (.23 < eta) & (eta < .68) & (.47 < chord) & (chord < .62) & (z > 0),
        "outer": (.90 < eta) & (eta < .99) & (.10 < chord) & (chord < .26) & (z > 0),
        "recovery": (.2 < eta) & (eta < .7) & (.51 < chord) & (chord < .79) & (z > 0),
        "trailing": (.95 < chord) & (chord < 1),
        "tip_lower": (.99 < eta) & (eta < 1) & (.10 < chord) & (chord < .26) & (z < 0),
        "tip_upper": (.99 < eta) & (eta < 1) & (.10 < chord) & (chord < .26) & (z > 0),
    }
    if inboard:
        zones["inboard"] = (.16 < eta) & (eta < .24) & (.55 < chord) & (chord < .68) & (z > 0)
    for name, mask in zones.items():
        if not mask.any() or not np.isfinite(lengths[mask]).all() or lengths[mask].min() <= 0:
            raise ValueError(f"Invalid CAD face lengths in {name}")
        p10, p50, p90, p95 = np.quantile(lengths[mask], [.1, .5, .9, .95])
        yield dict(zone=name, triangles=int(mask.sum()), p10_mm=p10, median_mm=p50, p90_mm=p90, p95_mm=p95)
