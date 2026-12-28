"""Pressure contributions on the SU2 dual surface and paired ONERA M6 cuts."""
import numpy as np

from .m6_surface import SEMISPAN, SPAN_LIMITS

SIN, COS = np.sin(np.deg2rad(3.06)), np.cos(np.deg2rad(3.06))
CHORD_LIMITS = (0., .02, .05, .1, .2, .4, .6, .8, .95)


def pitch_budget(reports):
    """Resolve consecutive pressure pitch changes into force and lever terms.

    The pressure resultant intersects z=0 at x=0.25+arm. This is an
    effective lever including the axial pressure moment. Both terms use
    endpoint means so they sum to the exact product difference.
    """
    previous = None
    for report in reports:
        loads = report["surface_loads"]
        p = loads["pressure"]
        fz = COS*p["CL"] + SIN*p["CD"]
        if not np.isfinite(fz) or abs(fz) < 1e-12:
            raise ValueError("Undefined pressure lever")
        arm = -.64607*p["CMy"]/fz
        result = dict(variant=report["variant"], receipt_sha256=report["receipt_sha256"],
                      pressure_fz=fz, effective_x_m=.25+arm, pressure_cmy=p["CMy"],
                      friction_cmy=loads["friction"]["CMy"], native_cmy=report["cmy"],
                      pressure_cd=p["CD"], friction_cd=loads["friction"]["CD"], native_cd=report["cd"])
        if previous is None:
            yield dict(**result, reference=None, delta_force_cmy=None, delta_arm_cmy=None)
        else:
            ref, old_force, old_arm, old_pitch = previous
            force_term = -(fz-old_force)*(arm+old_arm)/(2*.64607)
            arm_term = -(arm-old_arm)*(fz+old_force)/(2*.64607)
            if not np.isclose(force_term+arm_term, p["CMy"]-old_pitch, rtol=0, atol=1e-12):
                raise ValueError("Pressure moment split does not close")
            yield dict(**result, reference=ref, delta_force_cmy=force_term, delta_arm_cmy=arm_term)
        previous = report["variant"], fz, arm, p["CMy"]


def sensitivity(reference, candidate):
    """Compare pinned matched captures, reporting any unequal final iteration explicitly."""
    if reference.get("recipe", "tunnel") != candidate.get("recipe", "tunnel"):
        raise ValueError("Grid sensitivity requires identical flow recipes")
    if reference.get("jst_fourth", .02) != candidate.get("jst_fourth", .02):
        raise ValueError("Grid sensitivity requires identical JST coefficients")
    if (not reference["matched"] or not candidate["matched"]
            or reference["threads"] != candidate["threads"]
            or reference["execution"]["sha256"] != candidate["execution"]["sha256"]):
        raise ValueError("Expected matching thread options and SU2 executable")
    differences = []
    for a, b in zip(reference["sections"], candidate["sections"], strict=True):
        x, obs, left = np.array(a["taps"]).T
        y, experiment, right = np.array(b["taps"]).T
        if ((a["eta"], a["side"]) != (b["eta"], b["side"])
                or not np.array_equal(x, y) or not np.array_equal(obs, experiment)):
            raise ValueError("Mismatched pressure support")
        differences.extend(right-left)
    if len(differences) != 272 or not np.isfinite(differences).all():
        raise ValueError("Expected complete finite tap support")
    a, b = reference["surface_loads"], candidate["surface_loads"]
    return dict(reference=reference["variant"], variant=candidate["variant"],
                reference_rows=reference["rows"], rows=candidate["rows"],
                equal_budget=reference["rows"] == candidate["rows"],
                reference_area_m2=a["reference_area_m2"], area_m2=b["reference_area_m2"],
                delta_cl=candidate["cl"] - reference["cl"],
                delta_cd=candidate["cd"] - reference["cd"],
                delta_cd_pct=100*(candidate["cd"]/reference["cd"]-1),
                delta_pressure_cd=b["pressure"]["CD"] - a["pressure"]["CD"],
                delta_friction_cd=b["friction"]["CD"] - a["friction"]["CD"],
                tap_rms_change=np.sqrt(np.mean(np.square(differences))),
                tap_max_change=np.max(np.abs(differences)))


def wedge_effect(parent, trial):
    """Split the full wing pressure drag change at fixed x, y and node connectivity."""
    from .m6_surface import dual_normals

    a, fa, pa, area, ca = parent
    b, fb, pb, other, cb = trial
    if (not np.array_equal(a[:, :2], b[:, :2]) or not np.array_equal(fa, fb)
            or area != other or not area > 0 or pa.shape != pb.shape or pa.shape != (len(a),)):
        raise ValueError("Expected identical planform, node correspondence and area")
    direction = -np.array([COS, 0., SIN])/area
    ga, gb = (dual_normals(points, fa) @ direction for points in (a, b))
    if not np.allclose([pa @ ga, pb @ gb], [ca, cb], rtol=0, atol=1e-10):
        raise ValueError("Inconsistent pressure drag")
    field = .5*(ga+gb) @ (pb-pa)
    shape = .5*(pa+pb) @ (gb-ga)
    if not np.isclose(field+shape, cb-ca, rtol=0, atol=1e-10):
        raise ValueError("Unbalanced pressure split")
    return dict(parent_cd=ca, trial_cd=cb, parent_cp_on_trial=pa @ gb, trial_cp_on_parent=pb @ ga,
                field_counts=1e4*field, shape_counts=1e4*shape, net_counts=1e4*(cb-ca))


def below_plane(distances):
    """Fraction of each triangle on the negative side of a linear plane."""
    a, b, c = np.sort(distances, axis=1).T
    fraction = (c <= 0).astype(float)
    i = (a < 0) & (b >= 0) & (c > 0)
    fraction[i] = a[i]**2 / ((b[i]-a[i]) * (c[i]-a[i]))
    i = (b < 0) & (c > 0)
    fraction[i] = 1 - c[i]**2 / ((c[i]-a[i]) * (c[i]-b[i]))
    return fraction


def dual_triangles(points, faces, cp):
    """Split each nodal dual patch into two oriented constant-pressure triangles."""
    triangles, values = [], []
    for block in faces:
        p = points[block]
        mid = (p + np.roll(p, -1, axis=1))/2
        center = np.broadcast_to(p.mean(axis=1, keepdims=True), p.shape)
        for a, b in [(mid, center), (center, np.roll(mid, 1, axis=1))]:
            triangles.append(np.stack((p, a, b), axis=2).reshape(-1, 3, 3))
            values.append(cp[block].ravel())
    return np.vstack(triangles), np.concatenate(values)


def clipped_load(tri, cp, planes, area):
    """Integrate constant Cp on oriented triangles clipped to a convex window.

    Each plane is a vector [a,b,c,d] with ax+by+cz+d >= 0 inside.
    """
    contained = np.ones(len(tri), dtype=bool)
    overlap = contained.copy()
    for plane in planes:
        inside = tri @ plane[:3] + plane[3] >= 0
        contained &= inside.all(axis=1)
        overlap &= inside.any(axis=1)
    a, b, c = tri[contained].transpose(1, 0, 2)
    total = cp[contained] @ np.cross(b-a, c-a)
    for i in np.flatnonzero(overlap & ~contained):
        poly = tri[i]
        for plane in planes:
            dist = poly @ plane[:3] + plane[3]
            if dist.max() < 0:
                poly = []
                break
            if dist.min() >= 0:
                continue
            vertices = []
            for j, point in enumerate(poly):
                left, right = dist[j-1], dist[j]
                if left*right < 0:
                    vertices.append(poly[j-1] + left/(left-right)*(point-poly[j-1]))
                if right >= 0:
                    vertices.append(point)
            poly = np.asarray(vertices)
        if len(poly) >= 3:
            fan = poly[1:]-poly[0]
            total += cp[i]*np.cross(fan[:-1], fan[1:]).sum(axis=0)
    return -.5*total[[0, 2]]*[COS, SIN]/area


def local_drag(points, faces, cp, area, expected, stations):
    """Disjoint windows and remainder on the full native dual surface."""
    tri, values = dual_triangles(points, faces, cp)
    bounds = np.array([(s["plane"], s["leading"], s["trailing"]) for s in stations])
    slope, offset = np.polyfit(bounds[:, 0], bounds[:, 1:], 1)

    def aft(x):
        return np.array([1., -slope @ [1-x, x], 0., -offset @ [1-x, x]])

    def band(start, end):
        return [np.array([0., 1., 0., -SEMISPAN*start]), np.array([0., -1., 0., SEMISPAN*end])]

    upper = np.array([0., 0., 1., 0.])
    windows = {"nose": [*band(.89, .91), -aft(.012), upper],
               "shock": [*band(.97, 1.), aft(.115), -aft(.245), upper],
               "recovery": [*band(.2, .8), aft(.47), -aft(.80), upper],
               "trailing": [aft(.95)]}
    total = clipped_load(tri, values, [], area)
    if not np.isclose(total.sum(), expected, atol=1e-10, rtol=0):
        raise ValueError("Window integration disagrees with parent pressure load")
    parts = {k: clipped_load(tri, values, planes, area) for k, planes in windows.items()}
    parts["remaining"] = total - sum(parts.values())
    for name, (axial, vertical) in parts.items():
        yield dict(window=name, axial_counts=1.e4*axial, vertical_counts=1.e4*vertical,
                   pressure_counts=1.e4*(axial+vertical))


def pressure_regions(points, faces, cp, area, expected, stations, *, expected_pitch=None):
    """Two separate partitions of the entire wing. Retain the rounded tip."""
    tri, owner = dual_triangles(points, faces, np.arange(len(points)))
    a, b, c = tri.transpose(1, 0, 2)
    normal = .5 * np.cross(b-a, c-a)
    force = -cp[owner, None] * normal[:, [0, 2]] / area
    contributions = force * [COS, SIN]
    if expected_pitch is not None:
        # Apportion each nodal load by clipped dual area. Keep the SU2
        # moment arm at its owner, including the axial force at finite z.
        arms = np.column_stack((points[owner, 2], .25-points[owner, 0]))
        contributions = np.column_stack((contributions, force*arms/.64607))
        if not np.isclose(contributions[:, 2:].sum(), expected_pitch, rtol=0, atol=1e-10):
            raise ValueError("Pressure partition disagrees with nodal pitch")
    x, y = tri[:, :, 0], tri[:, :, 1]
    bounds = np.array([(s["plane"], s["leading"], s["trailing"]) for s in stations])
    slope, offset = np.polyfit(bounds[:, 0], bounds[:, 1:], 1)
    leading = offset[0] + y*slope[0]
    chord = (offset[1]-offset[0]) + y*(slope[1]-slope[0])
    if np.min(chord) <= 0 or not np.isfinite(contributions).all():
        raise ValueError("Invalid pressure geometry")
    for kind, starts in [("span", SPAN_LIMITS), ("chord", CHORD_LIMITS)]:
        previous = np.zeros(contributions.shape[1])
        for start, stop in zip(starts, (*starts[1:], None)):
            if stop is None:
                cumulative = contributions.sum(axis=0)
            else:
                d = y - SEMISPAN*stop if kind == "span" else x - leading - chord*stop
                cumulative = np.einsum("ij,i->j", contributions, below_plane(d))
            axial, vertical, *pitch = cumulative - previous
            extra = dict(axial_cmy=pitch[0], vertical_cmy=pitch[1], pressure_cmy=sum(pitch)) if pitch else {}
            yield dict(partition=kind, start=start, stop=stop, axial_cd=axial,
                       vertical_cd=vertical, pressure_cd=axial+vertical, area_m2=area, **extra)
            previous = cumulative
        if not np.isclose(previous[:2].sum(), expected, rtol=0, atol=1e-10):
            raise ValueError("Pressure partition disagrees with dual integration")


def profile(x, z, cp, plane):
    """Normalize one plane cut, sharing its actual leading and trailing edge endpoints."""
    lo, hi = x.min(), x.max()
    if hi <= lo or not np.isfinite([x, z, cp]).all():
        raise ValueError("Invalid pressure profile")
    result = dict(plane=plane, leading=lo, trailing=hi)
    for side, sign in [("upper", 1), ("lower", -1)]:
        take = (sign*z >= 0) | (x == lo) | (x == hi)
        curve = np.unique(np.c_[(x-lo)/(hi-lo), z/(hi-lo), cp][take], axis=0)
        if len(curve) < 3 or (np.diff(curve[:, 0]) <= 0).any():
            raise ValueError("Ambiguous section edge")
        result[side] = curve
    return result


def section_drag(reference, candidate):
    """Bilinear split on the union of both profiles' x/c knots, with no extrapolation."""
    if reference["plane"] != candidate["plane"]:
        raise ValueError("Span mismatch")
    for side, sign in [("upper", 1), ("lower", -1)]:
        a, b = reference[side], candidate[side]
        x = np.union1d(np.union1d(a[:, 0], b[:, 0]), CHORD_LIMITS)
        if any(curve[0, 0] != 0 or curve[-1, 0] != 1 for curve in (a, b)):
            raise ValueError("Missing chord endpoint")
        # Section pressure drag per local chord. Positive z is up.
        # Cp varies linearly along each straight segment.
        def factors(curve):
            z = np.interp(x, curve[:, 0], curve[:, 1])
            cp = np.interp(x, curve[:, 0], curve[:, 2])
            return sign*(COS*np.diff(z) - SIN*np.diff(x)), .5*(cp[1:] + cp[:-1])

        ga, pa = factors(a)
        gb, pb = factors(b)
        field = .5*(ga+gb)*(pb-pa)
        shape = .5*(pa+pb)*(gb-ga)
        for start, stop in zip(CHORD_LIMITS, (*CHORD_LIMITS[1:], 1.)):
            take = (x[:-1] >= start) & (x[:-1] < stop)
            yield dict(eta=round(reference["plane"]/SEMISPAN, 2), side=side, start=start, stop=stop,
                       reference_chord_m=reference["trailing"]-reference["leading"],
                       chord_m=candidate["trailing"]-candidate["leading"],
                       reference_cd=(ga*pa)[take].sum(), section_cd=(gb*pb)[take].sum(),
                       cp_term=field[take].sum(), shape_term=shape[take].sum())
