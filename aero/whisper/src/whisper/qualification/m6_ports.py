"""Test 2308 station 5 records and finite pressure-port sensitivity."""
import numpy as np

from .capture import digest
from .m6_surface import SEMISPAN

SCANS = {
    "page04.pdf": "1a19e599890a86478704a4c0e9636b71c830fba1909f70252e716a7219a7ee77",
    "page20.pdf": "28c46ddd0055a3d12e50ba37bc903f66db85849ca3e79b2b0aeede79f3c619c2",
    "page38.pdf": "8836b7b90175032b5e5988daaf0bc14b29633d19c8d1736082cd2ed7d6575860",
}
# Schmitt and Charpin, AGARD AR-138, B1-20, Table B1-14. Manually read
# from the printed section 5, checked independently against the digital tables.
PRINTED = {1: (.00057, .00379, .726), 45: (.00184, .00727, -.182),
           44: (.00626, .01361, -.181), 43: (.01228, .01873, -.576)}
RADIUS = .0004  # B1-4 section 5.1.4, diameter 0.8 mm


def original_records(scans, observations):
    for name, pin in SCANS.items():
        if digest(scans/name) != pin:
            raise ValueError("Unrecognized AGARD scan")
    section = [o for o in observations if o["eta"] == .90]
    if len(section) != 45 or sum(o["z"] > 0 for o in section) != 31:
        raise ValueError("Station 5 does not match Figure B1-1")
    for tap, (x, z, cp) in PRINTED.items():
        row, = [o for o in section if o["tap"] == tap]
        if ((row["nasa_x"], row["nasa_z"], row["nasa_cp"]) != (x, z, cp)
                or (row["x"], row["z"]) != (x, z) or abs(cp-row["cp2308"]) > .0005001):
            raise ValueError(f"Station 5 printed record mismatch for port {tap}")
        yield dict(eta=.90, tap=tap, x=x, z=z, printed=cp, nasa=row["nasa_cp"],
                   tmr=row["cp2308"], rounding=cp-row["cp2308"], diameter_mm=2e3*RADIUS)


def station_five(rows):
    """Reconcile the two pinned station tables in print order, retaining both abscissae."""
    section = [o for o in rows if o["eta"] == .90]
    order = [*range(15, 0, -1), *range(45, 15, -1)]
    if [o["tap"] for o in section] != order:
        raise ValueError("Unexpected station 5 table order")
    for index, row in enumerate(section, 1):
        x = row["x"]
        z = row["z"]
        # Tap 33 is printed indistinctly. Both NASA digital tables give
        # .29983, while TMR uses .29988 at both incidences. Do not rescore.
        nasa_x = .29983 if row["tap"] == 33 else x
        if (not np.isfinite([x, z, row["cp2308"], row["cp2565"], row["nasa_cp"]]).all()
                or (row["tap"] == 33 and x != .29988)
                or (z > 0) != (index > 14) or z == 0
                or (row["nasa_x"], row["nasa_z"]) != (nasa_x, z)
                or abs(row["cp2308"]-row["nasa_cp"]) > .0005001):
            raise ValueError(f"Station 5 table mismatch at tap {row['tap']}")
        yield dict(table_row=index, side="upper" if z > 0 else "lower", **row,
                   delta_x_over_c=x-nasa_x, scanner_channel="unknown")


def adjacent_pairs(rows):
    """Rank adjacent geometric pairs by the larger absolute Cp split in two tests."""
    pairs = []
    for eta in sorted({o["eta"] for o in rows}):
        for side, sign in (("upper", 1), ("lower", -1)):
            branch = sorted((o for o in rows if o["eta"] == eta and sign*o["z"] >= 0),
                            key=lambda o: o["x"])
            for a, b in zip(branch, branch[1:]):
                d1, d2 = (b[k]-a[k] for k in ("cp2308", "cp2565"))
                if b["x"] <= a["x"] or not np.isfinite([d1, d2]).all():
                    raise ValueError("Invalid pressure pair")
                pairs.append(dict(eta=eta, side=side, first=a["tap"], second=b["tap"],
                                  dx_over_c=b["x"]-a["x"], delta2308=d1, delta2565=d2,
                                  largest_split=max(abs(d1), abs(d2))))
    return sorted(pairs, key=lambda p: p["largest_split"])


def coordinate_check(variant, profiles, rows):
    """Quantify the station 5 x/c discrepancy without changing primary scoring."""
    p, = (p for p in profiles if abs(p["plane"]/SEMISPAN-.9) < 1.e-6)
    for row in station_five(rows):
        curve = p[row["side"]]
        x, other = row["x"], row["nasa_x"]
        if min(x, other) < curve[0, 0] or max(x, other) > curve[-1, 0]:
            raise ValueError("Uncovered station 5 tap")
        a, b = np.interp([x, other], curve[:, 0], curve[:, -1])
        yield dict(variant=variant, tap=row["tap"], side=row["side"], x=x, nasa_x=other,
                   measured=row["cp2308"], cp=a, cp_at_nasa_x=b, cp_change=b-a,
                   dx_mm=(other-x)*1000*(p["trailing"]-p["leading"]))


def nose_bounds(samples, limit):
    """Necessary conditions for a one-to-one relabeling. Never change any score.

    At the three foremost holes, three distinct readings must fall inside
    the union of their Cp intervals. The third nearest such reading gives
    a lower bound on the largest required chordwise move. Ignore z, allow
    both surfaces and even allow the same receiver to attract all donors.
    Each relaxation makes the bound more generous to the mapping hypothesis.
    """
    if (len(samples) != 45 or {s["tap"] for s in samples} != set(range(1, 46))
            or len({s["variant"] for s in samples}) != 1 or not 0 < limit < np.inf):
        raise ValueError("Need one complete station 5 and a positive peak limit")
    table = sorted(samples, key=lambda s: s["x"])
    x, value, predicted = np.array([[s[k] for s in table] for k in ("x", "measured", "cp")])
    if (not np.isfinite([x, value, predicted]).all() or np.any(np.diff(x) <= 0)
            or [s["tap"] for s in table[:4]] != [1, 45, 2, 44]):
        raise ValueError("Invalid station 5 pressure or coordinates")
    possible = abs(predicted[:3, None]-value) <= limit
    distances = np.where(possible, abs(x[:3, None]-x), np.inf).min(axis=0)
    bound = np.sort(distances)[2]
    # On the line, uncrossing two assignments never increases the
    # maximum absolute error. Sorting therefore gives the exact minimum.
    nose = x <= .10
    best = np.max(abs(np.sort(value[nose])-np.sort(predicted[nose])))
    return dict(variant=table[0]["variant"], limit=limit, nose_ports=int(nose.sum()),
                tap45_error=predicted[1]-value[1], swap_45_44_error=predicted[1]-value[3],
                best_peak_within_first_tenth=best,
                eligible_local_readings=int(np.isfinite(distances[nose]).sum()),
                eligible_station_readings=int(np.isfinite(distances).sum()),
                minimum_required_dx_over_c=float(bound) if np.isfinite(bound) else None,
                ruled_out_station_wide_by_bound=not np.isfinite(bound))


def shock_bracket(rows):
    """Split the pressure rise at tap 36 using the same three x/c for every code."""
    for variant, code in dict.fromkeys((r["variant"], r["code"]) for r in rows):
        taps = [r for r in rows if r["variant"] == variant and r["code"] == code
                and r["eta"] == .99 and r["tap"] in (37, 36, 35)]
        taps.sort(key=lambda r: r["x"])
        if [r["tap"] for r in taps] != [37, 36, 35]:
            raise ValueError("Incomplete 99% pressure bracket")
        out = dict(variant=variant, code=code)
        for name in ("observed", "nominal"):
            a, b, c = [r[name] for r in taps]
            if not np.isfinite([a, b, c]).all() or c <= a:
                raise ValueError("Invalid pressure rise")
            out.update({name+"_rise": c-a, name+"_before": b-a,
                        name+"_after": c-b, name+"_fraction_by_36": (b-a)/(c-a)})
        yield out


def disk_pressure(tri, values, center, radius=RADIUS, order=16):
    """Average the linear surface field on a disk in the local tangent plane.

    Project along the normal of a face containing the nominal center. Select
    the nearest intersection for each ray. Fail rather than fill coverage gaps.
    """
    if (radius <= 0 or order < 2 or not np.isfinite(radius) or tri.shape != (*values.shape, 3)
            or not np.isfinite(center).all()):
        raise ValueError("Invalid port geometry")
    close = ((tri.min(axis=1) <= center+2*radius) & (tri.max(axis=1) >= center-2*radius)).all(axis=1)
    v, cp = tri[close]-center, values[close]
    if not len(v) or not np.isfinite(v).all() or not np.isfinite(cp).all():
        raise ValueError("Missing port surface")
    a, b, c = v.transpose(1, 0, 2)
    n = np.cross(b-a, c-a)
    norm = np.linalg.norm(n, axis=1)
    if not np.all(norm > 0):
        raise ValueError("Degenerate port face")
    n /= norm[:, None]
    origin = np.einsum("ij,ij->i", a, n)
    inside = np.logical_and.reduce([np.sum(np.cross(p, q)*n, axis=1) >= -1.e-9*norm
                                    for p, q in ((a, b), (b, c), (c, a))])
    centers = np.flatnonzero(inside & (np.abs(origin) < 1.e-8))
    if not len(centers):
        raise ValueError("Port center off surface")
    normal = n[centers[0]]
    u = np.cross(normal, np.eye(3)[np.argmin(np.abs(normal))])
    u /= np.linalg.norm(u)
    axes = np.array([u, np.cross(normal, u)]).T
    # Gauss integration in squared radius, equally spaced azimuths.
    nodes, weights = np.polynomial.legendre.leggauss(order)
    theta = np.arange(6*order)*np.pi/(3*order)
    xy = radius*np.sqrt((1+nodes[:, None])/2)*np.exp(1j*theta)
    samples = np.c_[xy.real.ravel(), xy.imag.ravel()]
    distance = np.full(len(samples), np.inf)
    prediction = np.full(len(samples), np.nan)
    for face, field in zip(v, cp, strict=True):
        plane = face @ axes
        matrix = (plane[1:] - plane[0]).T
        if abs(np.linalg.det(matrix)) < 1.e-18:
            continue
        coeff = (samples - plane[0]) @ np.linalg.inv(matrix).T
        bary = np.c_[1 - coeff.sum(axis=1), coeff]
        height = np.abs(bary @ (face @ normal))
        use = (bary.min(axis=1) >= -1.e-10) & (height < distance)
        distance[use] = height[use]
        prediction[use] = bary[use] @ field
    if not np.isfinite(prediction).all() or distance.max() > radius:
        raise ValueError("Incomplete port support")
    mean = .5*weights @ prediction.reshape(order, -1).mean(axis=1)
    return dict(mean=float(mean), minimum=float(prediction.min()), maximum=float(prediction.max()))


def aperture_check(variant, points, faces, cp, profiles, observations):
    """Diagnostic only. The primary score still uses unmodified point measurements."""
    if len(faces) != 1 or faces[0].shape[1] != 3:
        raise ValueError("Expected a triangulated CAD wing")
    for p in profiles:
        eta = round(p["plane"]/SEMISPAN, 2)
        if eta not in (.90, .99):
            continue
        chord = p["trailing"] - p["leading"]
        u = p["upper"]
        for row in observations:
            if row["eta"] != eta or row["tap"] not in ((45, 44) if eta == .90 else (36,)):
                continue
            x = row["x"]
            if not u[0, 0] <= x <= u[-1, 0]:
                raise ValueError("Missing pressure port")
            center = np.array([p["leading"] + x*chord, p["plane"], chord*np.interp(x, u[:, 0], u[:, 1])])
            args = (points[faces[0]], cp[faces[0]], center)
            coarse = disk_pressure(*args, order=8)
            fine = disk_pressure(*args)
            nominal = np.interp(x, u[:, 0], u[:, 2])
            yield dict(variant=variant, eta=eta, tap=row["tap"], x=x, measured=row["cp2308"],
                       nominal=nominal, diameter_mm=2e3*RADIUS, **fine, change=fine["mean"]-nominal,
                       discrepancy=fine["mean"]-row["cp2308"], quadrature_delta=abs(fine["mean"]-coarse["mean"]))
