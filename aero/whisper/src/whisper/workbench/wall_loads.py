"""Area-weighted wall statistics and dimensional facet load reconciliation.

Inputs are declared SI face data, not point samples or inferred wall normals.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

REQUIRED = ('area_m2', 'cx_m', 'cy_m', 'cz_m', 'nx', 'ny', 'nz', 'pressure_pa')
SHEAR = ('tx_pa', 'ty_pa', 'tz_pa')


def finite(value, label):
    try:
        value = float(value)
    except (ValueError, TypeError):
        raise ValueError(f'{label} must be a finite number') from None
    if not math.isfinite(value):
        raise ValueError(f'{label} must be a finite number')
    return value


def vector(values, label):
    if len(values) != 3:
        raise ValueError(f'{label} requires three components')
    return tuple(finite(v, label) for v in values)


def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def read_facets(path):
    """Read cell-associated CSV; never assume a point CSV contains face areas."""
    path = Path(path).expanduser().resolve()
    content = path.read_bytes()
    import io
    reader = csv.DictReader(io.StringIO(content.decode('utf-8-sig')))
    columns = reader.fieldnames or []
    if len(set(columns)) != len(columns) or not set(REQUIRED) <= set(columns):
        raise ValueError('Wall CSV requires unique columns: ' + ', '.join(REQUIRED))
    shear = set(SHEAR) & set(columns)
    if shear and shear != set(SHEAR):
        raise ValueError('Supply all three shear traction components or omit all three')
    scalar_names = [name for name in columns if name.startswith('scalar:')]
    facets = []
    for row_number, row in enumerate(reader, 2):
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f'Row {row_number} has missing or extra columns')
        facet = {key: finite(row[key], f'Row {row_number}: {key}') for key in REQUIRED}
        if shear:
            facet.update({key: finite(row[key], f'Row {row_number}: {key}') for key in SHEAR})
        facet['scalars'] = {name.removeprefix('scalar:'): finite(row[name], f'Row {row_number}: {name}') for name in scalar_names}
        if '' in facet['scalars']:
            raise ValueError('Scalar columns require a name after scalar:')
        facets.append(facet)
    if not facets:
        raise ValueError('Wall CSV contains no facets')
    return facets, {'path': str(path), 'sha256': hashlib.sha256(content).hexdigest(), 'association': 'cell'}


def weighted_statistics(values, areas):
    """Piecewise-constant face statistics; P95 is the first cumulative area >=95%."""
    if len(values) != len(areas) or not values:
        raise ValueError('Statistics require matching nonempty fields and areas')
    values = [finite(v, 'Scalar value') for v in values]
    areas = [finite(a, 'Face area') for a in areas]
    if any(a <= 0 for a in areas):
        raise ValueError('Face areas must be positive')
    total = math.fsum(areas)
    if not math.isfinite(total):
        raise ValueError('Integrated area is not finite')
    weights = [a/total for a in areas]
    mean = math.fsum(w*v for w, v in zip(weights, values))
    variance = math.fsum(w*(v-mean)**2 for w, v in zip(weights, values))
    cumulative = 0
    p95 = max(values)
    for v, a in sorted(zip(values, areas)):
        cumulative += a
        if cumulative >= .95*total:
            p95 = v
            break
    if not math.isfinite(mean) or not math.isfinite(variance):
        raise ValueError('Area-weighted statistics are not finite')
    return {'area_m2': total, 'area_mean': mean, 'area_stddev': math.sqrt(variance),
            'minimum': min(values), 'maximum': max(values), 'area_p95': p95}


def integrate(facets, *, normals, pressure_reference_pa=0, moment_origin_m=(0, 0, 0),
              solver_force_n=None, solver_moment_nm=None):
    """Compute load on the body. Shear columns are fluid-on-body traction in Pa.

    Body-outward normals use -p*n; fluid-outward normals use +p*n.
    Facet centroids and fields are face averages; no quadrature is reconstructed.
    """
    if normals not in ('body_outward', 'fluid_outward'):
        raise ValueError('Declare normals as body_outward or fluid_outward')
    if not facets:
        raise ValueError('No facets to integrate')
    origin = vector(moment_origin_m, 'Moment origin')
    pref = finite(pressure_reference_pa, 'Pressure reference')
    sign = -1 if normals == 'body_outward' else 1
    areas, pressure, pressure_loads, shear_loads, pressure_moments, shear_moments = [], [], [], [], [], []
    scalar_names = set(facets[0].get('scalars', {}))
    scalars = {key: [] for key in scalar_names}
    if any(set(SHEAR) & set(f) and not set(SHEAR) <= set(f) for f in facets):
        raise ValueError('Supply all three shear traction components or omit all three')
    shear_presence = [set(SHEAR) <= set(f) for f in facets]
    if any(shear_presence) and not all(shear_presence):
        raise ValueError('Shear coverage is incomplete; every facet needs all three components')
    for f in facets:
        area = finite(f['area_m2'], 'Face area')
        if area <= 0:
            raise ValueError('Face areas must be positive')
        n = vector([f[k] for k in ('nx', 'ny', 'nz')], 'Face normal')
        if abs(math.hypot(*n)-1) > 1e-6:
            raise ValueError('Face normals must be unit vectors; no normalization is inferred')
        center = vector([f[k] for k in ('cx_m', 'cy_m', 'cz_m')], 'Face centroid')
        p = finite(f['pressure_pa'], 'Pressure')
        traction = vector([f[k] for k in SHEAR], 'Shear traction') if all(shear_presence) else (0, 0, 0)
        if set(f.get('scalars', {})) != scalar_names:
            raise ValueError('Scalar field coverage differs between facets')
        for name in scalar_names:
            scalars[name].append(finite(f['scalars'][name], name))
        fp = tuple(sign*(p-pref)*area*v for v in n)
        fs = tuple(area*v for v in traction)
        arm = tuple(c-o for c, o in zip(center, origin))
        areas.append(area)
        pressure.append(p)
        pressure_loads.append(fp)
        shear_loads.append(fs)
        pressure_moments.append(cross(arm, fp))
        shear_moments.append(cross(arm, fs))
    def total(rows):
        values = tuple(math.fsum(row[i] for row in rows) for i in range(3))
        if not all(math.isfinite(v) for v in values):
            raise ValueError('Integrated loads are not finite')
        return values
    fp, fs = total(pressure_loads), total(shear_loads)
    mp, ms = total(pressure_moments), total(shear_moments)
    force = tuple(a+b for a,b in zip(fp,fs))
    moment = tuple(a+b for a,b in zip(mp,ms))
    result = {'schema_version': 1, 'facets': len(facets), 'normals': normals,
              'pressure_reference_pa': pref, 'moment_origin_m': origin,
              'pressure_force_n': fp, 'shear_force_n': fs if all(shear_presence) else None,
              'force_n': force, 'pressure_moment_nm': mp,
              'shear_moment_nm': ms if all(shear_presence) else None, 'moment_nm': moment,
              'load_scope': 'pressure_and_shear' if all(shear_presence) else 'pressure_only',
              'statistics': {'pressure_pa': weighted_statistics(pressure, areas),
                             **{f'scalar:{name}': weighted_statistics(values, areas) for name,values in scalars.items()}},
              'notes': ['Face-area weighting uses supplied cell averages.',
                        'Normal orientation, wall coverage, units and reference frame are analyst declarations.',
                        'Reconciliation is diagnostic; no convergence or validation decision is inferred.']}
    for name, supplied, computed in (('force', solver_force_n, force), ('moment', solver_moment_nm, moment)):
        if supplied is None:
            continue
        reference = vector(supplied, f'Solver {name}')
        delta = tuple(a-b for a,b in zip(computed, reference))
        denominator = math.hypot(*reference)
        result[f'{name}_comparison'] = {'solver': reference, 'integrated_minus_solver': delta,
            'difference_norm': math.hypot(*delta),
            'relative_difference_norm': math.hypot(*delta)/denominator if denominator else None,
            'scope': result['load_scope']}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--normals', required=True, choices=('body_outward', 'fluid_outward'))
    parser.add_argument('--pressure-reference-pa', type=float, default=0)
    parser.add_argument('--moment-origin-m', type=float, nargs=3, default=(0,0,0))
    parser.add_argument('--solver-force-n', type=float, nargs=3)
    parser.add_argument('--solver-moment-nm', type=float, nargs=3)
    args = parser.parse_args(argv)
    try:
        facets, source = read_facets(args.csv)
        result = integrate(facets, normals=args.normals, pressure_reference_pa=args.pressure_reference_pa,
                           moment_origin_m=args.moment_origin_m, solver_force_n=args.solver_force_n,
                           solver_moment_nm=args.solver_moment_nm)
        result['source'] = source
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, OverflowError) as exc:
        parser.exit(2, str(exc)+'\n')


if __name__ == '__main__':
    main()
