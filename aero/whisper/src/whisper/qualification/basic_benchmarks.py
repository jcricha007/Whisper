"""Small analytical comparisons for repeatable CFD regression diagnostics.

These checks do not establish solver convergence, grid independence, or physical
validation. Inputs are nondimensional, at prescribed stations, for one specific
idealized model; no fit or coordinate inference is performed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


CASES = {
    'channel': {
        'coordinate': 'y_over_h', 'quantity': 'u_over_umax',
        'stations': (0., .25, .5, .75, 1.), 'tolerance': .02,
        'assumptions': 'Steady fully developed incompressible laminar plane Poiseuille flow; stationary no-slip walls separated by h; prescribed pressure gradient; umax=-dp_dx*h*h/(8*mu).',
    },
    'flat_plate': {
        'coordinate': 'x_over_L', 'quantity': 'cf_times_sqrt_ReL',
        'stations': (.1, .25, .5, .75, .9), 'tolerance': .05,
        'assumptions': 'Blasius steady incompressible laminar zero-pressure-gradient flat plate; Cf=tau_wall/(0.5*rho*U_inf^2), ReL=U_inf*L/nu; exclude leading edge and trailing edge; not a turbulent-plate reference.',
    },
    'cylinder': {
        'coordinate': 'theta_deg', 'quantity': 'cp',
        'stations': (0., 45., 90., 135., 180., 225., 270., 315.), 'tolerance': .05,
        'assumptions': 'Steady incompressible irrotational inviscid flow around a circular cylinder, zero circulation, unbounded domain; theta from freestream axis. Not a no-slip separated or vortex-shedding flow reference.',
    },
}


def reference(case: str, station: float) -> float:
    if not math.isfinite(station):
        raise ValueError('Station must be finite')
    if case == 'channel' and 0 <= station <= 1:
        return 4 * station * (1 - station)
    if case == 'flat_plate' and 0 < station <= 1:
        return .664 / math.sqrt(station)
    if case == 'cylinder' and 0 <= station < 360:
        return 1 - 4 * math.sin(math.radians(station))**2
    raise ValueError('Unknown benchmark or station outside its declared domain')


def compare(case: str, samples: list[tuple[float, float]], *, source_kind: str) -> dict:
    if case not in CASES or source_kind not in {'solver_samples', 'analytical_fixture'}:
        raise ValueError('Select a known case and declare the sample source kind')
    spec = CASES[case]
    if len(samples) != len(spec['stations']):
        raise ValueError('Provide exactly one sample at every prescribed station')
    ordered = sorted(samples)
    rows = []
    for (station, value), required in zip(ordered, spec['stations']):
        if not all(math.isfinite(v) for v in (station, value)):
            raise ValueError('All stations and values must be finite')
        if abs(station - required) > 1e-9:
            raise ValueError(f'Missing or duplicated prescribed station {required}')
        expected = reference(case, required)
        rows.append({'station': station, 'value': value, 'reference': expected,
                     'absolute_error': abs(value - expected)})
    maximum = max(row['absolute_error'] for row in rows)
    return {'schema_version': 1, 'case': case, 'source_kind': source_kind,
            'scope': 'prescribed-station analytical comparison only',
            'numerical_validation': 'not_established', 'physical_validation': 'not_established',
            'assumptions': spec['assumptions'], 'coordinate': spec['coordinate'],
            'quantity': spec['quantity'], 'tolerance': spec['tolerance'],
            'maximum_absolute_error': maximum, 'comparison_passed': maximum <= spec['tolerance'],
            'rows': rows}


def compare_csv(case: str, path: Path, *, source_kind: str) -> dict:
    spec = CASES[case]
    raw = path.read_bytes()
    reader = csv.DictReader(raw.decode('utf-8-sig').splitlines())
    if reader.fieldnames != [spec['coordinate'], spec['quantity']]:
        raise ValueError(f"Expected CSV columns {spec['coordinate']},{spec['quantity']}")
    try:
        samples = [(float(row[spec['coordinate']]), float(row[spec['quantity']])) for row in reader]
    except (TypeError, ValueError) as exc:
        raise ValueError('Invalid numeric sample') from exc
    report = compare(case, samples, source_kind=source_kind)
    report['source_sha256'] = hashlib.sha256(raw).hexdigest()
    report['source_file'] = str(path.resolve())
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=CASES)
    parser.add_argument('samples', type=Path)
    parser.add_argument('--source-kind', choices=['solver_samples', 'analytical_fixture'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = compare_csv(args.case, args.samples, source_kind=args.source_kind)
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write('\n')
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0 if report['comparison_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
