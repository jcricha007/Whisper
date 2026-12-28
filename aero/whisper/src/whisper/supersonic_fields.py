"""SI perfect-gas diagnostics from conservative samples, not mesh reconstruction.

Receipts prove internal consistency only, not solver execution or trusted origin.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import statistics
from pathlib import Path
from xml.etree import ElementTree as ET

from pydantic import ConfigDict, Field, model_validator

from .models import StrictModel
from .qualification.capture import local, read_json, seal, verify
from .service import write_json
from .wedge import _fresh, oblique_shock

MAX_TABLE_BYTES = 32 * 1024 * 1024
MAX_ROWS = 200_000
KIND = 'supersonic-field-diagnostics'


class AxisAlignedRegion(StrictModel):
    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False)
    minimum_m: list[float] = Field(min_length=2, max_length=3)
    maximum_m: list[float] = Field(min_length=2, max_length=3)

    @model_validator(mode='after')
    def ordered(self):
        if len(self.minimum_m) != len(self.maximum_m) or any(a >= b for a, b in zip(self.minimum_m, self.maximum_m)):
            raise ValueError('Region bounds require matching dimensions and minimum < maximum.')
        return self


class SupersonicFieldRequest(StrictModel):
    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False)
    gamma: float = Field(gt=1, le=2)
    gas_constant_j_kg_k: float = Field(gt=0)
    reference_pressure_pa: float = Field(gt=0)
    reference_density_kg_m3: float = Field(gt=0)
    upstream: AxisAlignedRegion | None = None
    downstream: AxisAlignedRegion | None = None
    expected_upstream_mach: float | None = Field(default=None, gt=1)
    expected_turn_deg: float | None = Field(default=None, gt=0, lt=90)

    @model_validator(mode='after')
    def paired(self):
        if (self.upstream is None) != (self.downstream is None):
            raise ValueError('Upstream and downstream regions must be supplied together.')
        if (self.expected_upstream_mach is None) != (self.expected_turn_deg is None):
            raise ValueError('Analytical Mach and turn must be supplied together.')
        if self.expected_upstream_mach is not None and self.upstream is None:
            raise ValueError('Analytical comparison requires sampled regions.')
        return self


def _request(request):
    # Revalidate even model instances: assignment or model_construct must not bypass checks.
    data = request.model_dump(mode='json') if isinstance(request, SupersonicFieldRequest) else request
    return SupersonicFieldRequest.model_validate(data)


def _source(path):
    path = Path(path).absolute()
    local(path.parent, path.name)
    if not path.is_file() or path.stat().st_size > MAX_TABLE_BYTES:
        raise ValueError('Missing or oversized conservative CSV.')
    with path.open('rb') as stream:
        data = stream.read(MAX_TABLE_BYTES + 1)
    if len(data) > MAX_TABLE_BYTES:
        raise ValueError('Oversized conservative CSV.')
    return data


def _derive(data, request):
    reader = csv.reader(io.StringIO(data.decode('utf-8-sig'), newline=''), strict=True)
    try:
        header = [s.strip() for s in next(reader)]
    except StopIteration:
        raise ValueError('Empty conservative CSV.') from None
    base = {'PointID', 'x', 'y', 'Density', 'Momentum_x', 'Momentum_y', 'Energy'}
    if (len(header) > 128 or any(not name for name in header) or len(header) != len(set(header))
            or not base <= set(header) or ('z' in header) != ('Momentum_z' in header)):
        raise ValueError('Expected conservative headers; duplicates, missing fields and partial dimensions are forbidden.')
    dimensions = 3 if 'z' in header else 2
    points, ids = [], set()
    for cells in reader:
        if len(cells) != len(header) or len(points) >= MAX_ROWS:
            raise ValueError('Malformed or oversized conservative table.')
        row = dict(zip(header, cells))
        if not re.fullmatch(r'\d+', row['PointID'].strip(), flags=re.ASCII):
            raise ValueError('PointID must be a nonnegative integer token.')
        point_id = int(row.pop('PointID'))
        if point_id > 2**63 - 1 or point_id in ids:
            raise ValueError('Duplicate or out-of-range PointID.')
        ids.add(point_id)
        values = {key: float(value) for key, value in row.items()}
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError('Nonfinite conservative field.')
        rho = values['Density']
        if rho <= 0:
            raise ValueError('Nonpositive density.')
        velocity = [values['Momentum_' + axis] / rho for axis in 'xyz'[:dimensions]]
        speed = math.hypot(*velocity)
        q = 0.5 * rho * speed**2
        pressure = (request.gamma - 1) * (values['Energy'] - q)
        if pressure <= 0 or not math.isfinite(pressure):
            raise ValueError('Nonpositive or nonfinite pressure.')
        temperature = pressure / rho / request.gas_constant_j_kg_k
        mach = speed / math.sqrt(request.gamma * pressure / rho)
        factor = 1 + (request.gamma - 1) * mach**2 / 2
        total_temperature = temperature * factor
        total_pressure = pressure * factor**(request.gamma / (request.gamma - 1))
        entropy = ((math.log(pressure) - math.log(request.reference_pressure_pa))
                   - request.gamma * (math.log(rho) - math.log(request.reference_density_kg_m3))) / (request.gamma - 1)
        fields = {'density_kg_m3': rho, 'pressure_pa': pressure, 'temperature_k': temperature,
                  'speed_m_s': speed, 'mach': mach, 'dynamic_pressure_pa': q,
                  'stagnation_pressure_pa': total_pressure, 'stagnation_temperature_k': total_temperature,
                  'entropy_departure_over_r': entropy}
        if not all(math.isfinite(v) for v in [*velocity, *fields.values()]) or temperature <= 0 or total_pressure <= 0:
            raise ValueError('Nonfinite or nonpositive derived thermodynamics.')
        points.append({'point_id': point_id, 'coordinates_m': [values[a] for a in 'xyz'[:dimensions]],
                       'velocity_m_s': velocity, **fields})
    if not points:
        raise ValueError('No conservative rows.')
    return dimensions, points, sorted(set(header) - base - {'z', 'Momentum_z'})


def _summary(points):
    keys = [key for key in points[0] if key not in ('point_id', 'coordinates_m', 'velocity_m_s')]
    result = {'sample_count': len(points), 'fields': {}}
    for key in keys:
        values = [p[key] for p in points]
        result['fields'][key] = {'minimum': min(values), 'median': statistics.median(values), 'maximum': max(values)}
    result['median_velocity_m_s'] = [statistics.median(p['velocity_m_s'][i] for p in points) for i in range(len(points[0]['velocity_m_s']))]
    return result


def _audit(points, request, dimensions):
    if request.upstream is None:
        return None
    masks = []
    for region in (request.upstream, request.downstream):
        if len(region.minimum_m) != dimensions:
            raise ValueError('Region dimensions must match conservative coordinates.')
        masks.append({i for i, p in enumerate(points) if all(a <= v <= b for a, v, b in zip(region.minimum_m, p['coordinates_m'], region.maximum_m))})
    if not all(masks) or masks[0] & masks[1]:
        raise ValueError('Regions require nonempty, disjoint sample masks (bounds inclusive).')
    before, after = [_summary([points[i] for i in sorted(mask)]) for mask in masks]
    ratios = {name: after['fields'][key]['median'] / before['fields'][key]['median'] for name, key in (
        ('pressure_ratio', 'pressure_pa'), ('density_ratio', 'density_kg_m3'), ('total_pressure_ratio', 'stagnation_pressure_pa'))}
    u, v = before['median_velocity_m_s'], after['median_velocity_m_s']
    norms = math.hypot(*u), math.hypot(*v)
    if 0 in norms:
        turn = None
    else:
        cosine = sum((a / norms[0]) * (b / norms[1]) for a, b in zip(u, v))
        turn = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
    result = {'upstream': before, 'downstream': after, 'sampled_ratios': ratios,
              'flow_turn_deg': turn, 'flow_turn_convention': 'unsigned angle between componentwise median velocity vectors; null for zero vector',
              'interpretation': 'Unweighted point-sample statistics, not area/volume averages or acceptance criteria.'}
    if request.expected_upstream_mach is not None:
        if dimensions != 2:
            raise ValueError('Analytical wedge comparison is restricted to 2D samples.')
        expected = oblique_shock(request.expected_upstream_mach, request.expected_turn_deg, request.gamma)
        result['analytical_oblique_shock'] = {'inputs': {'mach': request.expected_upstream_mach, 'turn_deg': request.expected_turn_deg, 'gamma': request.gamma}, 'expected': expected,
            'sampled_minus_expected': {'pressure_ratio': ratios['pressure_ratio'] - expected['pressure_ratio'], 'density_ratio': ratios['density_ratio'] - expected['density_ratio'], 'downstream_mach': after['fields']['mach']['median'] - expected['downstream_mach']},
            'scope': 'Perfect-gas inviscid 2D weak attached shock; no shock angle is extracted from this point cloud.'}
    return result


def _analyze(data, request):
    try:
        dimensions, points, ignored = _derive(data, request)
        report = {'schema_version': '1.0', 'kind': KIND,
                  'source': {'file': 'source.csv', 'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data), 'ignored_columns': ignored},
                  'request': request.model_dump(mode='json'), 'dimensions': dimensions,
                  'summary': _summary(points), 'region_audit': _audit(points, request, dimensions),
                  'physical_validation': 'not_assessed', 'numerical_acceptance': 'not_assessed',
                  'solver_execution': 'not_performed',
                  'assumptions': ['Explicit SI: coordinates m, density kg/m^3, momentum kg/(m^2 s), Energy J/m^3.',
                                  'Energy is total energy per volume, not specific energy.',
                                  'Additional unique finite numeric columns are retained but ignored, including supplied primitive quantities.',
                                  'Calorically perfect gas with user-declared gamma and gas constant; no inferred unit scaling.',
                                  'Stagnation quantities are local isentropic equivalents.',
                                  'Entropy departure/R = (ln(p/p_ref) - gamma ln(rho/rho_ref))/(gamma-1).'],
                  'topology': 'Point samples with VERTEX cells only; no original mesh connectivity or volume reconstruction.',
                  'receipt_scope': 'Internal file consistency only, not cryptographic trust, trusted origin, or proof of solver execution.'}
    except (ArithmeticError, csv.Error, UnicodeError) as exc:
        raise ValueError('Invalid or unrepresentable conservative field data.') from exc
    json.dumps(report, allow_nan=False)  # Reject overflow in ratios or sample summaries too.
    return report, points


def analyze_fields(source_csv, request):
    """Analyze explicit SI conservative samples without writing output."""
    return _analyze(_source(source_csv), _request(request))[0]


def _vtp(points):
    vtk = ET.Element('VTKFile', type='PolyData', version='0.1', byte_order='LittleEndian')
    vtk.append(ET.Comment('Derived from retained source.csv under request.json SI perfect-gas assumptions. Point samples with VERTEX cells only; no original mesh topology, volume reconstruction, or solver-execution claim. See report.json and receipt.json.'))
    poly = ET.SubElement(vtk, 'PolyData')
    piece = ET.SubElement(poly, 'Piece', NumberOfPoints=str(len(points)), NumberOfVerts=str(len(points)), NumberOfLines='0', NumberOfStrips='0', NumberOfPolys='0')
    def array(parent, name, values, kind='Float64', components=1):
        node = ET.SubElement(parent, 'DataArray', type=kind, Name=name, NumberOfComponents=str(components), format='ascii')
        node.text = ' '.join(str(v) for v in values)
    pd = ET.SubElement(piece, 'PointData')
    array(pd, 'PointID', (p['point_id'] for p in points), 'Int64')
    for key in points[0]:
        if key not in ('point_id', 'coordinates_m', 'velocity_m_s'):
            array(pd, key, (p[key] for p in points))
    array(pd, 'velocity_m_s', (v for p in points for v in (p['velocity_m_s'] + [0.0])[:3]), components=3)
    array(ET.SubElement(piece, 'Points'), 'coordinates_m', (v for p in points for v in (p['coordinates_m'] + [0.0])[:3]), components=3)
    verts = ET.SubElement(piece, 'Verts')
    array(verts, 'connectivity', range(len(points)), 'Int64')
    array(verts, 'offsets', range(1, len(points) + 1), 'Int64')
    return ET.tostring(vtk, encoding='utf-8', xml_declaration=True)


def export_fields(source_csv, request, output):
    """Retain exact source bytes and replayable point-cloud diagnostics in a fresh bundle."""
    request = _request(request)
    data = _source(source_csv)
    report, points = _analyze(data, request)
    root = _fresh(output)
    (root / 'source.csv').write_bytes(data)
    write_json(root / 'request.json', request.model_dump(mode='json'))
    write_json(root / 'report.json', report)
    (root / 'fields.vtp').write_bytes(_vtp(points))
    seal(root, KIND)
    replay_fields(root)
    return {'capture': str(root), 'integrity': 'passed', 'report': report}


def replay_fields(root):
    """Verify inventories and recompute report AND VTP; self-resealed tampering is not trusted."""
    root = Path(root).absolute()
    local(root.parent, root.name)
    expected = {'source.csv', 'request.json', 'report.json', 'fields.vtp', 'receipt.json'}
    if not root.is_dir() or {p.name for p in root.iterdir()} != expected or any(not p.is_file() or p.is_symlink() for p in root.iterdir()):
        raise ValueError('Expected exactly the five regular field-bundle files.')
    verify(root, KIND)
    request = _request(read_json(root / 'request.json'))
    report, points = _analyze(_source(root / 'source.csv'), request)
    expected_vtp = _vtp(points)
    if (read_json(root / 'report.json') != report
            or (root / 'fields.vtp').stat().st_size != len(expected_vtp)
            or (root / 'fields.vtp').read_bytes() != expected_vtp):
        raise ValueError('Recomputed field diagnostics differ from captured artifacts.')
    return {'capture': str(root), 'integrity': 'passed', 'report': report}
