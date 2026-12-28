"""Conservative-field diagnostics and portable point-cloud evidence."""
import csv
import json
import math
import shutil
from xml.etree import ElementTree as ET

import pytest
from pydantic import ValidationError

import whisper.supersonic_fields as sf
from whisper.qualification.capture import seal


@pytest.fixture
def request_data():
    return dict(gamma=1.4, gas_constant_j_kg_k=287.0,
                reference_pressure_pa=100000.0, reference_density_kg_m3=1.0)


def source(tmp_path, *, dimensions=2, rows=None):
    path = tmp_path / 'native.csv'
    header = ['PointID', 'x', 'y'] + (['z'] if dimensions == 3 else [])
    header += ['Density', 'Momentum_x', 'Momentum_y'] + (['Momentum_z'] if dimensions == 3 else []) + ['Energy']
    if rows is None:
        rows = [[0, 0, 0] + ([0] if dimensions == 3 else []) + [1, 500, 0] + ([0] if dimensions == 3 else []) + [375000],
                [1, 1, 0] + ([0] if dimensions == 3 else []) + [2, 600, 0] + ([0] if dimensions == 3 else []) + [590000]]
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def regions(data):
    return dict(data, upstream={'minimum_m': [-.1, -.1], 'maximum_m': [.1, .1]},
                downstream={'minimum_m': [.9, -.1], 'maximum_m': [1.1, .1]})


def test_physics_and_audit(tmp_path, request_data):
    report = sf.analyze_fields(source(tmp_path), regions(request_data))
    fields = report['region_audit']['upstream']['fields']
    assert fields['pressure_pa']['median'] == pytest.approx(100000)
    assert fields['temperature_k']['median'] == pytest.approx(100000 / 287)
    assert fields['mach']['median'] == pytest.approx(500 / math.sqrt(140000))
    assert fields['dynamic_pressure_pa']['median'] == 125000
    factor = 1 + .2 * (500**2 / 140000)
    assert fields['stagnation_pressure_pa']['median'] == pytest.approx(100000 * factor**3.5)
    assert fields['stagnation_temperature_k']['median'] == pytest.approx(100000 / 287 * factor)
    assert fields['entropy_departure_over_r']['median'] == pytest.approx(0)
    audit = report['region_audit']
    assert audit['sampled_ratios']['pressure_ratio'] == pytest.approx(2)
    assert audit['sampled_ratios']['density_ratio'] == pytest.approx(2)
    assert audit['flow_turn_deg'] == pytest.approx(0)
    assert report['physical_validation'] == 'not_assessed'
    assert report['numerical_acceptance'] == 'not_assessed'
    assert report['solver_execution'] == 'not_performed'


@pytest.mark.parametrize('dimensions', [2, 3])
def test_export_replay_relocation_and_vertices(tmp_path, request_data, dimensions):
    csv_path = source(tmp_path, dimensions=dimensions)
    root = tmp_path / 'bundle'
    result = sf.export_fields(csv_path, sf.SupersonicFieldRequest(**request_data), root)
    assert (root / 'source.csv').read_bytes() == csv_path.read_bytes()
    tree = ET.parse(root / 'fields.vtp')
    piece = tree.find('./PolyData/Piece')
    assert piece.attrib['NumberOfVerts'] == '2'
    assert piece.attrib['NumberOfPolys'] == '0'
    assert piece.find('./Verts/DataArray[@Name="connectivity"]').text == '0 1'
    assert len(piece.find('./Points/DataArray').text.split()) == 6
    moved = tmp_path / 'relocated'
    shutil.move(root, moved)
    csv_path.unlink()
    assert sf.replay_fields(moved)['report'] == result['report']
    with pytest.raises(ValueError, match='fresh'):
        sf.export_fields(moved / 'source.csv', request_data, moved)
    with pytest.raises(ValueError, match='sealed'):
        sf.export_fields(moved / 'source.csv', request_data, moved / 'nested')


@pytest.mark.parametrize('token', ['nan', 'inf', '-inf', 'bad', ''])
def test_nonfinite_and_bad_data(tmp_path, request_data, token):
    path = source(tmp_path)
    path.write_text(path.read_text().replace('500', token, 1))
    with pytest.raises(ValueError):
        sf.analyze_fields(path, request_data)


@pytest.mark.parametrize('point_id', ['0.0', '1e0', '-1', '+1', '9223372036854775808'])
def test_bad_point_ids(tmp_path, request_data, point_id):
    path = source(tmp_path, rows=[[point_id, 0, 0, 1, 500, 0, 375000]])
    with pytest.raises(ValueError, match='PointID'):
        sf.analyze_fields(path, request_data)


@pytest.mark.parametrize('mutation', ['duplicate_id', 'zero_density', 'negative_density', 'zero_pressure', 'negative_pressure', 'empty', 'short_row', 'long_row'])
def test_invalid_rows(tmp_path, request_data, mutation):
    rows = [[0, 0, 0, 1, 500, 0, 375000], [1, 1, 0, 2, 600, 0, 590000]]
    if mutation == 'duplicate_id': rows[1][0] = 0
    if mutation == 'zero_density': rows[0][3] = 0
    if mutation == 'negative_density': rows[0][3] = -1
    if mutation == 'zero_pressure': rows[0][-1] = 125000
    if mutation == 'negative_pressure': rows[0][-1] = 124999
    if mutation == 'empty': rows = []
    if mutation == 'short_row': rows[0].pop()
    if mutation == 'long_row': rows[0].append(1)
    with pytest.raises(ValueError):
        sf.analyze_fields(source(tmp_path, rows=rows), request_data)


@pytest.mark.parametrize('header', ['PointID,x,y,Density,Momentum_x,Momentum_y,Energy,Energy',
    'PointID,x,y,z,Density,Momentum_x,Momentum_y,Energy',
    'PointID,x,y,Density,Momentum_x,Momentum_y,Momentum_z,Energy',
    'PointID,x,y,Density,Momentum_x,Momentum_y,Pressure'])
def test_strict_headers(tmp_path, request_data, header):
    path = tmp_path / 'bad.csv'
    path.write_text(header + '\n')
    with pytest.raises(ValueError, match='headers'):
        sf.analyze_fields(path, request_data)


@pytest.mark.parametrize('key,value', [('gamma', 1), ('gamma', 2.1), ('gamma', '1.4'),
    ('gas_constant_j_kg_k', 0), ('reference_pressure_pa', float('nan')), ('reference_density_kg_m3', -1), ('unknown', 3)])
def test_request_validation(request_data, key, value):
    with pytest.raises(ValidationError):
        sf.SupersonicFieldRequest(**dict(request_data, **{key: value}))


def test_mutated_model_revalidated(tmp_path, request_data):
    request = sf.SupersonicFieldRequest(**request_data)
    request.gamma = 1.0
    with pytest.raises(ValidationError):
        sf.analyze_fields(source(tmp_path), request)


def test_bounds_and_empty_or_overlapping_masks(tmp_path, request_data):
    path = source(tmp_path)
    data = regions(request_data)
    data['downstream'] = data['upstream']
    with pytest.raises(ValueError, match='disjoint'):
        sf.analyze_fields(path, data)
    data = regions(request_data)
    data['downstream']['minimum_m'][0] = 3.0
    data['downstream']['maximum_m'][0] = 4.0
    with pytest.raises(ValueError, match='nonempty'):
        sf.analyze_fields(path, data)
    with pytest.raises(ValueError, match='dimensions'):
        sf.analyze_fields(source(tmp_path, dimensions=3), regions(request_data))
    with pytest.raises(ValidationError):
        sf.AxisAlignedRegion(minimum_m=[1., 0.], maximum_m=[1., 2.])
    with pytest.raises(ValidationError):
        sf.SupersonicFieldRequest(**dict(request_data, upstream=regions(request_data)['upstream']))


def test_analytical_comparison_and_zero_velocity(tmp_path, request_data):
    report = sf.analyze_fields(source(tmp_path), dict(regions(request_data), expected_upstream_mach=2.0, expected_turn_deg=10.0))
    assert report['region_audit']['analytical_oblique_shock']['expected']['pressure_ratio'] == pytest.approx(1.7065786)
    report = sf.analyze_fields(source(tmp_path, rows=[[0, 0, 0, 1, 0, 0, 250000], [1, 1, 0, 1, 0, 0, 250000]]), regions(request_data))
    assert report['region_audit']['flow_turn_deg'] is None


@pytest.mark.parametrize('name', ['source.csv', 'request.json', 'report.json', 'fields.vtp'])
def test_tamper_rejected(tmp_path, request_data, name):
    root = tmp_path / 'bundle'
    sf.export_fields(source(tmp_path), request_data, root)
    with (root / name).open('ab') as stream: stream.write(b' ')
    with pytest.raises(ValueError, match='hash'):
        sf.replay_fields(root)


@pytest.mark.parametrize('name', ['report.json', 'fields.vtp'])
def test_self_resealed_stale_outputs_rejected(tmp_path, request_data, name):
    root = tmp_path / 'bundle'
    sf.export_fields(source(tmp_path), request_data, root)
    if name.endswith('.json'):
        report = json.loads((root / name).read_text())
        report['summary']['sample_count'] = 999
        (root / name).write_text(json.dumps(report))
    else:
        (root / name).write_bytes((root / name).read_bytes().replace(b'pressure_pa', b'fake_pressure'))
    (root / 'receipt.json').unlink()
    seal(root, sf.KIND)
    with pytest.raises(ValueError, match='Recomputed'):
        sf.replay_fields(root)


def test_bounds_and_inventory(tmp_path, request_data, monkeypatch):
    path = source(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(sf, 'MAX_ROWS', 1)
        with pytest.raises(ValueError, match='oversized'): sf.analyze_fields(path, request_data)
    with monkeypatch.context() as patch:
        patch.setattr(sf, 'MAX_TABLE_BYTES', 4)
        with pytest.raises(ValueError, match='oversized'): sf.analyze_fields(path, request_data)
    root = tmp_path / 'bundle'
    sf.export_fields(path, request_data, root)
    (root / 'extra.txt').write_text('extra')
    with pytest.raises(ValueError, match='five'): sf.replay_fields(root)


def test_native_extra_primitives_are_ignored(tmp_path, request_data):
    path = source(tmp_path)
    rows = list(csv.reader(path.read_text().splitlines()))
    rows[0] += ['Pressure', 'Mach', 'Temperature']
    for row in rows[1:]: row += ['1', '99', '2']
    with path.open('w', newline='') as stream: csv.writer(stream).writerows(rows)
    report = sf.analyze_fields(path, regions(request_data))
    assert report['source']['ignored_columns'] == ['Mach', 'Pressure', 'Temperature']
    assert report['region_audit']['upstream']['fields']['pressure_pa']['median'] == pytest.approx(100000)
    assert report['region_audit']['upstream']['fields']['mach']['median'] != 99


def test_vtk_native_reader(tmp_path, request_data):
    vtk = pytest.importorskip('vtk')
    root = tmp_path / 'bundle'
    sf.export_fields(source(tmp_path), request_data, root)
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(str(root / 'fields.vtp'))
    reader.Update()
    data = reader.GetOutput()
    assert data.GetNumberOfPoints() == 2
    assert data.GetNumberOfVerts() == 2
    assert data.GetNumberOfPolys() == 0
    assert data.GetPointData().GetArray('velocity_m_s').GetNumberOfComponents() == 3
    assert data.GetPointData().GetArray('pressure_pa').GetTuple1(0) == pytest.approx(100000)


def test_entropy_reference_and_turned_flow(tmp_path, request_data):
    rows = [[0, 0, 0, 1, 500, 0, 375000], [1, 1, 0, 2, 0, 600, 590000]]
    report = sf.analyze_fields(source(tmp_path, rows=rows), regions(request_data))
    audit = report['region_audit']
    assert audit['flow_turn_deg'] == pytest.approx(90)
    assert audit['downstream']['fields']['entropy_departure_over_r']['median'] == pytest.approx(-math.log(2))


def test_three_dimensional_momentum(tmp_path, request_data):
    path = source(tmp_path, dimensions=3, rows=[[7, 1, 2, 3, 2, 6, 8, 24, 250169]])
    report = sf.analyze_fields(path, request_data)
    assert report['summary']['median_velocity_m_s'] == [3, 4, 12]
    assert report['summary']['fields']['speed_m_s']['median'] == 13
    assert report['summary']['fields']['pressure_pa']['median'] == pytest.approx(100000)


def test_resealed_changed_request_cannot_keep_stale_report(tmp_path, request_data):
    root = tmp_path / 'bundle'
    sf.export_fields(source(tmp_path), request_data, root)
    changed = dict(request_data, gamma=1.3)
    (root / 'request.json').write_text(json.dumps(changed))
    (root / 'receipt.json').unlink()
    seal(root, sf.KIND)
    with pytest.raises(ValueError, match='Recomputed'):
        sf.replay_fields(root)


def test_finite_inputs_with_overflow_are_rejected(tmp_path, request_data):
    path = source(tmp_path, rows=[[0, 0, 0, 1e-300, 1e300, 0, 1e300]])
    with pytest.raises(ValueError):
        sf.analyze_fields(path, request_data)
