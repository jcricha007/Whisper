"""Manufactured format fixtures, NOT native v2606 acceptance."""
import csv
import hashlib
import json

import pytest
from typer.testing import CliRunner
from whisper.qualification.capture import verify
from whisper.qualification.cli import app
import whisper.qualification.openfoam_walls as openfoam_walls
from whisper.qualification.openfoam_walls import Tokens, _face, _geometry, _residual_rows, stage_openfoam_walls
from whisper.slipstream import UPSTREAM_COMMIT


def foam(obj, cls, body):
    return ('/* manufactured fixture */\nFoamFile {version 2.0; format ascii; '
            f'class {cls}; object {obj}; location "constant/polyMesh";}}\n'+body+'\n')


@pytest.fixture
def native_case(tmp_path):
    case = tmp_path/'case'; mesh = case/'constant/polyMesh'; mesh.mkdir(parents=True)
    # Not a closed CFD mesh; export syntax only, not mesh validity/physics.
    files = {
        'points': ('vectorField', '8((0 0 0)(1 0 0)(1 1 0)(0 1 0)(1 0 0)(2 0 0)(2 1 0)(1 1 0))'),
        'faces': ('faceList', '3(4(0 1 2 3)4(4 5 6 7)3(0 1 2))'),
        'owner': ('labelList', '3(0 1 0)'), 'neighbour': ('labelList', '0()'),
        'boundary': ('polyBoundaryMesh', '2(plate {type wall; inGroups 1(wall); nFaces 2; startFace 0;} farfield {type patch; nFaces 1; startFace 2;})'),
    }
    for name, (cls, body) in files.items():
        (mesh/name).write_text(foam(name, cls, body))
    (case/'10').mkdir()
    (case/'10/yPlus').write_text(foam('yPlus', 'volScalarField', '''
    dimensions [0 0 0 0 0 0 0]; internalField uniform 0;
    boundaryField {
        plate {type calculated; value nonuniform List<scalar> 2(0.2 0.8);}
        farfield {type calculated; value uniform 0;}
    }'''))
    request = tmp_path/'request.json'
    request.write_text(json.dumps(dict(case='case', time='10', declared_runtime='software fixture, not native OpenCFD',
        field_provenance='Manufactured values, not solver results.', length_unit='m',
        coordinate='x_over_l', axis='x', origin_m=0, length_m=2)))
    return request, case


def change(case, name, old, new):
    path = case/name; path.write_text(path.read_text().replace(old, new))


def write_receipt(case, **overrides):
    files={'case/'+path.relative_to(case).as_posix():hashlib.sha256(path.read_bytes()).hexdigest()
           for path in case.rglob('*') if path.is_file()}
    record={'format':'whisper-slipstream-evidence','schema_version':'1.0','run_id':case.parent.name,
            'upstream_commit':UPSTREAM_COMMIT,'phase':'done','error':None,'files':files,
            'stages':[{'command':'mpirun -np 2 simpleFoam -parallel','status':'completed','return_code':0}],
            'runtime':{'identities':{'simpleFoam':'a'*64},'unchanged_at_terminal':True}}
    record.update(overrides)
    path=case.parent/'whisper-evidence.json';path.write_text(json.dumps(record));return path


def write_phi(case, dimensions='[0 3 -1 0 0 0 0]', plate='nonuniform List<scalar> 2(-2 2)',
              farfield='uniform 0'):
    (case/'10/phi').write_text(foam('phi','surfaceScalarField',f'''
    dimensions {dimensions}; oriented oriented; internalField nonuniform List<scalar> 0();
    boundaryField {{
        plate {{type calculated; value {plate};}}
        farfield {{type calculated; value {farfield};}}
    }}'''))


def enable_flux(request, case, **changes):
    # Make the two-face plate an open patch and retain one physical wall.
    change(case, 'constant/polyMesh/boundary', 'plate {type wall;', 'plate {type patch;')
    change(case, 'constant/polyMesh/boundary', 'farfield {type patch;', 'farfield {type wall;')
    data=json.loads(request.read_text())
    data.update(flux_patches=['plate'], constant_density_kg_m3=1.25)
    data.update(changes)
    request.write_text(json.dumps(data))


def stage(native_case, tmp_path):
    return stage_openfoam_walls(native_case[0], tmp_path/'stage')


def test_stages_exact_native_bytes_and_partial_tables(native_case, tmp_path):
    before = {p.relative_to(native_case[1]): p.read_bytes() for p in native_case[1].rglob('*') if p.is_file()}
    report = stage(native_case, tmp_path)
    assert report['status'] == 'partial_evidence' and report['capture_run_ready'] is False
    assert report['wall_faces'] == 2 and report['physical_validation'] == 'not_assessed'
    assert not (tmp_path/'stage/wall_samples.csv').exists()
    verify(tmp_path/'stage', 'openfoam-wall-stage')
    for name, contents in before.items():
        assert (native_case[1]/name).read_bytes() == contents
        assert (tmp_path/'stage/native'/name).read_bytes() == contents
    with (tmp_path/'stage/wall_inventory.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert [r['face_id'] for r in rows] == ['0', '1']
    assert [float(r['area_m2']) for r in rows] == [1, 1]
    assert [float(r['x_over_l']) for r in rows] == [.25, .75]


def test_stages_native_centres_mesh_solver_coefficients_and_owned_receipt(native_case, tmp_path):
    request, case = native_case
    (case/'10/C').write_text(foam('C','volVectorField','''
    dimensions [0 1 0 0 0 0 0];
    internalField nonuniform List<vector> 2((0.5 0.5 0.1)(1.5 0.5 0.2));
    boundaryField {
        plate {type calculated; value uniform (0 0 0);}
        farfield {type calculated; value uniform (0 0 0);}
    }'''))
    (case/'log.checkMesh').write_text('''cells: 2
Min volume = 0.25. Max volume = 0.75. Total volume = 1.
Mesh non-orthogonality Max: 12 average: 3
Max skewness = 0.4 OK.
Mesh OK.\n''')
    (case/'log.simpleFoam').write_text('''Time = 1
Solving for Ux, Initial residual = 0.1, Final residual = 0.01
time step continuity errors : sum local = 0.02, global = 0
Time = 2
Solving for Ux, Initial residual = 0.01, Final residual = 0.001
time step continuity errors : sum local = 0.002, global = 0\n''')
    coeff=case/'postProcessing/forceCoeffs1/0';coeff.mkdir(parents=True)
    (coeff/'coefficient.dat').write_text('# Time Cd Cl Cs CmRoll CmPitch CmYaw\n1 .1 .2 0 0 0 0\n2 .09 .21 0 0 0 0\n')
    write_receipt(case)
    report=stage(native_case,tmp_path)
    assert report['runtime_verification']=='verified'
    assert report['observations']['mesh_metrics']['measure_m3']==1
    assert report['observations']['mesh_metrics']['complete'] is True
    assert report['observations']['solver_iterations']==2
    assert report['observations']['coefficient_samples']==2
    assert report['capture_run_ready'] is False
    assert any(item.startswith('measured_layer_count:') for item in report['missing_evidence'])
    assert any(item.startswith('physical_mass_imbalance_fraction:') for item in report['missing_evidence'])
    with (tmp_path/'stage/wall_first_cell_height.csv').open() as stream:
        heights=[float(row['first_cell_height_m']) for row in csv.DictReader(stream)]
    assert heights==pytest.approx([.1,.2])
    assert json.loads((tmp_path/'stage/solver_history.json').read_text())['iterations'][-1]['maximum_initial_residual']==.01
    assert (tmp_path/'stage/coefficient_history.csv').is_file()
    verify(tmp_path/'stage','openfoam-wall-stage')


def test_dimension_aware_volumetric_phi_yields_explicit_mass_balance(native_case, tmp_path):
    request, case = native_case
    enable_flux(request, case)
    write_phi(case)
    report=stage(native_case,tmp_path)
    flux=json.loads((tmp_path/'stage/physical_flux.json').read_text())
    assert flux['status']=='qualified_snapshot' and flux['phi_kind']=='volumetric'
    assert flux['density_convention']=={'kind':'explicit_constant_density','kg_per_m3':1.25}
    assert flux['native_totals']=={'inward':2.0,'outward':2.0,'net_outward':0.0,'reference_throughput':2.0}
    assert flux['mass_totals_kg_s']['inward']==2.5
    assert flux['physical_mass_imbalance_fraction']==0
    assert report['observations']['physical_flux']['status']=='qualified_snapshot'
    assert not any(item.startswith('physical_mass_imbalance_fraction:') for item in report['missing_evidence'])


def test_native_mass_phi_does_not_accept_density_conversion(native_case, tmp_path):
    request, case = native_case
    enable_flux(request, case, solver='rhoSimpleFoam')
    write_phi(case, dimensions='[1 0 -1 0 0 0 0]')
    report=stage(native_case,tmp_path)
    flux=json.loads((tmp_path/'stage/physical_flux.json').read_text())
    assert flux['phi_kind']=='mass' and flux['status']=='unqualified_snapshot'
    assert flux['physical_mass_imbalance_fraction'] is None
    assert flux['qualification_reasons']==['density_conversion_not_applicable_to_mass_phi']
    assert any('density_conversion_not_applicable' in item for item in report['missing_evidence'])


def test_native_mass_phi_is_qualified_without_density_conversion(native_case, tmp_path):
    request, case = native_case
    enable_flux(request, case, solver='rhoSimpleFoam', constant_density_kg_m3=None)
    write_phi(case, dimensions='[1 0 -1 0 0 0 0]')
    stage(native_case,tmp_path)
    flux=json.loads((tmp_path/'stage/physical_flux.json').read_text())
    assert flux['status']=='qualified_snapshot' and flux['phi_kind']=='mass'
    assert flux['density_convention']=={'kind':'native_mass_flux','kg_per_m3':None}
    assert flux['mass_totals_kg_s']['reference_throughput']==2


@pytest.mark.parametrize(('changes','plate','reason'), [
    ({'constant_density_kg_m3':None}, 'nonuniform List<scalar> 2(-2 2)', 'constant_density_not_declared'),
    ({}, 'uniform 0', 'zero_throughput'),
    ({}, 'uniform 2', 'one_sided_transport'),
    ({'solver':'rhoCentralFoam','constant_density_kg_m3':None}, 'nonuniform List<scalar> 2(-2 2)',
     'transient_solver_snapshot_not_time_averaged'),
])
def test_flux_limitations_remain_explicit(native_case, tmp_path, changes, plate, reason):
    request, case = native_case
    enable_flux(request, case, **changes)
    dimensions='[1 0 -1 0 0 0 0]' if changes.get('solver')=='rhoCentralFoam' else '[0 3 -1 0 0 0 0]'
    write_phi(case, dimensions=dimensions, plate=plate)
    stage(native_case,tmp_path)
    flux=json.loads((tmp_path/'stage/physical_flux.json').read_text())
    assert flux['status']=='unqualified_snapshot'
    assert reason in flux['qualification_reasons']
    assert flux['physical_mass_imbalance_fraction'] is None


def test_unknown_flux_classification_is_rejected(native_case, tmp_path):
    request, case = native_case
    data=json.loads(request.read_text());data.update(flux_patches=['farfield'],zero_flux_patches=['ghost'],
                                                    constant_density_kg_m3=1.2)
    request.write_text(json.dumps(data));write_phi(case,plate='uniform 0',farfield='uniform 1')
    with pytest.raises(ValueError,match='Unknown classified flux patch'):
        stage(native_case,tmp_path)


@pytest.mark.parametrize(('dimensions','plate'), [
    ('[0 2 -1 0 0 0 0]', 'nonuniform List<scalar> 2(-2 2)'),
    ('[0 3 -1 0 0 0 0]', 'nonuniform List<scalar> 1(2)'),
    ('[0 3 -1 0 0 0 0]', 'nonuniform List<scalar> 2(-2 nan)'),
])
def test_invalid_phi_dimensions_counts_and_values_are_rejected(native_case, tmp_path, dimensions, plate):
    request, case = native_case
    enable_flux(request, case)
    write_phi(case, dimensions=dimensions, plate=plate)
    with pytest.raises(ValueError): stage(native_case,tmp_path)


def test_missing_phi_internal_field_with_oriented_is_controlled(native_case, tmp_path):
    request, case = native_case
    enable_flux(request, case)
    write_phi(case)
    change(case, '10/phi', 'internalField nonuniform List<scalar> 0();', '')
    with pytest.raises(ValueError,match='Unsupported phi field entries'):
        stage(native_case,tmp_path)
    assert not (tmp_path/'stage').exists()


@pytest.mark.parametrize(('plate','farfield','density','message'), [
    ('nonuniform List<scalar> 2(-1e307 1e308)', 'uniform 1e308', 1.25, 'Aggregate phi transport'),
    ('nonuniform List<scalar> 2(-2 2)', 'uniform 0', 1e308, 'Density conversion'),
])
def test_phi_aggregate_and_density_overflow_rejected_before_output(
        native_case, tmp_path, plate, farfield, density, message):
    request, case = native_case
    enable_flux(request, case, constant_density_kg_m3=density)
    write_phi(case, plate=plate, farfield=farfield)
    with pytest.raises(ValueError,match=message):
        stage(native_case,tmp_path)
    assert not (tmp_path/'stage').exists()


def test_closed_boundary_transport_blocks_flux_qualification(native_case, tmp_path):
    request, case = native_case
    enable_flux(request, case)
    write_phi(case, farfield='uniform 0.01')
    stage(native_case,tmp_path)
    flux=json.loads((tmp_path/'stage/physical_flux.json').read_text())
    assert flux['closed_boundary_check']['passed'] is False
    assert 'closed_boundary_transport_exceeds_declared_relative_tolerance' in flux['qualification_reasons']
    assert flux['physical_mass_imbalance_fraction'] is None


def test_opposite_sign_closed_patch_leak_does_not_cancel(native_case, tmp_path):
    request, case = native_case
    data=json.loads(request.read_text())
    data.update(flux_patches=['farfield'],zero_flux_patches=[],constant_density_kg_m3=1.2)
    request.write_text(json.dumps(data))
    write_phi(case,plate='nonuniform List<scalar> 2(-0.1 0.1)',farfield='uniform 1')
    stage(native_case,tmp_path)
    flux=json.loads((tmp_path/'stage/physical_flux.json').read_text())
    plate=next(row for row in flux['patches'] if row['patch']=='plate')
    assert plate['net_outward']==0 and plate['absolute_transport']==pytest.approx(.2)
    assert flux['closed_boundary_check']['passed'] is False
    assert 'closed_boundary_transport_exceeds_declared_relative_tolerance' in flux['qualification_reasons']


def test_tiny_permitted_closed_flux_is_included_in_domain_imbalance(native_case, tmp_path):
    request, case = native_case
    enable_flux(request, case)
    write_phi(case,farfield='uniform 1e-13')
    stage(native_case,tmp_path)
    flux=json.loads((tmp_path/'stage/physical_flux.json').read_text())
    assert flux['closed_boundary_check']['passed'] is True
    assert flux['native_totals']['net_outward']==pytest.approx(1e-13)
    assert flux['physical_mass_imbalance_fraction']==pytest.approx(5e-14)


def test_receipt_stale_phi_digest_is_rejected(native_case, tmp_path):
    request, case = native_case
    enable_flux(request, case)
    write_phi(case)
    write_receipt(case)
    change(case,'10/phi','2(-2 2)','2(-2 2.1)')
    with pytest.raises(ValueError,match='does not bind admitted source bytes'):
        stage(native_case,tmp_path)
    assert not (tmp_path/'stage').exists()


def test_uniform_and_comment_format(native_case, tmp_path):
    change(native_case[1], '10/yPlus', 'nonuniform List<scalar> 2(0.2 0.8)', 'uniform /* written field */ 0.5')
    stage(native_case, tmp_path)
    with (tmp_path/'stage/wall_yplus.csv').open() as stream:
        assert [float(r['y_plus']) for r in csv.DictReader(stream)] == [.5, .5]


def test_explicit_span_normalization(native_case, tmp_path):
    p = native_case[0]; data = json.loads(p.read_text()); data.update(coordinate='eta', axis='x'); p.write_text(json.dumps(data))
    stage(native_case, tmp_path)
    with (tmp_path/'stage/wall_inventory.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert [float(r['eta']) for r in rows] == [.25, .75]
    assert all(float(r['x_over_l']) == 0 for r in rows)


@pytest.mark.parametrize('name,old,new', [
    ('constant/polyMesh/points', 'format ascii', 'format binary'),
    ('constant/polyMesh/points', '8(', '9('),
    ('constant/polyMesh/points', '(0 0 0)', '(nan 0 0)'),
    ('constant/polyMesh/points', '(0 1 0)', '(0 1 1)'),
    ('constant/polyMesh/faces', '4(0 1 2 3)', '4(0 2 1 3)'),
    ('constant/polyMesh/faces', '4(0 1 2 3)', '4(0 1 2 9)'),
    ('constant/polyMesh/faces', '4(0 1 2 3)', '4(0 1 2 2)'),
    ('constant/polyMesh/owner', '3(0 1 0)', '2(0 1)'),
    ('constant/polyMesh/boundary', 'startFace 2', 'startFace 1'),
    ('constant/polyMesh/boundary', 'farfield {', 'plate {'),
    ('constant/polyMesh/boundary', 'type wall;', 'type wall; type patch;'),
    ('constant/polyMesh/boundary', 'type patch;', 'type cyclic;'),
    ('10/yPlus', 'internalField uniform 0', 'internalField uniform nan'),
    ('10/yPlus', 'internalField uniform 0', 'internalField garbage'),
    ('10/yPlus', 'internalField uniform 0', 'internalField nonuniform List<scalar> 1(0)'),
    ('10/yPlus', 'farfield {type calculated;', 'farfield {type garbage;'),
    ('10/yPlus', 'farfield {type calculated; value uniform 0;', 'farfield {type calculated; value uniform nan;'),
    ('10/yPlus', '2(0.2 0.8)', '1(0.2)'),
    ('10/yPlus', '2(0.2 0.8)', '2(0.2 inf)'),
    ('10/yPlus', '2(0.2 0.8)', '2(0.2 -1)'),
    ('10/yPlus', 'farfield {', 'missing {'),
    ('10/yPlus', 'value nonuniform', 'average nonuniform'),
    ('10/yPlus', 'dimensions [0', 'dimensions [1'),
    ('10/yPlus', 'internalField uniform 0;', '#include "other"\ninternalField uniform 0;'),
    ('10/yPlus', 'internalField uniform 0;', 'internalField $other;'),
    ('10/yPlus', 'internalField uniform 0;', 'internalField uniform 0; /*unterminated'),
])
def test_rejects_unsupported_or_inconsistent_evidence(native_case, tmp_path, name, old, new):
    change(native_case[1], name, old, new)
    with pytest.raises(ValueError): stage(native_case, tmp_path)
    assert not (tmp_path/'stage').exists()


@pytest.mark.parametrize('path', ['processor0', '20/polyMesh', 'constant/dynamicMeshDict'])
def test_rejects_decomposed_or_moving_case(native_case, tmp_path, path):
    (native_case[1]/path).mkdir(parents=True)
    with pytest.raises(ValueError): stage(native_case, tmp_path)


def test_output_fresh_and_outside_case(native_case, tmp_path):
    stage(native_case, tmp_path)
    with pytest.raises(ValueError): stage(native_case, tmp_path)
    with pytest.raises(ValueError): stage_openfoam_walls(native_case[0], native_case[1]/'export')
    assert not (native_case[1]/'export').exists()


@pytest.mark.parametrize('changes', [dict(length_unit='mm'), dict(length_m=0), dict(origin_m=float('nan')),
    dict(axis='-y'), dict(time='../10'), dict(case='../case'), dict(length_m=.1)])
def test_bad_units_paths_or_normalization(native_case, tmp_path, changes):
    p=native_case[0]; data=json.loads(p.read_text()); data.update(changes); p.write_text(json.dumps(data))
    with pytest.raises(ValueError): stage(native_case, tmp_path)


def test_symlink_source_refused(native_case, tmp_path):
    target = native_case[1]/'constant/polyMesh/owner'; other = tmp_path/'real-owner'; target.rename(other)
    try: target.symlink_to(other)
    except OSError: pytest.skip('Symlink creation unavailable')
    with pytest.raises(ValueError): stage(native_case, tmp_path)


def test_size_bound(native_case, tmp_path, monkeypatch):
    monkeypatch.setattr('whisper.qualification.openfoam_walls.MAX_FILE_BYTES', 10)
    with pytest.raises(ValueError, match='oversized'): stage(native_case, tmp_path)


def test_cli_partial_not_qualification(native_case, tmp_path):
    result = CliRunner().invoke(app, ['stage-openfoam-walls', str(native_case[0]), '--output', str(tmp_path/'stage')])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)['capture_run_ready'] is False
    result = CliRunner().invoke(app, ['stage-openfoam-walls', str(native_case[0]), '--output', str(tmp_path/'stage')])
    assert result.exit_code == 2
    result = CliRunner().invoke(app, ['export-openfoam-evidence', str(native_case[0]), '--output', str(tmp_path/'export')])
    assert result.exit_code == 0 and json.loads(result.output)['capture_run_ready'] is False


def test_hash_drift_detected(native_case, tmp_path):
    stage(native_case, tmp_path)
    (tmp_path/'stage/wall_yplus.csv').write_text('tampered')
    with pytest.raises(ValueError, match='hash mismatch'): verify(tmp_path/'stage', 'openfoam-wall-stage')


@pytest.mark.parametrize('path', ['constant/regionProperties', 'constant/fluid/polyMesh', '10/yPlus.gz'])
def test_multiregion_and_compressed_shadow_refused(native_case, tmp_path, path):
    (native_case[1]/path).mkdir(parents=True)
    with pytest.raises(ValueError): stage(native_case, tmp_path)


def test_global_face_ids_after_internal_faces(native_case, tmp_path):
    case = native_case[1]
    change(case, 'constant/polyMesh/faces', '3(4(0 1 2 3)', '4(3(0 1 2)4(0 1 2 3)')
    change(case, 'constant/polyMesh/owner', '3(0 1 0)', '4(0 0 1 0)')
    change(case, 'constant/polyMesh/neighbour', '0()', '1(1)')
    change(case, 'constant/polyMesh/boundary', 'startFace 0', 'startFace 1')
    change(case, 'constant/polyMesh/boundary', 'startFace 2', 'startFace 3')
    stage(native_case, tmp_path)
    with (tmp_path/'stage/wall_inventory.csv').open() as stream:
        assert [r['face_id'] for r in csv.DictReader(stream)] == ['1', '2']


def test_triangle_area_and_centroid(native_case, tmp_path):
    change(native_case[1], 'constant/polyMesh/faces', '4(0 1 2 3)', '3(0 1 2)')
    stage(native_case, tmp_path)
    with (tmp_path/'stage/wall_inventory.csv').open() as stream:
        row = next(csv.DictReader(stream))
    assert float(row['area_m2']) == .5
    assert float(row['x_over_l']) == pytest.approx(1/3)


def test_convex_planar_native_polygon():
    tokens=Tokens(b'5(0 1 2 3 4)');labels=_face(tokens);tokens.done()
    assert labels==[0,1,2,3,4]
    area,center,warp,_=_geometry([(0,0,0),(1,0,0),(1.5,.5,0),(1,1,0),(0,1,0)])
    assert area==pytest.approx(1.25) and center[2]==0 and warp==0


def test_warped_geometry_is_invariant_to_cyclic_and_reversed_vertex_order():
    points=[(0,0,0),(1,0,0),(1,1,.15),(0,1,0)]
    orders=[points,points[1:]+points[:1],list(reversed(points))]
    results=[_geometry(order) for order in orders]
    owner=(.5,.5,.3)
    for result in results[1:]:
        assert result[0]==pytest.approx(results[0][0])
        assert result[1]==pytest.approx(results[0][1])
        assert result[2]==pytest.approx(results[0][2])
        assert abs(sum((owner[i]-result[1][i])*result[3][i] for i in range(3)))==pytest.approx(
            abs(sum((owner[i]-results[0][1][i])*results[0][3][i] for i in range(3))))


def test_repeated_equation_solves_preserve_maximum_and_occurrences():
    rows=_residual_rows('''Time = 1
Solving for p, Initial residual = 0.8, Final residual = 0.1
Solving for p, Initial residual = 1e-6, Final residual = 1e-7
Solving for Ux, Initial residual = 0.2, Final residual = 0.01
time step continuity errors : sum local = 0.01, global = 0
''')
    assert rows[0]['maximum_initial_residual']==.8
    assert rows[0]['equations']['p']==.8
    assert rows[0]['initial_residual_occurrences']['p']==[.8,1e-6]


def test_receipt_must_bind_sources_and_have_typed_runtime(native_case,tmp_path):
    _,case=native_case;path=write_receipt(case)
    data=json.loads(path.read_text());data['files']['case/10/yPlus']='0'*64;path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='does not bind'): stage(native_case,tmp_path)
    assert not (tmp_path/'stage').exists()

    write_receipt(case,runtime={'identities':'not-a-map','unchanged_at_terminal':True})
    with pytest.raises(ValueError,match='runtime identities'): stage(native_case,tmp_path)


def test_failed_receipt_is_retained_but_never_verified(native_case,tmp_path):
    _,case=native_case;write_receipt(case,phase='failed',error='solver failed')
    report=stage(native_case,tmp_path)
    assert report['runtime_verification']=='incomplete'
    assert report['observations']['execution']['phase']=='failed'


@pytest.mark.parametrize('change_receipt',[
    lambda data: data.update(run_id='another-run'),
    lambda data: data.update(upstream_commit='0'*40),
    lambda data: data.update(stages='not-a-list'),
    lambda data: data.update(files=[]),
    lambda data: data.update(files={'case/10/yPlus':1}),
])
def test_malformed_or_mismatched_receipt_is_rejected(native_case,tmp_path,change_receipt):
    _,case=native_case;path=write_receipt(case);data=json.loads(path.read_text())
    change_receipt(data);path.write_text(json.dumps(data))
    with pytest.raises(ValueError): stage(native_case,tmp_path)
    assert not (tmp_path/'stage').exists()


def test_malformed_receipt_json_is_rejected(native_case,tmp_path):
    _,case=native_case;path=write_receipt(case);path.write_text('{')
    with pytest.raises(json.JSONDecodeError): stage(native_case,tmp_path)
    assert not (tmp_path/'stage').exists()


def test_duplicate_receipt_json_keys_are_rejected(native_case,tmp_path):
    _,case=native_case;path=write_receipt(case)
    path.write_text('{"format":"whisper-slipstream-evidence","format":"other"}')
    with pytest.raises(ValueError,match='Duplicate JSON key'): stage(native_case,tmp_path)
    assert not (tmp_path/'stage').exists()


def test_changed_receipt_is_detected_before_output(native_case,tmp_path,monkeypatch):
    _,case=native_case;write_receipt(case)
    original=openfoam_walls._execution_receipt
    def drift(path,solver,raw):
        report,contents=original(path,solver,raw)
        path.write_text(path.read_text()+' ')
        return report,contents
    monkeypatch.setattr(openfoam_walls,'_execution_receipt',drift)
    with pytest.raises(ValueError,match='receipt changed'): stage(native_case,tmp_path)
    assert not (tmp_path/'stage').exists()


def test_receipt_read_and_aggregate_are_bounded(native_case,monkeypatch):
    _,case=native_case;path=write_receipt(case);size=path.stat().st_size
    monkeypatch.setattr(openfoam_walls,'MAX_FILE_BYTES',size-1)
    with pytest.raises(ValueError,match='receipt exceeds'): openfoam_walls._execution_receipt(path,'simpleFoam',{})
    monkeypatch.setattr(openfoam_walls,'MAX_FILE_BYTES',size+1)
    monkeypatch.setattr(openfoam_walls,'MAX_AGGREGATE_BYTES',size-1)
    with pytest.raises(ValueError,match='Aggregate'): openfoam_walls._execution_receipt(path,'simpleFoam',{})


def test_output_symlink_parent_refused(native_case, tmp_path):
    parent = tmp_path/'real'; parent.mkdir()
    alias = tmp_path/'alias'
    try: alias.symlink_to(parent, target_is_directory=True)
    except OSError: pytest.skip('Symlink creation unavailable')
    with pytest.raises(ValueError): stage_openfoam_walls(native_case[0], alias/'new')
    assert list(parent.iterdir()) == []
