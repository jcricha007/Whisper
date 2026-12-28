import csv
import hashlib
import json
import shutil

import pytest
from typer.testing import CliRunner

from whisper.cli import app
from whisper.qualification.capture import capture_benchmark, capture_run, read_json, verify, verify_benchmark
from whisper.qualification.catalog import catalog
from whisper.qualification.review import review_run
from conftest import write_csv, write_json


def alter_csv(path, change):
    with path.open() as stream:
        reader = csv.reader(stream)
        columns = next(reader)
        rows = list(reader)
    change(rows)
    write_csv(path, columns, rows)


def test_offline_reference_capture_and_relocation(tmp_path, sources):
    capture_benchmark('tmr-flatplate-sa', tmp_path/'ref', sources=sources)
    shutil.move(tmp_path/'ref', tmp_path/'moved')
    assert verify_benchmark(tmp_path/'moved', 'tmr-flatplate-sa')['reference_kind'] == 'code_verification'
    data = next((tmp_path/'moved'/'references').rglob('*.dat'))
    data.write_text('changed')
    with pytest.raises(ValueError, match='hash mismatch'):
        verify(tmp_path/'moved')


def test_reference_pin_cannot_be_silently_refreshed(tmp_path, sources):
    (sources/catalog('tmr-onera-m6-2308')['assets'][0]['path']).write_text('different upstream content')
    with pytest.raises(ValueError, match='Pinned reference hash mismatch'):
        capture_benchmark('tmr-onera-m6-2308', tmp_path/'bad', sources=sources)
    assert not (tmp_path/'bad'/'receipt.json').exists()


def test_explicit_reference_download_uses_reviewed_commit(tmp_path, sources, monkeypatch):
    from io import BytesIO
    from whisper.qualification import capture as service
    from whisper.qualification.catalog import COMMIT
    assets = {a['url']:a for a in catalog('tmr-flatplate-sa')['assets']}
    calls = []
    def download(url, timeout):
        calls.append(url)
        assert COMMIT in url and timeout == 10
        return BytesIO((sources/assets[url]['path']).read_bytes())
    monkeypatch.setattr(service, 'urlopen', download)
    capture_benchmark('tmr-flatplate-sa', tmp_path/'ref')
    assert len(calls) == 3


def test_structured_grid_registry_does_not_change_legacy_benchmark_definition():
    paths=[asset['path'] for asset in catalog('tmr-flatplate-sa')['assets']]
    assert paths==['FlatPlate/SA/cf_plate.dat','FlatPlate/SA/cf_convergence.dat',
                   'FlatPlate/SA/flatplate_u+y+.dat']


def test_native_tip_only_patch_has_appropriate_spatial_coverage(tmp_path, exported):
    def mutate(req,p):
        req['walls'].update(required_patches=['surface','tip'], tip_patches=['tip'])
        alter_csv(p/req['files']['wall_inventory'], lambda rows:rows.append(['tip','tip-1','1','.5','1']))
        alter_csv(p/req['files']['wall_samples'], lambda rows:rows.append(['tip','tip-1','.5','.00001','12']))
    capture_run(exported(benchmark='tmr-onera-m6-2308', mutate=mutate), tmp_path/'run')
    report = review_run(tmp_path/'run')
    assert report['walls']['passed']
    assert [r['faces'] for r in report['walls']['regions'] if r['region'].startswith('tip:')] == [1]


def test_pinned_structured_flatplate_uses_distinct_wall_normal_metric(tmp_path, exported, monkeypatch):
    from whisper.qualification.structured_wall import KNOWN
    xrow=[0,.1,.5,.9,1];xs=xrow*3;ys=[0]*5+[.5]*5+[1]*5
    raw=('1\n5 3\n'+' '.join(map(str,xs+ys))+'\n').encode();sha=hashlib.sha256(raw).hexdigest()
    monkeypatch.setitem(KNOWN,sha,{'source':'fixture','source_commit':'fixture','wall_name':'surface',
        'wall_row':0,'wall_start_node':0,'wall_stop_node':5,'normal_step':1,
        'i_nodes':5,'j_nodes':3})
    def mutate(req,p):
        (p/req['files']['mesh']).write_bytes(raw)
        write_json(p/req['files']['mesh_metrics'],{'dimension':2,'cells':8,'measure':1,
            'minimum_cell_measure':.01,'maximum_nonorthogonality_deg':25,'maximum_skewness':.5})
        req['walls'].update(mesh_family='single_block_structured',minimum_wall_normal_cells=2)
        write_csv(p/req['files']['wall_inventory'],['patch','face_id','area_m2','x_over_l','eta'],
            [('surface',f'structured:{i}:{i+1}',xrow[i+1]-xrow[i],(xrow[i+1]+xrow[i])/2,0) for i in range(4)])
        write_csv(p/req['files']['wall_samples'],
            ['patch','face_id','y_plus','first_cell_height_m','wall_normal_cells_to_opposite_boundary'],
            [('surface',f'structured:{i}:{i+1}',.5,.00001,2) for i in range(4)])
    capture_run(exported(cells=8,mutate=mutate),tmp_path/'run')
    walls=review_run(tmp_path/'run')['walls']
    assert walls['passed'] and walls['mesh_family']=='single_block_structured'
    assert walls['structured_grid_provenance']=='catalog_bound'
    assert walls['row_count_is_prismatic_layer_count'] is False
    assert walls['regions'][0]['minimum_wall_normal_cells_to_opposite_boundary']==2
    assert walls['regions'][0]['minimum_prismatic_layers'] is None


def test_unpinned_structured_grid_cannot_pass_as_wall_evidence(tmp_path, exported):
    def mutate(req,p):
        req['walls']['mesh_family']='single_block_structured'
        write_csv(p/req['files']['wall_samples'],
            ['patch','face_id','y_plus','first_cell_height_m','wall_normal_cells_to_opposite_boundary'],
            [('surface',i,.5,.00001,24) for i in range(4)])
    capture_run(exported(mutate=mutate),tmp_path/'run')
    with pytest.raises(ValueError,match='exact pinned 2-D grid'):
        review_run(tmp_path/'run')


@pytest.mark.parametrize('change',['patch','face','coordinate','area'])
def test_pinned_structured_mapping_rejects_invented_wall_inventory(tmp_path,exported,monkeypatch,change):
    from whisper.qualification.structured_wall import KNOWN
    xrow=[0,.1,.5,.9,1];xs=xrow*3;ys=[0]*5+[.5]*5+[1]*5
    raw=('1\n5 3\n'+' '.join(map(str,xs+ys))+'\n').encode();sha=hashlib.sha256(raw).hexdigest()
    monkeypatch.setitem(KNOWN,sha,{'source':'fixture','source_commit':'fixture','wall_name':'surface',
        'wall_row':0,'wall_start_node':0,'wall_stop_node':5,'normal_step':1,'i_nodes':5,'j_nodes':3})
    def mutate(req,p):
        (p/req['files']['mesh']).write_bytes(raw)
        write_json(p/req['files']['mesh_metrics'],{'dimension':2,'cells':8,'measure':1,
            'minimum_cell_measure':.01,'maximum_nonorthogonality_deg':25,'maximum_skewness':.5})
        req['walls'].update(mesh_family='single_block_structured',minimum_wall_normal_cells=2)
        rows=[['surface',f'structured:{i}:{i+1}',xrow[i+1]-xrow[i],(xrow[i+1]+xrow[i])/2,0] for i in range(4)]
        if change=='patch':
            req['walls']['required_patches']=['bogus']
            for row in rows: row[0]='bogus'
        elif change=='face': rows[0][1]='structured:99:100'
        elif change=='coordinate': rows[0][3]=.2
        else: rows[0][2]=.3
        write_csv(p/req['files']['wall_inventory'],['patch','face_id','area_m2','x_over_l','eta'],rows)
        write_csv(p/req['files']['wall_samples'],
            ['patch','face_id','y_plus','first_cell_height_m','wall_normal_cells_to_opposite_boundary'],
            [(row[0],row[1],.5,.00001,2) for row in rows])
    capture_run(exported(cells=8,mutate=mutate),tmp_path/'run')
    with pytest.raises(ValueError,match='pinned grid mapping'):
        review_run(tmp_path/'run')


def test_run_relocation_and_cli_same_service(tmp_path, exported):
    path = exported()
    result = CliRunner().invoke(app, ['qualification','capture-run',str(path),'--output',str(tmp_path/'run')])
    assert result.exit_code == 0, result.output
    shutil.move(tmp_path/'run', tmp_path/'moved')
    report = review_run(tmp_path/'moved')
    assert report['exported_evidence_checks'] == 'passed'
    assert report['physical_validation'] == 'not_assessed'
    assert report['source_authenticity'] == 'exporter_review_required'
    result = CliRunner().invoke(app, ['qualification','review-run',str(tmp_path/'moved')])
    assert json.loads(result.output) == report
    with pytest.raises(ValueError, match='fresh'):
        capture_run(path, tmp_path/'moved')


@pytest.mark.parametrize('name', ['../escape', '/absolute', 'C:/absolute', 'parent\\file'])
def test_nonportable_export_paths_blocked(tmp_path, exported, name):
    path = exported(mutate=lambda r,p:r['files'].update(mesh=name))
    with pytest.raises(ValueError, match='portable relative'):
        capture_run(path, tmp_path/'bad')


def test_symlink_export_blocked(tmp_path, exported):
    path = exported()
    data = read_json(path)
    mesh = path.parent/data['files']['mesh']
    target = path.parent/'real'
    mesh.rename(target)
    try:
        mesh.symlink_to(target)
    except OSError:
        pytest.skip('Symlink creation unavailable on this host.')
    with pytest.raises(ValueError, match='Symlink'):
        capture_run(path, tmp_path/'bad')


@pytest.mark.parametrize('tamper', ['hash', 'extra', 'cached-report'])
def test_inventory_drift_rejected(tmp_path, exported, tamper):
    capture_run(exported(), tmp_path/'run')
    path = tmp_path/'run'/({'hash':'files/history','extra':'unexpected','cached-report':'review.json'}[tamper])
    path.write_text('{"passed":true}')
    with pytest.raises(ValueError, match='mismatch'):
        review_run(tmp_path/'run')


@pytest.mark.parametrize('column,value', [(2,'nan'), (3,'0'), (4,'-1')])
def test_invalid_wall_values_rejected(tmp_path, exported, column, value):
    def mutate(req,p):
        alter_csv(p/req['files']['wall_samples'], lambda rows:rows[0].__setitem__(column,value))
    capture_run(exported(mutate=mutate), tmp_path/'run')
    with pytest.raises(ValueError):
        review_run(tmp_path/'run')


@pytest.mark.parametrize('change', ['missing', 'duplicate'])
def test_probes_and_duplicate_faces_cannot_qualify(tmp_path, exported, change):
    def mutate(req,p):
        alter_csv(p/req['files']['wall_samples'], lambda rows:rows.pop() if change == 'missing' else rows.append(rows[0]))
    capture_run(exported(mutate=mutate), tmp_path/'run')
    with pytest.raises(ValueError, match='exactly cover|Duplicate'):
        review_run(tmp_path/'run')


def test_finite_wing_requires_tip_and_each_span_region(tmp_path, exported):
    def mutate(req,p):
        alter_csv(p/req['files']['wall_inventory'], lambda rows:rows[-1].__setitem__(4,'0.97'))
    capture_run(exported(benchmark='tmr-onera-m6-2308', mutate=mutate), tmp_path/'run')
    report = review_run(tmp_path/'run')
    assert not report['walls']['passed']
    assert report['walls']['regions'][-1]['faces'] == 0
    assert report['gates']['iterations']


def test_area_weighting_and_joint_layer_policy(tmp_path, exported):
    def mutate(req,p):
        alter_csv(p/req['files']['wall_inventory'], lambda rows:rows.append(['surface','extra', '.000001','.05','0']))
        alter_csv(p/req['files']['wall_samples'], lambda rows:rows.append(['surface','extra','100','.00001','0']))
    capture_run(exported(mutate=mutate), tmp_path/'run')
    report = review_run(tmp_path/'run')
    assert report['walls']['passed']
    assert report['walls']['regions'][0]['compliant_area_fraction'] > .999
    assert report['walls']['regions'][0]['minimum_layers'] == 0


@pytest.mark.parametrize('treatment,y,passed', [('wall_function',.5,False), ('wall_function',50,True), ('wall_resolved',50,False)])
def test_wall_treatment_is_explicit(tmp_path, exported, treatment, y, passed):
    def mutate(req,p):
        req['walls']['treatment'] = treatment
        alter_csv(p/req['files']['wall_samples'], lambda rows:[r.__setitem__(2,str(y)) for r in rows])
    capture_run(exported(mutate=mutate), tmp_path/'run')
    assert review_run(tmp_path/'run')['walls']['passed'] is passed


@pytest.mark.parametrize('column,value,gate', [(1,'0.01','residual_absolute'), (2,'2','qoi_stability'), (3,'.1','mass_conservation')])
def test_stable_qoi_does_not_hide_other_numerical_failure(tmp_path, exported, column, value, gate):
    def mutate(req,p):
        alter_csv(p/req['files']['history'], lambda rows:rows[-1].__setitem__(column,value))
    capture_run(exported(mutate=mutate), tmp_path/'run')
    report = review_run(tmp_path/'run')
    assert report['exported_evidence_checks'] == 'failed'
    assert not report['iterations']['gates'][gate]
    assert report['walls']['passed']


def test_wrong_benchmark_conditions_and_unknown_fields_blocked(tmp_path, exported):
    path = exported(mutate=lambda r,p:r['conditions'].update(mach=.3))
    capture_run(path, tmp_path/'run')
    with pytest.raises(ValueError, match='conditions'):
        review_run(tmp_path/'run')
    data = read_json(path)
    data['passed'] = True
    write_json(path, data)
    with pytest.raises(ValueError, match='Extra inputs'):
        capture_run(path, tmp_path/'bad')
