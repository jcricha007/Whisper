"""Manufactured topology fixtures; not physical flat-plate qualification."""
import hashlib
import json

import pytest
from typer.testing import CliRunner

from whisper.qualification.capture import verify
from whisper.qualification.cli import app
from whisper.qualification.structured_wall import KNOWN,TMR_35_SHA,audit_structured_wall


def fixture(tmp_path):
    grid=tmp_path/'grid.p2dfmt'
    grid.write_text('1\n3 3\n'+' '.join(map(str,
        [0,1,2,0,1,2,0,1,2, 0,0,0,1,1,1,2,2,2]))+'\n')
    request=tmp_path/'request.json'
    request.write_text(json.dumps({'grid':grid.name,'expected_sha256':hashlib.sha256(grid.read_bytes()).hexdigest(),
        'source':'manufactured software fixture','source_commit':'none','length_unit':'m','wall_name':'surface',
        'wall_row':0,'wall_start_node':0,'wall_stop_node':3,'normal_step':1}))
    return request,grid


def test_audits_structured_rows_without_inventing_layer_count(tmp_path):
    request,grid=fixture(tmp_path)
    report=audit_structured_wall(request,tmp_path/'out')
    assert report['status']=='construction_evidence'
    assert report['topology']['wall_normal_cell_rows_to_opposite_boundary']==2
    assert report['wall']['faces']==2
    assert report['first_off_wall_node_spacing_m']=={'minimum':1.0,'maximum':1.0}
    assert report['applicability']['prismatic_layers']=='not_applicable'
    assert report['provenance']=='operator_declared_unverified'
    assert 'layer_count' not in json.dumps(report)
    assert (tmp_path/'out/native/grid.p2dfmt').read_bytes()==grid.read_bytes()
    verify(tmp_path/'out','structured-wall-evidence')


@pytest.mark.parametrize('change', ['hash','count','fold','concave','mapping','interior','nonfinite'])
def test_rejects_unbound_or_invalid_structured_evidence(tmp_path,change):
    request,grid=fixture(tmp_path);data=json.loads(request.read_text())
    if change=='hash': data['expected_sha256']='0'*64
    elif change=='count': grid.write_text(grid.read_text()+' 1')
    elif change=='fold': grid.write_text(grid.read_text().replace('0 0 0 1 1 1 2 2 2','0 0 0 0 0 0 2 2 2'))
    elif change=='concave': grid.write_text('1\n3 3\n0 1 2 0 .2 2 0 1 2 0 0 0 1 .2 1 2 2 2\n')
    elif change=='mapping': data['wall_stop_node']=4
    elif change=='interior': data['wall_row']=1
    elif change=='nonfinite': grid.write_text(grid.read_text().replace('0 1 2','nan 1 2',1))
    if change not in {'hash','mapping','interior'}: data['expected_sha256']=hashlib.sha256(grid.read_bytes()).hexdigest()
    request.write_text(json.dumps(data))
    with pytest.raises(ValueError): audit_structured_wall(request,tmp_path/'out')
    assert not (tmp_path/'out').exists()


def test_cli_and_official_grid_pin(tmp_path):
    request,_=fixture(tmp_path)
    result=CliRunner().invoke(app,['audit-structured-wall-grid',str(request),'--output',str(tmp_path/'out')])
    assert result.exit_code==0,result.output
    assert TMR_35_SHA=='41c409f49afca8affaafd4a0a49c6ba934eca9007da502fe0c20afbd091500b0'
    assert KNOWN[TMR_35_SHA]['source_commit']=='20a39f549dbff988a6accc421ac84dafc4487695'


def test_rejects_output_beneath_symlink_parent(tmp_path):
    request,_=fixture(tmp_path)
    target=tmp_path/'real';target.mkdir()
    alias=tmp_path/'alias'
    try: alias.symlink_to(target,target_is_directory=True)
    except OSError: pytest.skip('symlink creation is unavailable')
    with pytest.raises(ValueError,match='Symlink evidence root or parent'):
        audit_structured_wall(request,alias/'out')
    assert not (target/'out').exists()


def test_global_overlap_is_explicitly_outside_local_construction_audit(tmp_path):
    request,_=fixture(tmp_path)
    report=audit_structured_wall(request,tmp_path/'out')
    assert report['topology']['global_nonoverlap']=='not_assessed'
    assert 'global overlap is not assessed' in report['applicability']['mesh_validity']


def test_fresh_output_and_seal_drift(tmp_path):
    request,_=fixture(tmp_path);audit_structured_wall(request,tmp_path/'out')
    with pytest.raises(ValueError): audit_structured_wall(request,tmp_path/'out')
    (tmp_path/'out/structured_wall.json').write_text('tampered')
    with pytest.raises(ValueError,match='hash mismatch'): verify(tmp_path/'out','structured-wall-evidence')
