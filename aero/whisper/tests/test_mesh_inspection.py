import hashlib
import pytest
from test_preparation_3d import MESH, case3d
from whisper import mesh_inspection as api


def test_structure_digest_suggestions_and_no_authority(monkeypatch):
    import subprocess
    monkeypatch.setattr(subprocess,'Popen',lambda *a,**k:pytest.fail('No process allowed'))
    raw=MESH.encode();report=api.inspect_mesh_bytes(raw)
    assert report==api.inspect_mesh_bytes(raw,expected_sha256=hashlib.sha256(raw).hexdigest())
    assert report['dimension']==3 and report['nodes']==4 and report['cells']==1
    assert {v['name']:v['suggested_role'] for v in report['markers']}=={'body':'wall','outer':'farfield'}
    assert report['units'] is report['frame'] is None and not report['assignments_confirmed']
    assert api.MESH_INSPECTION_PROTOCOL==report['protocol']==1


def test_ambiguous_unknown_unassigned():
    raw=MESH.replace('body','wall-farfield').replace('outer','unrecognized').encode()
    assert all(x['suggested_role'] is None for x in api.inspect_mesh_bytes(raw)['markers'])


@pytest.mark.parametrize('raw',[
    b'',b'x'*1025,b'x'*2049,b'1 '*17,b'x'*129,
    b'NELEM=999999999999',b'NMARK=129',b'NELEM=250000001',
    MESH.replace('NDIME= 3','NDIME= 2').encode(),b'malformed',(MESH+'unexpected trailing junk\n').encode(),(MESH+'UNKNOWN=1\n').encode(),
    MESH.replace('MARKER_TAG= body','MARKER_TAG= NONE').encode(),
    MESH.replace('0 0 0 0','nan 0 0 0').encode(),
], ids=['empty','oversize-bytes','oversize-line','too-many-tokens','oversize-token',
        'oversize-count-token','too-many-markers','oversize-section-count','two-dimensional',
        'malformed','trailing-data','unknown-section','reserved-marker','nonfinite-coordinate'])
def test_invalid_and_bounded(raw,monkeypatch):
    monkeypatch.setattr(api,'MAX_MESH_BYTES',1024)
    with pytest.raises(ValueError):api.inspect_mesh_bytes(raw)


def test_preflight_before_parser(monkeypatch):
    from whisper.workbench import cfd_transfer
    monkeypatch.setattr(cfd_transfer,'inspect_3d_mesh',lambda *a:pytest.fail('Parser reached'))
    with pytest.raises(ValueError):api.inspect_mesh_bytes(b'NELEM=999999999999')
    monkeypatch.setattr(api,'MAX_LINES',2)
    with pytest.raises(ValueError):api.inspect_mesh_bytes(b'%\n%\n%\n')


@pytest.mark.parametrize('roles',[{}, {'body':'wall'}, {'body':'wall','outer':'unassigned'},
    {'body':'wall','outer':'wall'},{'body':'wall','outer':'farfield','extra':'symmetry'}])
def test_roles_require_exact_explicit_assignments(roles):
    raw=MESH.encode()
    with pytest.raises(ValueError):api.validate_marker_roles(raw,hashlib.sha256(raw).hexdigest(),roles)


def test_roles_revalidate_source_and_cancel():
    raw=MESH.encode();digest=hashlib.sha256(raw).hexdigest();roles={'body':'wall','outer':'farfield'}
    assert api.validate_marker_roles(raw,digest,roles)['mesh_sha256']==digest
    with pytest.raises(ValueError,match='changed'):api.validate_marker_roles(raw+b'\n',digest,roles)
    def cancel():raise InterruptedError('cancelled')
    with pytest.raises(InterruptedError):api.inspect_mesh_bytes(raw,checkpoint=cancel)
    calls=0
    def later():
        nonlocal calls
        calls+=1
        if calls==3:raise InterruptedError('cancelled')
    with pytest.raises(InterruptedError):api.inspect_mesh_bytes(raw,checkpoint=later)


def test_inspected_creation_rechecks_bytes_and_keeps_original(case3d,tmp_path):
    from whisper.project_setup import ProjectSetup,create_from_setup
    from whisper.projects import open_project
    path=case3d.parent/'mesh.su2';raw=path.read_bytes();digest=hashlib.sha256(raw).hexdigest()
    setup=ProjectSetup(mesh=str(path),walls=['body'],farfield=['outer'],confirmed_mesh_frame=True)
    output=tmp_path/'project'
    create_from_setup(setup,output,expected_mesh_sha256=digest)
    assert path.read_bytes()==raw and open_project(output)[1].geometry.sha256==digest
    path.write_bytes(raw+b'\n')
    with pytest.raises(ValueError,match='changed'):create_from_setup(setup,tmp_path/'changed',expected_mesh_sha256=digest)
    assert not (tmp_path/'changed').exists()


@pytest.mark.parametrize('kind',['marker_count','marker_token','duplicate','connectivity','truncated'])
def test_structure_boundaries(kind):
    source={'marker_count':MESH.replace('NMARK= 2','NMARK= 1'),
            'marker_token':MESH.replace('body','wall;INCLUDE'),
            'duplicate':MESH.replace('outer','body'),
            'connectivity':MESH.replace('10 0 1 2 3 0','10 0 1 2 9 0'),
            'truncated':MESH[:MESH.rfind('5 1 2 3')]}[kind]
    with pytest.raises(ValueError):api.inspect_mesh_bytes(source.encode())


def test_capture_cancellation_before_write(case3d,tmp_path):
    from whisper.project_setup import ProjectSetup,create_from_setup
    path=case3d.parent/'mesh.su2';digest=hashlib.sha256(path.read_bytes()).hexdigest()
    setup=ProjectSetup(mesh=str(path),walls=['body'],farfield=['outer'],confirmed_mesh_frame=True)
    def cancel():raise InterruptedError('cancelled')
    with pytest.raises(InterruptedError):create_from_setup(setup,tmp_path/'cancelled',expected_mesh_sha256=digest,checkpoint=cancel)
    assert not (tmp_path/'cancelled').exists()


def test_read_rejects_symlink_and_nonregular(tmp_path):
    original=tmp_path/'mesh.su2';original.write_bytes(MESH.encode())
    assert api.read_mesh_bytes(original)==MESH.encode()
    with pytest.raises(ValueError):api.read_mesh_bytes(tmp_path)
    linked=tmp_path/'linked.su2'
    try:linked.symlink_to(original)
    except OSError:pytest.skip('Symlink creation not available.')
    with pytest.raises(ValueError):api.read_mesh_bytes(linked)


@pytest.mark.parametrize('digest',[None,True,'bad','A'*64])
def test_role_validation_requires_exact_digest(digest):
    with pytest.raises(ValueError):api.validate_marker_roles(MESH.encode(),digest,{'body':'wall','outer':'farfield'})

@pytest.mark.parametrize('raw',[b'NELEM=250000001',b'NMARK=129',b'NPOIN=50000001',b'%'*2049,b'%'*129,b'1 '*17])
def test_resource_refusals_are_distinct_from_malformed(raw):
    with pytest.raises(api.MeshInspectionBudgetExceeded):api.inspect_mesh_bytes(raw)

@pytest.mark.parametrize('raw',[b'',b'NELEM=invalid',b'NELEM=3 extra',b'NDIME=2',b'junk',b'NELEM=2\nNPOIN=3'])
def test_malformed_is_not_budget_refusal(raw):
    with pytest.raises(ValueError) as error:api.inspect_mesh_bytes(raw)
    assert not isinstance(error.value,api.MeshInspectionBudgetExceeded)
