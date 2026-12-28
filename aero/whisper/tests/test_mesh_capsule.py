"""Pure STEP capture tests; fixture is lexical input, never sent to Gmsh."""
from dataclasses import asdict,replace
import hashlib
import pytest
from whisper import mesh_capsule as api
from whisper.workbench.cfd_mesh3d import Mesh3dSettings

STEP=b"ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('test'),'2;1');\nFILE_NAME('part.step','',(''),(''),'','','');\nFILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\nENDSEC;\nDATA;\n#1=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));\nENDSEC;\nEND-ISO-10303-21;\n"

def request(operation='mesh3d'):
    return dict(protocol=1,operation=operation,job_id='job1',source_sha256=hashlib.sha256(STEP).hexdigest(),settings=asdict(Mesh3dSettings()) if operation=='mesh3d' else None)


@pytest.mark.parametrize("pos,label", enumerate(["device", "file ID", "mode", "size", "mtime", "ctime"]))
def test_mesh_inventory_metadata_still_blocks_capture(pos, label):
    original = (0, 1, 2, 3, 4, 5)
    changed = list(original)
    changed[pos] += 10
    with pytest.raises(ValueError) as error:
        api._check_output_inventory({"": original, "mesh.su2": original},
                                    {"": tuple(changed), "mesh.su2": tuple(changed)}, "during")
    assert f"changed {label} at 'outputs/mesh.su2'" in str(error.value)


@pytest.mark.parametrize("mutation,pass_number,detail", [
    ("add", 1, "added at 'outputs/new.json'"),
    ("remove", 1, "removed at 'outputs/mesh.su2'"),
    ("add", 2, "added at 'outputs/new.json'"),
    ("digest", 2, "Digest mismatch at 'outputs/mesh.su2'"),
])
def test_mesh_capture_preserves_refusal_and_identifies_member(tmp_path, monkeypatch, mutation, pass_number, detail):
    from whisper import bounded_run_evidence as bounded
    folder = tmp_path / "outputs"
    folder.mkdir()
    mesh = folder / "mesh.su2"
    mesh.write_bytes(b"fixture")
    capture = bounded.stream_capture
    calls = []

    def change(*args):
        digest = capture(*args)
        calls.append(True)
        if len(calls) == pass_number:
            if mutation == "add":
                (folder / "new.json").write_text("{}")
            elif mutation == "remove":
                mesh.unlink()
            else:
                return "0" * 64
        return digest

    monkeypatch.setattr(bounded, "stream_capture", change)
    with pytest.raises(ValueError) as error:
        api._capture_outputs(tmp_path, None, lambda: None)
    assert detail in str(error.value) and str(tmp_path) not in str(error.value)
    assert len(calls) == pass_number

@pytest.mark.parametrize('operation',['mesh3d','measure_step'])
def test_exact_source_request_staging_and_replay(tmp_path,operation):
    req=request(operation);a=api.admit_mesh(STEP,req);out=tmp_path/'mesh'
    assert a.step_bytes==STEP and a.record['operation']==operation
    assert a.record['numerical']==a.record['physical']=='not_assessed'
    pins=api.stage_mesh(a,out)
    assert len(pins['files'])==3
    assert (out/'inputs/source.step').read_bytes()==STEP
    assert api.verify_mesh(out,expected_admission_sha256=pins['admission_sha256'])==a
    with pytest.raises(FileExistsError):api.stage_mesh(a,out)
    with pytest.raises(ValueError):api.stage_mesh(replace(a,step_bytes=STEP+b'changed'),tmp_path/'bad')

@pytest.mark.parametrize('feature',[b'EXTERNAL_SOURCE',b'DOCUMENT_FILE',b'APPLIED_EXTERNAL_IDENTIFICATION_ASSIGNMENT',b'REFERENCE',b'ANCHOR',b'INCLUDE'])
def test_external_feature_families_refused(feature):
    raw=STEP.replace(b'#1=',b'#2='+feature+b"('target');\n#1=")
    with pytest.raises(ValueError,match='external-reference'):api.inspect_step_bytes(raw)

@pytest.mark.parametrize('raw',[b'',b'not step',STEP+b'\x00',STEP+b'\xff',STEP.replace(b'LENGTH_UNIT',b'OTHER_UNIT'),STEP.replace(b'DATA;',b'DATA;DATA;'),STEP.replace(b'END-ISO-10303-21;',b''),STEP.replace(b"'part.step'",b"'unterminated")])
def test_unsupported_or_incomplete_step_refuses(raw):
    with pytest.raises(ValueError):api.inspect_step_bytes(raw)

def test_header_strings_are_not_followed_or_treated_as_entity_instructions():
    raw=STEP.replace(b'part.step',b'C:\\original\\part.step').replace(b"'test'",b"'EXTERNAL_SOURCE is just a product label'")
    assert api.inspect_step_bytes(raw)['output_units']=='m'

@pytest.mark.parametrize('changes',[{'protocol':True},{'operation':'arbitrary'},{'job_id':'../source'},{'source_sha256':'0'*64},{'source':'other.step'}])
def test_request_cannot_supply_execution_or_source_authority(changes):
    req=request();req.update(changes)
    with pytest.raises(ValueError):api.admit_mesh(STEP,req)

@pytest.mark.parametrize('field,value',[('max_seconds',604801),('max_nodes',50000001),('max_cells',250000001),('threads',257),('threads',True),('body_size_mm','30'),('layer_mode','prisms'),('layer_geometry_policy','custom'),('max_seconds',float('nan'))])
def test_settings_are_preserved_or_refused_never_reduced(field,value):
    req=request();req['settings'][field]=value
    with pytest.raises(ValueError):api.admit_mesh(STEP,req)
    assert req['settings'][field] is value

def test_measurement_never_accepts_meshing_settings():
    req=request('measure_step');req['settings']={}
    with pytest.raises(ValueError):api.admit_mesh(STEP,req)

def test_pending_legacy_values_cannot_trigger_measurement():
    req=request();req['settings']['body_size_fraction']='.03'
    with pytest.raises(ValueError,match='legacy relative'):api.admit_mesh(STEP,req)

def test_private_stage_names_and_mutated_sources_refuse(tmp_path):
    a=api.admit_mesh(STEP,request())
    with pytest.raises(ValueError):api.stage_mesh(a,tmp_path/'.WHISPER-mesh-stage-hidden')
    out=tmp_path/'mesh';api.stage_mesh(a,out)
    (out/'inputs/source.step').write_bytes(STEP.replace(b'.MILLI.',b'.CENTI.'))
    with pytest.raises(ValueError):api.verify_mesh(out)


def facts(**changes):
    result=dict(status='completed',return_code=0,elapsed_seconds=.1,timed_out=False,root_exited=True,cleanup_verified=True,output_budget_exceeded=False,executable_unchanged=True,runtime_unchanged=True)
    result.update(changes);return result


def prepared_evidence(tmp_path,termination=None,operation='measure_step'):
    from whisper.captured_project_setup import _encoded
    req=request(operation);a=api.admit_mesh(STEP,req);out=tmp_path/'run';api.stage_mesh(a,out)
    runtime=dict(protocol=1,kind='whisper-owned-mesh-runtime',python_version='3.12.10',executable=r'C:\Python\python.exe',executable_sha256='1'*64,
        versions=dict(gmsh='4.15.2',numpy='2.3.5',whisper='test'),files=[dict(path=r'C:\Python\python312.dll',sha256='2'*64)],source_files=[dict(path=r'C:\Python\Lib\gmsh.py',sha256='3'*64)],
        import_roots={k:'C:/Python/'+k for k in ('stdlib','stdlib_dlls','site','whisper','gmsh_dll')},worker_files=list(api.WORKER_FILES))
    runtime_raw=_encoded(runtime);runtime_hash=hashlib.sha256(runtime_raw).hexdigest();admission_hash=hashlib.sha256(a.admission_json).hexdigest()
    gate=dict(protocol=1,runtime_sha256=runtime_hash,inputs={'request.json':hashlib.sha256(a.request_json).hexdigest(),'admission.json':admission_hash,'inputs/source.step':req['source_sha256']})
    result=dict(protocol=1,operation='measure_step',job_id=req['job_id'],request_sha256=gate['inputs']['request.json'],source_sha256=req['source_sha256'],settings=None,status='completed',payload=dict(reference_length_m=2.,definition='max_bbox_extent',units='m'),error='')
    for name,raw in {'runtime.json':runtime_raw,'terminal.json':_encoded(termination or facts()),'gate.json':_encoded(gate),'bootstrap.py':b'# synthetic bootstrap, never executed','outputs/result.json':_encoded(result),'stdout.log':b'synthetic\n','stderr.log':b''}.items():(out/name).write_bytes(raw)
    return a,out,admission_hash,runtime_hash


def test_measurement_receipt_pinned_replay_and_no_payload_read(tmp_path,monkeypatch):
    from whisper.captured_project_setup import _encoded
    a,out,ap,rp=prepared_evidence(tmp_path)
    (out/'_payload').mkdir();(out/'_payload'/'never_read').write_text('Not an execution output')
    receipt=api.build_mesh_receipt(out,facts(),expected_admission_sha256=ap,expected_runtime_sha256=rp)
    raw=_encoded(receipt);(out/'mesh_receipt.json').write_bytes(raw)
    report=api.inspect_mesh(out,expected_receipt_sha256=hashlib.sha256(raw).hexdigest())
    assert report['integrity']=='passed' and report['result']['payload']['reference_length_m']==2
    assert report['numerical']==report['physical']=='not_assessed'
    assert report['receipt_binding']=='external_receipt_pin_matched'
    assert report['eligible_for_run'] is False
    assert not any('_payload' in key for key in receipt['evidence_sha256'])
    (out/'_payload'/'never_read').write_text('Excluded payload: stored runtime hashes only, not a new attestation')
    assert api.inspect_mesh(out)['receipt_binding']=='self_consistency_only'

@pytest.mark.parametrize('termination',[facts(status='unresolved',return_code=None,root_exited=False,cleanup_verified=False),facts(status='cancelled',return_code=None,root_exited=False)])
def test_unresolved_neverstarted_has_no_output_authority(tmp_path,monkeypatch,termination):
    from whisper.captured_project_setup import _encoded
    _,out,ap,rp=prepared_evidence(tmp_path,termination)
    monkeypatch.setattr(api,'_capture_outputs',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('No output read')))
    receipt=api.build_mesh_receipt(out,termination,expected_admission_sha256=ap,expected_runtime_sha256=rp)
    assert receipt['evidence_scope']=='metadata_only' and receipt['summary']['result'] is None
    (out/'mesh_receipt.json').write_bytes(_encoded(receipt))
    assert api.inspect_mesh(out)['integrity']=='metadata_verified'


def test_accepted_pin_checked_before_other_source_reads(tmp_path,monkeypatch):
    _,out,_,_=prepared_evidence(tmp_path)
    monkeypatch.setattr(api,'verify_mesh',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('Pin first')))
    with pytest.raises(ValueError,match='missing'):api.inspect_mesh(out,expected_receipt_sha256='0'*64)
    (out/'mesh_receipt.json').write_text('{}')
    with pytest.raises(ValueError,match='changed'):api.inspect_mesh(out,expected_receipt_sha256='0'*64)


def test_owner_change_prevents_output_read(tmp_path,monkeypatch):
    from whisper.captured_project_setup import _encoded
    _,out,ap,rp=prepared_evidence(tmp_path)
    real=api._capture_outputs
    def changed(root,dest,checkpoint):
        (out/'terminal.json').write_bytes(_encoded(facts(status='unresolved',return_code=None,root_exited=False,cleanup_verified=False)))
        return real(root,dest,checkpoint)
    monkeypatch.setattr(api,'_capture_outputs',changed)
    with pytest.raises(ValueError,match='ownership or runtime'):api.build_mesh_receipt(out,facts(),expected_admission_sha256=ap,expected_runtime_sha256=rp)

@pytest.mark.parametrize('field,value',[('source_sha256','0'*64),('request_sha256','0'*64),('settings',{}),('payload',{'reference_length_m':0,'definition':'max_bbox_extent','units':'m'})])
def test_forged_measurement_result_refuses(tmp_path,field,value):
    import json
    from whisper.captured_project_setup import _encoded
    _,out,ap,rp=prepared_evidence(tmp_path)
    p=out/'outputs/result.json';result=json.loads(p.read_bytes());result[field]=value;p.write_bytes(_encoded(result))
    with pytest.raises(ValueError):api.build_mesh_receipt(out,facts(),expected_admission_sha256=ap,expected_runtime_sha256=rp)


def test_runtime_change_cannot_be_completed():
    with pytest.raises(ValueError):api.validate_mesh_termination(facts(runtime_unchanged=False))


def test_output_change_during_summary_replay_refuses(tmp_path,monkeypatch):
    _,out,ap,rp=prepared_evidence(tmp_path)
    original=api._result
    def change(*a,**kw):
        result=original(*a,**kw);(out/'outputs'/'late.txt').write_text('mutation');return result
    monkeypatch.setattr(api,'_result',change)
    with pytest.raises(ValueError,match='outputs changed'):api.build_mesh_receipt(out,facts(),expected_admission_sha256=ap,expected_runtime_sha256=rp)

MESH=b'''NDIME= 3
NELEM= 1
10 0 1 2 3 0
NPOIN= 4
0 0 0 0
1 0 0 1
0 1 0 2
0 0 1 3
NMARK= 2
MARKER_TAG= aircraft
MARKER_ELEMS= 1
5 0 1 2
MARKER_TAG= farfield
MARKER_ELEMS= 1
5 1 2 3
'''

def mesh_evidence(tmp_path,*,large=False,incomplete=False):
    import json
    from whisper.captured_project_setup import _encoded
    terminal=facts(status='failed',return_code=2) if incomplete else facts()
    a,out,ap,rp=prepared_evidence(tmp_path,terminal,operation='mesh3d');req=json.loads(a.request_json)
    mesh=MESH+(b'%'*(16*1024*1024)) if large else MESH
    digest=hashlib.sha256(mesh).hexdigest()
    metadata=dict(status='incomplete' if incomplete else 'completed',job_id=req['job_id'],mesh_path=r'C:\DO_NOT_READ\other.su2',mesh_sha256=digest,settings=req['settings'],source={'sha256':req['source_sha256'],'path':r'C:\DO_NOT_READ\source.step'},topology=dict(dimension=3,nodes=4,cells=1,markers={'aircraft':1,'farfield':1}),minimum_signed_quality=.1,warnings=[])
    raw=_encoded(metadata);(out/'outputs/mesh_metadata.json').write_bytes(raw);(out/'outputs/mesh.su2').write_bytes(mesh)
    result=dict(protocol=1,operation='mesh3d',job_id=req['job_id'],request_sha256=hashlib.sha256(a.request_json).hexdigest(),source_sha256=req['source_sha256'],settings=req['settings'],status=metadata['status'],payload=dict(mesh_sha256=digest,metadata_sha256=hashlib.sha256(raw).hexdigest(),mesh_path='outputs/mesh.su2'),error='')
    (out/'outputs/result.json').write_bytes(_encoded(result))
    return a,out,ap,rp,terminal

@pytest.mark.parametrize('large,incomplete',[(False,False),(True,False),(False,True)])
def test_mesh_structural_handoff_is_distinct_from_hash_verified_retention(tmp_path,large,incomplete):
    from whisper.captured_project_setup import _encoded
    a,out,ap,rp,terminal=mesh_evidence(tmp_path,large=large,incomplete=incomplete)
    receipt=api.build_mesh_receipt(out,terminal,expected_admission_sha256=ap,expected_runtime_sha256=rp)
    (out/'mesh_receipt.json').write_bytes(_encoded(receipt));report=api.inspect_mesh(out)
    assert report['eligible_for_run'] is (not large and not incomplete)
    assert report['structural_status']==('not_assessed_size_limit' if large else 'passed')
    assert report['mesh_metadata']['mesh_path']==r'C:\DO_NOT_READ\other.su2'  # provenance text, never read authority
    assert report['numerical']==report['physical']=='not_assessed'


def test_result_cannot_select_arbitrary_mesh_path(tmp_path):
    import json
    from whisper.captured_project_setup import _encoded
    a,out,ap,rp,terminal=mesh_evidence(tmp_path)
    result=json.loads((out/'outputs/result.json').read_bytes());result['payload']['mesh_path']='../elsewhere.su2'
    (out/'outputs/result.json').write_bytes(_encoded(result))
    with pytest.raises(ValueError,match='fixed mesh output'):api.build_mesh_receipt(out,terminal,expected_admission_sha256=ap,expected_runtime_sha256=rp)


def test_outputs_symlink_refuses_without_following(tmp_path):
    _,out,ap,rp=prepared_evidence(tmp_path);target=tmp_path/'outside';target.write_text('private')
    try:(out/'outputs/link').symlink_to(target)
    except OSError:pytest.skip('Symlink privileges unavailable')
    with pytest.raises(ValueError):api.build_mesh_receipt(out,facts(),expected_admission_sha256=ap,expected_runtime_sha256=rp)


def test_delimiter_flood_hits_preallocation_record_budget(monkeypatch):
    monkeypatch.setattr(api,'MAX_STEP_RECORDS',32)
    with pytest.raises(ValueError,match='record budget'):
        api.inspect_step_bytes(b';'*33)

@pytest.mark.parametrize('kind',['count','lines','malformed'])
def test_former_structural_budgets_now_pass_but_malformed_refuses(tmp_path,kind):
    import json
    from whisper.captured_project_setup import _encoded
    a,out,ap,rp,terminal=mesh_evidence(tmp_path)
    mesh=MESH
    nodes=4
    if kind=='count':
        nodes=250001
        mesh=MESH.replace(b'NPOIN= 4',b'NPOIN= 250001').replace(b'NMARK= 2',b''.join(f'0 0 0 {i}\n'.encode() for i in range(4,250001))+b'NMARK= 2')
    elif kind=='lines':mesh+=b'%\n'*250001
    else:mesh=MESH.replace(b'10 0 1 2 3 0',b'10 0 1 2 9 0')
    assert len(mesh)<16*1024*1024
    digest=hashlib.sha256(mesh).hexdigest()
    metadata=json.loads((out/'outputs/mesh_metadata.json').read_bytes())
    metadata['mesh_sha256']=digest;metadata['topology']['nodes']=nodes
    raw=_encoded(metadata)
    (out/'outputs/mesh_metadata.json').write_bytes(raw);(out/'outputs/mesh.su2').write_bytes(mesh)
    result=json.loads((out/'outputs/result.json').read_bytes())
    result['payload'].update(mesh_sha256=digest,metadata_sha256=hashlib.sha256(raw).hexdigest())
    (out/'outputs/result.json').write_bytes(_encoded(result))
    if kind=='malformed':
        with pytest.raises(ValueError):api.build_mesh_receipt(out,terminal,expected_admission_sha256=ap,expected_runtime_sha256=rp)
        return
    receipt=api.build_mesh_receipt(out,terminal,expected_admission_sha256=ap,expected_runtime_sha256=rp)
    (out/'mesh_receipt.json').write_bytes(_encoded(receipt))
    report=api.inspect_mesh(out)
    assert report['structural_status']=='passed'
    assert report['eligible_for_run'] is True
    assert report['mesh_metadata']['mesh_sha256']==digest
