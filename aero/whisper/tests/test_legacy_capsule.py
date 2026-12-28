"""Pure preserved-config admission/evidence; never a real solver or mesher."""
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import pytest
from whisper import legacy_capsule as api
from whisper.captured_project_setup import _encoded
from whisper.owned_su2 import admit_runtime
from whisper.workbench.cfd_run3d import build_run3d_case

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
MARKER_TAG= outer
MARKER_ELEMS= 1
5 1 2 3
'''
ROLES={'aircraft':'wall','outer':'farfield'}
MESH_INFO = {
    'markers': {'aircraft': 1, 'outer': 1},
    'cell_types': {'tetrahedra': 1, 'prisms': 0, 'hexahedra': 0},
}

def digest(raw):return hashlib.sha256(raw).hexdigest()

def config(solver='EULER',**values):
    with patch('whisper.workbench.cfd_run3d.inspect_3d_mesh',return_value=MESH_INFO),patch('whisper.workbench.cfd_run3d.digest',return_value=digest(MESH)):
        text,_=build_run3d_case(Path('mesh.su2'),dict(SOLVER=solver,REF_AREA='1',REF_LENGTH='1',REYNOLDS_LENGTH='1',**values),walls=['aircraft'],farfield=['outer'],symmetry=[])
    return text.encode('ascii')

def admission(raw=None,**kw):
    options=dict(roles=ROLES,confirmed_mesh_frame=True,mesh_reference='mesh.su2');options.update(kw)
    return api.admit_capsule(config() if raw is None else raw,MESH,**options)

def facts(**kw):
    value=dict(status='completed',return_code=0,elapsed_seconds=.1,timed_out=False,root_exited=True,cleanup_verified=True,output_budget_exceeded=False,executable_unchanged=True);value.update(kw);return value

def retained(tmp_path,terminal=None):
    a=admission();out=tmp_path/'capsule';api.stage_capsule(a,out)
    stdout=b'SU2 v8.5.0 "Harrier", The Open-Source CFD Code';stderr=b''
    runtime=admit_runtime(r'C:\SU2\SU2_CFD.exe','1'*64,stdout,stderr,facts())
    for name,data in {'runtime.json':_encoded(runtime),'probe-owner.json':_encoded(facts()),'probe-stdout.log':stdout,'probe-stderr.log':stderr,'terminal.json':_encoded(terminal or facts()),'stdout.log':b'test','stderr.log':b''}.items():(out/name).write_bytes(data)
    return a,out,digest(_encoded(runtime))

@pytest.mark.parametrize('solver,extra',[('EULER',{}),('NAVIER_STOKES',{}),('RANS',{}),('RANS',{'KIND_TURB_MODEL':'SA_NEG'}),('RANS',{'KIND_TURB_MODEL':'SST'})])
def test_existing_generated_models_preserved(solver,extra):
    raw=config(solver,**extra);a=admission(raw)
    before=api.strict_assignments(raw);after=api.strict_assignments(a.config)
    assert after==dict(before,**api.TRANSPORT)
    assert a.original_config==raw
    assert a.record['numerical']==a.record['physical']=='not_assessed'
    assert a.record['original_assignments']==before
    assert a.record['context']['roles']==ROLES
    assert a.record['original_config_sha256']==digest(raw)
    assert a.record['transport_delta']=={}

@pytest.mark.parametrize('line',[b'MACH_NUMBER= .4',b'CONFIG_LIST= (safe.cfg)',b'INLET_FILENAME= inlet.dat',b'MARKER_PYTHON_CUSTOM= (NONE)',b'RESTART_SOL= YES',b'TIME_DOMAIN= YES',b'MESH_OUT_FILENAME= harmless',b'LIBROM_BASE_FILENAME= safe',b'unknown line',b'mach_number= .4',b'ITER= 1 = 2',b'OUTPUT_FILES= (RESTART,\n PARAVIEW)',b'CUSTOM_SETTING= safe'])
def test_bad_or_extra_assignments_refuse(line):
    with pytest.raises(ValueError):admission(config()+b'\n'+line+b'\n')

@pytest.mark.parametrize('key,value',[('SOLVER','INC_RANS'),('KIND_TRANS_MODEL','LM'),('SA_OPTIONS','QCR2000'),('CFL_ADAPT','YES'),('MESH_FILENAME','../mesh.su2'),('CONV_FILENAME','C:\\outside'),('OUTPUT_FILES','(CSV, CUSTOM)'),('VOLUME_OUTPUT','(COORDINATES,../../file)'),('ITER','nan'),('MACH_NUMBER','inf'),('MACH_NUMBER','-1'),('MUSCL_KAPPA_TURB','2'),('SOLUTION_FILENAME','other.dat')])
def test_closed_vocab_and_ranges(key,value):
    raw=config();lines=raw.decode().splitlines();found=False
    for i,line in enumerate(lines):
        if line.split('=',1)[0].strip()==key:lines[i]=key+'= '+value;found=True
    if not found:lines.append(key+'= '+value)
    with pytest.raises(ValueError):admission(('\n'.join(lines)+'\n').encode())

@pytest.mark.parametrize('key',list(api.CONSTANTS))
def test_safety_constants_must_be_present(key):
    raw=b'\n'.join(line for line in config().splitlines() if line.split(b'=',1)[0].strip()!=key.encode())
    with pytest.raises(ValueError,match='Required capsule'):admission(raw)

@pytest.mark.parametrize('options',[{'confirmed_mesh_frame':False},{'execution_mode':'mpi'},{'processes':True},{'threads':0},{'campaign':True},{'roles':{'aircraft':'farfield','outer':'wall'}},{'mesh_reference':'other.su2'}])
def test_context_and_roles_refuse(options):
    with pytest.raises(ValueError):admission(**options)

def test_transport_delta_only_and_comment_preservation():
    raw=config().replace(b'CONV_FILENAME= history',b'CONV_FILENAME= oldhistory % keep my note')
    a=admission(raw)
    assert a.record['transport_delta']=={'CONV_FILENAME':{'original':'oldhistory','captured':'history'}}
    assert b'% keep my note' in a.config and a.original_config==raw

def test_capture_verify_immutable_idempotence(tmp_path):
    a=admission();out=tmp_path/'captured'
    result=api.stage_capsule(a,out)
    assert len(result['launch_files'])==6
    assert api.verify_capsule(out,expected_admission_sha256=result['admission_sha256'])==a
    with pytest.raises(FileExistsError):api.stage_capsule(a,out)
    with pytest.raises(ValueError):api.stage_capsule(replace(a,config=a.config+b'% changed'),tmp_path/'bad')
    (out/'native_case'/'mesh.su2').write_bytes(MESH+b'% changed')
    with pytest.raises(ValueError):api.verify_capsule(out)

def test_input_mutation_and_reserved_stage_refused(tmp_path):
    a=admission();out=tmp_path/'capsule';api.stage_capsule(a,out)
    count=0
    def checkpoint():
        nonlocal count
        count+=1
        if count==9:(out/'original.cfg').write_bytes(config()+b'% changed')
    with pytest.raises(ValueError):api.verify_capsule(out,checkpoint=checkpoint)
    with pytest.raises(ValueError,match='Reserved'):api.stage_capsule(a,tmp_path/'.WHISPER-capsule-stage')

def test_receipt_replay_pins_and_no_scientific_success(tmp_path):
    a,out,runtime_pin=retained(tmp_path)
    receipt=api.build_capsule_receipt(out,facts(),expected_admission_sha256=digest(a.admission_json),expected_runtime_sha256=runtime_pin)
    raw=_encoded(receipt);(out/'receipt.json').write_bytes(raw)
    report=api.inspect_capsule(out,expected_receipt_sha256=digest(raw))
    assert report['integrity']=='passed' and report['execution']=='completed'
    assert report['numerical']==report['physical']=='not_assessed'
    assert report['receipt_binding']=='external_receipt_pin_matched'
    assert api.inspect_capsule(out)['receipt_binding']=='self_consistency_only'
    assert api.build_capsule_receipt(out,facts(),expected_admission_sha256=digest(a.admission_json),expected_runtime_sha256=runtime_pin)==receipt
    (out/'native_case'/'surprise.txt').write_text('new evidence')
    with pytest.raises(ValueError,match='does not replay'):api.inspect_capsule(out)

@pytest.mark.parametrize('terminal',[facts(status='unresolved',return_code=None,root_exited=False,cleanup_verified=False),facts(status='cancelled',return_code=None,root_exited=False)])
def test_unknown_or_neverstarted_cleanup_never_scans_outputs(tmp_path,terminal):
    a,out,runtime_pin=retained(tmp_path,terminal)
    with patch('whisper.bounded_run_evidence.capture_job_snapshot',side_effect=AssertionError('Must not scan')):
        receipt=api.build_capsule_receipt(out,terminal,expected_admission_sha256=digest(a.admission_json),expected_runtime_sha256=runtime_pin)
        assert receipt['evidence_sha256'] is None
        (out/'receipt.json').write_bytes(_encoded(receipt))
        report=api.inspect_capsule(out)
        assert report['integrity']=='metadata_verified'
        assert report['evidence_scope']=='metadata_only'

def test_missing_terminal_and_external_receipt_pin_fail_before_other_reads(tmp_path):
    a=admission();out=tmp_path/'capsule';api.stage_capsule(a,out)
    assert api.inspect_capsule(out)['state']=='staged'
    (out/'ownership-pending.json').write_bytes(_encoded(dict(protocol=1,status='unresolved',cleanup_verified=False)))
    assert api.inspect_capsule(out)['state']=='unresolved'
    with patch.object(api,'verify_capsule',side_effect=AssertionError('Pin must go first')):
        with pytest.raises(ValueError,match='missing'):api.inspect_capsule(out,expected_receipt_sha256='a'*64)
        (out/'receipt.json').write_bytes(b'{}')
        with pytest.raises(ValueError,match='changed'):api.inspect_capsule(out,expected_receipt_sha256='a'*64)

def test_probe_binding_and_terminal_disagreement_refuse(tmp_path):
    a,out,runtime_pin=retained(tmp_path)
    with pytest.raises(ValueError,match='terminal facts'):api.build_capsule_receipt(out,facts(elapsed_seconds=2),expected_admission_sha256=digest(a.admission_json),expected_runtime_sha256=runtime_pin)
    (out/'probe-stdout.log').write_bytes(b'not admitted')
    with pytest.raises(ValueError):api.build_capsule_receipt(out,facts(),expected_admission_sha256=digest(a.admission_json),expected_runtime_sha256=runtime_pin)

@pytest.mark.parametrize('value',[r'\\server\share\capsule',r'\\?\C:\capsule',r'C:\capsule:stream','/tmp/../capsule','/tmp/CON','/tmp/file:stream','relative','/tmp/alias.'])
def test_local_path_refusal_precedes_filesystem(value):
    with patch.object(api,'_no_link_path',side_effect=AssertionError('No filesystem')):
        with pytest.raises(ValueError):api.verify_capsule(value)
        with pytest.raises(ValueError):api.inspect_capsule(value)

def test_saved_accuracy_or_duplicate_stopping_never_loses_campaign():
    for comment in (b'% WHISPER_RUN_STOPPING={"mode":"Accuracy targets"}',
                    b'% WHISPER_RUN_STOPPING={"mode":"SU2 criteria","mode":"Accuracy targets"}',
                    b'% WHISPER_RUN_STOPPING={}\n% WHISPER_RUN_STOPPING={}',
                    b' % WHISPER_RUN_STOPPING={} '):
        with pytest.raises(ValueError):admission(config()+comment+b'\n')
    raw=config()+b'% WHISPER_RUN_STOPPING={"mode":"SU2 criteria","minutes":"120"}\n'
    assert admission(raw).original_config==raw

def test_owner_change_at_capture_entry_blocks_all_output_reads(tmp_path):
    from whisper import bounded_run_evidence as evidence
    a,out,runtime_pin=retained(tmp_path)
    capture=evidence.capture_job_snapshot
    def swap(root,dest,checkpoint):
        (out/'terminal.json').write_bytes(_encoded(facts(status='unresolved',return_code=None,root_exited=False,cleanup_verified=False)))
        return capture(root,dest,checkpoint)
    with patch.object(evidence,'capture_job_snapshot',side_effect=swap),patch.object(evidence,'_read',side_effect=AssertionError('No output read after owner changed')):
        with pytest.raises(ValueError,match='ownership changed'):
            api.build_capsule_receipt(out,facts(),expected_admission_sha256=digest(a.admission_json),expected_runtime_sha256=runtime_pin)


def transfer_config(*,explicit=False):
    from whisper.workbench.cfd_transfer import build_3d_case,TARGET_KEYS
    model={'SOLVER':'RANS','KIND_TURB_MODEL':'SA','SA_OPTIONS':'NEGATIVE'}
    if explicit:model.update(SA_OPTIONS='NONE',KIND_TRANS_MODEL='NONE',FLUID_MODEL='STANDARD_AIR')
    profile={'schema_version':1,'kind':'whisper_2d_calibration','model':model,
        'numerics':{'CFL_NUMBER':'3','CONV_NUM_METHOD_FLOW':'ROE'},
        'turbulence':{'FREESTREAM_NU_FACTOR':4.2},
        'source':{'status':'calibrated_no_holdout','fit_met':True,'observations':[{'mach':.3,'reynolds':1e6,'alpha':2}]}}
    target=dict(zip(TARGET_KEYS,['.5','5','0','280','2000000','.7','1.2','.7','.2','0','0']))
    with patch('whisper.workbench.cfd_transfer.inspect_3d_mesh',return_value=MESH_INFO),patch('whisper.workbench.cfd_transfer.digest',return_value=digest(MESH)):
        text,_=build_3d_case(profile,Path('mesh.su2'),target,walls=['aircraft'],farfield=['outer'],symmetry=[],turbulence=None,reuse_reason='Explicit target reuse assumption',carry_numerics=True)
    return text.encode()


def test_realistic_transfer_missing_safety_setting_refuses_unchanged(tmp_path):
    raw=transfer_config();source=tmp_path/'source.cfg';source.write_bytes(raw)
    with pytest.raises(ValueError,match='Required capsule setting: KIND_TRANS_MODEL=NONE'):
        admission(source.read_bytes())
    assert source.read_bytes()==raw


def test_transfer_with_user_explicit_supported_model_keeps_physics():
    raw=transfer_config(explicit=True);a=admission(raw)
    assert a.original_config==raw
    assert api.strict_assignments(a.config)==dict(api.strict_assignments(raw),**api.TRANSPORT)
    assert a.record['original_assignments']['FREESTREAM_NU_FACTOR']=='4.2'
    assert a.record['original_assignments']['INIT_OPTION']=='REYNOLDS'
    assert a.record['physical']=='not_assessed'


@pytest.mark.parametrize('solver',['EULER','RANS'])
def test_canonical_constant_viscosity_configuration_preserved(tmp_path,solver):
    from whisper.project_setup import ProjectSetup
    from whisper.preparation import configuration
    mesh=tmp_path/'mesh.su2';mesh.write_bytes(MESH)
    setup=ProjectSetup(mesh=str(mesh),confirmed_mesh_frame=True,walls=['aircraft'],farfield=['outer'],solver=solver)
    case,recipe=setup.contracts()
    text,_=configuration(case,mesh,recipe)
    raw=text.encode('ascii');original=digest(raw)
    a=admission(raw)
    assert a.original_config==raw and digest(raw)==original
    before=api.strict_assignments(raw)
    assert before['VISCOSITY_MODEL']=='CONSTANT_VISCOSITY'
    assert before['MU_CONSTANT']=='1.7894e-05'
    assert api.strict_assignments(a.config)==dict(before,**api.TRANSPORT)
    assert a.record['original_assignments']==before
    assert a.record['transport_delta']=={}
    assert a.record['physical']==a.record['numerical']=='not_assessed'


@pytest.mark.parametrize('mu',['1.7894e-05','0.000017894','+1.789400E-5'])
def test_optional_viscosity_pair_retains_raw_scalar_in_dormant_euler(mu):
    raw=config()+('VISCOSITY_MODEL= CONSTANT_VISCOSITY\nMU_CONSTANT= '+mu+'\n').encode()
    a=admission(raw)
    assert a.original_config==raw
    assert a.record['original_assignments']['MU_CONSTANT']==mu
    assert api.strict_assignments(a.config)==dict(api.strict_assignments(raw),**api.TRANSPORT)


@pytest.mark.parametrize('extra',[
    'VISCOSITY_MODEL= CONSTANT_VISCOSITY\n',
    'MU_CONSTANT= 1.7894e-05\n',
    'VISCOSITY_MODEL= SUTHERLAND\nMU_CONSTANT= 1.7894e-05\n',
    'VISCOSITY_MODEL= POLYNOMIAL_VISCOSITY\nMU_CONSTANT= 1.7894e-05\n',
    'VISCOSITY_MODEL= CONSTANT_VISCOSITY\nMU_CONSTANT= (1.7894e-05)\n',
    'VISCOSITY_MODEL= CONSTANT_VISCOSITY\nMU_CONSTANT= (1.7894e-05,2e-05)\n',
    'VISCOSITY_MODEL= CONSTANT_VISCOSITY\nMU_CONSTANT= 1.7894e-05 2e-05\n',
    'VISCOSITY_MODEL= CONSTANT_VISCOSITY\nMU_CONSTANT= 0\n',
    'VISCOSITY_MODEL= CONSTANT_VISCOSITY\nMU_CONSTANT= -1e-5\n',
    'VISCOSITY_MODEL= CONSTANT_VISCOSITY\nMU_CONSTANT= nan\n',
    'VISCOSITY_MODEL= CONSTANT_VISCOSITY\nMU_CONSTANT= inf\n',
    'VISCOSITY_MODEL= CONSTANT_VISCOSITY\nMU_CONSTANT= 1e309\n',
    'VISCOSITY_MODEL= CONSTANT_VISCOSITY\nMU_CONSTANT= 1e-999\n',
    'VISCOSITY_MODEL= CONSTANT_VISCOSITY\nMU_CONSTANT= 1e-5\nSPECIES_INIT= (0.5)\n',
    'VISCOSITY_MODEL= CONSTANT_VISCOSITY\nMU_CONSTANT= 1e-5\nFILENAMES_INTERPOLATOR= (model.dat)\n',
])
def test_viscosity_pair_refusal_does_not_change_source(extra):
    raw=config()+extra.encode();before=raw
    with pytest.raises(ValueError):admission(raw)
    assert raw==before


def test_absent_viscosity_pair_does_not_inject_defaults():
    a=admission()
    assert 'VISCOSITY_MODEL' not in a.record['original_assignments']
    assert 'MU_CONSTANT' not in api.strict_assignments(a.config)


def test_constant_viscosity_pair_does_not_admit_fluid_mixtures():
    raw=config().replace(b'FLUID_MODEL= STANDARD_AIR',b'FLUID_MODEL= FLUID_MIXTURE')
    raw+=b'VISCOSITY_MODEL= CONSTANT_VISCOSITY\nMU_CONSTANT= 1.7894e-05\n'
    with pytest.raises(ValueError,match='Unsupported FLUID_MODEL'):admission(raw)

