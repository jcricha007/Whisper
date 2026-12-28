"""Closed SU2 8.5 single-process 3D capsule admission. Never starts a process.

Preserves original settings, not a canonical recipe or scientific qualification.
Trusted local single-writer workflow; filesystem checks are not a sandbox.
"""
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import tempfile

from .captured_project_setup import _read, _encoded, _no_link_path, _publish_no_replace
from .mesh_inspection import validate_marker_roles, MAX_MESH_BYTES

LEGACY_CAPSULE_PROTOCOL = 1
MAX_CONFIG_BYTES = 256 * 1024
MAX_RECORD_BYTES = 1024 * 1024
TRANSPORT = {'MESH_FILENAME': 'mesh.su2', 'CONV_FILENAME': 'history',
             'VOLUME_FILENAME': 'flow', 'SURFACE_FILENAME': 'surface_flow',
             'RESTART_FILENAME': 'restart_flow'}
CONSTANTS = {'MATH_PROBLEM': 'DIRECT', 'RESTART_SOL': 'NO', 'TIME_DOMAIN': 'NO',
    'MESH_FORMAT': 'SU2', 'SYSTEM_MEASUREMENTS': 'SI', 'REF_DIMENSIONALIZATION': 'DIMENSIONAL',
    'FREESTREAM_OPTION': 'TEMPERATURE_FS', 'KIND_TRANS_MODEL': 'NONE'}
ENUMS = {
    'SOLVER': {'EULER','NAVIER_STOKES','RANS'}, 'FLUID_MODEL': {'STANDARD_AIR','IDEAL_GAS'},
    'INIT_OPTION': {'TD_CONDITIONS','REYNOLDS'}, 'KIND_TURB_MODEL': {'NONE','SA','SA_NEG','SST'},
    'SA_OPTIONS': {'NONE'}, 'SST_OPTIONS': {'NONE'},
    'VISCOSITY_MODEL': {'CONSTANT_VISCOSITY'},
    'NUM_METHOD_GRAD': {'GREEN_GAUSS','WEIGHTED_LEAST_SQUARES'},
    'CONV_NUM_METHOD_FLOW': {'JST','JST_MAT','ROE','HLLC','AUSMPLUSUP'},
    'MUSCL_FLOW': {'YES','NO'}, 'SLOPE_LIMITER_FLOW': {'VENKATAKRISHNAN','BARTH_JESPERSEN','NONE'},
    'TIME_DISCRE_FLOW': {'EULER_IMPLICIT','RUNGE-KUTTA_EXPLICIT'},
    'LINEAR_SOLVER': {'FGMRES','BCGSTAB','CONJUGATE_GRADIENT'},
    'LINEAR_SOLVER_PREC': {'ILU','LU_SGS','JACOBI'}, 'CFL_ADAPT': {'NO'}, 'MGCYCLE': {'V_CYCLE'},
    'CONV_NUM_METHOD_TURB': {'SCALAR_UPWIND'}, 'MUSCL_TURB': {'YES','NO'},
    'SLOPE_LIMITER_TURB': {'VENKATAKRISHNAN','VENKATAKRISHNAN_WANG','BARTH_JESPERSEN','NISHIKAWA_R3','NISHIKAWA_R4','NISHIKAWA_R5','NONE'},
    'TIME_DISCRE_TURB': {'EULER_IMPLICIT','EULER_EXPLICIT'}, 'TABULAR_FORMAT': {'CSV'},
    'SOLUTION_FILENAME': {'solution_flow'},
}
POSITIVE = set('MU_CONSTANT MACH_NUMBER FREESTREAM_PRESSURE FREESTREAM_TEMPERATURE GAMMA_VALUE GAS_CONSTANT REYNOLDS_NUMBER REYNOLDS_LENGTH REF_AREA REF_LENGTH FREESTREAM_NU_FACTOR FREESTREAM_TURBULENCEINTENSITY FREESTREAM_TURB2LAMVISCRATIO CFL_NUMBER LINEAR_SOLVER_ERROR CONV_CAUCHY_EPS CENTRAL_JACOBIAN_FIX_FACTOR CFL_REDUCTION_TURB'.split())
SIGNED = set('AOA SIDESLIP_ANGLE REF_ORIGIN_MOMENT_X REF_ORIGIN_MOMENT_Y REF_ORIGIN_MOMENT_Z CONV_RESIDUAL_MINVAL MUSCL_KAPPA_TURB'.split())
NONNEGATIVE = {'ENTROPY_FIX_COEFF'}
INTEGERS = {'ITER':1,'LINEAR_SOLVER_ITER':1,'MGLEVEL':0,'CONV_STARTITER':0,'CONV_CAUCHY_ELEMS':1,'OUTPUT_WRT_FREQ':1,'HISTORY_WRT_FREQ_INNER':1}
TUPLES = {'JST_SENSOR_COEFF':2,'CFL_ADAPT_PARAM':4}
GROUPS = {
    'OUTPUT_FILES': {'RESTART','PARAVIEW','SURFACE_PARAVIEW_ASCII','SURFACE_CSV'},
    'HISTORY_OUTPUT': {'ITER','RMS_RES','AERO_COEFF'},
    'VOLUME_OUTPUT': {'COORDINATES','SOLUTION','PRIMITIVE','Y_PLUS'},
    'SCREEN_OUTPUT': {'INNER_ITER','WALL_TIME','RMS_RES','LIFT','DRAG'},
    'CONV_FIELD': {'RMS_DENSITY','RMS_MOMENTUM-X','RMS_MOMENTUM-Y','RMS_MOMENTUM-Z','RMS_ENERGY','RMS_NU_TILDE','RMS_TKE','RMS_DISSIPATION','RMS_RES','LIFT','DRAG','MOMENT_X','MOMENT_Y','MOMENT_Z'},
}
MARKERS = {'MARKER_EULER','MARKER_HEATFLUX','MARKER_ISOTHERMAL','MARKER_FAR','MARKER_SYM','MARKER_MONITORING','MARKER_PLOTTING'}
ALLOWED = set(CONSTANTS)|set(ENUMS)|POSITIVE|SIGNED|NONNEGATIVE|set(INTEGERS)|set(TUPLES)|set(GROUPS)|MARKERS|set(TRANSPORT)
_SHA = re.compile(r'[a-f0-9]{64}\Z')
_TOKEN = re.compile(r'[A-Za-z][A-Za-z0-9_.-]{0,127}\Z')
_NUMBER = re.compile(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z')
FILES = ('admission.json','original.cfg','inputs/case.cfg','inputs/mesh.su2','native_case/case.cfg','native_case/mesh.su2')


def _hash(raw): return hashlib.sha256(raw).hexdigest()


def local_capsule_path(value):
    """Lexical local absolute-path admission before any filesystem access."""
    raw=os.fspath(value)
    if type(raw)is not str or not raw or len(raw)>32767 or any(ord(c)<32 for c in raw):
        raise ValueError('Capsule paths require bounded local absolute strings.')
    windows=PureWindowsPath(raw);path=Path(raw)
    if raw.startswith(('//','\\\\')) or windows.drive.startswith('\\') or '..' in path.parts or '..' in windows.parts or not path.is_absolute() or windows.drive and os.name!='nt':
        raise ValueError('Capsule paths refuse traversal, UNC, device and nonlocal namespaces.')
    parts=windows.parts[1:] if windows.drive else path.parts[1:]
    if any(':' in part or part.endswith(('.', ' ')) or PureWindowsPath(part).is_reserved() for part in parts):
        raise ValueError('Capsule paths refuse ADS, reserved devices and ambiguous aliases.')
    return path.absolute()


def strict_assignments(raw):
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_CONFIG_BYTES:
        raise ValueError('Configuration must be nonempty bytes within 256 KiB.')
    try: text = raw.decode('ascii')
    except UnicodeDecodeError: raise ValueError('Capsule configurations require ASCII text.') from None
    if any(ord(c)<32 and c not in '\r\n\t' or ord(c)==127 for c in text):
        raise ValueError('Configuration contains unsupported control characters.')
    lines=text.splitlines()
    if len(lines)>2048: raise ValueError('Configuration line budget exceeded.')
    result={}
    stop_records=[]
    for line in lines:
        if 'WHISPER_RUN_STOPPING' in line:
            if not line.startswith('% WHISPER_RUN_STOPPING='):raise ValueError('Malformed saved stopping metadata.')
            stop_records.append(line.split('=',1)[1].strip())
        if len(line)>32768: raise ValueError('Configuration line budget exceeded.')
        active=line.split('%',1)[0].strip()
        if not active:continue
        if active.count('=')!=1:raise ValueError('Each active line must contain exactly one assignment.')
        key,value=(part.strip() for part in active.split('='))
        if not re.fullmatch(r'[A-Z][A-Z0-9_]{0,127}',key) or not value:
            raise ValueError('Malformed uppercase configuration assignment.')
        if key in result:raise ValueError('Duplicate configuration assignment: '+key)
        if key not in ALLOWED:raise ValueError('Unsupported configuration option: '+key)
        tokens=re.split(r'[\s(),]+',value)
        if len(tokens)>512 or any(len(t)>128 for t in tokens):raise ValueError('Configuration token budget exceeded.')
        result[key]=value
        if len(result)>256:raise ValueError('Configuration assignment budget exceeded.')
    if len(stop_records)>1:raise ValueError('Duplicate saved stopping metadata.')
    if stop_records:
        from .workbench.cfd_run_stop import STOP_DEFAULTS
        record=_json(stop_records[0])
        if type(record)is not dict or set(record)-STOP_DEFAULTS.keys() or any(type(v)is not str for v in record.values()) or record.get('mode','SU2 criteria')!='SU2 criteria':
            raise ValueError('Capsules do not execute saved accuracy campaigns or malformed stopping settings.')
    return result


def _number(raw,key):
    if not _NUMBER.fullmatch(raw):raise ValueError('Invalid numeric option: '+key)
    value=float(raw)
    if not math.isfinite(value):raise ValueError('Nonfinite option: '+key)
    return value


def _list(raw,key):
    if not (raw.startswith('(') and raw.endswith(')')):raise ValueError('Expected parenthesized list: '+key)
    tokens=[x.strip() for x in raw[1:-1].split(',')]
    if not tokens or any(not x or '(' in x or ')' in x for x in tokens):raise ValueError('Malformed list: '+key)
    return tokens


def _validate_options(values):
    # Optional explicit scalar pair only. Preserve dormant Euler assignments,
    # but never infer a viscosity model or inject SU2's default coefficient.
    if ('VISCOSITY_MODEL' in values) != ('MU_CONSTANT' in values):
        raise ValueError('Explicit VISCOSITY_MODEL=CONSTANT_VISCOSITY and scalar MU_CONSTANT must be supplied together.')
    for key,value in CONSTANTS.items():
        if values.get(key)!=value:raise ValueError('Required capsule setting: '+key+'='+value)
    required={'SOLVER','FLUID_MODEL','INIT_OPTION','KIND_TURB_MODEL','MACH_NUMBER','AOA','SIDESLIP_ANGLE','FREESTREAM_TEMPERATURE','REF_AREA','REF_LENGTH','REF_ORIGIN_MOMENT_X','REF_ORIGIN_MOMENT_Y','REF_ORIGIN_MOMENT_Z','ITER','TABULAR_FORMAT','OUTPUT_FILES','HISTORY_OUTPUT','VOLUME_OUTPUT',*TRANSPORT,*MARKERS}
    missing=required-values.keys()
    if missing:raise ValueError('Missing explicit capsule settings: '+', '.join(sorted(missing)))
    for key,value in values.items():
        if key in ENUMS and value not in ENUMS[key]:raise ValueError('Unsupported '+key+': '+value)
        if key in POSITIVE|SIGNED|NONNEGATIVE|set(INTEGERS):
            number=_number(value,key)
            if key in POSITIVE and number<=0 or key in NONNEGATIVE and number<0:raise ValueError('Invalid range: '+key)
            if key in INTEGERS and (number!=int(number) or not INTEGERS[key]<=number<=100000000):raise ValueError('Invalid bounded integer: '+key)
            if key=='GAMMA_VALUE' and number<=1 or key=='FREESTREAM_TURBULENCEINTENSITY' and number>1 or key=='MUSCL_KAPPA_TURB' and not -1<=number<=1 or key=='CONV_RESIDUAL_MINVAL' and number>=0:raise ValueError('Invalid range: '+key)
        if key in TUPLES:
            tokens=_list(value,key)
            if len(tokens)!=TUPLES[key] or any(_number(t,key)<0 for t in tokens):raise ValueError('Invalid coefficient tuple: '+key)
        if key in GROUPS:
            tokens=_list(value,key) if value.startswith('(') else [value]
            if len(tokens)!=len(set(tokens)) or not set(tokens)<=GROUPS[key]:raise ValueError('Unsupported output/convergence group: '+key)
        if key in TRANSPORT and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}',value):
            raise ValueError('Use simple local capsule filenames: '+key)
    if values['FLUID_MODEL']=='IDEAL_GAS' and not {'GAMMA_VALUE','GAS_CONSTANT'}<=values.keys():raise ValueError('Explicit ideal-gas constants required.')
    if values['INIT_OPTION']=='REYNOLDS':
        if not {'REYNOLDS_NUMBER','REYNOLDS_LENGTH'}<=values.keys():raise ValueError('Explicit Reynolds state required.')
    elif 'FREESTREAM_PRESSURE' not in values:raise ValueError('Explicit freestream pressure required.')
    solver=values['SOLVER'];family=values['KIND_TURB_MODEL']
    if solver=='EULER' and values['INIT_OPTION']!='TD_CONDITIONS':raise ValueError('Euler capsule requires thermodynamic initialization.')
    if solver=='RANS':
        required_turb={'FREESTREAM_TURBULENCEINTENSITY','FREESTREAM_TURB2LAMVISCRATIO'} if family=='SST' else {'FREESTREAM_NU_FACTOR'}
        if family=='NONE' or not required_turb<=values.keys():raise ValueError('Explicit supported RANS family and inflow required.')
    elif family!='NONE':raise ValueError('Non-RANS capsule cannot activate turbulence.')
    if set(_list(values['HISTORY_OUTPUT'],'HISTORY_OUTPUT'))!={'ITER','RMS_RES','AERO_COEFF'}:raise ValueError('Capsule requires existing bounded history groups.')


def _validate_boundaries(values,roles):
    groups={}
    for key in MARKERS:
        tokens=_list(values[key],key)
        if tokens==['NONE']:groups[key]=[];continue
        if key in {'MARKER_HEATFLUX','MARKER_ISOTHERMAL'}:
            if len(tokens)%2:raise ValueError('Wall marker/value pairs required: '+key)
            names=tokens[::2]
            for raw in tokens[1::2]:
                number=_number(raw,key)
                if key=='MARKER_HEATFLUX' and number!=0 or key=='MARKER_ISOTHERMAL' and number<=0:raise ValueError('Only adiabatic or positive-temperature walls supported.')
        else:names=tokens
        if any(not _TOKEN.fullmatch(name) or name=='NONE' for name in names) or len(names)!=len(set(names)):
            raise ValueError('Invalid or repeated marker: '+key)
        groups[key]=names
    byrole={r:{n for n,v in roles.items() if v==r} for r in ('wall','farfield','symmetry')}
    if set(groups['MARKER_FAR'])!=byrole['farfield'] or set(groups['MARKER_SYM'])!=byrole['symmetry']:raise ValueError('Farfield/symmetry roles differ from confirmed mesh roles.')
    if values['SOLVER']=='EULER':
        if set(groups['MARKER_EULER'])!=byrole['wall'] or groups['MARKER_HEATFLUX'] or groups['MARKER_ISOTHERMAL']:raise ValueError('Euler wall roles differ from confirmed mesh roles.')
    elif groups['MARKER_EULER'] or set(groups['MARKER_HEATFLUX'])&set(groups['MARKER_ISOTHERMAL']) or set(groups['MARKER_HEATFLUX']+groups['MARKER_ISOTHERMAL'])!=byrole['wall']:
        raise ValueError('Viscous wall roles differ from confirmed mesh roles.')
    for key in ('MARKER_MONITORING','MARKER_PLOTTING'):
        if not set(groups[key])<=byrole['wall']:raise ValueError('Monitoring/plotting may reference confirmed walls only.')
    if not groups['MARKER_MONITORING']:raise ValueError('At least one monitored wall required.')


@dataclass(frozen=True)
class CapsuleAdmission:
    original_config: bytes
    config: bytes
    mesh: bytes
    admission_json: bytes

    @property
    def record(self): return json.loads(self.admission_json)


def admit_capsule(config_bytes,mesh_bytes,*,roles,confirmed_mesh_frame,mesh_reference,
                  execution_mode='serial',processes=1,threads=1,campaign=False,checkpoint=lambda:None):
    checkpoint()
    from .capacity import MAX_THREADS
    if execution_mode!='serial' or type(processes)is not int or processes!=1 or campaign is not False:
        raise ValueError('Capsules support one process with optional OpenMP, not MPI or campaigns.')
    if type(threads)is not int or not 1 <= threads <= MAX_THREADS:
        raise ValueError(f'OpenMP threads must be an integer from 1 to {MAX_THREADS}.')
    if confirmed_mesh_frame is not True:raise ValueError('Confirm mesh metres, x downstream, y spanwise and z up explicitly.')
    values=strict_assignments(config_bytes);_validate_options(values)
    if type(mesh_reference)is not str or values['MESH_FILENAME']!=mesh_reference:raise ValueError('Selected mesh must match the original configuration reference explicitly.')
    report=validate_marker_roles(mesh_bytes,_hash(mesh_bytes),roles,checkpoint=checkpoint)
    _validate_boundaries(values,roles)
    # Rewrite only transport values. Preserve every other active line and comment.
    lines=[]
    for line in config_bytes.decode('ascii').splitlines(keepends=True):
        active=line.split('%',1)[0]
        if '=' in active and active.split('=',1)[0].strip() in TRANSPORT:
            key=active.split('=',1)[0].strip();prefix=line[:len(line)-len(line.lstrip())]
            suffix=(' %'+line.split('%',1)[1].rstrip('\r\n')) if '%' in line else ''
            ending='\r\n' if line.endswith('\r\n') else '\n' if line.endswith('\n') else ''
            line=prefix+key+'= '+TRANSPORT[key]+suffix+ending
        lines.append(line)
    normalized=''.join(lines).encode('ascii')
    expected=dict(values,**TRANSPORT)
    if strict_assignments(normalized)!=expected:raise ValueError('Configuration transport rewrite changed other settings.')
    context=dict(roles=dict(roles),confirmed_mesh_frame=True,mesh_reference=mesh_reference,
        execution_mode='serial',processes=1,threads=threads,campaign=False)
    record=dict(protocol=1,kind='whisper-legacy-serial3d-capsule',su2_version='8.5.0',
        original_config_sha256=_hash(config_bytes),config_sha256=_hash(normalized),mesh_sha256=_hash(mesh_bytes),
        original_assignments=values,transport_delta={k:{'original':values[k],'captured':v} for k,v in TRANSPORT.items() if values[k]!=v},
        context=context,mesh_summary=report,
        limitations=['Preserved configuration, not a canonical recipe.','Runtime defaults are not normalized or scientifically qualified.','Trusted executable and local single-writer workflow; not a security sandbox.'],
        numerical='not_assessed',physical='not_assessed')
    raw=_encoded(record)
    if len(raw)>MAX_RECORD_BYTES:raise ValueError('Capsule admission record exceeds bound.')
    checkpoint()
    return CapsuleAdmission(config_bytes,normalized,mesh_bytes,raw)


def _replay(admission,checkpoint):
    if type(admission)is not CapsuleAdmission:raise ValueError('Expected capsule admission.')
    try:context=admission.record['context']
    except (KeyError,TypeError,ValueError):raise ValueError('Invalid capsule admission context.') from None
    checked=admit_capsule(admission.original_config,admission.mesh,**context,checkpoint=checkpoint)
    if checked!=admission:raise ValueError('Capsule admission bytes do not replay.')
    return checked


def stage_capsule(admission,destination,*,checkpoint=lambda:None):
    checked=_replay(admission,checkpoint)
    destination=local_capsule_path(destination);_no_link_path(destination.parent)
    if destination.name.lower().startswith('.whisper-capsule-'):raise ValueError('Reserved capsule staging name.')
    if destination.exists() or destination.is_symlink():raise FileExistsError('Capsule destination already exists.')
    stage=Path(tempfile.mkdtemp(prefix='.whisper-capsule-',dir=destination.parent))
    try:
        (stage/'inputs').mkdir();(stage/'native_case').mkdir()
        (stage/'original.cfg').write_bytes(checked.original_config)
        (stage/'admission.json').write_bytes(checked.admission_json)
        for folder in ('inputs','native_case'):
            (stage/folder/'case.cfg').write_bytes(checked.config);(stage/folder/'mesh.su2').write_bytes(checked.mesh)
        checkpoint();_publish_no_replace(stage,destination)
    finally:shutil.rmtree(stage,ignore_errors=True)
    payloads={'admission.json':checked.admission_json,'original.cfg':checked.original_config,
        'inputs/case.cfg':checked.config,'inputs/mesh.su2':checked.mesh,
        'native_case/case.cfg':checked.config,'native_case/mesh.su2':checked.mesh}
    return {'admission_sha256':_hash(checked.admission_json),'launch_files':{name:_hash(data) for name,data in payloads.items()}}


capture_capsule=stage_capsule


def verify_capsule(directory,*,expected_admission_sha256=None,checkpoint=lambda:None):
    directory=local_capsule_path(directory)
    if directory.name.lower().startswith('.whisper-capsule-'):raise ValueError('Unpublished capsule staging directory.')
    _no_link_path(directory)
    captures={}
    for name in FILES:
        checkpoint();_no_link_path(directory/name)
        captures[name]=_read(directory/name,MAX_MESH_BYTES if name.endswith('.su2') else MAX_RECORD_BYTES if name.endswith('.json') else MAX_CONFIG_BYTES)
    if expected_admission_sha256 is not None and (type(expected_admission_sha256)is not str or not _SHA.fullmatch(expected_admission_sha256) or _hash(captures['admission.json'])!=expected_admission_sha256):raise ValueError('Capsule admission pin changed.')
    checked=_replay(CapsuleAdmission(captures['original.cfg'],captures['inputs/case.cfg'],captures['inputs/mesh.su2'],captures['admission.json']),checkpoint)
    if captures['native_case/case.cfg']!=checked.config or captures['native_case/mesh.su2']!=checked.mesh:raise ValueError('Capsule launch inputs changed.')
    for name,raw in captures.items():
        checkpoint()
        if _read(directory/name,len(raw))!=raw:raise ValueError('Capsule inputs changed during inspection.')
    return checked


def _json(raw):
    def pairs(items):
        result={}
        for k,v in items:
            if k in result:raise ValueError('Duplicate retained JSON key.')
            result[k]=v
        return result
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda _:(_ for _ in ()).throw(ValueError('Nonfinite retained JSON.')))


def _fixed(directory,name,limit=MAX_RECORD_BYTES):
    path=local_capsule_path(directory)/name;_no_link_path(path)
    return _read(path,limit)


def _terminal_context(directory,termination,admission_pin,runtime_pin,checkpoint):
    from .owned_su2 import validate_termination, _runtime, admit_runtime
    facts=validate_termination(termination)
    admission=verify_capsule(directory,expected_admission_sha256=admission_pin,checkpoint=checkpoint)
    raw={name:_fixed(directory,name,65536 if name.startswith('probe-') and name.endswith('.log') else MAX_RECORD_BYTES)
         for name in ('terminal.json','runtime.json','probe-owner.json','probe-stdout.log','probe-stderr.log')}
    if _encoded(_json(raw['terminal.json']))!=_encoded(facts):raise ValueError('Saved terminal facts differ from supplied ownership facts.')
    if type(runtime_pin)is not str or not _SHA.fullmatch(runtime_pin) or _hash(raw['runtime.json'])!=runtime_pin:raise ValueError('Selected runtime pin changed.')
    threads=admission.record['context']['threads']
    runtime=_runtime(_json(raw['runtime.json']),threads=threads)
    probe=admit_runtime(runtime['executable'],runtime['executable_sha256'],raw['probe-stdout.log'],raw['probe-stderr.log'],_json(raw['probe-owner.json']),threads=threads)
    if probe!=runtime:raise ValueError('Runtime receipt does not bind retained probe evidence.')
    if threads > 1 and facts['status'] == 'completed':
        from .openmp import verify_openmp_environment
        verify_openmp_environment(_fixed(directory,'stderr.log',8*1024**2),threads)
    return admission,facts,raw


def build_capsule_receipt(directory,termination,*,expected_admission_sha256,expected_runtime_sha256,checkpoint=lambda:None):
    """Pure deterministic finalization; cleanup gate precedes any output scan."""
    if type(expected_admission_sha256)is not str or not _SHA.fullmatch(expected_admission_sha256):raise ValueError('Explicit admission pin required.')
    directory=local_capsule_path(directory)
    admission,facts,raw=_terminal_context(directory,termination,expected_admission_sha256,expected_runtime_sha256,checkpoint)
    metadata={name:_hash(data) for name,data in raw.items()}
    inventory=None
    if facts['root_exited'] and facts['cleanup_verified']:
        from .bounded_run_evidence import capture_job_snapshot
        with tempfile.TemporaryDirectory(prefix='whisper-capsule-evidence-') as folder:
            snapshot=Path(folder)
            def guarded_checkpoint():
                checkpoint()
                # Recheck fixed ownership first, before each inventory/read step.
                if _fixed(directory,'terminal.json')!=raw['terminal.json']:
                    raise ValueError('Capsule ownership changed during evidence capture.')
                if _fixed(directory,'runtime.json')!=raw['runtime.json'] or _fixed(directory,'admission.json')!=admission.admission_json:
                    raise ValueError('Capsule admission changed during evidence capture.')
            guarded_checkpoint()
            # Capsule layout differs from canonical run/: enforce its fixed
            # log/history budgets explicitly before general bounded capture.
            for member in ('stdout.log','stderr.log','native_case/history.csv'):
                guarded_checkpoint()
                try:_fixed(directory,member,8*1024*1024)
                except FileNotFoundError:pass
            inventory=capture_job_snapshot(directory,snapshot,guarded_checkpoint)
            for member in ('stdout.log','stderr.log','native_case/history.csv'):
                guarded_checkpoint()
                try:
                    output_raw=_fixed(snapshot,member,8*1024*1024)
                    if member.endswith('history.csv') and len(output_raw.splitlines())>100001:
                        raise ValueError('Capsule history row budget exceeded.')
                except FileNotFoundError:pass
            captured,captured_facts,captured_raw=_terminal_context(snapshot,termination,expected_admission_sha256,expected_runtime_sha256,checkpoint)
            if captured!=admission or captured_facts!=facts or captured_raw!=raw:raise ValueError('Capsule metadata changed during evidence capture.')
            inventory.pop('receipt.json',None)
    # No broad filesystem walk for unresolved cleanup or never-created execution.
    again,again_facts,again_raw=_terminal_context(directory,termination,expected_admission_sha256,expected_runtime_sha256,checkpoint)
    if again!=admission or again_facts!=facts or again_raw!=raw:raise ValueError('Capsule changed during finalization.')
    return dict(protocol=1,kind='whisper-legacy-capsule-receipt',admission_sha256=expected_admission_sha256,
        runtime_sha256=expected_runtime_sha256,metadata_sha256=metadata,termination=facts,
        evidence_sha256=inventory,execution=facts['status'],numerical='not_assessed',physical='not_assessed',
        scope='Bounded preserved-configuration software execution evidence only; not canonical or scientific qualification.')


def inspect_capsule(directory,*,expected_receipt_sha256=None,expected_admission_sha256=None,checkpoint=lambda:None):
    """Read-only pinned receipt inspection, no process-owner package dependency."""
    directory=local_capsule_path(directory);checkpoint()
    receipt_raw=None
    try:receipt_raw=_fixed(directory,'receipt.json')
    except FileNotFoundError:
        if expected_receipt_sha256 is not None:raise ValueError('Expected retained capsule receipt is missing.') from None
    if expected_receipt_sha256 is not None:
        if type(expected_receipt_sha256)is not str or not _SHA.fullmatch(expected_receipt_sha256) or _hash(receipt_raw)!=expected_receipt_sha256:raise ValueError('Accepted capsule receipt changed.')
    admission=verify_capsule(directory,expected_admission_sha256=expected_admission_sha256,checkpoint=checkpoint)
    record=admission.record
    report=dict(protocol=1,kind='whisper-legacy-capsule-inspection',state='staged',execution='not_recorded',integrity='not_assessed',
        numerical='not_assessed',physical='not_assessed',receipt_binding='none',receipt_sha256=None,
        admission_sha256=_hash(admission.admission_json),provenance={key:record[key] for key in ('original_config_sha256','config_sha256','mesh_sha256','transport_delta','context')})
    try:terminal_raw=_fixed(directory,'terminal.json');facts=_json(terminal_raw)
    except FileNotFoundError:
        if receipt_raw is not None:raise ValueError('Retained receipt is missing terminal facts.') from None
        try:
            pending=_json(_fixed(directory,'ownership-pending.json'))
            if _encoded(pending)!=_encoded({'protocol':1,'status':'unresolved','cleanup_verified':False}):raise ValueError('Invalid pending ownership record.')
            report.update(state='unresolved',execution='unresolved')
        except FileNotFoundError:pass
        return report
    from .owned_su2 import validate_termination
    facts=validate_termination(facts)
    report.update(state='unresolved' if not facts['cleanup_verified'] else 'incomplete',execution=facts['status'])
    if receipt_raw is None:return report
    receipt=_json(receipt_raw)
    if type(receipt)is not dict or type(receipt.get('protocol'))is not int or receipt.get('protocol')!=1 or receipt.get('kind')!='whisper-legacy-capsule-receipt':raise ValueError('Unsupported capsule receipt.')
    rebuilt=build_capsule_receipt(directory,facts,expected_admission_sha256=receipt.get('admission_sha256'),expected_runtime_sha256=receipt.get('runtime_sha256'),checkpoint=checkpoint)
    if _encoded(receipt)!=_encoded(rebuilt):raise ValueError('Retained capsule receipt does not replay.')
    if _fixed(directory,'receipt.json')!=receipt_raw or _fixed(directory,'terminal.json')!=terminal_raw:raise ValueError('Retained capsule receipt changed during inspection.')
    report.update(state='unresolved' if not facts['cleanup_verified'] else 'retained',integrity='passed' if facts['cleanup_verified'] and facts['root_exited'] else 'metadata_verified',
        receipt_binding='external_receipt_pin_matched' if expected_receipt_sha256 is not None else 'self_consistency_only',receipt_sha256=_hash(receipt_raw),
        evidence_scope='metadata_only' if receipt['evidence_sha256'] is None else 'bounded_snapshot',termination=facts)
    return report

