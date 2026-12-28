"""Pure captured STEP meshing/measurement admission; never imports Gmsh.

STEP checks are conservative lexical admission, not a complete STEP validator
or filesystem sandbox. Native importer interpretation of declared units is not
independent geometric or physical qualification.
"""
from dataclasses import asdict, dataclass
from .capacity import MAX_NODES, MAX_CELLS, MAX_SECONDS, MAX_THREADS, MAX_MESH_BYTES, MAX_OUTPUT_BYTES
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import tempfile

from .captured_project_setup import _encoded, _read, _no_link_path, _publish_no_replace
from .legacy_capsule import local_capsule_path
from .workbench.cfd_mesh3d import Mesh3dSettings, validate_settings

MESH_CAPSULE_PROTOCOL=1
MAX_STEP_BYTES=256*1024*1024
MAX_RECORD_BYTES=1024*1024
MAX_STEP_RECORD_BYTES=256*1024
MAX_STEP_RECORDS=1000000
FIXED_INPUTS=('inputs/source.step','request.json','admission.json')
_SHA=re.compile(r'[0-9a-f]{64}\Z')
_JOB=re.compile(r'[A-Za-z0-9_-]{1,128}\Z')


def _hash(raw):return hashlib.sha256(raw).hexdigest()


def inspect_step_bytes(raw,*,checkpoint=lambda:None):
    """Bound bytes/records and refuse explicit external-reference feature families.

    Quoted text and comments are never interpreted as entity instructions.
    This gate supports ASCII Part 21 single DATA-section files only. It does
    not resolve entity graphs or establish that units/geometry are correct.
    """
    checkpoint()
    if type(raw)is not bytes or not 0<len(raw)<=MAX_STEP_BYTES:
        raise ValueError('STEP input must be nonempty bytes within 256 MiB.')
    if not raw.isascii() or re.search(rb'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]',raw):raise ValueError('Owned STEP admission supports ASCII Part 21 only.')
    masked=bytearray(raw)
    # Gmsh receives the untouched original bytes; this is admission-only text.
    pattern=re.compile(rb"/\*.*?\*/|'(?:''|[^'])*'",re.S)
    for match in pattern.finditer(raw):
        checkpoint()
        if match.end()-match.start()>MAX_STEP_RECORD_BYTES:raise ValueError('STEP literal/comment exceeds admitted bound.')
        masked[match.start():match.end()]=b' '*(match.end()-match.start())
    if b"'" in masked or b'/*' in masked or b'*/' in masked:raise ValueError('Unterminated STEP string/comment.')
    cleaned=bytes(masked);del masked
    # Count without allocating a record list: a delimiter flood must refuse
    # before split could create hundreds of millions of Python objects.
    if cleaned.count(b';')>=MAX_STEP_RECORDS:raise ValueError('STEP record budget exceeded.')
    checkpoint()
    records=cleaned.split(b';')
    if len(records)>MAX_STEP_RECORDS or any(len(record)>MAX_STEP_RECORD_BYTES for record in records):
        raise ValueError('STEP record budget exceeded.')
    structural=[];length_unit=False;entities=0;in_data=False;data_ended=False
    for index,record in enumerate(records):
        if index%256==0:checkpoint()
        active=record.strip()
        if not active:continue
        if active==b'DATA':
            if in_data or data_ended:raise ValueError('Multiple STEP DATA sections are unsupported.')
            in_data=True
        elif active==b'ENDSEC' and in_data:in_data=False;data_ended=True
        if active.startswith(b'#'):
            if not in_data:raise ValueError('STEP entities must occur inside the DATA section.')
            if not re.match(rb'#[0-9]+\s*=',active):raise ValueError('Malformed STEP entity declaration.')
            entities+=1
        else:structural.append(active)
        words=set(re.findall(rb'[A-Za-z_][A-Za-z0-9_]*',active))
        if any(b'EXTERNAL' in word.upper() or b'DOCUMENT' in word.upper() or word.upper() in {b'REFERENCE',b'ANCHOR',b'SIGNATURE',b'INCLUDE'} for word in words):
            raise ValueError('STEP external-reference/document features are unsupported; use a self-contained STEP export.')
        length_unit=length_unit or b'LENGTH_UNIT' in words
    # Header fields retain no data authority; only the standard bounded envelope.
    if len(structural)!=9 or structural[0]!=b'ISO-10303-21' or structural[1]!=b'HEADER' or structural[5]!=b'ENDSEC' or structural[6]!=b'DATA' or structural[7]!=b'ENDSEC' or structural[8]!=b'END-ISO-10303-21':
        raise ValueError('Use a single DATA-section ASCII STEP Part 21 file.')
    if [x.split(b'(',1)[0].strip() for x in structural[2:5]]!=[b'FILE_DESCRIPTION',b'FILE_NAME',b'FILE_SCHEMA']:
        raise ValueError('Unsupported STEP header structure.')
    if not entities or not length_unit:raise ValueError('STEP must contain entities and explicit LENGTH_UNIT declarations; no scale is guessed.')
    checkpoint()
    return dict(source_sha256=_hash(raw),source_bytes=len(raw),entity_records=entities,
        source_units='STEP declared length units; importer interpretation not independently verified',
        output_units='m',frame='source_axes_preserved',
        validation='Conservative ASCII Part 21 lexical admission, not full format or geometry validation.')


def validate_mesh_request(request,source_sha256):
    fields={'protocol','operation','job_id','source_sha256','settings'}
    if type(request)is not dict or set(request)!=fields or type(request['protocol'])is not int or request['protocol']!=1:
        raise ValueError('Unsupported owned mesh request schema.')
    if request['operation'] not in ('mesh3d','measure_step') or type(request['job_id'])is not str or not _JOB.fullmatch(request['job_id']):
        raise ValueError('Invalid owned mesh operation/job identity.')
    if type(request['source_sha256'])is not str or not _SHA.fullmatch(request['source_sha256']) or request['source_sha256']!=source_sha256:
        raise ValueError('Captured STEP does not match its requested source hash.')
    values=request['settings']
    if request['operation']=='measure_step':
        if values is not None:raise ValueError('Measurement cannot supply meshing settings.')
    else:
        defaults=asdict(Mesh3dSettings())
        if type(values)is not dict or set(values)!=set(defaults):raise ValueError('Supply every typed mesh setting explicitly; legacy relative sizes are not admitted.')
        for key,default in defaults.items():
            value=values[key]
            if type(default)is float:
                if type(value) not in (int,float) or not math.isfinite(value):raise ValueError('Mesh setting must be finite numeric: '+key)
            elif type(value)is not type(default):raise ValueError('Mesh setting has incorrect type: '+key)
            if type(value)is str and (len(value)>128 or any(ord(c)<32 for c in value)):raise ValueError('Mesh setting string exceeds bound: '+key)
        validate_settings(Mesh3dSettings(**values))
        if not 0<values['max_seconds']<=MAX_SECONDS or not 0<values['threads']<=MAX_THREADS or values['max_nodes']>MAX_NODES or values['max_cells']>MAX_CELLS:
            raise ValueError('Mesh request exceeds owned time/thread/node/cell policy; settings were not reduced.')
        if values['layer_geometry_policy']!='gmsh':raise ValueError('Owned STEP meshing requires explicit existing Gmsh geometry policy.')
    raw=_encoded(request)
    if len(raw)>MAX_RECORD_BYTES:raise ValueError('Mesh request exceeds metadata budget.')
    return json.loads(raw)


@dataclass(frozen=True)
class MeshAdmission:
    step_bytes:bytes
    request_json:bytes
    admission_json:bytes

    @property
    def record(self):return json.loads(self.admission_json)


def admit_mesh(step_bytes,request,*,checkpoint=lambda:None):
    summary=inspect_step_bytes(step_bytes,checkpoint=checkpoint)
    cooked=validate_mesh_request(request,summary['source_sha256'])
    request_raw=_encoded(cooked)
    record=dict(protocol=1,kind='whisper-owned-step-admission',operation=cooked['operation'],job_id=cooked['job_id'],
        source_sha256=summary['source_sha256'],request_sha256=_hash(request_raw),geometry=summary,
        numerical='not_assessed',physical='not_assessed',
        limitations=['Original STEP bytes and explicit settings preserved.','No geometry repair, simplification, axis transform or default unit inference.','Trusted native importer; process ownership is not a filesystem sandbox.'])
    return MeshAdmission(step_bytes,request_raw,_encoded(record))


def _replay(admission,checkpoint):
    if type(admission)is not MeshAdmission:raise ValueError('Expected owned STEP admission.')
    result=admit_mesh(admission.step_bytes,json.loads(admission.request_json),checkpoint=checkpoint)
    if result!=admission:raise ValueError('Owned STEP admission does not replay exactly.')
    return result


def stage_mesh(admission,destination,*,checkpoint=lambda:None):
    checked=_replay(admission,checkpoint)
    destination=local_capsule_path(destination)
    if destination.name.casefold().startswith('.whisper-mesh-stage-'):raise ValueError('Private mesh staging names are reserved.')
    _no_link_path(destination.parent)
    if destination.exists() or destination.is_symlink():raise FileExistsError('Choose a fresh owned mesh directory.')
    stage=Path(tempfile.mkdtemp(prefix='.whisper-mesh-stage-',dir=destination.parent))
    payloads={'inputs/source.step':checked.step_bytes,'request.json':checked.request_json,'admission.json':checked.admission_json}
    try:
        (stage/'inputs').mkdir();(stage/'outputs').mkdir()
        for name,raw in payloads.items():(stage/name).write_bytes(raw)
        checkpoint();_publish_no_replace(stage,destination)
    finally:shutil.rmtree(stage,ignore_errors=True)
    return dict(admission_sha256=_hash(checked.admission_json),files={name:_hash(raw) for name,raw in payloads.items()})


def verify_mesh(directory,*,expected_admission_sha256=None,checkpoint=lambda:None):
    directory=local_capsule_path(directory)
    if directory.name.casefold().startswith('.whisper-mesh-stage-'):raise ValueError('Unpublished mesh staging directory.')
    payloads={}
    for name in FIXED_INPUTS:
        checkpoint();payloads[name]=_read(directory/name,MAX_STEP_BYTES if name.endswith('.step') else MAX_RECORD_BYTES)
    if expected_admission_sha256 is not None and (type(expected_admission_sha256)is not str or not _SHA.fullmatch(expected_admission_sha256) or _hash(payloads['admission.json'])!=expected_admission_sha256):
        raise ValueError('Owned STEP admission pin changed.')
    admission=_replay(MeshAdmission(payloads['inputs/source.step'],payloads['request.json'],payloads['admission.json']),checkpoint)
    for name,raw in payloads.items():
        checkpoint()
        if _read(directory/name,len(raw))!=raw:raise ValueError('Owned STEP inputs changed during replay.')
    return admission


# Runtime paths are provenance strings only. Readers never open any such path.
RUNTIME_KEYS={'protocol','kind','python_version','executable','executable_sha256','versions','files','source_files','import_roots','worker_files'}
LEGACY_WORKER_FILES=('workbench/cfd_mesh3d.py','workbench/cfd_transfer.py','workbench/cfd_run.py','workbench/cfd_layers3d.py','workbench/cfd_mesh_sizing3d.py')
WORKER_FILES=LEGACY_WORKER_FILES+('capacity.py',)
MAX_RUNTIME_BYTES=4*1024*1024
MAX_OUTPUT_FILE_BYTES=MAX_MESH_BYTES
MAX_LOG_BYTES=8*1024*1024


def _json(raw):
    from .legacy_capsule import _json as parse
    return parse(raw)


def _fixed(root,name,limit=MAX_RECORD_BYTES):
    return _read(local_capsule_path(root)/name,limit)


def validate_mesh_termination(value):
    from .owned_su2 import validate_termination
    if type(value)is not dict or type(value.get('runtime_unchanged'))is not bool:raise ValueError('Mesh terminal runtime identity flag required.')
    other=dict(value);unchanged=other.pop('runtime_unchanged')
    checked=validate_termination(other)
    if checked['status']=='completed' and not unchanged:raise ValueError('Changed runtime cannot produce completed mesh execution.')
    return dict(checked,runtime_unchanged=unchanged)


def _runtime(raw):
    record=_json(raw)
    if type(record)is not dict or set(record)!=RUNTIME_KEYS or type(record['protocol'])is not int or record['protocol']!=1 or record['kind']!='whisper-owned-mesh-runtime':raise ValueError('Unsupported mesh runtime descriptor.')
    if type(record['python_version'])is not str or not re.fullmatch(r'3\.12\.[0-9]{1,3}',record['python_version']):raise ValueError('Unsupported mesh Python runtime descriptor.')
    def path(value):
        # No filesystem operations; read-only receipts are portable evidence.
        from pathlib import PureWindowsPath
        if type(value)is not str or not 0<len(value)<=32767 or any(ord(c)<32 for c in value):raise ValueError('Invalid runtime provenance path.')
        p=PureWindowsPath(value)
        if not p.is_absolute() or not re.fullmatch(r'[A-Za-z]:',p.drive) or '..' in p.parts or any(':' in part for part in p.parts[1:]):raise ValueError('Runtime provenance must describe local Windows paths.')
    def sha(value):
        if type(value)is not str or not _SHA.fullmatch(value):raise ValueError('Invalid mesh runtime digest.')
    path(record['executable']);sha(record['executable_sha256'])
    if type(record['versions'])is not dict or set(record['versions'])!={'gmsh','numpy','whisper'} or any(type(v)is not str or not 0<len(v)<=64 for v in record['versions'].values()):raise ValueError('Missing mesh dependency provenance.')
    for key in ('files','source_files'):
        records=record[key]
        if type(records)is not list or not 0<len(records)<=8192:raise ValueError('Runtime provenance file budget exceeded.')
        seen=set()
        for entry in records:
            if type(entry)is not dict or set(entry)!={'path','sha256'}:raise ValueError('Invalid runtime file record.')
            path(entry['path']);sha(entry['sha256'])
            name=entry['path'].casefold()
            if name in seen:raise ValueError('Duplicate runtime provenance path.')
            seen.add(name)
    roots=record['import_roots']
    if type(roots)is not dict or set(roots)!={'stdlib','stdlib_dlls','site','whisper','gmsh_dll'}:raise ValueError('Unsupported runtime import-root descriptor.')
    for value in roots.values():path(value)
    if record['worker_files'] not in (list(WORKER_FILES),list(LEGACY_WORKER_FILES)):raise ValueError('Unsupported fixed mesh worker sources.')
    return record


def _terminal_context(root,termination,admission_pin,runtime_pin,checkpoint):
    facts=validate_mesh_termination(termination)
    admission=verify_mesh(root,expected_admission_sha256=admission_pin,checkpoint=checkpoint)
    raw={name:_fixed(root,name,MAX_RUNTIME_BYTES if name=='runtime.json' else MAX_RECORD_BYTES)
         for name in ('terminal.json','runtime.json','gate.json','bootstrap.py')}
    if _encoded(_json(raw['terminal.json']))!=_encoded(facts):raise ValueError('Saved mesh terminal facts changed.')
    if type(runtime_pin)is not str or not _SHA.fullmatch(runtime_pin) or _hash(raw['runtime.json'])!=runtime_pin:raise ValueError('Mesh runtime descriptor pin changed.')
    runtime=_runtime(raw['runtime.json']);gate=_json(raw['gate.json'])
    expected=dict(protocol=1,runtime_sha256=runtime_pin,inputs={'request.json':_hash(admission.request_json),'admission.json':_hash(admission.admission_json),'inputs/source.step':_hash(admission.step_bytes)})
    if _encoded(gate)!=_encoded(expected):raise ValueError('Mesh gate does not bind runtime and captured inputs.')
    return admission,facts,runtime,raw


def _check_output_inventory(before, after, phase):
    """Report the first difference without exposing the local case path."""
    if before == after:
        return
    added = after.keys() - before.keys()
    missing = before.keys() - after.keys()
    if added or missing:
        reason = "added" if added else "removed"
        name = min(added or missing)
    else:
        # Prefer a file over a parent directory timestamp that changed with it.
        changed = (key for key in before if before[key] != after[key])
        name = min(changed, key=lambda key: (-len(Path(key).parts), key))
        fields = ("device", "file ID", "mode", "size", "mtime", "ctime")
        changes = [field for field, a, b in zip(fields, before[name], after[name], strict=True) if a != b]
        reason = "changed " + ", ".join(changes)
    member = "outputs/" + name
    raise ValueError(f"Mesh outputs changed {phase} capture ({reason} at {member!r}). "
                     "Preserve the original evidence and check for an active writer before replaying.")


def _capture_outputs(root,destination,checkpoint):
    """Capture outputs/ only. Private runtime payload is explicitly out of scope."""
    import os
    import stat
    from .bounded_run_evidence import _identity,_regular,stream_capture,_relative
    source=Path(root)/'outputs'
    def scan():
        _no_link_path(source);found={};stack=[(source,'',0)];entries=0;total=0
        while stack:
            directory,prefix,depth=stack.pop();checkpoint()
            info=directory.lstat();_regular(info)
            if not stat.S_ISDIR(info.st_mode) or depth>4:raise ValueError('Mesh output directory budget exceeded.')
            found[prefix]=_identity(info)
            with os.scandir(directory) as iterator:
                for entry in iterator:
                    checkpoint();entries+=1
                    if entries>256:raise ValueError('Mesh output entry budget exceeded.')
                    name=_relative(prefix+'/'+entry.name if prefix else entry.name)
                    child=Path(entry.path);info=child.lstat();_regular(info)
                    if stat.S_ISDIR(info.st_mode):stack.append((child,name,depth+1))
                    elif stat.S_ISREG(info.st_mode):
                        limit=MAX_LOG_BYTES if name.endswith(('.json','.jsonl','.log')) else MAX_OUTPUT_FILE_BYTES
                        if info.st_nlink!=1 or info.st_size>limit:raise ValueError('Mesh output member budget exceeded.')
                        total+=info.st_size
                        if total>MAX_OUTPUT_BYTES:raise ValueError('Mesh output byte budget exceeded.')
                        found[name]=_identity(info)
                    else:raise ValueError('Nonregular mesh output refused.')
        return found
    before=scan();hashes={}
    for name,identity in sorted(before.items()):
        if not name:continue
        target=destination/name if destination is not None else None
        if stat.S_ISDIR(identity[2]):
            if target is not None:target.mkdir(parents=True,exist_ok=True)
            continue
        if target is not None: target.parent.mkdir(parents=True,exist_ok=True)
        hashes['outputs/'+name]=stream_capture(source,name,identity,checkpoint,target)
    _check_output_inventory(before, scan(), "during")
    for name,digest in hashes.items():
        relative=name.removeprefix('outputs/')
        if stream_capture(source,relative,before[relative],checkpoint)!=digest:
            raise ValueError(f"Mesh outputs changed after capture. Digest mismatch at {name!r}.")
    _check_output_inventory(before, scan(), "after")
    return hashes


def _result(snapshot,admission,facts,checkpoint,*,inspection_policy=2):
    empty=dict(result=None,mesh_metadata=None,structural_status='not_assessed',eligible_for_run=False)
    path=Path(snapshot)/'result.json'
    try:raw=_read(path,MAX_LOG_BYTES)
    except FileNotFoundError:
        if facts['status']=='completed':raise ValueError('Completed mesh worker omitted its result.') from None
        return empty
    result=_json(raw);request=_json(admission.request_json)
    keys={'protocol','operation','job_id','request_sha256','source_sha256','settings','status','payload','error'}
    if type(result)is not dict or set(result)!=keys or type(result['protocol'])is not int or result['protocol']!=1:raise ValueError('Unsupported mesh result schema.')
    for key in ('operation','job_id','source_sha256','settings'):
        if _encoded(result[key])!=_encoded(request[key]):raise ValueError('Mesh result differs from captured request: '+key)
    if result['request_sha256']!=_hash(admission.request_json) or result['status'] not in ('completed','incomplete','failed') or type(result['error'])is not str or len(result['error'])>4096:raise ValueError('Invalid mesh result outcome/binding.')
    if facts['status']=='completed' and result['status']!='completed':raise ValueError('Worker completion disagrees with its result status.')
    if result['status']=='failed':
        if result['payload'] is not None:raise ValueError('Failed mesh result cannot confer output authority.')
        return dict(empty,result=result)
    if not facts['runtime_unchanged']:return empty
    payload=result['payload']
    if request['operation']=='measure_step':
        if result['status']!='completed' or type(payload)is not dict or set(payload)!={'reference_length_m','definition','units'} or payload['definition']!='max_bbox_extent' or payload['units']!='m':raise ValueError('Invalid explicit measurement result.')
        length=payload['reference_length_m']
        if type(length) not in (int,float) or not math.isfinite(length) or length<=0:raise ValueError('Measured reference length must be finite positive metres.')
        return dict(empty,result=result)
    if type(payload)is not dict or set(payload)!={'mesh_sha256','metadata_sha256','mesh_path'} or payload['mesh_path']!='outputs/mesh.su2':raise ValueError('Mesh result must reference the fixed mesh output only.')
    metadata_raw=_read(Path(snapshot)/'mesh_metadata.json',MAX_LOG_BYTES)
    from .bounded_run_evidence import stream_capture, _identity
    mesh_path=Path(snapshot)/'mesh.su2'
    if mesh_path.stat().st_size>MAX_OUTPUT_FILE_BYTES:raise ValueError('Mesh output file byte limit exceeded.')
    mesh_digest=stream_capture(mesh_path.parent,mesh_path.name,_identity(mesh_path.lstat()),checkpoint)
    if _hash(metadata_raw)!=payload['metadata_sha256'] or mesh_digest!=payload['mesh_sha256']:raise ValueError('Mesh output hashes disagree with its result.')
    metadata=_json(metadata_raw)
    if type(metadata)is not dict or metadata.get('status')!=result['status'] or metadata.get('job_id')!=request['job_id'] or metadata.get('mesh_sha256')!=payload['mesh_sha256'] or _encoded(metadata.get('settings'))!=_encoded(request['settings']) or type(metadata.get('source'))is not dict or metadata['source'].get('sha256')!=request['source_sha256']:raise ValueError('Mesh metadata does not match immutable request and source.')
    topology=metadata.get('topology')
    if type(topology)is not dict or set(topology)!={'dimension','nodes','cells','markers'} or type(topology['dimension'])is not int or topology['dimension']!=3:
        raise ValueError('Invalid reported mesh topology.')
    if any(type(topology[k])is not int or not 0<topology[k]<=request['settings']['max_'+k] for k in ('nodes','cells')):
        raise ValueError('Reported mesh counts exceed captured settings.')
    if type(topology['markers'])is not dict or set(topology['markers'])!={request['settings']['wall_marker'],request['settings']['farfield_marker']} or any(type(v)is not int or v<=0 for v in topology['markers'].values()):
        raise ValueError('Reported mesh markers differ from captured settings.')
    warnings=metadata.get('warnings')
    if type(warnings)is not list or len(warnings)>256 or any(type(v)is not str or len(v)>4096 for v in warnings):raise ValueError('Mesh quality warnings exceed supported metadata bounds.')
    quality=metadata.get('minimum_signed_quality')
    if quality is not None and (type(quality) not in (int,float) or not math.isfinite(quality)):raise ValueError('Invalid signed mesh quality metadata.')
    structural='not_assessed_size_limit';eligible=False;detail=''
    if inspection_policy==2 or mesh_path.stat().st_size<=16*1024*1024:
        from .mesh_inspection import inspect_mesh_file, MeshInspectionBudgetExceeded
        try:
            inspected=inspect_mesh_file(mesh_path,expected_sha256=payload['mesh_sha256'],checkpoint=checkpoint,_legacy=inspection_policy==1)
            topology=dict(dimension=inspected['dimension'],nodes=inspected['nodes'],cells=inspected['cells'],markers={m['name']:m['element_count'] for m in inspected['markers']})
            if _encoded(metadata.get('topology'))!=_encoded(topology):raise ValueError('Retained mesh topology differs from structural inspection.')
            if set(topology['markers'])!={request['settings']['wall_marker'],request['settings']['farfield_marker']}:raise ValueError('Retained mesh markers differ from requested roles.')
            structural='passed'
            eligible=facts['status']=='completed' and result['status']=='completed' and quality is not None and quality>0
        except MeshInspectionBudgetExceeded as exc:
            detail=str(exc)
    summary=dict(result=result,mesh_metadata=metadata,structural_status=structural,eligible_for_run=eligible)
    if inspection_policy==2:
        summary['structural_detail']=detail or ('Structural checks passed.' if structural=='passed' else 'Structural checks not completed.')
    return summary


def build_mesh_receipt(directory,termination,*,expected_admission_sha256,expected_runtime_sha256,checkpoint=lambda:None,inspection_policy=2):
    directory=local_capsule_path(directory)
    if type(expected_admission_sha256)is not str or not _SHA.fullmatch(expected_admission_sha256):raise ValueError('Explicit owned mesh admission pin required.')
    admission,facts,runtime,raw=_terminal_context(directory,termination,expected_admission_sha256,expected_runtime_sha256,checkpoint)
    def guard():
        checkpoint()
        for name in ('terminal.json','runtime.json','gate.json','bootstrap.py'):
            if _fixed(directory,name,MAX_RUNTIME_BYTES if name=='runtime.json' else MAX_RECORD_BYTES)!=raw[name]:raise ValueError('Mesh ownership or runtime metadata changed during capture.')
        if _fixed(directory,'admission.json')!=admission.admission_json or _fixed(directory,'request.json')!=admission.request_json:raise ValueError('Mesh input authority changed during capture.')
    hashes={name:_hash(value) for name,value in raw.items()};report=dict(result=None,mesh_metadata=None,structural_status='not_assessed',eligible_for_run=False)
    scope='metadata_only'
    if facts['root_exited'] and facts['cleanup_verified']:
        guard()
        with tempfile.TemporaryDirectory(prefix='whisper-mesh-evidence-') as temporary:
            output=Path(temporary);inventory=_capture_outputs(directory,output,guard);hashes.update(inventory)
            for name in ('stdout.log','stderr.log'):
                guard()
                try:data=_fixed(directory,name,MAX_LOG_BYTES)
                except FileNotFoundError:continue
                hashes[name]=_hash(data)
            report=_result(output,admission,facts,guard,inspection_policy=inspection_policy);scope='fixed_metadata_and_outputs'
            if _capture_outputs(directory,None,guard)!=inventory:raise ValueError('Mesh outputs changed during result replay.')
            for name in ('stdout.log','stderr.log'):
                guard()
                try:latest=_hash(_fixed(directory,name,MAX_LOG_BYTES))
                except FileNotFoundError:latest=None
                if latest!=hashes.get(name):raise ValueError('Mesh logs changed during result replay.')
        guard()
    again,again_facts,again_runtime,again_raw=_terminal_context(directory,termination,expected_admission_sha256,expected_runtime_sha256,checkpoint)
    if again!=admission or again_facts!=facts or again_raw!=raw:raise ValueError('Mesh source changed during finalization.')
    receipt=dict(protocol=1,kind='whisper-owned-mesh-receipt',operation=admission.record['operation'],admission_sha256=expected_admission_sha256,
        runtime_sha256=expected_runtime_sha256,source_sha256=admission.record['source_sha256'],request_sha256=admission.record['request_sha256'],
        termination=facts,evidence_sha256=hashes,evidence_scope=scope,summary=report,
        numerical='not_assessed',physical='not_assessed',limitations=['Fixed inputs, metadata and outputs only; private runtime payload and unrelated root files excluded.','Runtime paths are recorded provenance, not reopened or publisher-authenticated.','Ownership and mesh structure are not numerical or physical qualification.'])
    if inspection_policy==2:receipt['inspection_policy']=2
    if len(_encoded(receipt))>16*1024*1024:raise ValueError('Mesh receipt exceeds retained metadata budget.')
    return receipt


def inspect_mesh(directory,*,expected_receipt_sha256=None,expected_admission_sha256=None,checkpoint=lambda:None):
    directory=local_capsule_path(directory);checkpoint();receipt_raw=None
    try:receipt_raw=_fixed(directory,'mesh_receipt.json',16*1024*1024)
    except FileNotFoundError:
        if expected_receipt_sha256 is not None:raise ValueError('Expected mesh receipt is missing.') from None
    if expected_receipt_sha256 is not None and (type(expected_receipt_sha256)is not str or not _SHA.fullmatch(expected_receipt_sha256) or _hash(receipt_raw)!=expected_receipt_sha256):raise ValueError('Accepted mesh receipt changed.')
    admission=verify_mesh(directory,expected_admission_sha256=expected_admission_sha256,checkpoint=checkpoint)
    report=dict(protocol=1,kind='whisper-owned-mesh-inspection',operation=admission.record['operation'],state='staged',execution='not_recorded',integrity='not_assessed',
        evidence_scope='metadata_only',receipt_binding='none',receipt_sha256=None,admission_sha256=_hash(admission.admission_json),
        provenance=admission.record,numerical='not_assessed',physical='not_assessed',result=None,mesh_metadata=None,structural_status='not_assessed',eligible_for_run=False)
    try:terminal_raw=_fixed(directory,'terminal.json');facts=validate_mesh_termination(_json(terminal_raw))
    except FileNotFoundError:
        if receipt_raw is not None:raise ValueError('Mesh receipt is missing terminal facts.') from None
        return report
    report.update(state='incomplete' if facts['cleanup_verified'] else 'unresolved',execution=facts['status'])
    if receipt_raw is None:return report
    receipt=_json(receipt_raw)
    if type(receipt)is not dict or type(receipt.get('protocol'))is not int or receipt.get('protocol')!=1 or receipt.get('kind')!='whisper-owned-mesh-receipt':raise ValueError('Unsupported mesh receipt.')
    policy=receipt.get('inspection_policy',1)
    if type(policy) is not int or policy not in (1,2):raise ValueError('Unsupported mesh inspection policy.')
    rebuilt=build_mesh_receipt(directory,facts,expected_admission_sha256=receipt.get('admission_sha256'),expected_runtime_sha256=receipt.get('runtime_sha256'),checkpoint=checkpoint,inspection_policy=policy)
    if _encoded(receipt)!=_encoded(rebuilt):raise ValueError('Owned mesh receipt does not replay.')
    if _fixed(directory,'mesh_receipt.json',16*1024*1024)!=receipt_raw or _fixed(directory,'terminal.json')!=terminal_raw:raise ValueError('Owned mesh terminal receipt changed during inspection.')
    report.update(receipt['summary'])
    if policy==1 and facts['root_exited'] and facts['cleanup_verified']:
        # Authenticate the original receipt under its original policy first,
        # then inspect the exact pinned mesh with current limits. Never rewrite it.
        report.update(_result(directory/'outputs',admission,facts,checkpoint))
        if _fixed(directory,'mesh_receipt.json',16*1024*1024)!=receipt_raw:raise ValueError('Mesh receipt changed during reinspection.')
    report.update(state='retained' if facts['cleanup_verified'] else 'unresolved',
        integrity='passed' if facts['root_exited'] and facts['cleanup_verified'] else 'metadata_verified',evidence_scope=receipt['evidence_scope'],
        receipt_binding='external_receipt_pin_matched' if expected_receipt_sha256 is not None else 'self_consistency_only',receipt_sha256=_hash(receipt_raw),termination=facts)
    report['provenance']=dict(admission.record,runtime_sha256=receipt['runtime_sha256'],worker_bootstrap_sha256=receipt['evidence_sha256']['bootstrap.py'])
    return report
