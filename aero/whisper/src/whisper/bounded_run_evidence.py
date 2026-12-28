"""Bounded, captured SU2 job evidence replay, never execution or discovery.

The caller supplies an explicitly admitted job directory and pinned identities.
Snapshot hashes establish captured consistency, not producer authenticity. This
is an optimistic local-filesystem check, not a hostile-filesystem sandbox.
"""
from __future__ import annotations

import csv
import hashlib
from .capacity import MAX_MESH_BYTES, MAX_OUTPUT_BYTES, MAX_SECONDS
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tempfile

from .manifest import _canonical_hash
from .models import ExecutionRecord, ExecutionStatus, RunManifest
from .projects import JobRequest, JobState, ProjectRecord
from .scoped_project_inspection import _json, _model
from .evidence import verify_execution
from .su2_results import assess_su2_run, parse_su2_history

RUN_EVIDENCE_PROTOCOL = 1
MAX_TOTAL_BYTES = MAX_OUTPUT_BYTES
MAX_FILE_BYTES = MAX_MESH_BYTES
MAX_RECORD_BYTES = 1024 * 1024
MAX_LOG_BYTES = 8 * 1024 * 1024
MAX_HISTORY_BYTES = 8 * 1024 * 1024
MAX_HISTORY_ROWS = 100000
MAX_FILES = 256
MAX_ENTRIES = 512
MAX_DEPTH = 4
MAX_CHART_POINTS = 2000
MAX_LOG_TAIL_BYTES = 64 * 1024
_SHA = re.compile(r'[0-9a-f]{64}\Z')
_JOB = re.compile(r'wj_[0-9a-f]{32}\Z')


class EvidenceRefused(ValueError):
    reason = 'evidence_unavailable'


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _relative(value):
    if type(value) is not str or not value or '\\' in value or ':' in value:
        raise EvidenceRefused('Unsafe evidence path.')
    parts = PurePosixPath(value).parts
    if PurePosixPath(value).is_absolute() or '/'.join(parts) != value or any(
            p in ('.', '..') or p.rstrip(' .') != p or any(ord(c) < 32 for c in p)
            or p.split('.')[0].upper() in {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(1,10)), *(f'LPT{i}' for i in range(1,10))}
            for p in parts):
        raise EvidenceRefused('Unsafe evidence path.')
    return value


def _identity(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


def _regular(info):
    if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
        raise EvidenceRefused('Evidence links/reparse points are unsupported.')


def _scan(root, checkpoint):
    # Check admitted root components as well as every bounded child.
    for p in (root, *root.parents):
        _regular(p.lstat())
    found = {}; stack = [(root, '', 0)]; entries = 0; files = 0; total = 0
    while stack:
        directory, prefix, depth = stack.pop(); checkpoint()
        info = directory.lstat(); _regular(info)
        if not stat.S_ISDIR(info.st_mode): raise EvidenceRefused('Evidence root is not a directory.')
        found[prefix] = _identity(info)
        with os.scandir(directory) as iterator:
            for entry in iterator:
                checkpoint(); entries += 1
                if entries > MAX_ENTRIES: raise EvidenceRefused('Evidence entry budget exceeded.')
                relative = _relative(prefix + '/' + entry.name if prefix else entry.name)
                # Windows DirEntry.stat may omit device/inode identity. Use
                # the same full no-follow path stat as capture, then retain the
                # pre/post-open fstat identity checks (never normalize to zero).
                child = Path(entry.path).lstat(); _regular(child)
                if stat.S_ISDIR(child.st_mode):
                    if depth + 1 > MAX_DEPTH: raise EvidenceRefused('Evidence depth budget exceeded.')
                    stack.append((Path(entry.path), relative, depth + 1))
                elif stat.S_ISREG(child.st_mode):
                    files += 1; total += child.st_size
                    limit = MAX_RECORD_BYTES if relative.endswith('.json') else MAX_FILE_BYTES
                    if relative in ('run/stdout.log','run/stderr.log'): limit = MAX_LOG_BYTES
                    if relative == 'run/native_case/history.csv': limit = MAX_HISTORY_BYTES
                    if files > MAX_FILES or child.st_size > limit or total > MAX_TOTAL_BYTES:
                        raise EvidenceRefused('Evidence byte/file budget exceeded.')
                    found[relative] = _identity(child)
                else: raise EvidenceRefused('Evidence contains a nonregular member.')
    return found


def stream_capture(root, relative, identity, checkpoint, destination=None):
    """Hash/copy a stable member without allocating a file-sized byte buffer."""
    return _read(root, relative, identity, checkpoint, destination=destination, digest_only=True)


def _read(root, relative, identity, checkpoint, *, destination=None, digest_only=False):
    checkpoint(); path = root / relative
    before = path.lstat(); _regular(before)
    if _identity(before) != identity: raise EvidenceRefused('Evidence changed before capture.')
    fd = os.open(path, os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0))
    try:
        handle_before = _identity(os.fstat(fd))
        # Windows path stat and fd stat can report different ctime semantics
        # (creation time versus change time). Compare common identity fields
        # across APIs, but keep full ctime checks within each API family.
        if handle_before[:5] != identity[:5]: raise EvidenceRefused('Evidence changed at open.')
        chunks = []; size = 0; digest = hashlib.sha256()
        from contextlib import nullcontext
        with (destination.open('wb') if destination is not None else nullcontext(None)) as output:
            while True:
                checkpoint(); chunk = os.read(fd, min(1024*1024, identity[3] - size + 1))
                if not chunk: break
                size += len(chunk)
                if size > identity[3]: raise EvidenceRefused('Evidence grew during capture.')
                digest.update(chunk)
                if output is not None: output.write(chunk)
                if not digest_only: chunks.append(chunk)
        if size != identity[3] or _identity(os.fstat(fd)) != handle_before or _identity(path.lstat()) != identity:
            raise EvidenceRefused('Evidence changed during capture.')
        return digest.hexdigest() if digest_only else b''.join(chunks)
    finally: os.close(fd)


def _capture(root, destination, checkpoint):
    inventory = _scan(root, checkpoint); hashes = {}
    for name, identity in sorted(inventory.items()):
        if not name: continue
        target = destination / name
        if stat.S_ISDIR(identity[2]): target.mkdir(parents=True, exist_ok=True); continue
        target.parent.mkdir(parents=True, exist_ok=True)
        hashes[name] = stream_capture(root, name, identity, checkpoint, target)
    # Re-read originals and their inventory: a coherent captured byte set is
    # required before assessment. At most twice the admitted byte budget is read.
    if _scan(root, checkpoint) != inventory: raise EvidenceRefused('Evidence inventory changed.')
    for name, digest in hashes.items():
        if stream_capture(root, name, inventory[name], checkpoint) != digest:
            raise EvidenceRefused('Evidence bytes changed after capture.')
    if _scan(root, checkpoint) != inventory: raise EvidenceRefused('Evidence inventory changed.')
    return hashes


def capture_job_snapshot(root, destination, checkpoint=lambda: None):
    """Capture a full bounded job into a caller-owned empty private directory.

    This helper neither creates the destination nor publishes it. The caller
    owns cleanup on failure. Hashes refer to every captured regular file.
    """
    root, destination = Path(root).absolute(), Path(destination).absolute()
    if destination == root or destination.is_relative_to(root) or root.is_relative_to(destination):
        raise EvidenceRefused('Snapshot destination must be outside source.')
    if not destination.is_dir() or any(destination.iterdir()):
        raise EvidenceRefused('Snapshot requires an empty private directory.')
    for component in (destination, *destination.parents): _regular(component.lstat())
    hashes = _capture(root, destination, checkpoint)
    history = destination / 'run/native_case/history.csv'
    if history.is_file(): validate_history_budget(history)
    return hashes


def _fixed_metadata(root, destination, checkpoint):
    """Only fixed metadata, never enumerate or inspect solver output paths."""
    for component in (root, *root.parents): _regular(component.lstat())
    hashes = {}; identities = {}
    for name in ('request.json','state.json','admission.json','project.json','owner.json'):
        checkpoint()
        try: info = (root/name).lstat()
        except FileNotFoundError:
            if name == 'owner.json': continue
            raise EvidenceRefused('Missing required retained metadata.')
        _regular(info)
        if not stat.S_ISREG(info.st_mode) or info.st_size > (16384 if name=='owner.json' else MAX_RECORD_BYTES):
            raise EvidenceRefused('Invalid fixed retained metadata.')
        identity = _identity(info); raw = _read(root,name,identity,checkpoint)
        (destination/name).write_bytes(raw); hashes[name] = _sha(raw); identities[name]=identity
    for name,digest in hashes.items():
        if _sha(_read(root,name,identities[name],checkpoint)) != digest:
            raise EvidenceRefused('Fixed retained metadata changed.')
    return hashes,identities


def _record(root, name):
    raw = (root / name).read_bytes()
    if len(raw) > MAX_RECORD_BYTES: raise EvidenceRefused('Evidence record too large.')
    return _json(raw)


def _typed(model, payload, version):
    if payload.get('schema_version') != version:
        raise EvidenceRefused('Unsupported explicit evidence schema.')
    result = model.model_validate(payload)
    def same(raw, cooked):
        if type(raw) is dict and type(cooked) is dict:
            return all(k in cooked and same(v, cooked[k]) for k,v in raw.items())
        if type(raw) is list and type(cooked) is list:
            return len(raw)==len(cooked) and all(same(a,b) for a,b in zip(raw,cooked))
        if type(raw) in (int,float) and type(cooked) in (int,float): return raw==cooked
        return type(raw) is type(cooked) and raw==cooked
    if not same(payload,result.model_dump(mode='json')):
        raise EvidenceRefused('Evidence requires exact JSON scalar types.')
    return result


def _history_bound(path):
    with path.open(encoding='utf-8-sig', errors='replace', newline='') as stream:
        rows = csv.reader(stream); header = next(rows, None)
        if header is None: return 0
        if len(header) > 128: raise EvidenceRefused('History column budget exceeded.')
        count = 0
        for row in rows:
            if len(row) > 128: raise EvidenceRefused('History column budget exceeded.')
            if any(cell.strip() for cell in row): count += 1
            if count > MAX_HISTORY_ROWS: raise EvidenceRefused('History row budget exceeded.')
    return count


def validate_history_budget(path):
    """Admit row/column/field size only; native parser still judges content."""
    try: return _history_bound(Path(path))
    except csv.Error as exc:
        raise EvidenceRefused('History field budget or CSV structure exceeded.') from exc


def _chart(history, dimension):
    count = len(history.iterations)
    indices = list(range(count)) if count <= MAX_CHART_POINTS else [
        i*(count-1)//(MAX_CHART_POINTS-1) for i in range(MAX_CHART_POINTS)]
    names = {'iteration':'iterations','density_residual':'density_residuals','CL':'lifts',
        'CD':'drags','CSF':'side_forces','CMx':'rolling_moments',
        'CMy' if dimension == 3 else 'CMz':'pitching_moments'}
    if dimension == 3: names['CMz'] = 'yawing_moments'
    return {'original_count':count, 'display_count':len(indices),
        'sampled':count > MAX_CHART_POINTS, 'sampling':'even-index display samples; gates use full admitted history',
        'series':{key: [getattr(history, attr)[i] for i in indices]
                  for key, attr in names.items() if getattr(history, attr) is not None and len(getattr(history, attr)) == count}}


def inspect_retained_job(directory, *, expected_request_sha256, expected_project_revision,
                         expected_runtime_sha256, expected_admission_sha256,
                         expected_owner_sha256=None, expected_execution_sha256=None, checkpoint=lambda: None):
    """Replay a bounded captured job; no solver, executable or plugin is loaded.

    Errors/budget exhaustion refuse the whole review, never publish partial green
    evidence. The caller must label refusal/incomplete separately from completion.
    """
    for value in (expected_request_sha256, expected_runtime_sha256, expected_admission_sha256):
        if type(value) is not str or not _SHA.fullmatch(value): raise EvidenceRefused('Expected pinned SHA-256.')
    if type(expected_project_revision) is not str or not expected_project_revision.startswith('sha256:') or not _SHA.fullmatch(expected_project_revision[7:]):
        raise EvidenceRefused('Expected pinned project revision.')
    for value in (expected_owner_sha256, expected_execution_sha256):
        if value is not None and (type(value) is not str or not _SHA.fullmatch(value)):
            raise EvidenceRefused('Expected optional terminal SHA-256.')
    root = Path(directory).absolute()
    with tempfile.TemporaryDirectory(prefix='whisper-evidence-') as temporary:
        snapshot = Path(temporary)
        hashes, identities = _fixed_metadata(root, snapshot, checkpoint)
        if hashes.get('request.json') != expected_request_sha256 or hashes.get('admission.json') != expected_admission_sha256 or hashes.get('project.json') != expected_project_revision[7:]:
            raise EvidenceRefused('Fixed metadata differs from admitted pins.')
        if expected_owner_sha256 is not None and hashes.get('owner.json') != expected_owner_sha256:
            raise EvidenceRefused('Owner receipt differs from saved snapshot.')
        admission = _record(snapshot,'admission.json')
        if not isinstance(admission.get('runtime'),dict) or admission['runtime'].get('executable_sha256') != expected_runtime_sha256:
            raise EvidenceRefused('Fixed runtime receipt differs from admitted pin.')
        from .owned_su2 import _load_owned
        try: _load_owned(snapshot)
        except (ValueError, KeyError) as exc: raise EvidenceRefused('Invalid fixed owned admission.') from exc
        owner = _owner_record(snapshot, expected_request_sha256) if 'owner.json' in hashes else None
        capture_scope = 'fixed_metadata_only'
        if owner is not None and owner['cleanup_verified'] and owner['root_exited']:
            admitted_owner_hash = hashes['owner.json']; admitted_owner_identity = identities['owner.json']
            def quiescent_checkpoint():
                checkpoint()
                if _sha(_read(root,'owner.json',admitted_owner_identity,checkpoint)) != admitted_owner_hash:
                    raise EvidenceRefused('Owned termination changed before replay.')
            full = snapshot / 'captured'; full.mkdir()
            hashes = capture_job_snapshot(root, full, quiescent_checkpoint)
            if hashes.get('owner.json') != admitted_owner_hash:
                raise EvidenceRefused('Owned termination changed during capture.')
            snapshot = full
            capture_scope = 'full_quiescent_snapshot'
        for name, expected in (('admission.json',expected_admission_sha256),
                               ('owner.json',expected_owner_sha256),('run/execution.json',expected_execution_sha256)):
            if expected is not None and hashes.get(name) != expected:
                raise EvidenceRefused('Evidence differs from pinned admission/terminal snapshot.')
        result = _inspect(snapshot, hashes, expected_request_sha256,
                          expected_project_revision, expected_runtime_sha256, checkpoint)
    result['evidence_capture_scope'] = capture_scope
    result['request_sha256'] = hashes['request.json']
    result['admission_sha256'] = hashes['admission.json']
    result['owner_sha256'] = hashes.get('owner.json')
    result['execution_sha256'] = hashes.get('run/execution.json')
    result['registration_state'] = 'not_determined_by_native_review'
    result['snapshot_binding'] = 'terminal_receipts_bound' if expected_owner_sha256 is not None and expected_execution_sha256 is not None else 'fresh_unregistered_consistency'
    result['source_sha256'] = _canonical_hash(hashes)
    result['source_files'] = hashes
    result['protocol'] = RUN_EVIDENCE_PROTOCOL
    result['limitations'] = ['Captured hashes are consistency checks, not authenticity signatures.',
        'Numerical gates do not establish mesh/domain independence, conservation, near-wall adequacy or physical validation.']
    if len(json.dumps(result, allow_nan=False).encode()) > 2*1024*1024:
        raise EvidenceRefused('Evidence display report exceeds its budget.')
    checkpoint(); return result


def _owner_record(root, request_sha):
    owner = _record(root, 'owner.json')
    owner_fields = {'protocol','request_sha256','status','return_code','elapsed_seconds','timed_out',
        'root_exited','cleanup_verified','output_budget_exceeded','executable_unchanged'}
    if set(owner) != owner_fields or type(owner['protocol']) is not int or owner['protocol'] != 1 or owner['request_sha256'] != request_sha:
        raise EvidenceRefused('Invalid owned termination receipt identity.')
    from .owned_su2 import validate_termination
    try: validate_termination({k:v for k,v in owner.items() if k not in ('protocol','request_sha256')})
    except ValueError as exc: raise EvidenceRefused('Invalid owned termination facts.') from exc
    return owner


def _inspect(root, hashes, request_sha, project_revision, runtime_sha, checkpoint):
    request = _model(JobRequest, _record(root, 'request.json'))
    state = _model(JobState, _record(root, 'state.json'))
    admission = _record(root, 'admission.json')
    from .owned_su2 import _load_owned
    try: _load_owned(root)  # One authoritative admitted-runtime/canonical-job contract.
    except (ValueError, KeyError) as exc: raise EvidenceRefused('Invalid owned job admission.') from exc
    if hashes.get('request.json') != request_sha or state.request_sha256 != request_sha or state.job_id != request.job_id:
        raise EvidenceRefused('Captured job request/state identity mismatch.')
    if not _JOB.fullmatch(request.job_id): raise EvidenceRefused('Invalid captured job identity.')
    if admission.get('request_sha256') != request_sha or admission.get('accepted_project_revision') != project_revision:
        raise EvidenceRefused('Admitted request/project identity mismatch.')
    if type(admission.get('protocol')) is not int or admission['protocol'] != 1:
        raise EvidenceRefused('Unsupported admission protocol.')
    runtime = admission.get('runtime', {})
    if type(runtime) is not dict or type(runtime.get('protocol')) is not int or runtime['protocol'] != 1 or runtime.get('mode') != 'native-windows-serial':
        raise EvidenceRefused('Unsupported runtime admission.')
    if runtime.get('executable_sha256') != runtime_sha or runtime.get('executable') != request.executable:
        raise EvidenceRefused('Admitted runtime identity mismatch.')
    if hashes.get('project.json') != project_revision[7:]:
        raise EvidenceRefused('Captured project bytes differ from accepted revision.')
    project = _model(ProjectRecord, _record(root, 'project.json'))
    if project != request.project or _canonical_hash(request.case.model_dump(mode='json')) != project.case_sha256:
        raise EvidenceRefused('Captured project/case linkage mismatch.')
    report = {'job_id':request.job_id,'project_id':project.project_id,
        'execution_state':state.phase,'integrity':'not_assessed','numerical':'inconclusive',
        'physical':'not_assessed','coefficients':None,'gates':[], 'convergence':None,
        'criteria':request.criteria.model_dump(mode='json'),'elapsed_seconds':None,
        'reference':request.case.reference.model_dump(mode='json'),
        'warnings':[], 'log_tails':{}}
    for name in ('stdout','stderr'):
        p = root/'run'/(name+'.log')
        if p.is_file():
            raw = p.read_bytes(); report['log_tails'][name] = {
                'text':raw[-MAX_LOG_TAIL_BYTES:].decode('utf-8',errors='replace'),
                'truncated':len(raw)>MAX_LOG_TAIL_BYTES,'total_bytes':len(raw)}
    owner = _owner_record(root, request_sha) if 'owner.json' in hashes else None
    if 'run/execution.json' not in hashes:
        if owner is not None:
            if owner['status'] == 'completed': raise EvidenceRefused('Completed owner has no execution evidence.')
            report['execution_state'] = owner['status']
            report['elapsed_seconds'] = owner['elapsed_seconds']
            report['ownership_cleanup_verified'] = owner['cleanup_verified']
        report['warnings'].append('No terminal execution record; no live process is inferred or resumed.')
        return report
    execution = _typed(ExecutionRecord, _record(root,'run/execution.json'), '1.2')
    manifest = _typed(RunManifest, _record(root,'run/manifest.json'), '1.0')
    if execution.schema_version != '1.2' or execution.input_snapshot_directory != 'inputs' or execution.working_directory != 'native_case':
        raise EvidenceRefused('Unsupported retained execution layout.')
    for value in (execution.config_path,execution.stdout_path,execution.stderr_path): _relative(value)
    if execution.stdout_path!='stdout.log' or execution.stderr_path!='stderr.log': raise EvidenceRefused('Unsupported log layout.')
    for records in (execution.input_artifacts,execution.output_artifacts):
        if len(records)>MAX_FILES or len({r.path for r in records})!=len(records): raise EvidenceRefused('Invalid artifact inventory.')
        for artifact in records: _relative(artifact.path)
    if execution.command != [request.executable, execution.config_path] or execution.backend_version != runtime.get('version') or manifest.backend.version != runtime.get('version') or execution.executable_sha256 != runtime_sha or manifest.case != request.case or manifest.case_sha256 != project.case_sha256 or {r.path:r.sha256 for r in execution.input_artifacts} != request.native_inputs:
        raise EvidenceRefused('Execution differs from admitted request/runtime.')
    checkpoint(); integrity = verify_execution(root/'run'); checkpoint()
    report['integrity'] = 'passed' if integrity['passed'] else 'failed'
    report['execution_state'] = execution.status.value; report['elapsed_seconds'] = execution.elapsed_seconds
    if not integrity['passed']:
        report['warnings'].append('Input/output integrity failed; coefficients and convergence are withheld.')
        return report
    if owner is None:
        report['warnings'].append('Owned process cleanup is not verified; numerical results are withheld.')
        return report
    if owner['status'] != execution.status.value or owner['status'] != state.phase or owner['return_code'] != execution.return_code or owner['timed_out'] != execution.timed_out or max(owner['elapsed_seconds'], .000001) != execution.elapsed_seconds:
        raise EvidenceRefused('Owned termination differs from canonical execution/state.')
    report['elapsed_seconds'] = owner['elapsed_seconds']  # Preserve the owner's zero-duration fact, not canonical positive floor.
    if not owner['cleanup_verified']:
        report['warnings'].append('Owned process cleanup is not verified; numerical results are withheld.')
        return report
    if execution.status == ExecutionStatus.COMPLETED and not (owner['root_exited'] and owner['return_code'] == 0 and owner['executable_unchanged'] and not owner['timed_out'] and not owner['output_budget_exceeded']):
        raise EvidenceRefused('Completed receipt lacks owned successful termination.')
    history_path = root/'run/native_case/history.csv'
    if history_path.is_file(): validate_history_budget(history_path)
    checkpoint(); result = assess_su2_run(root/'run',request.criteria); checkpoint()
    report['gates'] = [g.model_dump(mode='json') for g in result.quality_gates]
    report['warnings'].extend(result.warnings)
    gates = {g.name:g.passed for g in result.quality_gates}
    if execution.status == ExecutionStatus.COMPLETED and gates.get('history_integrity') is True and gates.get('history_parse') is True:
        history = parse_su2_history(history_path, dimension=integrity['dimension'])
        report['coefficients'] = result.coefficients.model_dump(mode='json')
        report['convergence'] = _chart(history, integrity['dimension'])
        report['moment_convention'] = result.provenance['moment_convention']
    if execution.status == ExecutionStatus.COMPLETED and report['gates']:
        report['numerical'] = 'passed' if all(g['passed'] for g in report['gates']) else 'failed'
    return report
