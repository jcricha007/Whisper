"""Pure staging and evidence finalization for a trusted external process owner.

No helper in this module starts, probes, discovers or kills any process. Runtime
receipts are captured consistency records, never standalone launch authority.
"""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
import hashlib
from .capacity import MAX_MESH_BYTES, MAX_OUTPUT_BYTES, MAX_SECONDS
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import tempfile
import uuid

from .adapters.base import AdapterCapability
from .captured_project_setup import (_read, _encoded, _exact, _check_json,
    _no_link_path, _publish_no_replace, inspect_captured_case)
from .manifest import build_manifest, _canonical_hash
from .models import (AnalysisCase, ConvergenceCriteria, ExecutionRecord,
    ExecutionStatus, ArtifactRecord, FidelityTier)
from .preparation import ExternalFlowRecipe
from .projects import JobRequest, JobState, ProjectRecord, utc_now
from .service import write_json

OWNED_SU2_PROTOCOL = 1
SUPPORTED_SU2_VERSION = '8.5.0'
PROBE_ARGUMENTS = ('--help',)
MAX_PROBE_BYTES = 65536
MAX_TOTAL_BYTES = MAX_OUTPUT_BYTES
MAX_FILE_BYTES = MAX_MESH_BYTES
MAX_LOG_BYTES = 8 * 1024**2
MAX_HISTORY_BYTES = 8 * 1024**2
MAX_FILES = 256
MAX_DEPTH = 4
MAX_RECORD_BYTES = 1024**2
_SHA = re.compile(r'[0-9a-f]{64}\Z')
_REV = re.compile(r'sha256:[0-9a-f]{64}\Z')
_TERMINATION = {'status', 'return_code', 'elapsed_seconds', 'timed_out', 'root_exited',
                'cleanup_verified', 'output_budget_exceeded', 'executable_unchanged'}


def _hash(raw): return hashlib.sha256(raw).hexdigest()


def validate_termination(value):
    if type(value) is not dict or set(value) != _TERMINATION:
        raise ValueError('Unsupported owned termination schema.')
    if value['status'] not in ('completed', 'failed', 'cancelled', 'timed_out', 'blocked', 'unresolved'):
        raise ValueError('Invalid owned termination status.')
    if value['return_code'] is not None and type(value['return_code']) is not int:
        raise ValueError('Invalid owned return code.')
    if type(value['elapsed_seconds']) not in (int, float) or not math.isfinite(value['elapsed_seconds']) or not 0 <= value['elapsed_seconds'] <= 86400:
        raise ValueError('Invalid owned elapsed time.')
    for name in _TERMINATION - {'status', 'return_code', 'elapsed_seconds'}:
        if type(value[name]) is not bool: raise ValueError('Owned flags require booleans.')
    if value['status'] == 'unresolved':
        if value['cleanup_verified']: raise ValueError('Unresolved cleanup cannot be verified.')
    elif not value['cleanup_verified']:
        raise ValueError('Unverified cleanup must remain unresolved.')
    elif not value['root_exited'] and not (value['status'] in ('blocked', 'cancelled') and value['return_code'] is None):
        raise ValueError('Only a never-created blocked/cancelled launch may lack root exit.')
    if (value['status'] == 'timed_out') != value['timed_out']:
        raise ValueError('Owned timeout facts disagree.')
    if value['status'] == 'completed' and (value['return_code'] != 0 or not value['root_exited'] or value['output_budget_exceeded'] or not value['executable_unchanged']):
        raise ValueError('Owned completion facts do not support success.')
    return dict(value)


def _runtime(receipt, *, threads=1):
    from .capacity import MAX_THREADS
    if type(threads) is not int or not 1 <= threads <= MAX_THREADS:
        raise ValueError(f"OpenMP threads must be an integer from 1 to {MAX_THREADS}.")
    required = {'protocol', 'kind', 'executable', 'executable_sha256', 'version', 'mode',
                'probe_stdout_sha256', 'probe_stderr_sha256', 'environment'}
    if type(receipt) is not dict or set(receipt) != required or type(receipt['protocol']) is not int or receipt['protocol'] != 1 or receipt['kind'] != 'whisper-su2-admission':
        raise ValueError('Invalid selected-runtime receipt.')
    executable = receipt['executable']
    if type(executable) is not str or len(executable) > 1024:
        raise ValueError('Invalid selected executable path.')
    path = PureWindowsPath(executable)
    if not path.is_absolute() or not re.fullmatch(r'[A-Za-z]:', path.drive) or '..' in path.parts or path.name.lower() != 'su2_cfd.exe':
        raise ValueError('Select a local native Windows SU2_CFD.exe explicitly.')
    for name in ('executable_sha256', 'probe_stdout_sha256', 'probe_stderr_sha256'):
        if type(receipt[name]) is not str or not _SHA.fullmatch(receipt[name]):
            raise ValueError('Invalid selected-runtime identity hash.')
    mode = 'native-windows-serial' if threads == 1 else 'native-windows-openmp'
    environment = {'OMP_NUM_THREADS': '1'} if threads == 1 else {
        'OMP_NUM_THREADS': str(threads), 'OMP_THREAD_LIMIT': str(threads), 'OMP_DYNAMIC': 'FALSE', 'OMP_DISPLAY_ENV': 'VERBOSE'}
    if receipt['version'] != SUPPORTED_SU2_VERSION or receipt['mode'] != mode or receipt['environment'] != environment:
        raise ValueError('Unsupported selected-runtime mode or version.')
    return json.loads(_encoded(receipt))


def admit_runtime(executable, executable_sha256, stdout, stderr, termination, *, threads=1):
    """Parse explicit owned --help output only; does not execute a probe."""
    facts = validate_termination(termination)
    if facts['status'] != 'completed' or facts['elapsed_seconds'] > 5:
        raise ValueError('Runtime probe did not complete within its admitted duration.')
    if type(stdout) is not bytes or type(stderr) is not bytes or len(stdout) + len(stderr) > MAX_PROBE_BYTES:
        raise ValueError('Runtime probe output exceeded admission limits.')
    text = (stdout + b'\n' + stderr).decode('utf-8', errors='strict')
    versions = set(re.findall(r'\bSU2\s+v(\d+\.\d+\.\d+)\b', text))
    if versions != {SUPPORTED_SU2_VERSION} or 'SU2 v8.5.0 "Harrier", The Open-Source CFD Code' not in text:
        raise ValueError('Unsupported or ambiguous SU2 help banner.')
    if threads != 1:
        if '--threads' not in text:
            raise ValueError('Selected SU2 help does not advertise --threads; select an OpenMP-enabled build.')
        from .openmp import verify_openmp_environment
        verify_openmp_environment(stderr, threads)
    return _runtime({'protocol': 1, 'kind': 'whisper-su2-admission', 'executable': executable,
        'executable_sha256': executable_sha256, 'version': SUPPORTED_SU2_VERSION,
        'mode': 'native-windows-serial' if threads == 1 else 'native-windows-openmp', 'probe_stdout_sha256': _hash(stdout),
        'probe_stderr_sha256': _hash(stderr), 'environment': {'OMP_NUM_THREADS': '1'} if threads == 1 else {
            'OMP_NUM_THREADS': str(threads), 'OMP_THREAD_LIMIT': str(threads), 'OMP_DYNAMIC': 'FALSE', 'OMP_DISPLAY_ENV': 'VERBOSE'}}, threads=threads)


def _request(request):
    _check_json(request)
    required = {'protocol', 'operation_id', 'project_revision', 'capture_revision',
                'runtime', 'timeout_seconds', 'criteria'}
    if type(request) is not dict or set(request) != required or type(request['protocol']) is not int or request['protocol'] != 1:
        raise ValueError('Unsupported owned run request.')
    if type(request['operation_id']) is not str or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', request['operation_id']):
        raise ValueError('Invalid owned run identity.')
    for name in ('project_revision', 'capture_revision'):
        if type(request[name]) is not str or not _REV.fullmatch(request[name]): raise ValueError('Invalid accepted project revision.')
    timeout = request['timeout_seconds']
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 < timeout <= MAX_SECONDS:
        raise ValueError('Owned run timeout must be within 604800 seconds.')
    if type(request['criteria']) is not dict: raise ValueError('Expected explicit numerical criteria.')
    criteria = ConvergenceCriteria.model_validate(request['criteria'])
    cooked = criteria.model_dump(mode='json')
    if not _exact(request['criteria'], cooked) or criteria.min_rows > 100000 or criteria.tail_window > 100000:
        raise ValueError('Numerical criteria exceed supported history bounds.')
    return dict(request, runtime=_runtime(request['runtime']), criteria=cooked)


def _capability(runtime):
    return AdapterCapability(name='su2', role='Explicitly admitted native Windows serial SU2',
        source_url='https://github.com/su2code/SU2', license_id='LGPL-2.1-or-later',
        integration_mode='executable', numerical_authority=True,
        tiers=(FidelityTier.ENGINEERING_CFD,), available=True, version=runtime['version'],
        execution_enabled=True, detail='Selected owned runtime; hash/version consistency is not authenticity or CFD validation.')


def _plan(output, request, admission):
    return {'protocol': 1, 'job_id': request.job_id,
        'request_sha256': admission['request_sha256'],
        'admission_sha256': _hash(_read(output / 'admission.json', MAX_RECORD_BYTES)),
        'command': [admission['runtime']['executable'], 'case.cfg'],
        'working_directory': str(output / 'run/native_case'),
        'stdout_path': str(output / 'run/stdout.log'), 'stderr_path': str(output / 'run/stderr.log'),
        'timeout_seconds': request.timeout_seconds, 'environment': {'OMP_NUM_THREADS': '1'},
        'launch_files': {name: _hash(_read(output / name, MAX_FILE_BYTES)) for name in
            ('project.json', 'request.json', 'admission.json', 'run/manifest.json',
             'run/inputs/case.cfg', 'run/inputs/mesh.su2', 'run/native_case/case.cfg', 'run/native_case/mesh.su2')}}


def prepare_owned_run(project_root, request, output, *, checkpoint=lambda: None):
    """Capture fresh canonical inputs; returned launch plan grants no authority."""
    checkpoint(); spec = _request(request)
    project_root, output = Path(project_root).absolute(), Path(output).absolute()
    captured = inspect_captured_case(project_root, checkpoint=checkpoint)
    if captured['project_revision'] != spec['project_revision'] or captured['capture_revision'] != spec['capture_revision']:
        raise ValueError('Accepted captured case changed before run staging.')
    _no_link_path(output.parent)
    if output.exists() or output.is_symlink(): raise FileExistsError('Owned job destination exists.')
    stage = Path(tempfile.mkdtemp(prefix='.whisper-owned-run-', dir=output.parent))
    try:
        raw_project = _read(project_root / 'project.json', MAX_RECORD_BYTES)
        if 'sha256:' + _hash(raw_project) != spec['project_revision']: raise ValueError('Project changed during capture.')
        record = ProjectRecord.model_validate_json(raw_project)
        case = AnalysisCase.model_validate_json(_read(project_root / 'prepared/case.json', MAX_RECORD_BYTES))
        recipe = ExternalFlowRecipe.model_validate_json(_read(project_root / 'prepared/recipe.json', MAX_RECORD_BYTES))
        run = stage / 'run'; native = run / 'native_case'; native.mkdir(parents=True)
        inputs = run / 'inputs'; inputs.mkdir()
        hashes = {}
        for name in ('case.cfg', 'mesh.su2'):
            checkpoint(); raw = _read(project_root / 'prepared/native' / name, 16 * 1024**2)
            hashes[name] = _hash(raw)
            (native / name).write_bytes(raw); (inputs / name).write_bytes(raw)
        if hashes['mesh.su2'] != case.geometry.sha256: raise ValueError('Prepared mesh changed during run capture.')
        # Verify copied native configuration corresponds to the accepted preparation.
        source_receipt = json.loads(_read(project_root / 'prepared/receipt.json', MAX_RECORD_BYTES))
        if any(source_receipt['files']['native/' + name] != value for name, value in hashes.items()):
            raise ValueError('Prepared native inputs changed during capture.')
        manifest = build_manifest(project_root / 'prepared/case.json', selected_capability=_capability(spec['runtime']))
        if not manifest.ready: raise ValueError('Selected case is not admitted for native execution.')
        if manifest.case != case: raise ValueError('Case changed while building selected manifest.')
        job = JobRequest(job_id='wj_' + uuid.uuid4().hex, project=record, case=case, recipe=recipe,
            native_inputs=hashes, executable=spec['runtime']['executable'], timeout_seconds=spec['timeout_seconds'],
            criteria=ConvergenceCriteria(**spec['criteria']))
        write_json(stage / 'request.json', job.model_dump(mode='json'))
        (stage / 'project.json').write_bytes(raw_project)
        write_json(run / 'manifest.json', manifest.model_dump(mode='json'))
        admission = {'protocol': 1, 'kind': 'whisper-owned-run-admission',
            'operation_id': spec['operation_id'], 'job_id': job.job_id,
            'request_sha256': _hash(_read(stage / 'request.json', MAX_RECORD_BYTES)),
            'project_sha256': _hash(raw_project), 'accepted_project_revision': spec['project_revision'], 'capture_sha256': spec['capture_revision'][7:],
            'case_sha256': record.case_sha256, 'runtime': spec['runtime']}
        write_json(stage / 'admission.json', admission)
        write_json(stage / 'state.json', JobState(job_id=job.job_id,
            request_sha256=admission['request_sha256'], phase='running', started_at_utc=utc_now()).model_dump(mode='json'))
        # The sole process owner exclusively creates stdout/stderr logs; native
        # staging must not precreate, truncate or replace those output records.
        if inspect_captured_case(project_root, checkpoint=checkpoint) != captured:
            raise ValueError('Captured case changed before owned stage publication.')
        checkpoint(); _publish_no_replace(stage, output)
        return _plan(output, job, admission)
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def _load_owned(output):
    from .scoped_project_inspection import _json
    raw_request = _read(output / 'request.json', MAX_RECORD_BYTES)
    request = JobRequest.model_validate_json(raw_request)
    admission = _json(_read(output / 'admission.json', MAX_RECORD_BYTES))
    runtime = _runtime(admission['runtime'])
    project = _read(output / 'project.json', MAX_RECORD_BYTES)
    if (type(admission.get('protocol')) is not int or admission['protocol'] != 1
            or admission.get('kind') != 'whisper-owned-run-admission'
            or admission.get('job_id') != request.job_id
            or admission.get('request_sha256') != _hash(raw_request)
            or admission.get('project_sha256') != _hash(project)
            or admission.get('accepted_project_revision') != 'sha256:' + _hash(project)
            or ProjectRecord.model_validate_json(project) != request.project
            or admission.get('case_sha256') != request.project.case_sha256
            or _canonical_hash(request.case.model_dump(mode='json')) != request.project.case_sha256
            or request.executable != runtime['executable']):
        raise ValueError('Owned job admission differs from captured request.')
    state = JobState.model_validate_json(_read(output / 'state.json', MAX_RECORD_BYTES))
    if state.job_id != request.job_id or state.request_sha256 != _hash(raw_request):
        raise ValueError('Owned job state identity differs from request.')
    return request, admission, state


def _terminal_report(output, request, admission, facts, *, execution_sha256=None):
    return {'protocol': 1, 'job_id': request.job_id, 'status': facts['status'],
        'request_sha256': admission['request_sha256'],
        'admission_sha256': _hash(_read(output / 'admission.json', MAX_RECORD_BYTES)),
        'owner_sha256': _hash(_read(output / 'owner.json', MAX_RECORD_BYTES)),
        'execution_sha256': execution_sha256,
        'cleanup_verified': facts['cleanup_verified'], 'numerical_validation': 'not_assessed',
        'physical_validation': 'not_assessed'}


def finalize_owned_run(output, termination, *, checkpoint=lambda: None):
    """Retain owner facts and bounded canonical execution evidence, never execute.

    Unresolved cleanup retains metadata only; it does not read live solver files.
    A terminal output/identity limit failure similarly preserves evidence in place
    without fabricating a complete execution inventory. Caller can retry metadata
    recovery after interruption; this function never resumes or reruns a solver.
    """
    checkpoint(); output = Path(output).absolute(); facts = validate_termination(termination)
    request, admission, state = _load_owned(output)
    owner = {'protocol': 1, 'request_sha256': admission['request_sha256'], **facts}
    owner_path = output / 'owner.json'
    if owner_path.exists():
        previous = json.loads(_read(owner_path, MAX_RECORD_BYTES))
        if previous != owner and not (previous.get('status') == 'unresolved' and previous.get('request_sha256') == admission['request_sha256']):
            raise ValueError('A different terminal owner report is already retained.')
    write_json(owner_path, owner)
    state.phase = 'blocked' if facts['status'] in ('blocked', 'unresolved') else facts['status']
    state.finished_at_utc = None if facts['status'] == 'unresolved' else utc_now()
    state.error = ('owned_cleanup_unresolved' if facts['status'] == 'unresolved'
                   else 'owned_output_budget_exceeded' if facts['output_budget_exceeded']
                   else 'admitted_executable_changed' if not facts['executable_unchanged'] else None)
    write_json(output / 'state.json', state.model_dump(mode='json'))
    if (facts['status'] in ('blocked', 'unresolved') or not facts['root_exited']
            or facts['output_budget_exceeded'] or not facts['executable_unchanged']):
        return _terminal_report(output, request, admission, facts)
    from .bounded_run_evidence import capture_job_snapshot
    with tempfile.TemporaryDirectory(prefix='whisper-owned-finalize-') as temporary:
        snapshot = Path(temporary)
        hashes = capture_job_snapshot(output, snapshot, checkpoint=checkpoint)
        run = snapshot / 'run'
        if not {'run/stdout.log', 'run/stderr.log'} <= set(hashes):
            state.error = 'owned_diagnostic_logs_missing'
            if facts['status'] == 'completed': state.phase = 'blocked'
            write_json(output / 'state.json', state.model_dump(mode='json'))
            if facts['status'] == 'completed':
                raise ValueError('Completed execution requires both retained owner-created logs.')
            return _terminal_report(output, request, admission, facts)
        from .models import RunManifest
        manifest = RunManifest.model_validate_json(_read(run / 'manifest.json', MAX_RECORD_BYTES))
        if manifest.case != request.case or manifest.case_sha256 != request.project.case_sha256 or manifest.backend.version != admission['runtime']['version']:
            raise ValueError('Owned manifest differs from admitted case/runtime.')
        for name, digest in request.native_inputs.items():
            if name not in ('case.cfg', 'mesh.su2') or hashes.get('run/inputs/' + name) != digest:
                raise ValueError('Owned immutable native input snapshot changed.')
        execution_path = output / 'run/execution.json'
        if execution_path.exists():
            execution = ExecutionRecord.model_validate_json(_read(execution_path, MAX_RECORD_BYTES))
            if (execution.status.value != facts['status'] or execution.return_code != facts['return_code']
                    or execution.timed_out != facts['timed_out']
                    or execution.elapsed_seconds != max(facts['elapsed_seconds'], .000001)
                    or execution.executable_sha256 != admission['runtime']['executable_sha256']
                    or execution.case_sha256 != request.project.case_sha256
                    or execution.geometry_sha256 != request.case.geometry.sha256
                    or execution.manifest_id != manifest.manifest_id
                    or execution.backend != 'su2' or execution.backend_version != admission['runtime']['version']
                    or execution.command != [request.executable, 'case.cfg']
                    or execution.environment != {'OMP_NUM_THREADS': '1'}
                    or execution.working_directory != 'native_case' or execution.input_snapshot_directory != 'inputs'
                    or execution.config_path != 'case.cfg' or execution.stdout_path != 'stdout.log' or execution.stderr_path != 'stderr.log'
                    or {r.path: r.sha256 for r in execution.input_artifacts} != request.native_inputs):
                raise ValueError('Retained execution differs from the recorded owner.')
            # Reject every artifact path not present in the already bounded
            # snapshot before invoking the legacy verifier.
            for artifact in execution.output_artifacts:
                if hashes.get('run/' + artifact.path) != artifact.sha256:
                    raise ValueError('Retained execution artifact differs from captured output.')
            from .evidence import verify_execution
            if not verify_execution(run)['passed']:
                raise ValueError('Retained execution evidence no longer verifies.')
            return _terminal_report(output, request, admission, facts, execution_sha256=_hash(_read(execution_path, MAX_RECORD_BYTES)))
        finished = datetime.now(UTC)
        # No claim of exact process start wall time: this is derived from owner
        # elapsed duration at finalization, documented in execution.warning.
        started = finished - timedelta(seconds=facts['elapsed_seconds'])
        outputs = []
        for name, digest in sorted(hashes.items()):
            if not name.startswith('run/') or name == 'run/execution.json': continue
            relative = name[4:]
            outputs.append(ArtifactRecord(path=relative, size_bytes=(snapshot / name).stat().st_size, sha256=digest))
        execution = ExecutionRecord(run_id='wr_' + request.job_id[3:19], manifest_id=manifest.manifest_id,
            case_sha256=manifest.case_sha256, geometry_sha256=request.case.geometry.sha256,
            config_path='case.cfg', input_snapshot_directory='inputs',
            executable_sha256=admission['runtime']['executable_sha256'], backend='su2',
            backend_version=admission['runtime']['version'], adapter_version=__import__('whisper').__version__,
            command=[request.executable, 'case.cfg'], environment={'OMP_NUM_THREADS': '1'},
            working_directory='native_case', started_at_utc=started.isoformat(), finished_at_utc=finished.isoformat(),
            elapsed_seconds=max(facts['elapsed_seconds'], .000001), status=ExecutionStatus(facts['status']),
            return_code=facts['return_code'], timed_out=facts['timed_out'],
            stdout_path='stdout.log', stderr_path='stderr.log',
            input_artifacts=[ArtifactRecord(path=name, size_bytes=(run / 'inputs' / name).stat().st_size, sha256=digest)
                             for name, digest in sorted(request.native_inputs.items())],
            output_artifacts=outputs,
            warning='Owned process facts are supplied by the trusted host; hashes establish consistency, not authenticity. '
                    'Wall timestamps are finalization-derived using owner elapsed duration, not measured process creation timestamps. '
                    'Execution completion is not numerical or physical validation.')
        checkpoint(); write_json(execution_path, execution.model_dump(mode='json'))
        return _terminal_report(output, request, admission, facts, execution_sha256=_hash(_read(execution_path, MAX_RECORD_BYTES)))


def _retry_manifest(snapshot, request, admission):
    """Replay launch semantics, not the unavailable original manifest byte pin."""
    from .models import RunManifest
    actual = RunManifest.model_validate_json(_read(snapshot/'run/manifest.json', MAX_RECORD_BYTES))
    if request.case.geometry.uri != 'native/mesh.su2':
        raise ValueError('Recovery requires the canonical portable mesh URI.')
    with tempfile.TemporaryDirectory(prefix='whisper-retry-manifest-') as temporary:
        root = Path(temporary); (root/'native').mkdir()
        (root/'native/mesh.su2').write_bytes(_read(snapshot/'run/inputs/mesh.su2', MAX_FILE_BYTES))
        write_json(root/'case.json', request.case.model_dump(mode='json'))
        expected = build_manifest(root/'case.json', selected_capability=_capability(admission['runtime']))
    # Producer version is retained provenance, not a requirement to use the
    # currently installed release. Replay its identity rather than invalidating
    # older evidence whenever the application package is upgraded.
    recorded_identity = _canonical_hash({'case_sha256': actual.case_sha256,
        'geometry_sha256': actual.geometry_qualification.actual_sha256,
        'backend': actual.backend.name, 'backend_version': actual.backend.version,
        'whisper_version': actual.whisper_version})
    if actual.manifest_id != 'wm_' + recorded_identity[:16]:
        raise ValueError('Retained manifest producer identity does not replay.')
    left, right = actual.model_dump(mode='json'), expected.model_dump(mode='json')
    right['whisper_version'] = left['whisper_version']
    right['manifest_id'] = left['manifest_id']
    # Environment and resolved source path describe the original staging host.
    # They are not regenerated execution authority or original-byte evidence.
    left.pop('environment'); right.pop('environment')
    for payload in (left, right):
        geometry = payload['geometry_qualification']; geometry.pop('resolved_path')
        for check in geometry['checks']:
            if check['name'] == 'exists': check['detail'] = '<captured source path>'
    if left != right or not actual.ready:
        raise ValueError('Retained manifest does not replay admitted launch semantics.')


def retry_owned_run(output, termination, *, expected_request_sha256,
                    expected_admission_sha256, expected_project_revision,
                    expected_capture_revision, expected_runtime_sha256,
                    operation_id, checkpoint=lambda: None):
    """Explicit bounded finalization retry; no process, probe, or solver replay.

    Authority comes from caller-held pins and confirmed terminal facts. Existing
    terminal records are immutable; only a matching incomplete state may advance.
    All validation is performed on private captures before publishing anything.
    """
    checkpoint(); output = Path(output).absolute()
    facts = validate_termination(termination)
    if not facts['cleanup_verified'] or facts['status'] == 'unresolved':
        raise ValueError('Finalization retry requires confirmed terminal cleanup.')
    request, admission, state = _load_owned(output)
    if (expected_request_sha256 != admission['request_sha256']
            or expected_admission_sha256 != _hash(_read(output/'admission.json', MAX_RECORD_BYTES))
            or expected_project_revision != admission['accepted_project_revision']
            or expected_capture_revision != 'sha256:' + admission['capture_sha256']
            or expected_runtime_sha256 != admission['runtime']['executable_sha256']
            or operation_id != admission['operation_id']):
        raise ValueError('Finalization retry differs from saved admission pins.')
    owner = {'protocol': 1, 'request_sha256': admission['request_sha256'], **facts}
    owner_path = output/'owner.json'
    if owner_path.exists() or owner_path.is_symlink():
        from .scoped_project_inspection import _json
        if not _exact(_json(_read(owner_path, MAX_RECORD_BYTES)), owner):
            raise ValueError('Finalization retry differs from retained terminal owner.')
    phase = 'blocked' if facts['status'] == 'blocked' else facts['status']
    if state.phase not in ('running', phase, 'blocked') or (state.phase == 'blocked' and state.error not in
            (None, 'owned_diagnostic_logs_missing', 'owned_output_budget_exceeded', 'admitted_executable_changed')):
        raise ValueError('Finalization retry conflicts with retained state.')
    metadata_only = (facts['status'] == 'blocked' or not facts['root_exited']
                     or facts['output_budget_exceeded'] or not facts['executable_unchanged'])
    if metadata_only and ((output/'run/execution.json').exists() or (output/'run/execution.json').is_symlink()):
        raise ValueError('Metadata-only terminal facts conflict with retained execution.')
    with tempfile.TemporaryDirectory(prefix='whisper-finalization-retry-') as temporary:
        snapshot = Path(temporary)/'snapshot'; snapshot.mkdir()
        if metadata_only:
            hashes = {}
            for name in ('request.json', 'admission.json', 'project.json', 'state.json', 'owner.json'):
                path = output/name
                if name == 'owner.json' and not path.exists() and not path.is_symlink(): continue
                raw = _read(path, MAX_RECORD_BYTES); hashes[name] = _hash(raw)
                (snapshot/name).write_bytes(raw)
            # Do not inspect possibly live/unstarted output files, even to recover.
        else:
            from .bounded_run_evidence import capture_job_snapshot
            hashes = capture_job_snapshot(output, snapshot, checkpoint=checkpoint)
            for name in ('case.cfg', 'mesh.su2'):
                for parent in ('inputs', 'native_case'):
                    if hashes.get('run/'+parent+'/'+name) != request.native_inputs.get(name):
                        raise ValueError('Finalization retry native launch inputs changed.')
            _retry_manifest(snapshot, request, admission)
        captured_request, captured_admission, captured_state = _load_owned(snapshot)
        if (captured_request != request or captured_admission != admission or captured_state != state
                or hashes.get('request.json') != expected_request_sha256
                or hashes.get('admission.json') != expected_admission_sha256
                or 'sha256:' + hashes.get('project.json', '') != expected_project_revision):
            raise ValueError('Pinned admission changed during recovery capture.')
        if 'owner.json' in hashes:
            from .scoped_project_inspection import _json
            if not _exact(_json(_read(snapshot/'owner.json', MAX_RECORD_BYTES)), owner):
                raise ValueError('Terminal owner changed during recovery capture.')
        original_state = _read(snapshot/'state.json', MAX_RECORD_BYTES)
        # Existing pipeline validates canonical execution/output bindings on this
        # private copy. Its writes cannot mutate the retained source on conflict.
        result = finalize_owned_run(snapshot, facts, checkpoint=checkpoint)
        generated = {}
        for name in ('owner.json', 'run/execution.json'):
            candidate = snapshot/name
            if not candidate.exists(): continue
            if name in hashes:
                # Existing records remain byte-for-byte authoritative. The legacy
                # finalizer rewrites owner JSON formatting only inside the copy.
                continue
            generated[name] = _read(candidate, MAX_RECORD_BYTES)
        final_state = JobState.model_validate_json(_read(snapshot/'state.json', MAX_RECORD_BYTES))
        prior_state = JobState.model_validate_json(original_state)
        # Preserve a previously retained terminal timestamp, including an earlier
        # finalization interrupted after owner/state but before execution capture.
        if prior_state.finished_at_utc is not None:
            final_state.finished_at_utc = prior_state.finished_at_utc
        state_bytes = _encoded(final_state.model_dump(mode='json'))
        if final_state == prior_state: state_bytes = original_state

        def unchanged():
            if not metadata_only:
                with tempfile.TemporaryDirectory(prefix='whisper-retry-recheck-') as check_root:
                    current = capture_job_snapshot(output, Path(check_root))
                if current != hashes:
                    raise ValueError('Retained job inventory changed during finalization retry.')
            for name, digest in hashes.items():
                if _hash(_read(output/name, MAX_FILE_BYTES)) != digest:
                    raise ValueError('Retained job changed during finalization retry.')
            for name in generated:
                if name not in hashes and ((output/name).exists() or (output/name).is_symlink()):
                    raise ValueError('Terminal publication collided with another writer.')

        checkpoint(); unchanged()
        for name, raw in generated.items():
            checkpoint(); unchanged()
            path = output/name
            # Same-filesystem atomic exclusive publication; never truncate a
            # conflicting terminal record, including a racing writer's record.
            descriptor, temporary_name = tempfile.mkstemp(prefix='.whisper-retry-', dir=path.parent)
            try:
                with os.fdopen(descriptor, 'wb') as stream: stream.write(raw)
                _publish_no_replace(Path(temporary_name), path)
            finally:
                Path(temporary_name).unlink(missing_ok=True)
            hashes[name] = _hash(raw)
        checkpoint(); unchanged()
        if state_bytes != original_state:
            write_json(output/'state.json', final_state.model_dump(mode='json'))
        return _terminal_report(output, request, admission, facts,
            execution_sha256=result['execution_sha256'])

