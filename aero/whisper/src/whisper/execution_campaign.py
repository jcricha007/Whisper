"""Checkpointed local execution of frozen canonical SU2 packages."""
from __future__ import annotations

import re
import os
import stat
import shutil
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Event

from pydantic import Field, model_validator

from .evidence import verify_execution
from .models import ExecutionStatus, StrictModel
from .preparation import verify_prepared
from .service import RunSummary, solve_prepared, write_json
from .qualification.capture import check_cancel, digest, fresh, local, read_json

NAME = re.compile(r'[a-z][a-z0-9-]{0,47}\Z')


@contextmanager
def _campaign_lock(root, *, cancel=None, timeout_seconds=920):
    """Serialize writers with bounded, cancellation-aware acquisition on both OSes."""
    check_cancel(cancel)
    path = local(Path(root).absolute(), '.lifecycle.lock')
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_RDWR | os.O_CREAT | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
    descriptor = os.open(path, flags, 0o600)
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError('Lifecycle lock must be an owned regular, non-linked file.')
        stream = os.fdopen(descriptor, 'r+b')
    except BaseException:
        os.close(descriptor)
        raise
    unlock = lambda: None
    acquired = False
    deadline = time.monotonic() + timeout_seconds
    try:
        stream.seek(0)
        try:
            import msvcrt
        except ImportError:  # non-Windows hosts
            import fcntl
            def attempt():
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            unlock = lambda: fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        else:
            def attempt():
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            unlock = lambda: msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        while True:
            check_cancel(cancel)
            try:
                attempt(); acquired = True; break
            except OSError as exc:
                if exc.errno not in (11, 13, 35, 36):
                    raise
                if time.monotonic() >= deadline:
                    raise TimeoutError('Timed out waiting for the execution campaign lifecycle owner.') from exc
                if cancel is None:
                    time.sleep(.05)
                else:
                    cancel.wait(.05)
        check_cancel(cancel)
        # Windows byte-range locks may cover EOF. Initialize only while owned;
        # writing byte zero before acquisition would fail under another owner.
        stream.seek(0); stream.write(b'0'); stream.flush(); stream.seek(0)
        yield
    finally:
        try:
            if acquired: unlock()
        finally: stream.close()


class ExecutionCampaignCase(StrictModel):
    name: str = Field(min_length=1, max_length=48)
    prepared_package: str = Field(min_length=1)


class ExecutionCampaignRequest(StrictModel):
    format: str = Field(default='whisper-execution-campaign', pattern=r'^whisper-execution-campaign$')
    schema_version: str = Field(default='1.0', pattern=r'^1\.0$')
    timeout_seconds: float = Field(default=900, gt=0, le=900)
    cases: list[ExecutionCampaignCase] = Field(min_length=1, max_length=10)

    @model_validator(mode='after')
    def valid_cases(self):
        names = [case.name for case in self.cases]
        if len(set(names)) != len(names) or any(not NAME.fullmatch(name) for name in names):
            raise ValueError('Execution campaign case names must be unique lowercase slugs.')
        return self


def _summarize(state):
    statuses = [case['status'] for case in state['cases']]
    state['status'] = ('cancelled' if state.get('cancelled') else
        'failed' if any(value in {'failed', 'reviewed_failed'} for value in statuses) else
        'complete' if all(value == 'passed' for value in statuses) else 'pending')
    state.pop('passed', None)
    if state['status'] == 'complete': state['passed'] = True
    elif state['status'] == 'failed': state['passed'] = False
    return state


def _state(root):
    value = read_json(local(root, 'state.json'))
    required = {'format', 'schema_version', 'request_sha256', 'campaign_sha256',
                'cancelled', 'cases', 'status'}
    if (not isinstance(value, dict) or set(value) not in (required, required | {'passed'})
            or value.get('format') != 'whisper-execution-campaign-state'
            or value.get('schema_version') != '1.0' or type(value.get('cancelled')) is not bool
            or not isinstance(value.get('cases'), list)
            or value.get('status') not in {'pending', 'failed', 'complete', 'cancelled'}
            or ('passed' in value and type(value['passed']) is not bool)):
        raise ValueError('Invalid execution campaign state.')
    return value


def create_execution_campaign(request_path, output, *, capture_sources=False):
    request_path = Path(request_path).absolute()
    request = ExecutionCampaignRequest.model_validate(read_json(request_path))
    packages = []
    for case in request.cases:
        package = local(request_path.parent, case.prepared_package)
        verify_prepared(package)
        packages.append((case, package, digest(package / 'receipt.json')))
    output = Path(output).absolute().resolve()
    for _, package, _ in packages:
        resolved = package.resolve()
        if output == resolved or output.is_relative_to(resolved) or resolved.is_relative_to(output):
            raise ValueError('Campaign output and prepared packages must not overlap.')
    root = fresh(output)
    if capture_sources:
        for case, package, receipt in packages:
            target = local(root / 'sources', case.prepared_package)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copytree(package, target, symlinks=True)
            verify_prepared(target)
            if digest(target / 'receipt.json') != receipt:
                raise ValueError('Prepared source changed while capturing campaign.')
    (root / 'source-request.json').write_bytes(request_path.read_bytes())
    config = {'format': 'whisper-execution-campaign-config', 'schema_version': '1.0',
        'source_root': '@captured' if capture_sources else str(request_path.parent), 'timeout_seconds': request.timeout_seconds,
        'cases': [case.model_dump(mode='json') | {'prepared_receipt_sha256': receipt}
                  for case, _, receipt in packages]}
    write_json(root / 'campaign.json', config)
    state = {'format': 'whisper-execution-campaign-state', 'schema_version': '1.0',
        'request_sha256': digest(root / 'source-request.json'),
        'campaign_sha256': digest(root / 'campaign.json'), 'cancelled': False,
        'cases': [{'name': case.name, 'prepared_package': case.prepared_package,
                   'prepared_receipt_sha256': receipt, 'status': 'pending', 'attempts': 0,
                   'latest_attempt': None, 'attempt_history': [], 'error': None}
                  for case, _, receipt in packages]}
    write_json(root / 'state.json', _summarize(state))
    return execution_campaign_status(root)


def _verify_attempt(root, case, record):
    attempt = local(root, record['path'])
    receipt = read_json(attempt / 'receipt.json')
    if set(receipt) != {'format', 'schema_version', 'case', 'package_receipt_sha256',
            'execution_sha256', 'result_sha256', 'job_sha256'}:
        raise ValueError('Malformed execution attempt receipt: ' + case['name'])
    if (receipt['format'] != 'whisper-execution-attempt' or receipt['schema_version'] != '1.0'
            or receipt['case'] != case['name']
            or receipt['package_receipt_sha256'] != case['prepared_receipt_sha256']
            or digest(attempt / 'receipt.json') != record['receipt_sha256']):
        raise ValueError('Execution attempt identity mismatch: ' + case['name'])
    run = attempt / 'run'
    integrity = verify_execution(run)
    if not integrity['passed']:
        raise ValueError('Execution attempt artifact verification failed: ' + case['name'])
    if (digest(run / 'execution.json') != receipt['execution_sha256']
            or digest(run / 'result.json') != receipt['result_sha256']
            or digest(run / 'job.json') != receipt['job_sha256']):
        raise ValueError('Execution attempt evidence changed: ' + case['name'])
    summary = RunSummary.model_validate(read_json(run / 'job.json'))
    if (summary.execution_sha256 != receipt['execution_sha256']
            or summary.result_sha256 != receipt['result_sha256']
            or summary.prepared_receipt_sha256 != receipt['package_receipt_sha256']):
        raise ValueError('Execution attempt summary differs from bound evidence: ' + case['name'])
    expected = ('passed' if summary.execution == ExecutionStatus.COMPLETED
                and summary.numerical_checks == 'passed' else 'reviewed_failed')
    if record['status'] != expected:
        raise ValueError('Execution campaign status differs from replayed evidence: ' + case['name'])


def execution_campaign_status(root):
    root = Path(root).absolute(); state = _state(root)
    if (digest(root / 'source-request.json') != state.get('request_sha256')
            or digest(root / 'campaign.json') != state.get('campaign_sha256')):
        raise ValueError('Execution campaign request or configuration changed.')
    request = ExecutionCampaignRequest.model_validate(read_json(root / 'source-request.json'))
    config = read_json(root / 'campaign.json')
    expected_config = {'format': 'whisper-execution-campaign-config', 'schema_version': '1.0',
        'source_root': config.get('source_root'), 'timeout_seconds': request.timeout_seconds,
        'cases': [case.model_dump(mode='json') | {'prepared_receipt_sha256': row['prepared_receipt_sha256']}
                  for case, row in zip(request.cases, state.get('cases', []))]}
    if config != expected_config:
        raise ValueError('Execution campaign configuration differs from its source request.')
    if config['source_root'] == '@captured':
        for row in config['cases']:
            package = local(root / 'sources', row['prepared_package'])
            verify_prepared(package)
            if digest(package / 'receipt.json') != row['prepared_receipt_sha256']:
                raise ValueError('Captured campaign package changed.')
    wanted = [(case.name, case.prepared_package) for case in request.cases]
    actual = []
    allowed = {'pending', 'running', 'passed', 'failed', 'reviewed_failed'}
    for case in state.get('cases', []):
        if (not isinstance(case, dict) or set(case) != {'name', 'prepared_package',
                'prepared_receipt_sha256', 'status', 'attempts', 'latest_attempt',
                'attempt_history', 'error'} or case.get('status') not in allowed
                or type(case.get('attempts')) is not int or case['attempts'] < 0
                or not isinstance(case.get('prepared_receipt_sha256'), str)
                or not isinstance(case.get('attempt_history'), list)
                or len(case['attempt_history']) != case['attempts']
                or (case.get('error') is not None and not isinstance(case['error'], str))):
            raise ValueError('Malformed execution campaign case state.')
        expected_attempt = (f"runs/{case['name']}/attempt-{case['attempts']:03d}"
                            if case['attempts'] else None)
        if case.get('latest_attempt') != expected_attempt:
            raise ValueError('Execution attempt identity differs from lifecycle state: ' + case['name'])
        actual.append((case['name'], case['prepared_package']))
        for index, record in enumerate(case['attempt_history'], 1):
            expected_path = f"runs/{case['name']}/attempt-{index:03d}"
            if (not isinstance(record, dict)
                    or set(record) != {'path', 'status', 'receipt_sha256', 'error'}
                    or record.get('path') != expected_path
                    or record.get('status') not in {'running', 'failed', 'passed', 'reviewed_failed'}
                    or (record.get('receipt_sha256') is not None and not isinstance(record['receipt_sha256'], str))
                    or (record.get('error') is not None and not isinstance(record['error'], str))):
                raise ValueError('Malformed execution attempt history: ' + case['name'])
            if record['status'] in {'passed', 'reviewed_failed'}:
                _verify_attempt(root, case, record)
            elif record['receipt_sha256'] is not None:
                raise ValueError('Failed/running attempt cannot claim a sealed receipt: ' + case['name'])
        if (case['status'] != 'pending' and case['attempt_history']
                and case['attempt_history'][-1]['status'] != case['status']):
            raise ValueError('Latest attempt differs from case lifecycle state: ' + case['name'])
    if actual != wanted:
        raise ValueError('Execution campaign case identity differs from its request.')
    return _summarize(state)


def _advance_execution_campaign_unlocked(root, *, executable=None, cancel: Event | None = None):
    root = Path(root).absolute(); state = execution_campaign_status(root)
    config = read_json(root / 'campaign.json')
    if state['cancelled']:
        raise ValueError('Execution campaign is cancelled; retained evidence was not changed.')
    interrupted = next((case for case in state['cases'] if case['status'] == 'running'), None)
    if interrupted:
        interrupted['status'] = 'failed'
        interrupted['error'] = 'Interrupted execution checkpoint recovered; retry creates a new attempt.'
        interrupted['attempt_history'][-1].update(status='failed', error=interrupted['error'])
        write_json(root / 'state.json', _summarize(state)); return _summarize(state)
    pending = next((case for case in state['cases'] if case['status'] == 'pending'), None)
    if pending is None: return state
    check_cancel(cancel)
    pending['attempts'] += 1
    relative = f"runs/{pending['name']}/attempt-{pending['attempts']:03d}"
    pending.update(status='running', latest_attempt=relative, error=None)
    pending['attempt_history'].append({'path': relative, 'status': 'running',
                                       'receipt_sha256': None, 'error': None})
    write_json(root / 'state.json', _summarize(state))
    attempt = local(root, relative)
    try:
        source_root = root / 'sources' if config['source_root'] == '@captured' else Path(config['source_root'])
        package = local(source_root, pending['prepared_package'])
        verify_prepared(package)
        package_sha = digest(package / 'receipt.json')
        if package_sha != pending['prepared_receipt_sha256']:
            raise ValueError('Prepared package changed after campaign creation: ' + pending['name'])
        attempt.mkdir(parents=True)
        outcome = solve_prepared(package, attempt / 'run', timeout_seconds=config['timeout_seconds'],
                                 executable=executable, cancel=cancel)
        summary = outcome.summary
        write_json(attempt / 'receipt.json', {'format': 'whisper-execution-attempt',
            'schema_version': '1.0', 'case': pending['name'],
            'package_receipt_sha256': package_sha,
            'execution_sha256': digest(attempt / 'run/execution.json'),
            'result_sha256': digest(attempt / 'run/result.json'),
            'job_sha256': digest(attempt / 'run/job.json')})
        pending['status'] = ('passed' if summary.execution == ExecutionStatus.COMPLETED
                             and summary.numerical_checks == 'passed' else 'reviewed_failed')
        pending['error'] = (None if pending['status'] == 'passed'
                            else 'Execution or numerical checks did not pass; inspect retained evidence.')
        pending['attempt_history'][-1].update(status=pending['status'],
            receipt_sha256=digest(attempt / 'receipt.json'), error=pending['error'])
    except Exception as exc:
        pending['status'] = 'failed'; pending['error'] = type(exc).__name__ + ': ' + str(exc)
        pending['attempt_history'][-1].update(status='failed', error=pending['error'])
    write_json(root / 'state.json', _summarize(state))
    return execution_campaign_status(root) if pending['status'] in {'passed', 'reviewed_failed'} else _summarize(state)


def advance_execution_campaign(root, *, executable=None, cancel: Event | None = None):
    root = Path(root).absolute()
    with _campaign_lock(root, cancel=cancel):
        return _advance_execution_campaign_unlocked(root, executable=executable, cancel=cancel)


def retry_execution_campaign_case(root, name, *, cancel=None):
    root = Path(root).absolute()
    with _campaign_lock(root, cancel=cancel):
        state = execution_campaign_status(root)
        case = next((row for row in state['cases'] if row['name'] == name), None)
        if case is None: raise ValueError('Unknown execution campaign case: ' + name)
        if case['status'] not in {'failed', 'reviewed_failed'}:
            raise ValueError('Only a failed execution campaign case can be retried.')
        case.update(status='pending', error=None)
        write_json(root / 'state.json', _summarize(state)); return _summarize(state)


def cancel_execution_campaign(root, *, cancel=None):
    root = Path(root).absolute()
    with _campaign_lock(root, cancel=cancel):
        state = execution_campaign_status(root)
        if state['status'] == 'complete': raise ValueError('Completed execution campaign cannot be cancelled.')
        state['cancelled'] = True
        write_json(root / 'state.json', _summarize(state)); return _summarize(state)
