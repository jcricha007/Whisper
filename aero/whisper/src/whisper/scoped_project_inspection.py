"""Protocol 1: bounded record inspection, not native replay or solver admission.

The caller supplies a read-only, root-confined capability. It must reject links,
reparse points and changing sources before returning bytes or directory entries.
No path is opened by this module. All returned structures are detached snapshots.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Protocol

from .manifest import _canonical_hash
from .models import AnalysisCase
from .preparation import ExternalFlowRecipe
from .projects import JobRequest, JobState, ProjectRecord

PROJECT_INSPECTION_PROTOCOL = 1
MAX_RECORD_BYTES = 2 * 1024 * 1024
MAX_TOTAL_BYTES = 8 * 1024 * 1024
MAX_DEPTH = 32
MAX_NODES = 50000
MAX_JOBS = 1000
_JOB = re.compile(r'wj_[0-9a-f]{32}\Z')
_SHA = re.compile(r'[0-9a-f]{64}\Z')
_RECEIPT_FILES = {'case.json', 'recipe.json', 'preparation.json', 'native/case.cfg', 'native/mesh.su2'}


class InspectionResources(Protocol):
    def read_bytes(self, relative: str, *, scope: str = 'project') -> bytes: ...
    def list_children(self, relative: str, *, scope: str = 'project'): ...


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key: ' + key)
        result[key] = value
    return result


def _json(raw):
    if type(raw) is not bytes or len(raw) > MAX_RECORD_BYTES:
        raise ValueError('Inspection record byte limit exceeded or not bytes.')
    def constant(value):
        raise ValueError('Nonfinite JSON number: ' + value)
    try:
        value = json.loads(raw.decode('utf-8'), object_pairs_hook=_pairs, parse_constant=constant)
    except (UnicodeError, RecursionError) as exc:
        raise ValueError('Invalid or excessively nested inspection JSON.') from exc
    stack, count = [(value, 0)], 0
    while stack:
        item, depth = stack.pop()
        count += 1
        if depth > MAX_DEPTH or count > MAX_NODES:
            raise ValueError('Inspection JSON complexity limit exceeded.')
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError('Nonfinite JSON number.')
        if isinstance(item, dict):
            stack.extend((v, depth + 1) for v in item.values())
        elif isinstance(item, list):
            stack.extend((v, depth + 1) for v in item)
    if not isinstance(value, dict):
        raise ValueError('Inspection record must be an object.')
    return value


def _model(model, payload):
    if payload.get('schema_version') != '1.0':
        raise ValueError('Missing or unsupported explicit record schema_version.')
    if model in (ProjectRecord, JobRequest, JobState) and 'format' not in payload:
        raise ValueError('Missing explicit record format.')
    if model is JobRequest:
        for name in ('project', 'case', 'recipe'):
            if not isinstance(payload.get(name), dict) or payload[name].get('schema_version') != '1.0':
                raise ValueError('Missing or unsupported captured record schema_version.')
        if payload['project'].get('format') != 'whisper-project':
            raise ValueError('Missing explicit captured project format.')
    value = model.model_validate(payload)
    normalized = value.model_dump(mode='json')
    def compare(raw, cooked):
        if isinstance(raw, dict) and isinstance(cooked, dict):
            return all(k in cooked and compare(v, cooked[k]) for k, v in raw.items())
        if isinstance(raw, list) and isinstance(cooked, list):
            return len(raw) == len(cooked) and all(compare(a, b) for a, b in zip(raw, cooked))
        if type(raw) in (int, float) and type(cooked) in (int, float):
            return raw == cooked
        return type(raw) is type(cooked) and raw == cooked
    if not compare(payload, normalized):
        raise ValueError('Inspection record requires exact JSON field types and values.')
    return value


class _Capture:
    def __init__(self, resources, checkpoint):
        self.resources, self.checkpoint = resources, checkpoint
        self.hashes, self.size = {}, 0

    def read(self, path):
        self.checkpoint()
        raw = self.resources.read_bytes(path, scope='project')
        self.checkpoint()
        if type(raw) is not bytes:
            raise ValueError('Inspection capability must return bytes.')
        self.size += len(raw)
        if self.size > MAX_TOTAL_BYTES:
            raise ValueError('Inspection total byte limit exceeded.')
        self.hashes[path] = hashlib.sha256(raw).hexdigest()
        return _json(raw)

    def seal(self, result):
        self.checkpoint()
        result.update(protocol=PROJECT_INSPECTION_PROTOCOL,
            source_files=dict(sorted(self.hashes.items())),
            source_sha256=_canonical_hash(self.hashes),
            native_integrity='not_assessed', numerical_checks='not_assessed',
            physical_validation='not_assessed',
            limitations=['Recorded metadata only; no mesh, configuration or result replay.',
                'Hashes establish captured consistency, not producer authenticity.',
                'Recorded running state does not prove a live owned solver; no run is resumed.'])
        return result


def _project(capture):
    record = _model(ProjectRecord, capture.read('project.json'))
    case = _model(AnalysisCase, capture.read('prepared/case.json'))
    recipe = _model(ExternalFlowRecipe, capture.read('prepared/recipe.json'))
    receipt = capture.read('prepared/receipt.json')
    if (set(receipt) != {'format', 'schema_version', 'files'}
            or receipt['format'] != 'whisper-prepared-3d' or receipt['schema_version'] != '1.0'
            or not isinstance(receipt['files'], dict) or set(receipt['files']) != _RECEIPT_FILES
            or any(type(v) is not str or not _SHA.fullmatch(v) for v in receipt['files'].values())):
        raise ValueError('Invalid prepared receipt record.')
    if (record.case_sha256 != _canonical_hash(case.model_dump(mode='json'))
            or record.prepared_receipt_sha256 != capture.hashes['prepared/receipt.json']
            or receipt['files']['case.json'] != capture.hashes['prepared/case.json']
            or receipt['files']['recipe.json'] != capture.hashes['prepared/recipe.json']
            or case.geometry.uri != 'native/mesh.su2'
            or case.geometry.sha256 != receipt['files']['native/mesh.su2']):
        raise ValueError('Captured project definition record mismatch.')
    return record, case, recipe, receipt


def inspect_project(resources: InspectionResources, *, checkpoint=lambda: None) -> dict:
    """Read four fixed records and nonrecursive job names. No job evidence read."""
    capture = _Capture(resources, checkpoint)
    record, case, recipe, _ = _project(capture)
    checkpoint()
    jobs = []
    seen = set()
    for entry in resources.list_children('jobs', scope='project').entries:
        checkpoint()
        # Capability supplies immediate listing-relative entries, never a recursive tree.
        path, kind = entry.path, entry.kind
        name = path
        if (type(name) is not str or not _JOB.fullmatch(name)
                or kind != 'directory' or name in seen or len(jobs) >= MAX_JOBS):
            raise ValueError('Invalid or excessive project job directory entries.')
        seen.add(name)
        jobs.append({'job_id': name, 'review': 'not_inspected'})
    return capture.seal({'format': 'whisper-project-inspection',
        'project': record.model_dump(mode='json'), 'case': case.model_dump(mode='json'),
        'recipe': recipe.model_dump(mode='json'), 'record_consistency': 'passed',
        'job_choices': 'captured_names_only',
        'jobs': sorted(jobs, key=lambda row: row['job_id'])})


def inspect_job(resources: InspectionResources, job_id: str, *, checkpoint=lambda: None) -> dict:
    """Recheck four project records plus one request/state pair; no run files read."""
    if type(job_id) is not str or not _JOB.fullmatch(job_id):
        raise ValueError('Invalid selected job ID.')
    capture = _Capture(resources, checkpoint)
    record, case, recipe, receipt = _project(capture)
    project_source_sha256 = _canonical_hash(capture.hashes)
    prefix = 'jobs/' + job_id + '/'
    request = _model(JobRequest, capture.read(prefix + 'request.json'))
    state = _model(JobState, capture.read(prefix + 'state.json'))
    expected_native = {name.removeprefix('native/'): receipt['files'][name]
                       for name in ('native/case.cfg', 'native/mesh.su2')}
    if (request.job_id != job_id or state.job_id != job_id or request.project != record
            or request.case != case or request.recipe != recipe or request.native_inputs != expected_native
            or state.request_sha256 != capture.hashes[prefix + 'request.json']):
        raise ValueError('Captured job request/state/project record mismatch.')
    return capture.seal({'format': 'whisper-job-inspection', 'job_id': job_id,
        'project_id': record.project_id, 'project_source_sha256': project_source_sha256, 'record_consistency': 'passed',
        'recorded_phase': state.phase, 'started_at_utc': state.started_at_utc,
        'finished_at_utc': state.finished_at_utc, 'error': state.error,
        'execution': 'not_assessed', 'result': 'not_inspected'})
