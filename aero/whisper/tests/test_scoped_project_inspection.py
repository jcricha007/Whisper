"""Pure capability tests. Real preparation fixture creates records before inspection."""
import hashlib
import json
from types import SimpleNamespace

import pytest
from test_preparation_3d import case3d, recipe
from whisper.projects import create_project, JobRequest, JobState
from whisper.scoped_project_inspection import inspect_project, inspect_job, _json, MAX_RECORD_BYTES
from whisper.models import AnalysisCase
from whisper.preparation import ExternalFlowRecipe


class Captured:
    def __init__(self, root):
        self.files = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob('*') if p.is_file()}
        self.jobs = []
        self.reads = []

    def read_bytes(self, relative, *, scope):
        assert scope == 'project'
        self.reads.append(relative)
        return self.files[relative]

    def list_children(self, relative, *, scope):
        assert relative == 'jobs' and scope == 'project'
        return SimpleNamespace(entries=tuple(SimpleNamespace(path=j, kind='directory') for j in self.jobs))


@pytest.fixture
def captured(case3d, tmp_path):
    root = tmp_path / 'project'
    record = create_project(case3d, recipe(), root)
    resources = Captured(root)
    job_id = 'wj_' + '1' * 32
    request = JobRequest(job_id=job_id, project=record,
        case=AnalysisCase.model_validate_json(resources.files['prepared/case.json']),
        recipe=ExternalFlowRecipe.model_validate_json(resources.files['prepared/recipe.json']),
        native_inputs={name: hashlib.sha256(resources.files['prepared/native/' + name]).hexdigest()
                       for name in ['case.cfg', 'mesh.su2']})
    raw = request.model_dump_json().encode()
    state = JobState(job_id=job_id, request_sha256=hashlib.sha256(raw).hexdigest(),
        phase='running', started_at_utc='2026-11-14T00:00:00Z')
    resources.files['jobs/' + job_id + '/request.json'] = raw
    resources.files['jobs/' + job_id + '/state.json'] = state.model_dump_json().encode()
    resources.jobs = [job_id]
    return resources, job_id


def test_bounded_project_and_job(captured):
    resources, job = captured
    project = inspect_project(resources)
    assert len(resources.reads) == 4
    assert project['jobs'] == [{'job_id': job, 'review': 'not_inspected'}]
    resources.reads.clear()
    report = inspect_job(resources, job)
    assert len(resources.reads) == 6
    assert report['project_source_sha256'] == project['source_sha256']
    assert report['recorded_phase'] == 'running'
    assert report['native_integrity'] == report['numerical_checks'] == report['physical_validation'] == 'not_assessed'
    assert not any('/run/' in p or p.endswith('.su2') for p in resources.reads)
    report['source_files'].clear()
    assert inspect_job(resources, job)['source_files']


@pytest.mark.parametrize('raw', [b'{"a":1,"a":2}', b'{"a":NaN}', b'{"a":1e999}', b'[]',
    b'{"a":' + b'[' * 40 + b'0' + b']' * 40 + b'}', b' ' * (MAX_RECORD_BYTES + 1)],
    ids=['duplicate-key', 'nan', 'nonfinite-exponent', 'wrong-root', 'too-deep', 'too-large'])
def test_json_guards(raw):
    with pytest.raises(ValueError): _json(raw)


@pytest.mark.parametrize('field,value', [('project_id','wp_'+'2'*32), ('case_sha256','0'*64), ('title',True)])
def test_changed_project_rejected(captured, field, value):
    resources, job = captured
    record = json.loads(resources.files['project.json'])
    record[field] = value
    resources.files['project.json'] = json.dumps(record).encode()
    with pytest.raises(ValueError): inspect_job(resources, job)


@pytest.mark.parametrize('phase', ['completed','failed','cancelled','timed_out','blocked'])
def test_recorded_phase_not_execution(captured, phase):
    resources, job = captured
    path = 'jobs/' + job + '/state.json'
    state = json.loads(resources.files[path]); state['phase'] = phase
    resources.files[path] = json.dumps(state).encode()
    result = inspect_job(resources, job)
    assert result['recorded_phase'] == phase
    assert result['execution'] == 'not_assessed'


def test_mismatched_request_and_paths(captured):
    resources, job = captured
    resources.files['jobs/' + job + '/request.json'] += b' '
    with pytest.raises(ValueError): inspect_job(resources, job)
    for bad in ['../escape', job + '/run', '', True]:
        with pytest.raises(ValueError): inspect_job(resources, bad)
    resources.jobs = ['../escape']
    with pytest.raises(ValueError): inspect_project(resources)


def test_cancel_checkpoint(captured):
    resources, _ = captured
    def stop(): raise RuntimeError('cancelled')
    with pytest.raises(RuntimeError, match='cancelled'): inspect_project(resources, checkpoint=stop)
    assert resources.reads == []


def test_project_choices_duplicate_and_excess(captured):
    resources, job = captured
    resources.jobs = [job, job]
    with pytest.raises(ValueError): inspect_project(resources)
    resources.jobs = ['wj_' + format(i, '032x') for i in range(1001)]
    with pytest.raises(ValueError): inspect_project(resources)


def test_receipt_link_and_scalar_coercion(captured):
    resources, _ = captured
    case = json.loads(resources.files['prepared/case.json'])
    case['flow']['mach'] = str(case['flow']['mach'])
    resources.files['prepared/case.json'] = json.dumps(case).encode()
    with pytest.raises(ValueError, match='exact JSON'): inspect_project(resources)


def test_missing_record_propagates(captured):
    resources, job = captured
    del resources.files['jobs/' + job + '/state.json']
    with pytest.raises(KeyError): inspect_job(resources, job)


@pytest.mark.parametrize('field', ['schema_version', 'format'])
def test_explicit_header_versions_required(captured, field):
    resources, _ = captured
    data = json.loads(resources.files['project.json']); del data[field]
    resources.files['project.json'] = json.dumps(data).encode()
    with pytest.raises(ValueError): inspect_project(resources)
