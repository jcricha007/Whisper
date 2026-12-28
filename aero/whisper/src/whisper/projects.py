"""Portable standalone CFD projects and captured jobs; no client-app imports."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import Field

from .manifest import _canonical_hash
from .models import (AnalysisCase, ConvergenceCriteria, ExecutionRecord, ExecutionStatus,
                     PositiveFloat, RunManifest, Sha256, StrictModel)
from .preparation import ExternalFlowRecipe, prepare_3d, verify_prepared
from .service import solve_prepared, write_json
from .su2_results import assess_su2_run
from .validation import load_case, sha256_file


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


class ProjectRecord(StrictModel):
    format: Literal['whisper-project'] = 'whisper-project'
    schema_version: Literal['1.0'] = '1.0'
    project_id: str = Field(pattern=r'^wp_[0-9a-f]{32}$')
    title: str = Field(min_length=1, max_length=160)
    created_at_utc: str
    case_sha256: Sha256
    prepared_receipt_sha256: Sha256


class JobRequest(StrictModel):
    format: Literal['whisper-project-job-request'] = 'whisper-project-job-request'
    schema_version: Literal['1.0'] = '1.0'
    job_id: str = Field(pattern=r'^wj_[0-9a-f]{32}$')
    project: ProjectRecord
    case: AnalysisCase
    recipe: ExternalFlowRecipe
    native_inputs: dict[str, Sha256]
    executable: str | None = None
    timeout_seconds: PositiveFloat = 3600
    criteria: ConvergenceCriteria = Field(default_factory=ConvergenceCriteria)


class JobState(StrictModel):
    format: Literal['whisper-project-job-state'] = 'whisper-project-job-state'
    schema_version: Literal['1.0'] = '1.0'
    job_id: str = Field(pattern=r'^wj_[0-9a-f]{32}$')
    request_sha256: Sha256
    phase: Literal['running', 'completed', 'failed', 'timed_out', 'cancelled', 'blocked']
    started_at_utc: str
    finished_at_utc: str | None = None
    error: str | None = None


def _no_links(root: Path) -> None:
    if root.is_symlink() or any(p.is_symlink() for p in root.rglob('*')):
        raise ValueError('Project inputs and evidence cannot contain symbolic links.')


def create_project(case_path: Path, recipe: ExternalFlowRecipe,
                   output: Path, *, title: str | None = None) -> ProjectRecord:
    """Atomically capture one immutable case/recipe; no solver is started."""
    case_path, output = Path(case_path).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError('Choose a fresh project folder; existing projects are never overwritten.')
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.whisper-project-', dir=output.parent))
    try:
        prepare_3d(case_path, recipe, stage / 'prepared')
        case = load_case(stage / 'prepared/case.json')
        record = ProjectRecord(project_id='wp_' + uuid.uuid4().hex,
            title=title or case.case_id, created_at_utc=utc_now(),
            case_sha256=_canonical_hash(case.model_dump(mode='json')),
            prepared_receipt_sha256=sha256_file(stage / 'prepared/receipt.json'))
        (stage / 'jobs').mkdir()
        write_json(stage / 'project.json', record.model_dump(mode='json'))
        if output.exists():
            raise ValueError('Project output appeared during preparation.')
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return record


def open_project(root: Path) -> tuple[ProjectRecord, AnalysisCase, ExternalFlowRecipe]:
    """Replay the project definition; inspection never executes a native tool."""
    root = Path(root).resolve()
    _no_links(root)
    record = ProjectRecord.model_validate_json((root / 'project.json').read_text(encoding='utf-8'))
    verify_prepared(root / 'prepared')
    case = load_case(root / 'prepared/case.json')
    recipe = ExternalFlowRecipe.model_validate_json((root / 'prepared/recipe.json').read_text(encoding='utf-8'))
    if (record.case_sha256 != _canonical_hash(case.model_dump(mode='json'))
            or record.prepared_receipt_sha256 != sha256_file(root / 'prepared/receipt.json')):
        raise ValueError('Project definition no longer matches its captured case and recipe.')
    return record, case, recipe


def list_jobs(root: Path) -> list[dict]:
    """Read lifecycle records only; recorded states require explicit re-review."""
    root = Path(root).resolve()
    project = ProjectRecord.model_validate_json((root / 'project.json').read_text(encoding='utf-8'))
    jobs = root / 'jobs'
    if jobs.is_symlink():
        raise ValueError('Job directory cannot be a symbolic link.')
    rows = []
    for directory in sorted(jobs.iterdir()) if jobs.exists() else []:
        if not directory.is_dir() or directory.is_symlink():
            raise ValueError('Unexpected entry in the project jobs directory.')
        row = {'job_id': directory.name, 'phase': 'invalid', 'review': 'required'}
        try:
            state = JobState.model_validate_json((directory / 'state.json').read_text(encoding='utf-8'))
            request = JobRequest.model_validate_json((directory / 'request.json').read_text(encoding='utf-8'))
            if state.job_id != directory.name or request.job_id != directory.name or request.project.project_id != project.project_id:
                raise ValueError('Job identity mismatch.')
            if sha256_file(directory / 'request.json') != state.request_sha256:
                raise ValueError('Captured job request checksum mismatch.')
            row.update(phase=state.phase, started_at_utc=state.started_at_utc,
                       finished_at_utc=state.finished_at_utc, error=state.error)
        except (OSError, ValueError) as exc:
            row['error'] = str(exc)
        rows.append(row)
    return rows


def run_project(root: Path, *, executable: str | None = None,
                timeout_seconds: float = 3600, criteria: ConvergenceCriteria | None = None,
                cancel: threading.Event | None = None, on_started=None) -> Path:
    """Capture a request, run through the common service, retain terminal evidence.

    Each invocation owns its process tree. Independent CLI calls may create
    independent jobs; the desktop controller admits one active task at a time.
    """
    if os.name == 'nt':
        from .standalone_windows import owner_api, selected_image, _cancel_check
        owner_api(); _cancel_check(cancel); selected_image(executable)
        from .captured_project_setup import _no_link_path
        _no_link_path(Path(root).absolute())
    root = Path(root).resolve()
    project, _, _ = open_project(root)
    with tempfile.TemporaryDirectory(prefix='whisper-project-run-') as temporary:
        captured = Path(temporary) / 'prepared'
        shutil.copytree(root / 'prepared', captured, symlinks=True)
        verify_prepared(captured)
        if sha256_file(captured / 'receipt.json') != project.prepared_receipt_sha256:
            raise ValueError('Project changed while its job was being captured.')
        case = load_case(captured / 'case.json')
        recipe = ExternalFlowRecipe.model_validate_json((captured / 'recipe.json').read_text())
        request = JobRequest(job_id='wj_' + uuid.uuid4().hex, project=project,
            case=case, recipe=recipe, executable=executable, timeout_seconds=timeout_seconds,
            criteria=criteria or ConvergenceCriteria(),
            native_inputs={p.relative_to(captured / 'native').as_posix(): sha256_file(p)
                for p in (captured / 'native').rglob('*') if p.is_file()})
        directory = root / 'jobs' / request.job_id
        directory.mkdir(parents=True, exist_ok=False)
        write_json(directory / 'request.json', request.model_dump(mode='json'))
        state = JobState(job_id=request.job_id, request_sha256=sha256_file(directory / 'request.json'),
                         phase='running', started_at_utc=utc_now())
        write_json(directory / 'state.json', state.model_dump(mode='json'))
        try:
            if on_started is not None:
                on_started(directory)
            outcome = solve_prepared(captured, directory / 'run', executable=executable,
                timeout_seconds=timeout_seconds, criteria=request.criteria, cancel=cancel)
            state.phase = outcome.execution.status.value
        except KeyboardInterrupt:
            state.phase, state.error = 'cancelled', 'Interrupted by the owning client.'
            raise
        except Exception as exc:
            state.phase, state.error = 'blocked', str(exc)
            raise
        finally:
            state.finished_at_utc = utc_now()
            write_json(directory / 'state.json', state.model_dump(mode='json'))
    return directory


def review_job(directory: Path) -> dict:
    """Reassess native records against the captured request, ignoring cached results."""
    directory = Path(directory).resolve()
    _no_links(directory)
    request = JobRequest.model_validate_json((directory / 'request.json').read_text(encoding='utf-8'))
    state = JobState.model_validate_json((directory / 'state.json').read_text(encoding='utf-8'))
    if (request.job_id != directory.name or state.job_id != request.job_id
            or sha256_file(directory / 'request.json') != state.request_sha256
            or _canonical_hash(request.case.model_dump(mode='json')) != request.project.case_sha256):
        raise ValueError('Captured request, project or job identity mismatch.')
    report = {'job_id': request.job_id, 'project_id': request.project.project_id,
        'recorded_phase': state.phase, 'case': request.case.model_dump(mode='json'),
        'recipe': request.recipe.model_dump(mode='json'), 'criteria': request.criteria.model_dump(mode='json'),
        'execution': 'not_recorded', 'integrity': 'not_assessed', 'numerical_checks': 'inconclusive',
        'physical_validation': 'not_assessed', 'coefficients': None, 'error': state.error}
    run = directory / 'run'
    if not (run / 'execution.json').exists():
        return report
    execution = ExecutionRecord.model_validate_json((run / 'execution.json').read_text(encoding='utf-8'))
    manifest = RunManifest.model_validate_json((run / 'manifest.json').read_text(encoding='utf-8'))
    if (manifest.case != request.case or manifest.case_sha256 != request.project.case_sha256
            or {r.path: r.sha256 for r in execution.input_artifacts} != request.native_inputs):
        raise ValueError('Native run differs from the captured project job request.')
    result = assess_su2_run(run, request.criteria)
    integrity = result.provenance['bundle_integrity']['passed']
    evaluable = integrity and execution.status == ExecutionStatus.COMPLETED
    report.update(execution=execution.status.value, integrity='passed' if integrity else 'failed',
        numerical_checks=('passed' if all(g.passed for g in result.quality_gates) else 'failed')
            if evaluable else 'inconclusive',
        coefficients=result.coefficients.model_dump(mode='json'),
        quality_gates=[g.model_dump(mode='json') for g in result.quality_gates],
        warnings=result.warnings, execution_sha256=sha256_file(run / 'execution.json'))
    return report


def review_project(root: Path) -> dict:
    record, case, recipe = open_project(root)
    rows = []
    for entry in list_jobs(root):
        try:
            report = review_job(Path(root) / 'jobs' / entry['job_id'])
            if report['project_id'] != record.project_id:
                raise ValueError('Job belongs to another project.')
            rows.append(report)
        except (OSError, ValueError, ImportError) as exc:
            rows.append({'job_id': entry['job_id'], 'integrity': 'failed', 'error': str(exc),
                         'physical_validation': 'not_assessed'})
    return {'format': 'whisper-project-review', 'schema_version': '1.0',
        'project': record.model_dump(mode='json'), 'case': case.model_dump(mode='json'),
        'recipe': recipe.model_dump(mode='json'), 'jobs': rows,
        'physical_validation': 'not_assessed',
        'limitations': ['Recorded job phases are lifecycle evidence, not convergence or physical validation.',
            'Reviews recheck captured native inputs and results; hash receipts do not authenticate the producer.',
            'A running record without an owned live task remains unresolved; opening a project never resumes it.']}
