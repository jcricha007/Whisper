"""Standalone project commands shared with the desktop client."""
from pathlib import Path
import json
import typer
from .projects import create_project, list_jobs, run_project, review_project
from .preparation import ExternalFlowRecipe
from .project_bundles import export_project, import_project

app = typer.Typer(help='Captured CFD projects, jobs, review and portable bundles.')

def _checked(task):
    try:
        return task()
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        typer.echo(f'PROJECT BLOCKED: {exc}', err=True)
        raise typer.Exit(2) from exc


def invoke(task):
    value = _checked(task)
    if hasattr(value, 'model_dump'): value = value.model_dump(mode='json')
    typer.echo(json.dumps(value, indent=2, default=str))
    return value

@app.command('create')
def create(case: Path, recipe: Path = typer.Option(...), output: Path = typer.Option(...)):
    invoke(lambda: create_project(case, ExternalFlowRecipe.model_validate_json(recipe.read_text(encoding='utf-8')), output))

@app.command('run')
def run(project: Path, executable: str = typer.Option(None), timeout: float = typer.Option(3600)):
    directory = invoke(lambda: run_project(project, executable=executable, timeout_seconds=timeout))
    from .projects import review_job
    report = _checked(lambda: review_job(directory))
    _check_job_outcome(report)


def _check_job_outcome(report):
    if report['execution'] != 'completed':
        raise typer.Exit(4)
    if report['integrity'] != 'passed' or report['numerical_checks'] != 'passed':
        raise typer.Exit(3)


@app.command('review-job')
def review_saved_job(directory: Path):
    """Reassess only the chosen retained job directory without solving again."""
    from .projects import review_job

    report = invoke(lambda: review_job(directory))
    _check_job_outcome(report)

@app.command('describe')
def describe(project: Path):
    """Check a saved definition without replaying or running jobs."""
    from .projects import open_project

    def summarize():
        record, case, recipe = open_project(project)
        return dict(format='whisper-project-definition', schema_version='1.0',
                    project=record.model_dump(mode='json'),
                    case=case.model_dump(mode='json'),
                    recipe=recipe.model_dump(mode='json'),
                    prepared_definition_checked=True, job_evidence_checked=False)
    invoke(summarize)


@app.command('compare-definitions')
def compare_definitions(left: Path, right: Path):
    """Compare two checked archived project definitions; do not review jobs."""
    from .projects import open_project

    def compare():
        a, _, _ = open_project(left)
        b, _, _ = open_project(right)
        def identity(record):
            return dict(project_id=record.project_id, case_sha256=record.case_sha256,
                        prepared_receipt_sha256=record.prepared_receipt_sha256)

        return dict(format='whisper-project-definition-comparison', schema_version='1.0',
                    left=identity(a), right=identity(b),
                    same_project_id=a.project_id == b.project_id,
                    same_case=a.case_sha256 == b.case_sha256,
                    same_prepared_definition=(
                        a.prepared_receipt_sha256 == b.prepared_receipt_sha256),
                    job_evidence_checked=False)

    invoke(compare)


@app.command('list-jobs')
def list_saved_jobs(project: Path):
    """List saved lifecycle records without running or reassessing any job."""
    invoke(lambda: {
        'format': 'whisper-project-job-list',
        'schema_version': '1.0',
        'scope': 'recorded_lifecycle_only',
        'jobs': list_jobs(project),
    })


@app.command('review')
def review(project: Path, require_passing_jobs: bool = typer.Option(
        False, '--require-passing-jobs',
        help='Fail unless the project has saved jobs and every job passes its recorded checks.'),
        summary_only: bool = typer.Option(
            False, '--summary-only', help='Print outcomes and errors without all detailed evidence.')):
    report = _checked(lambda: review_project(project))
    jobs = report['jobs']
    if summary_only:
        def keys(*names):
            return [{name: job[name] for name in names if name in job} for job in jobs]

        report = dict(format='whisper-project-review-summary', schema_version='1.0',
                      project=report['project'], job_count=len(jobs),
                      jobs=keys('job_id', 'recorded_phase', 'execution', 'integrity',
                                'numerical_checks', 'physical_validation', 'error'),
                      physical_validation=report['physical_validation'],
                      limitations=report['limitations'])
    invoke(lambda: report)
    if any(job.get('integrity') == 'failed' for job in jobs):
        raise typer.Exit(3)
    if require_passing_jobs:
        if not jobs or any(job.get('execution') != 'completed' for job in jobs):
            raise typer.Exit(4)
        if any(job.get('integrity') != 'passed' or job.get('numerical_checks') != 'passed'
               for job in jobs):
            raise typer.Exit(3)

@app.command('export')
def export(project: Path, output: Path = typer.Option(...)):
    invoke(lambda: export_project(project, output))

@app.command('import')
def unpack(bundle: Path, output: Path = typer.Option(...)):
    invoke(lambda: import_project(bundle, output))

@app.command('create-setup')
def create_setup(setup: Path, output: Path = typer.Option(...)):
    from .project_setup import ProjectSetup, create_from_setup
    invoke(lambda: create_from_setup(ProjectSetup.model_validate_json(setup.read_text(encoding='utf-8')),output,base=setup.resolve().parent))

@app.command('setup-schema')
def setup_schema():
    from .project_setup import ProjectSetup
    typer.echo(json.dumps(ProjectSetup.model_json_schema(),indent=2))

@app.command('validate-setup')
def validate_setup(setup: Path):
    """Validate saved setup settings without opening the mesh or running a solver."""
    from .project_setup import ProjectSetup
    from .manifest import _canonical_hash

    def summarize():
        record = ProjectSetup.model_validate_json(setup.read_text(encoding='utf-8'))
        settings = record.model_dump(mode='json')
        return dict(format='whisper-setup-validation', schema_version='1.0',
                    status='settings_validated', case_id=record.case_id,
                    mesh_reference=record.mesh, geometry_revision=record.revision,
                    settings=settings, settings_sha256=_canonical_hash(settings),
                    mesh_checked=False, native_solver_executed=False)
    invoke(summarize)
