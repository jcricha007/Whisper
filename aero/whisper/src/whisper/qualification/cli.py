"""CLI client of the same capture/review services used by the desktop."""
import json
from pathlib import Path
from typing import Annotated, Literal

import typer

from .capture import capture_benchmark, capture_run
from .catalog import catalog
from .models import RunRequest, StudyRequest
from .pygcs import evaluate
from .review import review_run
from .study import review_study, run_study

app = typer.Typer(no_args_is_help=True, help='Capture benchmark references, review exported walls and assess three grids.')


def emit(work):
    try:
        report = work()
    except (OSError, ValueError, KeyError, ImportError) as exc:
        typer.echo('QUALIFICATION BLOCKED: '+str(exc), err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(json.dumps(report, indent=2, allow_nan=False))
    if (report.get('execution') in ('incomplete','cancelled') or report.get('passed') is False or report.get('exported_study_checks') == 'failed'
            or report.get('exported_evidence_checks') == 'failed' or report.get('comparison_checks') == 'failed'
            or (report.get('format') == 'whisper-qualification-workspace' and report.get('status') == 'failed')):
        raise typer.Exit(code=3)


@app.command('catalog')
def show_catalog():
    """Show source pins, case conditions and geometry/reference caveats offline."""
    emit(catalog)


@app.command('schema')
def schema(kind: Literal['run', 'study']):
    """Print an input schema; all relative paths resolve beside that input JSON."""
    emit(lambda: (RunRequest if kind == 'run' else StudyRequest).model_json_schema())


@app.command('capture-benchmark')
def benchmark(benchmark: str, output: Annotated[Path, typer.Option('--output', '-o')],
              sources: Annotated[Path | None, typer.Option(exists=True, file_okay=False)] = None):
    """Explicitly fetch pinned primary data, or capture an exact offline mirror."""
    emit(lambda: capture_benchmark(benchmark, output, sources=sources))


@app.command('capture-run')
def capture(request: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
            output: Annotated[Path, typer.Option('--output', '-o')]):
    """Freeze solver-exported inputs and observations; does not execute a solver."""
    emit(lambda: capture_run(request, output))


@app.command('review-run')
def review(root: Annotated[Path, typer.Argument(exists=True, file_okay=False)]):
    """Recompute mesh, full-wall, stability and conservation gates offline."""
    emit(lambda: review_run(root))


@app.command('study')
def study(request: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
          output: Annotated[Path, typer.Option('--output', '-o')]):
    """Capture exactly three grids; run admitted external pyGCS in an owned process."""
    emit(lambda: run_study(request, output))


@app.command('review-study')
def replay(root: Annotated[Path, typer.Argument(exists=True, file_okay=False)]):
    """Verify and replay the study using recorded external output, without execution."""
    emit(lambda: review_study(root))


@app.command('evaluate-pygcs')
def evaluate_component(output: Annotated[Path, typer.Option('--output', '-o')]):
    """Check the real external package against published and independent examples."""
    emit(lambda: evaluate(output))


@app.command('stage-openfoam-walls')
def stage_walls(request: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
                output: Annotated[Path, typer.Option('--output', '-o')]):
    """Compatibility name for the bounded native OpenFOAM evidence export."""
    from .openfoam_walls import stage_openfoam_walls
    emit(lambda: stage_openfoam_walls(request, output))


@app.command('export-openfoam-evidence')
def export_openfoam(request: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
                    output: Annotated[Path, typer.Option('--output', '-o')]):
    """Seal native mesh/wall/history/runtime evidence; report unavailable gates."""
    from .openfoam_walls import stage_openfoam_walls
    emit(lambda: stage_openfoam_walls(request, output))


@app.command('audit-structured-wall-grid')
def structured_wall(request: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
                    output: Annotated[Path, typer.Option('--output', '-o')]):
    """Seal auditable structured-row wall evidence without inventing prism layers."""
    from .structured_wall import audit_structured_wall
    emit(lambda: audit_structured_wall(request, output))


@app.command('create-campaign')
def campaign_create(request: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
                    output: Annotated[Path, typer.Option('--output','-o')]):
    """Create a resumable campaign for imported sealed run evidence."""
    from .campaign import create_campaign
    emit(lambda:create_campaign(request,output))


@app.command('advance-campaign')
def campaign_advance(root: Annotated[Path, typer.Argument(exists=True,file_okay=False)]):
    """Import and independently review the next pending campaign case."""
    from .campaign import advance_campaign
    emit(lambda:advance_campaign(root))


@app.command('campaign-status')
def campaign_show(root: Annotated[Path, typer.Argument(exists=True,file_okay=False)]):
    """Re-verify sealed campaign evidence and show lifecycle state."""
    from .campaign import campaign_status
    emit(lambda:campaign_status(root))


@app.command('retry-campaign-case')
def campaign_retry(root: Annotated[Path, typer.Argument(exists=True,file_okay=False)],name:str):
    """Return one retained failed import to pending for a new attempt."""
    from .campaign import retry_campaign_case
    emit(lambda:retry_campaign_case(root,name))


@app.command('cancel-campaign')
def campaign_cancel(root: Annotated[Path, typer.Argument(exists=True,file_okay=False)]):
    """Cancel future imports while retaining campaign evidence."""
    from .campaign import cancel_campaign
    emit(lambda:cancel_campaign(root))


@app.command('compare-campaign')
def campaign_compare(request: Annotated[Path, typer.Argument(exists=True,dir_okay=False)],
                     output: Annotated[Path, typer.Option('--output','-o')]):
    """Seal honest grid/domain observations from passed campaign cases."""
    from .comparison import compare_campaign
    emit(lambda:compare_campaign(request,output))


@app.command('create-execution-campaign')
def execution_create(request: Annotated[Path, typer.Argument(exists=True,dir_okay=False)],
                     output: Annotated[Path, typer.Option('--output','-o')]):
    """Create a bounded campaign over frozen canonical SU2 packages."""
    from whisper.execution_campaign import create_execution_campaign
    emit(lambda:create_execution_campaign(request,output))


@app.command('advance-execution-campaign')
def execution_advance(root: Annotated[Path, typer.Argument(exists=True,file_okay=False)],
                      executable: Annotated[str | None, typer.Option('--executable')]=None):
    """Execute one pending prepared package with the admitted SU2 service."""
    from whisper.execution_campaign import advance_execution_campaign
    emit(lambda:advance_execution_campaign(root,executable=executable))


@app.command('execution-campaign-status')
def execution_show(root: Annotated[Path, typer.Argument(exists=True,file_okay=False)]):
    from whisper.execution_campaign import execution_campaign_status
    emit(lambda:execution_campaign_status(root))


@app.command('retry-execution-campaign-case')
def execution_retry(root: Annotated[Path, typer.Argument(exists=True,file_okay=False)],name:str):
    from whisper.execution_campaign import retry_execution_campaign_case
    emit(lambda:retry_execution_campaign_case(root,name))


@app.command('cancel-execution-campaign')
def execution_cancel(root: Annotated[Path, typer.Argument(exists=True,file_okay=False)]):
    from whisper.execution_campaign import cancel_execution_campaign
    emit(lambda:cancel_execution_campaign(root))


@app.command('compare-reference')
def reference_compare(request: Annotated[Path, typer.Argument(exists=True,dir_okay=False)],
                      output: Annotated[Path, typer.Option('--output','-o')]):
    """Seal native Cf, Cp or u+ comparisons to pinned benchmark bytes."""
    from .reference_compare import compare_reference
    emit(lambda:compare_reference(request,output))


@app.command('study-campaign')
def campaign_study(request: Annotated[Path, typer.Argument(exists=True,dir_okay=False)],
                   output: Annotated[Path, typer.Option('--output','-o')]):
    """Build a self-contained three-grid study from passed campaign cases."""
    from .campaign_study import run_campaign_study
    emit(lambda:run_campaign_study(request,output))


@app.command('review-campaign-study')
def campaign_study_review(root: Annotated[Path, typer.Argument(exists=True,file_okay=False)]):
    """Replay an embedded campaign study without its source campaign."""
    from .campaign_study import review_campaign_study
    emit(lambda:review_campaign_study(root))


@app.command('create-workspace')
def workspace_create(output: Annotated[Path, typer.Option('--output','-o')]):
    from .workspace import create_workspace
    emit(lambda:create_workspace(output))


@app.command('workspace-status')
def workspace_show(root: Annotated[Path, typer.Argument(exists=True,file_okay=False)]):
    from .workspace import workspace_status
    emit(lambda:workspace_status(root))


@app.command('import-workspace-artifact')
def workspace_import(root: Annotated[Path, typer.Argument(exists=True,file_okay=False)],
                     source: Annotated[Path, typer.Argument(exists=True,file_okay=False)],
                     name: Annotated[str, typer.Option('--name')]):
    from .workspace import import_workspace_artifact
    emit(lambda:import_workspace_artifact(root,source,name))


@app.command('retry-workspace-artifact')
def workspace_retry(root: Annotated[Path, typer.Argument(exists=True,file_okay=False)],
                    source: Annotated[Path, typer.Argument(exists=True,file_okay=False)],
                    name: Annotated[str, typer.Option('--name')]):
    from .workspace import retry_workspace_artifact
    emit(lambda:retry_workspace_artifact(root,source,name))


@app.command('recover-workspace')
def workspace_recover(root: Annotated[Path, typer.Argument(exists=True,file_okay=False)]):
    from .workspace import recover_workspace
    emit(lambda:recover_workspace(root))


@app.command('native-plate')
def native_plate(output: Annotated[Path, typer.Option('--output','-o')],
                 executable: Annotated[Path, typer.Option(exists=True,dir_okay=False)],
                 mode: Literal['single','study']='single',
                 family: Literal['published','wall-focused']='published',
                 recipe: Literal['legacy-farfield','pressure-outlet','pressure-outlet-first-order-sa']='legacy-farfield',
                 sources: Annotated[Path | None, typer.Option(exists=True,file_okay=False)]=None,
                 iterations: int=6000, timeout_seconds: int=600, threads: int=1):
    """Run one plate or three grids plus an expanded domain with installed SU2 8.5.0."""
    from .native_plate import PlatePlan, acquire_plate
    emit(lambda:acquire_plate(output,executable,PlatePlan(mode=mode,family=family,recipe=recipe,iterations=iterations,
              timeout_seconds=timeout_seconds,threads=threads),sources=sources,
              progress=lambda case:typer.echo('Running native '+case,err=True)))


@app.command('inspect-native-plate')
def inspect_native_plate(root: Annotated[Path, typer.Argument(exists=True,file_okay=False)]):
    """Verify the sealed suite and recompute exports/assessments from its native files."""
    from .native_plate import inspect_plate
    emit(lambda:inspect_plate(root))


@app.command('plate-field-map')
def plate_field_map(root: Annotated[Path,typer.Argument(exists=True,file_okay=False)],
                    output: Annotated[Path,typer.Option('--output','-o')],case: str='coarse',
                    field: Literal['Mach','Pressure_Coefficient','Velocity','Density']='Mach'):
    """Render a verified native field with the optional viewer extra."""
    from .plate_view import export_field_map
    emit(lambda:export_field_map(root,case,field,output))


@app.command('audit-plate-drag')
def audit_plate_drag(root: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
                     output: Annotated[Path, typer.Option('--output', '-o')],
                     longer: Annotated[Path | None, typer.Option(exists=True, file_okay=False)] = None):
    """Reconcile native wall drag and locate reference errors in a portable audit."""
    from .plate_audit import export_plate_audit
    emit(lambda: export_plate_audit(root, output, longer=longer))


@app.command('inspect-plate-drag')
def inspect_plate_drag(root: Annotated[Path, typer.Argument(exists=True, file_okay=False)]):
    """Recompute an audit from its captured native suites without running a solver."""
    from .plate_audit import inspect_plate_audit
    emit(lambda: inspect_plate_audit(root))


@app.command('qualify-plate')
def qualify_native_plate(output: Annotated[Path, typer.Option('--output', '-o')],
                         executable: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
                         sources: Annotated[Path | None, typer.Option(exists=True, file_okay=False)] = None,
                         threads: int = 1):
    """Acquire eight native runs and assess the fixed plate verification gates."""
    from .plate_qualification import qualify_plate
    emit(lambda: qualify_plate(output, executable, sources=sources, threads=threads,
                               progress=lambda name: typer.echo('Plate qualification: ' + name, err=True)))


@app.command('inspect-plate-qualification')
def inspect_qualified_plate(root: Annotated[Path, typer.Argument(exists=True, file_okay=False)]):
    from .plate_qualification import inspect_plate_qualification
    emit(lambda: inspect_plate_qualification(root))


@app.command('native-wing')
def native_wing(request: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
                output: Annotated[Path, typer.Option('--output','-o')],
                sources: Annotated[Path | None, typer.Option(exists=True, file_okay=False)] = None):
    """Run the native OpenCFD M6 campaign inside Linux/WSL; retain every failed gate."""
    from .native_wing import acquire_wing, WingPlan
    from .capture import read_json
    emit(lambda: acquire_wing(output, WingPlan.model_validate(read_json(request)),sources=sources,
                             progress=lambda stage: typer.echo('ONERA M6: ' + stage,err=True)))


@app.command('inspect-native-wing')
def inspect_native_wing(root: Annotated[Path, typer.Argument(exists=True, file_okay=False)]):
    from .native_wing import inspect_wing
    emit(lambda: inspect_wing(root))


@app.command('compare-wing-meshes')
def compare_wing_meshes(
    baseline: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    candidate: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    output: Annotated[Path, typer.Option('--output')],
):
    from .wing_mesh_study import compare_wing_meshes as compare
    emit(lambda: compare(baseline, candidate, output))


@app.command('inspect-wing-mesh-comparison')
def inspect_wing_mesh_comparison(root: Annotated[Path, typer.Argument(exists=True, file_okay=False)]):
    from .wing_mesh_study import inspect_wing_mesh_comparison as inspect
    emit(lambda: inspect(root))


@app.command('prepare-wing-study')
def prepare_wing_study(request: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
                       output: Annotated[Path, typer.Option('--output', '-o')]):
    """Freeze a bounded level/shrinker matrix without starting native programs."""
    from .capture import read_json
    from .wing_study import prepare_wing_study as prepare
    emit(lambda: prepare(read_json(request), output))


@app.command('inspect-wing-study')
def inspect_wing_study(root: Annotated[Path, typer.Argument(exists=True, file_okay=False)]):
    """Recompute every retained admitted attempt, including portable snapshots."""
    from .wing_study import inspect_wing_study as inspect
    emit(lambda: inspect(root))


@app.command('advance-wing-study')
def advance_wing_study(root: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
                       max_cases: Annotated[int, typer.Option(min=1, max=6)] = 1,
                       sources: Annotated[Path | None, typer.Option(exists=True, file_okay=False)] = None):
    """Run pending native mesh cases, stopping on acquisition failure; never auto-retry."""
    from .wing_study import advance_wing_study as advance
    def run():
        result = advance(root, max_cases=max_cases, sources=sources,
                         progress=lambda stage: typer.echo('Wing study: ' + stage, err=True))
        return result
    # A blocked scientific screen is retained normally; failed acquisition is nonzero.
    result = {}
    def capture_result():
        result.update(run())
        return result
    emit(capture_result)
    if any(row['status'] in {'failed', 'cancelled', 'interrupted'} or row['execution'] == 'incomplete'
           for row in result['cases']):
        raise typer.Exit(code=3)


@app.command('retry-wing-study-case')
def retry_wing_study_case(root: Annotated[Path, typer.Argument(exists=True, file_okay=False)], name: str):
    """Queue a new attempt, retaining all earlier native evidence and failures."""
    from .wing_study import retry_wing_study_case as retry
    emit(lambda: retry(root, name))


@app.command('import-wing-study-case')
def import_wing_study_case(root: Annotated[Path, typer.Argument(exists=True, file_okay=False)], name: str,
                           source: Annotated[Path, typer.Argument(exists=True, file_okay=False)]):
    """Own and replay an existing matching native mesh capture without rerunning it."""
    from .wing_study import import_wing_study_case as import_case
    emit(lambda: import_case(root, name, source))


@app.command('export-wing-study')
def export_wing_study(root: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
                      output: Annotated[Path, typer.Option('--output', '-o')]):
    """Seal portable evidence, case metrics and every span bin in CSV tables."""
    from .wing_study import export_wing_study as export
    emit(lambda: export(root, output))


@app.command('recover-wing-study')
def recover_wing_study(root: Annotated[Path, typer.Argument(exists=True, file_okay=False)]):
    """Mark abandoned attempts interrupted without starting any native process."""
    from .wing_study import recover_wing_study as recover
    emit(lambda: recover(root))


@app.command('export-wing-study-case')
def export_wing_study_case(root: Annotated[Path, typer.Argument(exists=True, file_okay=False)], name: str,
                           output: Annotated[Path, typer.Option('--output', '-o')]):
    """Copy the latest captured study mesh for independent flow work."""
    from .wing_study import export_wing_study_case as export
    emit(lambda: export(root, name, output))


@app.command('run-wing-flow')
def run_wing_flow(source: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
                  output: Annotated[Path, typer.Option('--output', '-o')],
                  iterations: Annotated[int, typer.Option(min=40, max=10000)] = 1000,
                  timeout: Annotated[int, typer.Option(min=1, max=14400)] = 3600,
                  diagnostic: Annotated[bool, typer.Option('--diagnostic')] = False):
    """Fresh solve on an exact saved mesh; diagnostic explicitly retains failed screening."""
    from .wing_flow import WingFlowPlan, run_wing_flow as run
    result = {}
    def work():
        result.update(run(source, output, WingFlowPlan(iterations=iterations,
                      stage_timeout_seconds=timeout, diagnostic=diagnostic),
                      progress=lambda stage: typer.echo('Wing flow: ' + stage, err=True)))
        return result
    emit(work)
    if result['execution'] != 'completed':
        raise typer.Exit(code=3)


@app.command('inspect-wing-flow')
def inspect_wing_flow(root: Annotated[Path, typer.Argument(exists=True, file_okay=False)]):
    from .wing_flow import inspect_wing_flow as inspect
    emit(lambda: inspect(root))


@app.command('compare-wing-flows')
def compare_wing_flows(baseline: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
                       longer: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
                       output: Annotated[Path, typer.Option('--output', '-o')]):
    from .wing_flow import compare_wing_flows as compare
    emit(lambda: compare(baseline, longer, output))


@app.command('inspect-wing-flow-comparison')
def inspect_wing_flow_comparison(root: Annotated[Path, typer.Argument(exists=True, file_okay=False)]):
    from .wing_flow import inspect_wing_flow_comparison as inspect
    emit(lambda: inspect(root))


@app.command('review-wing-readiness')
def review_wing_readiness(root: Annotated[Path, typer.Argument(exists=True, file_okay=False)]):
    """Recompute ordered mesh/flow blockers without launching a solver."""
    from .wing_readiness import review_wing_readiness as review
    emit(lambda: review(root))


@app.command('export-wing-readiness')
def export_wing_readiness(root: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
                          output: Annotated[Path, typer.Option('--output', '-o')]):
    """Capture the source, ordered actions and CSV for independent offline replay."""
    from .wing_readiness import export_wing_readiness as export
    emit(lambda: export(root, output))


@app.command('inspect-wing-readiness')
def inspect_wing_readiness(root: Annotated[Path, typer.Argument(exists=True, file_okay=False)]):
    from .wing_readiness import inspect_wing_readiness as inspect
    emit(lambda: inspect(root))


@app.command('prepare-wing-flow-study')
def prepare_wing_flow_study(source: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
                            request: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
                            output: Annotated[Path, typer.Option('--output', '-o')]):
    """Freeze an exact saved mesh and ordered budgets without starting a solver."""
    from .capture import read_json
    from .wing_flow_study import prepare_wing_flow_study as prepare
    emit(lambda: prepare(source, read_json(request), output))


@app.command('inspect-wing-flow-study')
def inspect_wing_flow_study(root: Annotated[Path, typer.Argument(exists=True, file_okay=False)]):
    from .wing_flow_study import inspect_wing_flow_study as inspect
    emit(lambda: inspect(root))


@app.command('review-wing-campaign')
def review_wing_campaign(root: Annotated[Path, typer.Argument(exists=True, file_okay=False)]):
    """Replay an exported M6 iteration study and show the evidence for each budget."""
    from .wing_campaign import review_campaign
    emit(lambda: review_campaign(root))


@app.command('advance-wing-flow-study')
def advance_wing_flow_study(root: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
                            max_cases: Annotated[int, typer.Option(min=1, max=8)] = 1):
    """Run bounded pending budgets; stop on acquisition failure and never auto-retry."""
    from .wing_flow_study import advance_wing_flow_study as advance
    result = {}
    def work():
        result.update(advance(root, max_cases=max_cases,
                             progress=lambda stage: typer.echo('Wing flow study: ' + stage, err=True)))
        return result
    emit(work)
    if any(r['status'] in {'failed', 'cancelled', 'interrupted'} or r['execution'] == 'incomplete'
           for r in result['cases']):
        raise typer.Exit(code=3)


@app.command('retry-wing-flow-study-case')
def retry_wing_flow_study_case(root: Annotated[Path, typer.Argument(exists=True, file_okay=False)], name: str):
    from .wing_flow_study import retry_wing_flow_study_case as retry
    emit(lambda: retry(root, name))


@app.command('import-wing-flow-study-case')
def import_wing_flow_study_case(root: Annotated[Path, typer.Argument(exists=True, file_okay=False)], name: str,
                                source: Annotated[Path, typer.Argument(exists=True, file_okay=False)]):
    from .wing_flow_study import import_wing_flow_study_case as import_case
    emit(lambda: import_case(root, name, source))


@app.command('recover-wing-flow-study')
def recover_wing_flow_study(root: Annotated[Path, typer.Argument(exists=True, file_okay=False)]):
    from .wing_flow_study import recover_wing_flow_study as recover
    emit(lambda: recover(root))


@app.command('cancel-wing-flow-study-pending')
def cancel_wing_flow_study_pending(root: Annotated[Path, typer.Argument(exists=True, file_okay=False)]):
    """Cancel pending budgets without stopping a separately owned live process."""
    from .wing_flow_study import cancel_wing_flow_study_pending as cancel_pending
    emit(lambda: cancel_pending(root))


@app.command('export-wing-flow-study')
def export_wing_flow_study(root: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
                           output: Annotated[Path, typer.Option('--output', '-o')]):
    from .wing_flow_study import export_wing_flow_study as export
    emit(lambda: export(root, output))
