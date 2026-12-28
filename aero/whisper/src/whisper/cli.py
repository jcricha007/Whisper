"""Whisper's standalone command-line client."""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError

from .adapters import discover_adapters
from .adapters.su2 import execute_su2
from .demo import install_su2_demo
from .geometry import qualify_geometry
from .manifest import write_manifest
from .su2_results import write_su2_result
from .models import (AnalysisCase, ConvergenceCriteria, ExecutionStatus, ResultPackage,
    ResultStatus)
from .validation import load_case


app = typer.Typer(no_args_is_help=True, help="Whisper CFD orchestration tools.")
from .project_cli import app as project_app
app.add_typer(project_app, name="project")
from .slipstream.cli import app as slipstream_app
app.add_typer(slipstream_app, name="slipstream")
from .qualification.cli import app as qualification_app
app.add_typer(qualification_app, name="qualification")
from .wedge_cli import app as wedge_app
app.add_typer(wedge_app, name="wedge")
from .supersonic_cli import app as supersonic_app
app.add_typer(supersonic_app, name="supersonic")


@app.callback(invoke_without_command=True)
def options(version: Annotated[bool, typer.Option("--version", is_eager=True)] = False):
    if version:
        from . import __version__
        typer.echo(__version__)
        raise typer.Exit()


@app.command("workbench")
def launch_workbench():
    """Open the independent 2D/3D mesh, solver, study and results desktop."""
    try:
        from .workbench.cfd_ui import main as launch
        launch()
    except ImportError as exc:
        typer.echo('Install the desktop/meshing dependencies: pip install -e ".[cfd]"', err=True)
        raise typer.Exit(code=2) from exc


@app.command("prepare-3d")
def prepare_three_dimensional(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    recipe: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output: Annotated[Path, typer.Option("--output", "-o")],
):
    """Generate a portable steady Euler/RANS SU2 package from explicit SI inputs."""
    try:
        from .preparation import ExternalFlowRecipe, prepare_3d
        settings = ExternalFlowRecipe.model_validate_json(recipe.read_text(encoding="utf-8"))
        prepared = prepare_3d(path, settings, output)
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        typer.echo(f"PREPARATION BLOCKED: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"PREPARED: {prepared}")
    typer.echo("Run case.json with --native-case native --config case.cfg. Aerodynamic validation remains unassessed.")


@app.command("verify-prepared")
def verify_prepared_package(path: Annotated[Path, typer.Argument(exists=True, file_okay=False)]):
    """Verify checksums and replay a prepared canonical 3D package."""
    try:
        from .preparation import verify_prepared
        audit = verify_prepared(path)
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        typer.echo(f"PACKAGE INVALID: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(json.dumps(audit, indent=2, allow_nan=False))


@app.command("verify-run")
def verify_run(path: Annotated[Path, typer.Argument(exists=True, file_okay=False)]):
    """Check captured inputs, output hashes and canonical provenance."""
    try:
        from .evidence import verify_execution
        report = verify_execution(path)
    except (OSError, ValueError) as exc:
        typer.echo(f"BUNDLE INVALID: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(json.dumps(report, indent=2))
    if not report["passed"]:
        raise typer.Exit(code=3)


@app.command("solve")
def solve_package(
    package: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    output: Annotated[Path, typer.Option("--output", "-o")],
    executable: Annotated[str | None, typer.Option("--executable")] = None,
    timeout: Annotated[float, typer.Option("--timeout", min=.001)] = 3600,
    criteria: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
):
    """Verify, freeze, execute and assess a prepared 3D package in one service."""
    try:
        from .service import solve_prepared
        gates = ConvergenceCriteria.model_validate_json(criteria.read_text()) if criteria else None
        outcome = solve_prepared(package, output, executable=executable,
                                 timeout_seconds=timeout, criteria=gates)
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        typer.echo(f"SOLVE BLOCKED: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(outcome.summary.model_dump_json(indent=2))
    if outcome.summary.execution != ExecutionStatus.COMPLETED:
        raise typer.Exit(code=4)
    if outcome.summary.integrity != 'passed' or outcome.summary.numerical_checks != 'passed':
        raise typer.Exit(code=3)


@app.command("prepare-sweep")
def prepare_angle_sweep(
    case: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    recipe: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    angles: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output: Annotated[Path, typer.Option("--output", "-o")],
):
    """Freeze a Cartesian alpha/beta study with one explicit mesh and state."""
    try:
        from .preparation import ExternalFlowRecipe
        from .sweeps import AngleSweep, prepare_sweep
        result = prepare_sweep(case,
            ExternalFlowRecipe.model_validate_json(recipe.read_text()),
            AngleSweep.model_validate_json(angles.read_text()), output)
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        typer.echo(f"SWEEP BLOCKED: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"PREPARED SWEEP: {result}")


@app.command("run-sweep")
def run_angle_sweep(
    package: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    output: Annotated[Path, typer.Option("--output", "-o")],
    executable: Annotated[str | None, typer.Option("--executable")] = None,
    timeout: Annotated[float, typer.Option("--timeout", min=.001)] = 3600,
    criteria: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
):
    """Run a frozen study locally, retaining a report after every point."""
    try:
        from .sweeps import run_sweep
        gates = ConvergenceCriteria.model_validate_json(criteria.read_text()) if criteria else None
        report = run_sweep(package, output, executable=executable,
                           timeout_seconds=timeout, criteria=gates)
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        typer.echo(f"SWEEP STOPPED: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(json.dumps(report, indent=2, allow_nan=False))
    if not report['all_executions_completed']:
        raise typer.Exit(code=4)
    if not report['all_numerical_checks_passed']:
        raise typer.Exit(code=3)


@app.command("assess-sweep")
def assess_angle_sweep(
    package: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    runs: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    criteria: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
):
    """Reassess all raw study evidence, including interrupted studies."""
    try:
        from .sweeps import assess_sweep
        gates = ConvergenceCriteria.model_validate_json(criteria.read_text()) if criteria else None
        report = assess_sweep(package, runs, gates)
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        typer.echo(f"SWEEP INVALID: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(json.dumps(report, indent=2, allow_nan=False))
    if not report['all_executions_completed'] or not report['all_numerical_checks_passed']:
        raise typer.Exit(code=3)


@app.command("screen-section")
def screen_airfoil(
    airfoil: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    request: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output: Annotated[Path, typer.Option("--output", "-o")],
    timeout: Annotated[float, typer.Option("--timeout", min=.001)] = 120,
):
    """Evaluate a normalized 2D Selig section through optional NeuralFoil."""
    try:
        from .adapters.neuralfoil import SectionRequest, screen_section
        report = screen_section(airfoil, SectionRequest.model_validate_json(request.read_text()),
                                output, timeout_seconds=timeout)
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        typer.echo(f"SCREENING BLOCKED: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(json.dumps(report, indent=2, allow_nan=False))
    if report['status'] == 'failed':
        raise typer.Exit(code=4)
    if report['status'] != 'screening':
        raise typer.Exit(code=3)


@app.command("assess-section")
def reassess_section(path: Annotated[Path, typer.Argument(exists=True, file_okay=False)]):
    """Check native screening receipts and rebuild the confidence report."""
    try:
        from .adapters.neuralfoil import assess_section
        report = assess_section(path)
    except (OSError, ValueError) as exc:
        typer.echo(f"SCREENING INVALID: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(json.dumps(report, indent=2, allow_nan=False))
    if report['status'] != 'screening':
        raise typer.Exit(code=3)


@app.command("compare")
def compare_run_packages(paths: Annotated[list[Path], typer.Argument(exists=True, file_okay=False)]):
    """Reassess compatible runs and emit coefficient differences from the first."""
    try:
        from .comparison import compare_runs
        report = compare_runs(paths)
    except (OSError, ValueError) as exc:
        typer.echo(f"COMPARISON BLOCKED: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(json.dumps(report, indent=2, allow_nan=False))


def _owned_step_platform():
    import os
    return os.name=='nt'


@app.command("mesh3d")
def generate_three_dimensional_mesh(
    path: Annotated[Path, typer.Argument(dir_okay=False)],
    output: Annotated[Path, typer.Option("--output", "-o")],
    settings: Annotated[Path | None, typer.Option(dir_okay=False)] = None,
    evidence_dir: Annotated[Path | None, typer.Option("--evidence-dir")] = None,
):
    """Mesh solid STEP with external Gmsh in a separate, time-bounded process."""
    import sys
    import uuid
    from dataclasses import asdict
    try:
        from .execution import run_process
        from .workbench.cfd_mesh3d import Mesh3dSettings, validate_settings, validate_mesh_result, worker_command
        if _owned_step_platform():
            from .legacy_capsule import local_capsule_path
            from .captured_project_setup import _read, _no_link_path
            path=local_capsule_path(path.absolute())
            if settings:
                settings=local_capsule_path(settings.absolute());_no_link_path(settings)
                values=json.loads(_read(settings,1024*1024))
            else:values={}
        else:
            if not path.is_file():raise ValueError('Choose an existing STEP file.')
            values = json.loads(settings.read_text(encoding="utf-8")) if settings else {}
        options = Mesh3dSettings(**values)
        validate_settings(options)
        if _owned_step_platform():
            from .owned_step import execute_step,admit_export_paths,export_step_mesh
            if evidence_dir is None:raise ValueError('Owned Windows meshing requires an explicit fresh --evidence-dir in addition to separate --output.')
            evidence,destination=admit_export_paths(evidence_dir.absolute(),output.absolute())
            outcome=execute_step(path.absolute(),evidence,settings=asdict(options))
            try:exported=export_step_mesh(outcome,destination)
            except (ValueError,OSError) as exc:raise ValueError('Meshing evidence retained at '+str(evidence)+'; export failed without rerun: '+str(exc)) from exc
            report=outcome['report']
            if report.get('eligible_for_run') is not True:
                typer.echo(f"DIAGNOSTIC MESH: {exported}; evidence: {evidence}; "
                           "not eligible for a solver run. Inspect the retained quality warnings.", err=True)
                raise typer.Exit(code=2)
            typer.echo(f"MESH: {exported}; evidence: {evidence}; structural: {report.get('structural_status')}; numerical/physical: not assessed")
            return
        if evidence_dir is not None:raise ValueError('--evidence-dir currently applies only to owned Windows STEP execution; POSIX --output behavior is unchanged.')
        destination = output.resolve()
        if destination.exists():
            raise ValueError("Output already exists; choose a fresh mesh folder.")
        destination.mkdir(parents=True)
        request = destination / "request.json"
        job_id = uuid.uuid4().hex
        request.write_text(json.dumps({"source": str(path.resolve()), "settings": asdict(options),
            "job_id": job_id}), encoding="utf-8")
        outcome = run_process(command=worker_command(request), working_directory=destination,
            stdout_path=destination / "stdout.log", stderr_path=destination / "stderr.log",
            timeout_seconds=options.max_seconds)
        if outcome.status != ExecutionStatus.COMPLETED:
            raise ValueError(f"Gmsh worker {outcome.status.value}; inspect {destination / 'stderr.log'} and stdout.log")
        result = json.loads((destination / "result.json").read_text(encoding="utf-8"))
        validate_mesh_result(result, expected_job_id=job_id)
    except (OSError, ValueError, TypeError, ImportError, RuntimeError, InterruptedError) as exc:
        typer.echo(f"MESH BLOCKED: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"MESH: {result['mesh_path']} ({result['topology']['cells']} cells)")


@app.command("measure-step")
def measure_step_reference(
    path: Annotated[Path, typer.Argument(dir_okay=False)],
    evidence_dir: Annotated[Path,typer.Option("--evidence-dir")],
):
    """Explicit owned STEP max-bounds measurement; never converts saved settings."""
    try:
        if not _owned_step_platform():raise ValueError('Owned STEP measurement currently requires the supported Windows runtime.')
        from .owned_step import execute_step
        outcome=execute_step(path.absolute(),evidence_dir.absolute(),operation='measure_step')
        result=outcome['report'].get('result')
        if not result or result.get('status')!='completed' or outcome['report'].get('execution')!='completed' or outcome['report'].get('integrity')!='passed':
            raise ValueError('Measurement execution/integrity not complete; retained evidence: '+str(evidence_dir))
        typer.echo(f"STEP maximum bounding-box extent: {result['payload']['reference_length_m']} m; no settings changed; evidence: {evidence_dir}")
    except (OSError,ValueError,TypeError,ImportError,RuntimeError,InterruptedError) as exc:
        typer.echo(f"MEASUREMENT BLOCKED: {exc}",err=True);raise typer.Exit(code=2) from exc


class SchemaName(str, Enum):
    case = "case"
    result = "result"
    execution = "execution"
    section_request = "section-request"
    angle_sweep = "angle-sweep"
    job = "job"


@app.command("validate")
def validate_case(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
) -> None:
    """Validate a canonical Whisper case without modifying it."""

    try:
        case = load_case(path)
    except (OSError, ValidationError, ValueError, RuntimeError) as exc:
        typer.echo(f"INVALID: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"VALID: {case.case_id} (Tier {int(case.fidelity)}, {case.backend})")


@app.command("adapters")
def list_adapters(
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Show optional backend availability without importing solver packages."""

    capabilities = discover_adapters()
    if as_json:
        typer.echo(json.dumps([
            {
                "name": item.name,
                "role": item.role,
                "source_url": item.source_url,
                "license_id": item.license_id,
                "integration_mode": item.integration_mode,
                "numerical_authority": item.numerical_authority,
                "tiers": [int(tier) for tier in item.tiers],
                "available": item.available,
                "version": item.version,
                "execution_enabled": item.execution_enabled,
                "detail": item.detail,
            }
            for item in capabilities
        ], indent=2))
        return
    typer.echo("NAME         AVAILABLE  EXECUTION  TIERS  ROLE")
    for item in capabilities:
        tiers = ",".join(str(int(tier)) for tier in item.tiers)
        typer.echo(
            f"{item.name:<12} {str(item.available):<10} "
            f"{str(item.execution_enabled):<10} {tiers:<6} {item.role}"
        )


@app.command("qualify")
def qualify_case_geometry(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Run deterministic geometry-file and provenance checks."""

    try:
        case = load_case(path)
        result = qualify_geometry(case, path)
    except (OSError, ValidationError, ValueError, RuntimeError) as exc:
        typer.echo(f"INVALID: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    if as_json:
        typer.echo(json.dumps(result.model_dump(mode="json"), indent=2))
    else:
        typer.echo(f"GEOMETRY {'PASS' if result.passed else 'FAIL'}: {case.case_id}")
        for check in result.checks:
            typer.echo(f"  {check.status.value.upper():<4} {check.name}: {check.detail}")
    if not result.passed:
        raise typer.Exit(code=3)


@app.command("manifest")
def create_manifest(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    output: Annotated[Path | None, typer.Option("--output", "-o")] = None,
) -> None:
    """Create a reproducible, solver-aware run manifest without executing CFD."""

    destination = output or path.with_suffix(".manifest.json")
    try:
        manifest = write_manifest(path, destination)
    except (OSError, ValidationError, ValueError, RuntimeError) as exc:
        typer.echo(f"MANIFEST FAILED: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"MANIFEST: {destination} ({manifest.manifest_id})")
    typer.echo(f"READY: {manifest.ready}")
    for blocker in manifest.blockers:
        typer.echo(f"  BLOCKED: {blocker}")
    if not manifest.ready:
        raise typer.Exit(code=3)


@app.command("run")
def run_case(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    native_case: Annotated[
        Path, typer.Option("--native-case", exists=True, file_okay=False, readable=True)
    ],
    config: Annotated[Path, typer.Option("--config")],
    output: Annotated[Path, typer.Option("--output", "-o")],
    timeout: Annotated[float, typer.Option("--timeout", min=0.001)] = 3600,
) -> None:
    """Execute a staged native SU2 case and preserve its evidence bundle."""

    try:
        record = execute_su2(
            case_path=path,
            native_case=native_case,
            config=config,
            output_directory=output,
            timeout_seconds=timeout,
        )
    except (OSError, ValidationError, ValueError, RuntimeError) as exc:
        typer.echo(f"RUN BLOCKED: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"RUN: {record.run_id} ({record.status.value})")
    typer.echo(f"EVIDENCE: {output / 'execution.json'}")
    if record.status != ExecutionStatus.COMPLETED:
        raise typer.Exit(code=4)


@app.command("demo")
def install_demo(output: Annotated[Path, typer.Argument()]):
    """Install the pinned official SU2 NACA0012 demonstration case."""
    try:
        installed = install_su2_demo(output)
    except (OSError, ValueError) as exc:
        typer.echo(f"DEMO INSTALL FAILED: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"DEMO: {installed.root}")
    typer.echo(f"CASE: {installed.case_path}")
    typer.echo(f"CONFIG: {installed.config_path}")


@app.command("assess")
def assess_run(
    run_directory: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    output: Annotated[Path | None, typer.Option("--output", "-o")] = None,
    min_rows: Annotated[int, typer.Option("--min-rows", min=2)] = 20,
    tail_window: Annotated[int, typer.Option("--tail-window", min=2)] = 10,
    max_final_residual: Annotated[float, typer.Option("--max-final-residual")] = -6.0,
    min_residual_drop: Annotated[float, typer.Option("--min-residual-drop", min=0)] = 3.0,
    max_cl_span: Annotated[float, typer.Option("--max-cl-span", min=0)] = 1e-4,
    max_cd_span: Annotated[float, typer.Option("--max-cd-span", min=0)] = 1e-5,
):
    """Assess solver-native SU2 history without claiming aerodynamic validation."""
    destination = output or run_directory / "result.json"
    try:
        criteria = ConvergenceCriteria(min_rows=min_rows, tail_window=tail_window,
            max_final_density_residual=max_final_residual,
            min_density_residual_drop=min_residual_drop,
            max_lift_tail_span=max_cl_span, max_drag_tail_span=max_cd_span)
        result = write_su2_result(run_directory, destination, criteria)
    except (OSError, ValidationError, ValueError, RuntimeError) as exc:
        typer.echo(f"ASSESS FAILED: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"RESULT: {destination} ({result.status.value})")
    for gate in result.quality_gates:
        typer.echo(f"  {'PASS' if gate.passed else 'FAIL'} {gate.name}: {gate.measured}")
    if result.status == ResultStatus.FAILED:
        raise typer.Exit(code=4)
    if not all(gate.passed for gate in result.quality_gates):
        raise typer.Exit(code=3)


@app.command("schema")
def emit_schema(name: SchemaName) -> None:
    """Emit the authoritative JSON Schema for a canonical contract."""

    from .models import ExecutionRecord
    from .adapters.neuralfoil import SectionRequest
    from .sweeps import AngleSweep
    from .service import RunSummary

    model = {
        SchemaName.case: AnalysisCase,
        SchemaName.result: ResultPackage,
        SchemaName.execution: ExecutionRecord,
        SchemaName.section_request: SectionRequest,
        SchemaName.angle_sweep: AngleSweep,
        SchemaName.job: RunSummary,
    }[name]
    typer.echo(json.dumps(model.model_json_schema(), indent=2))


def main() -> None:
    app()


if __name__ == "__main__":
    main()

