"""CLI parity for the supersonic desktop workspace."""
import json
from pathlib import Path
import typer
from .supersonic import SupersonicStudy, prepare_study, inspect_study, advance_study, retry_point, export_csv

app = typer.Typer(no_args_is_help=True)


def emit(operation):
    try:
        report = operation()
        typer.echo(json.dumps(report, indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc
    if report.get('status') in {'failed', 'cancelled'}:
        raise typer.Exit(3)


@app.command()
def prepare(request: Path, output: Path = typer.Option(..., '--output')):
    """Freeze every Mach/angle point in a new portable study; do not execute."""
    emit(lambda: prepare_study(SupersonicStudy.model_validate_json(request.read_text(encoding='utf-8')), output, base=request.parent))


@app.command()
def inspect(study: Path):
    """Replay captured inputs and every completed attempt."""
    emit(lambda: inspect_study(study))


@app.command()
def advance(study: Path, executable: str = typer.Option(..., '--executable')):
    """Execute one pending point with its captured timeout."""
    emit(lambda: advance_study(study, executable=executable))


@app.command()
def retry(study: Path, name: str):
    """Queue a failed point for a new attempt; retain all prior evidence."""
    emit(lambda: retry_point(study, name))


@app.command('export-csv')
def export(study: Path, output: Path = typer.Option(..., '--output')):
    """Write a new CSV with coefficients and their execution/quality status."""
    emit(lambda: export_csv(study, output))


@app.command('inspect-fields')
def inspect_fields(source: Path, request: Path):
    """Reconstruct SI perfect-gas diagnostics from native conservative CSV."""
    from .supersonic_fields import SupersonicFieldRequest, analyze_fields
    from .qualification.capture import read_json
    emit(lambda: analyze_fields(source, SupersonicFieldRequest.model_validate(read_json(request))))


@app.command('export-fields')
def export_fields_command(source: Path, request: Path, output: Path = typer.Option(..., '--output')):
    """Capture native fields, request and point-cloud VTP for offline ParaView review."""
    from .supersonic_fields import SupersonicFieldRequest, export_fields
    from .qualification.capture import read_json
    emit(lambda: export_fields(source, SupersonicFieldRequest.model_validate(read_json(request)), output))


@app.command('replay-fields')
def replay_fields_command(capture: Path):
    """Verify a portable capture and recompute its diagnostics without a solver."""
    from .supersonic_fields import replay_fields
    emit(lambda: replay_fields(capture))
