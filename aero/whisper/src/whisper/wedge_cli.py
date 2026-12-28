"""Explicit pinned-wedge actions; no implicit solver installation."""
from pathlib import Path
import typer
from .wedge import prepare_wedge, run_wedge, replay_wedge, inspect_wedge

app = typer.Typer(no_args_is_help=True)

def _emit(action):
    import json
    try:
        report = action()
        typer.echo(json.dumps(report,indent=2,allow_nan=False))
    except (ValueError,OSError) as exc:
        typer.echo(str(exc),err=True)
        raise typer.Exit(2)
    if report.get('status') == 'failed': raise typer.Exit(3)
    if report.get('status') == 'blocked': raise typer.Exit(2)

@app.command('prepare')
def prepare(mesh:Path, output:Path=typer.Option(...)):
    """Import the pinned official CGNS mesh and freeze the case/policy."""
    _emit(lambda:prepare_wedge(mesh,output))

@app.command('run')
def run(package:Path, executable:Path=typer.Option(...), output:Path=typer.Option(...),
        timeout_seconds:float=900, threads:int=2, mesh_format:str="CGNS"):
    """Run installed SU2 8.5.0 and measure native shock fields."""
    _emit(lambda:run_wedge(package,executable,output,timeout_seconds=timeout_seconds,threads=threads,mesh_format=mesh_format))

@app.command('replay')
def replay(path:Path):
    """Recompute the sealed analytical comparison without invoking SU2."""
    _emit(lambda:replay_wedge(path))


@app.command('inspect')
def inspect(path:Path):
    """Verify a package or inspect a sealed run, retaining failure states."""
    _emit(lambda:inspect_wedge(path))

@app.command('grid-study')
def grid_study(executable:Path=typer.Option(...), output:Path=typer.Option(...),
               timeout_seconds:float=900, threads:int=2):
    """Run installed Gmsh 4.15.2 / SU2 8.5.0 on three fixed wedge grids."""
    from .wedge_grid import run_grid_study
    _emit(lambda:run_grid_study(executable,output,timeout_seconds=timeout_seconds,threads=threads))

@app.command('replay-grid-study')
def replay_grid_study(path:Path):
    """Recompute a grid sensitivity capture offline; no independence claim."""
    from .wedge_grid import replay_grid_study as replay
    _emit(lambda:replay(path))
