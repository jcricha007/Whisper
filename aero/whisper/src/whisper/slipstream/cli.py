"""Slipstream launch, diagnostics and offline evidence through the Whisper CLI."""
from pathlib import Path
import json
import sys
import time
import typer
from .models import SlipstreamConfig

app=typer.Typer(help='Original Slipstream UI/backend, hosted locally with captured CFD evidence.')

def config_file(path): return SlipstreamConfig.model_validate_json(Path(path).read_text(encoding='utf-8-sig'))

def invoke(work):
    try: value=work()
    except (ValueError,OSError,ImportError) as exc:
        typer.echo('SLIPSTREAM BLOCKED: '+str(exc),err=True);raise typer.Exit(2) from exc
    typer.echo(json.dumps(value,indent=2,default=str,allow_nan=False));return value

@app.command('schema')
def schema(): typer.echo(json.dumps(SlipstreamConfig.model_json_schema(),indent=2))

@app.command('verify-component')
def verify_component():
    from . import verify_vendor
    receipt=invoke(verify_vendor)

@app.command('doctor')
def doctor(config: Path):
    from .runtime import probe
    from . import verify_vendor
    def check():
        snapshot=verify_vendor();cfg=config_file(config)
        return {'component_commit':snapshot['upstream_commit'],'runtime':probe(cfg.runtime),
            'engine_python':cfg.python,'workspace':cfg.workspace,'note':'Engine Python must contain whisper-cfd[slipstream]; launch verifies server identity.'}
    invoke(check)

@app.command('launch')
def launch(config: Path, log: Path=typer.Option(Path('whisper-slipstream.log')), browser: bool=True):
    from .client import Session
    session=Session(config_file(config))
    try:
        invoke(lambda:session.start(log,open_browser=browser))
        typer.echo('Slipstream is owned by this console. Press Ctrl+C to stop its engine and active run.')
        while session.process.poll() is None: time.sleep(.3)
    except KeyboardInterrupt: pass
    finally: session.stop()

@app.command('review')
def review_evidence(path: Path):
    from .evidence import review
    result=invoke(lambda:review(path))
    if result['integrity']!='passed' or result['numerical_checks']!='passed': raise typer.Exit(3)

@app.command('export')
def export(path: Path, output: Path=typer.Option(...)):
    from .bundles import export_evidence
    invoke(lambda:export_evidence(path,output))

@app.command('import')
def unpack(path: Path, output: Path=typer.Option(...)):
    from .bundles import import_evidence
    invoke(lambda:import_evidence(path,output))

@app.command('capture')
def capture(path: Path, output: Path=typer.Option(...)):
    from .bundles import capture_existing
    invoke(lambda:capture_existing(path,output))
