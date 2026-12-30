"""Explicit native Linux / Windows WSL runtime admission and process ownership.

Fixed shell fragments bootstrap an installed OpenFOAM environment; case paths,
installation roots and command arguments are positional values, never shell code.
"""
from __future__ import annotations
import json
import math
import os
import re
import signal
import subprocess
import time
from pathlib import Path
from .models import FoamRuntime
from . import foam_runtime
from .wsl_status import output, wsl_problem

TOOLS=('surfaceFeatureExtract','blockMesh','snappyHexMesh','checkMesh','decomposePar','reconstructParMesh','reconstructPar','simpleFoam','rhoSimpleFoam','rhoCentralFoam','topoSet','postProcess','foamToVTK','gmshToFoam','fluent3DMeshToFoam','foamFormatConvert','transformPoints','surfaceMeshExtract','mpirun')
# The sourced setup can consume file arguments as shell input. Keep the
# caller's complete argument vector private until the environment is ready.
FOAM_SETUP = foam_runtime.SETUP
FOAM_EXEC = FOAM_SETUP + 'exec -- "${_whisper_argv[@]:1}"'

_PROBE=FOAM_SETUP + r'''
printf 'VERSION=%s\nROOT=%s\n' "$WM_PROJECT_VERSION" "$WM_PROJECT_DIR"
sha256sum "$WM_PROJECT_DIR/etc/bashrc" || exit 72
for tool in surfaceFeatureExtract blockMesh snappyHexMesh checkMesh decomposePar reconstructParMesh reconstructPar simpleFoam rhoSimpleFoam rhoCentralFoam topoSet postProcess foamToVTK gmshToFoam fluent3DMeshToFoam foamFormatConvert transformPoints surfaceMeshExtract mpirun; do
 p=$(command -v "$tool") || exit 73
 if [[ "$tool" != mpirun ]]; then
   [[ "$(realpath "$p")" == "$(realpath "$WM_PROJECT_DIR")/"* ]] || exit 74
 fi
 sha256sum "$p" || exit 74
done
for lib in libOpenFOAM.so libfiniteVolume.so libmeshTools.so libincompressibleTurbulenceModels.so; do
 sha256sum "$FOAM_LIBBIN/$lib" || exit 75
done
simpleFoam -help 2>&1
'''

def _prefix(runtime):
    if runtime.mode=='native':
        if os.name=='nt': raise ValueError('Native OpenCFD requires Linux; select WSL on Windows.')
        return []
    return ['wsl.exe','--distribution',runtime.distribution,'--exec']

def linux_path(runtime: FoamRuntime, path: Path) -> str:
    path=Path(path).resolve()
    if runtime.mode=='wsl':
        out=subprocess.run(_prefix(runtime)+['wslpath','-a','-u',str(path)],capture_output=True,timeout=15)
        if out.returncode:
            raise ValueError(wsl_problem(runtime.distribution,out.stdout,out.stderr)
                             or 'WSL could not map the selected host path.')
        name=output(out.stdout).strip()
    else: name=str(path)
    if not name.startswith('/') or any(c.isspace() for c in name) or '\x00' in name:
        raise ValueError('OpenFOAM case paths must be absolute and contain no whitespace; choose a short local folder.')
    return name

def probe(runtime: FoamRuntime) -> dict:
    """Probe identities/help only. No case or numerical tool execution."""
    if runtime.version != foam_runtime.VERSION:
        raise ValueError("Historical OpenCFD configuration. Select v2612 before executing a new case.")
    command=_prefix(runtime)+['bash','--noprofile','--norc','-c',_PROBE,'whisper-probe',runtime.root]
    try:
        result=subprocess.run(command,capture_output=True,timeout=30,check=False)
    except (OSError,subprocess.SubprocessError) as exc:
        raise ValueError('OpenFOAM environment probe failed: '+str(exc)) from exc
    text,stderr=output(result.stdout),output(result.stderr)
    if runtime.mode=='wsl' and result.returncode:
        problem=wsl_problem(runtime.distribution,text,stderr)
        if problem:
            raise ValueError(problem)
    if result.returncode or not re.search(r'^VERSION=v?'+runtime.version+r'$',text,re.M) or 'www.openfoam.com' not in text:
        raise ValueError('Require OpenCFD v2612 and all admitted tools/libraries. Probe output: '+(text+stderr)[-4000:])
    identities={m.group(2):m.group(1) for m in re.finditer(r'^([0-9a-f]{64})\s+(.+)$',text,re.M)}
    if len(identities)!=len(TOOLS)+5: raise ValueError('Incomplete runtime identity capture.')
    return {'format':'whisper-openfoam-runtime','schema_version':'1.0','runtime':runtime.model_dump(mode='json'),
            'identities':identities,'probe_stdout':text,'probe_stderr':stderr,
            'profile':foam_runtime.PROFILE, 'execution_enabled':True,'physical_validation':'not_assessed',
            'scope':'Pinned Slipstream native OpenCFD workflow; each physics model remains separately unqualified'}
