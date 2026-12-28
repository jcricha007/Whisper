"""Compatibility with stock `openfoam -c`, without evaluating command text.

Slipstream emits cd/cmd/redirection fragments. Parse that limited grammar into
argv, then source only the explicitly configured installed runtime environment.
"""
from __future__ import annotations
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

from .runtime import FOAM_SETUP

TOOLS={'surfaceFeatureExtract','blockMesh','snappyHexMesh','checkMesh','decomposePar','reconstructParMesh',
       'reconstructPar','simpleFoam','rhoSimpleFoam','rhoCentralFoam','topoSet','postProcess','foamToVTK',
       'gmshToFoam','fluent3DMeshToFoam','foamFormatConvert','transformPoints','surfaceMeshExtract','mpirun'}
BOOT = FOAM_SETUP + 'cd -- "${_whisper_argv[1]}" || exit 72; exec -- "${_whisper_argv[@]:2}"'

def parse_command(command):
    words=shlex.split(command)
    if len(words)<4 or words[0]!='cd' or words[2]!='&&':
        raise ValueError('Unsupported OpenFOAM wrapper command grammar.')
    case=Path(words[1]).resolve();argv=words[3:];log=None
    if '>' in argv:
        i=argv.index('>')
        if argv[i+2:]!=['2>&1']: raise ValueError('Unsupported output redirection.')
        log=Path(argv[i+1]);log=log if log.is_absolute() else case/log;argv=argv[:i]
    if not argv or argv[0] not in TOOLS or any(t in {';','&&','||','|','&','<','>>'} for t in argv):
        raise ValueError('Unsupported OpenFOAM executable or shell operator.')
    tool=argv[0];args=argv[1:]
    if tool=='mpirun':
        if not re.fullmatch(r'mpirun -np [1-9][0-9]? (?:--oversubscribe )?(?:snappyHexMesh|simpleFoam|rhoSimpleFoam|rhoCentralFoam) -parallel(?: -overwrite)?',' '.join(argv)):
            raise ValueError('Only generated local OpenFOAM MPI commands are admitted.')
    elif tool in {'surfaceFeatureExtract','blockMesh'}:
        if args: raise ValueError('Unexpected mesher arguments.')
    elif tool=='snappyHexMesh':
        if args!=['-overwrite']: raise ValueError('Unexpected snappyHexMesh arguments.')
    elif tool=='decomposePar':
        if args!=['-force']: raise ValueError('Unexpected decomposition arguments.')
    elif tool in {'simpleFoam','rhoSimpleFoam','rhoCentralFoam'}:
        if args not in (['-postProcess','-func','yPlus','-latestTime'],
                        ['-postProcess','-func','writeCellCentres','-latestTime']):
            raise ValueError('Unexpected solver postprocessing arguments.')
    elif tool=='checkMesh':
        if args not in ([],['-constant']): raise ValueError('Unexpected mesh-check arguments.')
    elif tool in {'reconstructPar','reconstructParMesh','foamFormatConvert'}:
        if args not in (['-latestTime'],['-constant']): raise ValueError('Unexpected reconstruction arguments.')
    elif tool=='postProcess':
        if len(args)!=3 or args[0]!='-func' or not re.fullmatch(r'onDemand[A-Za-z0-9_]+',args[1]) or args[2]!='-latestTime':
            raise ValueError('Unexpected on-demand postprocessing arguments.')
    elif tool=='topoSet':
        if args!=['-dict','system/topoSetDict.props']: raise ValueError('Unexpected actuator-zone arguments.')
    elif tool in {'gmshToFoam','fluent3DMeshToFoam'}:
        if len(args)!=1: raise ValueError('Unexpected mesh import arguments.')
    elif tool=='transformPoints':
        if len(args)!=2 or args[0] not in {'-scale','-translate'} or not re.fullmatch(r'\([+\-0-9.eE ]+\)',args[1]):
            raise ValueError('Unexpected mesh transformation arguments.')
    elif tool=='surfaceMeshExtract':
        if len(args)!=3 or args[0]!='-patches' or not re.fullmatch(r'\([A-Za-z0-9_. -]+\)',args[1]):
            raise ValueError('Unexpected patch extraction arguments.')
    else: raise ValueError('Unsupported wrapper tool.')
    workspace=Path(os.environ['WHISPER_SLIPSTREAM_WORKSPACE']).resolve()
    if not case.is_relative_to(workspace) or not case.is_dir() or case.is_symlink():
        raise ValueError('Native case must be inside the owned workspace.')
    if log and not log.resolve().is_relative_to(case): raise ValueError('Log output escapes its case.')
    for name in ('system','0','constant'):
        directory=case/name
        if not directory.exists(): continue
        for path in directory.rglob('*'):
            if path.is_symlink(): raise ValueError('Linked native case input is unsupported.')
            if path.is_file() and path.stat().st_size<32*1024**2:
                if re.search(rb'#\s*(?:code|calc|eval|include|inputMode)',path.read_bytes(),re.I):
                    raise ValueError('Executable or external dictionary directives are unsupported in imported native inputs.')
    return case,argv,log

def main():
    if len(sys.argv)!=3 or sys.argv[1]!='-c': raise SystemExit('Expected -c and a generated Slipstream command.')
    try:
        case,argv,log=parse_command(sys.argv[2])
        root=os.environ['WHISPER_FOAM_ROOT']
        command=['bash','--noprofile','--norc','-c',BOOT,'whisper-foam',root,str(case),*argv]
        # exec keeps the stage process group intact for cancellation and MPI.
        if log:
            fd=os.open(log,os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600);os.dup2(fd,1);os.dup2(fd,2);os.close(fd)
        os.execvp(command[0],command)
    except (ValueError,OSError,KeyError) as exc:
        print('WHISPER OpenFOAM wrapper blocked: '+str(exc),file=sys.stderr);raise SystemExit(2)

if __name__=='__main__': main()
