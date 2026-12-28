"""Explicit native SU2 OpenMP smoke campaign; creates only a fresh output tree.

Windows uses WHISPER's owned saved-case route. --direct-posix is an explicitly
separate reference run; it cannot qualify Windows Job ownership or the desktop.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

from whisper.legacy_owned_run import execute_saved_case
from whisper.legacy_capsule import admit_capsule, inspect_capsule
from whisper.openmp import verify_openmp_environment
from whisper.workbench.cfd_run3d import build_run3d_case


def make_case(root):
    """216 hexahedra, uniform Mach .2 flow parallel to an inviscid planar wall."""
    root.mkdir()
    n = 6
    node = lambda i, j, k: (k*(n+1)+j)*(n+1)+i
    points = [(2*i/n, j/n, k/n) for k in range(n+1) for j in range(n+1) for i in range(n+1)]
    cells, wall, far = [], [], []
    for k in range(n):
        for j in range(n):
            for i in range(n):
                a,b,c,d,e,f,g,h = [node(i+di,j+dj,k+dk) for di,dj,dk in
                    ((0,0,0),(1,0,0),(1,1,0),(0,1,0),(0,0,1),(1,0,1),(1,1,1),(0,1,1))]
                cells.append((a,b,c,d,e,f,g,h))
                if j == 0: wall.append((a,b,f,e))
                if j == n-1: far.append((d,h,g,c))
                if i == 0: far.append((a,e,h,d))
                if i == n-1: far.append((b,c,g,f))
                if k == 0: far.append((a,d,c,b))
                if k == n-1: far.append((e,f,g,h))
    lines = ['NDIME= 3', f'NELEM= {len(cells)}']
    lines += ['12 '+' '.join(map(str, cell)) for cell in cells]
    lines += [f'NPOIN= {len(points)}']
    lines += [' '.join(map(str, point))+f' {index}' for index,point in enumerate(points)]
    lines += ['NMARK= 2']
    for name,faces in [('wall',wall),('farfield',far)]:
        lines += [f'MARKER_TAG= {name}',f'MARKER_ELEMS= {len(faces)}']
        lines += ['9 '+' '.join(map(str, face)) for face in faces]
    mesh = root/'mesh.su2'
    mesh.write_text('\n'.join(lines)+'\n', encoding='ascii')
    config, audit = build_run3d_case(mesh, dict(SOLVER='EULER', MACH_NUMBER='0.2', AOA='0',
        REF_AREA='2', REF_LENGTH='2', ITER='20', CONV_STARTITER='10'),
        walls=['wall'],farfield=['farfield'],symmetry=[])
    (root/'case.cfg').write_bytes(config.encode('ascii'))
    (root/'case.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    return root/'case.cfg'


def metrics(path):
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream, skipinitialspace=True))
    if not rows: raise ValueError('SU2 did not produce history rows.')
    values = {k.strip().strip('"'):float(v) for k,v in rows[-1].items()}
    if not all(math.isfinite(v) for v in values.values()): raise ValueError('Nonfinite history values.')
    coefficients = {key:values[key] for key in ('CL','CD','CSF','CMx','CMy','CMz')}
    residuals = {k:v for k,v in values.items() if k.startswith('rms[')}
    if len(residuals) < 5 or max(residuals.values()) > -8:
        raise ValueError('Uniform-flow smoke case did not converge below -8 in all five residuals.')
    return dict(rows=len(rows),coefficients=coefficients,final_residuals=residuals)


def campaign(executable, output, threads, *, direct_posix=False):
    if threads[0] != 1 or len(set(threads)) != len(threads) or any(type(n) is not int or not 1 <= n <= 256 for n in threads):
        raise ValueError('Use unique thread counts from 1 to 256, starting with the serial baseline 1.')
    if os.name != 'nt' and not direct_posix: raise OSError('Windows acceptance requires Windows; POSIX references need --direct-posix.')
    if os.name == 'nt' and direct_posix: raise OSError('--direct-posix is not a Windows fallback.')
    executable = executable.resolve(strict=True)
    output = output.absolute()
    output.mkdir(parents=True,exist_ok=False)
    config = make_case(output/'saved-case')
    raw, mesh = config.read_bytes(), (config.parent/'mesh.su2').read_bytes()
    runs = []
    summary = dict(scope='POSIX direct reference' if direct_posix else 'Windows owned saved-3D execution',
                   executable_sha256=hashlib.sha256(executable.read_bytes()).hexdigest(),
                   config_sha256=hashlib.sha256(raw).hexdigest(),mesh_sha256=hashlib.sha256(mesh).hexdigest(),
                   scientific_scope='Uniform-flow smoke check only; not aircraft qualification or a scaling benchmark.',
                   passed=False,runs=runs)
    try:
        for count in threads:
            target = output/f'threads-{count}'
            started = time.monotonic()
            if direct_posix:
                admission = admit_capsule(raw,mesh,roles={'wall':'wall','farfield':'farfield'},
                    confirmed_mesh_frame=True,mesh_reference='mesh.su2',threads=count)
                target.mkdir()
                (target/'case.cfg').write_bytes(admission.config)
                shutil.copyfile(config.parent/'mesh.su2',target/'mesh.su2')
                environment = dict(os.environ,OMP_NUM_THREADS=str(count),OMP_THREAD_LIMIT=str(count),
                                   OMP_DYNAMIC='FALSE',OMP_DISPLAY_ENV='VERBOSE',
                                   OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
                with (target/'stdout.log').open('wb') as stdout, (target/'stderr.log').open('wb') as stderr:
                    subprocess.run([str(executable),'case.cfg','--threads',str(count)],cwd=target,
                                   env=environment,stdout=stdout,stderr=stderr,timeout=120,check=True)
                verify_openmp_environment((target/'stderr.log').read_bytes(),count)
                native = target
            else:
                result = execute_saved_case(config,target,executable=str(executable),
                    confirmed_mesh_frame=True,threads=count,timeout_seconds=120)
                if result['execution'] != 'completed' or inspect_capsule(target)['integrity'] != 'passed':
                    raise ValueError(f'Owned {count}-thread run did not complete with verified evidence.')
                native = target/'native_case'
            measured = metrics(native/'history.csv')
            if not (native/'flow.vtu').is_file(): raise ValueError('Missing 3D volume output.')
            if any(abs(v) > 1e-8 for v in measured['coefficients'].values()):
                raise ValueError('Nonzero force/moment in the uniform-flow smoke case.')
            if runs and any(abs(v-runs[0]['coefficients'][k]) > 1e-8 for k,v in measured['coefficients'].items()):
                raise ValueError('OpenMP coefficients differ from the serial baseline.')
            runs.append(dict(threads=count,elapsed_seconds=time.monotonic()-started,**measured))
            print(f'{count} thread(s): passed', flush=True)
        summary['passed'] = True
    except Exception as exc:
        summary['error'] = str(exc)
        raise
    finally:
        (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--su2',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--threads',type=int,nargs='+',default=[1,2,4,8])
    parser.add_argument('--direct-posix',action='store_true')
    args = parser.parse_args()
    campaign(args.su2,args.output,args.threads,direct_posix=args.direct_posix)
