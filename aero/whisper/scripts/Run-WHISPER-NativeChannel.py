"""Run real SU2 3D periodic laminar Poiseuille verification on nested hexa grids.

No manufactured solution or exact-profile initialization is supplied to SU2.
Body acceleration=1.2 m/s², rho=1 kg/m³, mu=.1 Pa s, wall gap=1 m.
The independent steady reference is u(y)=6 y (1-y), umax=1.5 m/s.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import platform
import subprocess
import time

def build(root, nx=4, ny=8, nz=2, iterations=5000, cfl=100.0):
    """Write the periodic cube as SU2 hexahedra with explicit face winding."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    def node(i, j, k):
        return i + (nx+1) * (j + (ny+1)*k)

    cells = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                cells.append([node(i,j,k), node(i+1,j,k), node(i+1,j+1,k), node(i,j+1,k),
                              node(i,j,k+1), node(i+1,j,k+1), node(i+1,j+1,k+1), node(i,j+1,k+1)])
    boundaries = {name: [] for name in ('periodic_in','periodic_out','walls','symmetry')}
    for k in range(nz):
        for j in range(ny):
            boundaries['periodic_in'].append([node(0,j,k),node(0,j,k+1),node(0,j+1,k+1),node(0,j+1,k)])
            boundaries['periodic_out'].append([node(nx,j,k),node(nx,j+1,k),node(nx,j+1,k+1),node(nx,j,k+1)])
    for k in range(nz):
        for i in range(nx):
            boundaries['walls'].append([node(i,0,k),node(i+1,0,k),node(i+1,0,k+1),node(i,0,k+1)])
            boundaries['walls'].append([node(i,ny,k),node(i,ny,k+1),node(i+1,ny,k+1),node(i+1,ny,k)])
    for j in range(ny):
        for i in range(nx):
            boundaries['symmetry'].append([node(i,j,0),node(i,j+1,0),node(i+1,j+1,0),node(i+1,j,0)])
            boundaries['symmetry'].append([node(i,j,nz),node(i+1,j,nz),node(i+1,j+1,nz),node(i,j+1,nz)])
    with (root/'mesh.su2').open('w') as stream:
        stream.write(f'NDIME= 3\nNELEM= {len(cells)}\n')
        for index, cell in enumerate(cells):
            stream.write('12 ' + ' '.join(map(str,cell)) + f' {index}\n')
        stream.write(f'NPOIN= {(nx+1)*(ny+1)*(nz+1)}\n')
        for k in range(nz+1):
            for j in range(ny+1):
                for i in range(nx+1):
                    stream.write(f'{i/nx:.16g} {j/ny:.16g} {k/nz:.16g} {node(i,j,k)}\n')
        stream.write('NMARK= 4\n')
        for name, faces in boundaries.items():
            stream.write(f'MARKER_TAG= {name}\nMARKER_ELEMS= {len(faces)}\n')
            for face in faces:
                stream.write('9 ' + ' '.join(map(str,face)) + '\n')
    config = f'''SOLVER= INC_NAVIER_STOKES
KIND_TURB_MODEL= NONE
MATH_PROBLEM= DIRECT
RESTART_SOL= NO
INC_DENSITY_MODEL= CONSTANT
INC_ENERGY_EQUATION= NO
INC_DENSITY_INIT= 1.0
INC_VELOCITY_INIT= ( 1.0, 0.0, 0.0 )
INC_TEMPERATURE_INIT= 300.0
VISCOSITY_MODEL= CONSTANT_VISCOSITY
MU_CONSTANT= 0.1
BODY_FORCE= YES
BODY_FORCE_VECTOR= ( 1.2, 0.0, 0.0 )
MARKER_HEATFLUX= ( walls, 0.0 )
MARKER_PERIODIC= ( periodic_in, periodic_out, 0.0,0.0,0.0, 0.0,0.0,0.0, 1.0,0.0,0.0 )
MARKER_SYM= ( symmetry )
MARKER_MONITORING= ( walls )
MARKER_PLOTTING= ( walls )
REF_LENGTH= 1.0
REF_AREA= 1.0
INC_NONDIM= DIMENSIONAL
NUM_METHOD_GRAD= WEIGHTED_LEAST_SQUARES
CFL_NUMBER= {cfl}
CFL_ADAPT= NO
ITER= {iterations}
LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_PREC= ILU
LINEAR_SOLVER_ERROR= 1E-8
LINEAR_SOLVER_ITER= 20
CONV_NUM_METHOD_FLOW= FDS
MUSCL_FLOW= YES
SLOPE_LIMITER_FLOW= NONE
TIME_DISCRE_FLOW= EULER_IMPLICIT
CONV_FIELD= (RMS_PRESSURE,RMS_VELOCITY-X,RMS_VELOCITY-Y,RMS_VELOCITY-Z)
CONV_RESIDUAL_MINVAL= -10
CONV_STARTITER= 20
MESH_FILENAME= mesh.su2
MESH_FORMAT= SU2
TABULAR_FORMAT= CSV
CONV_FILENAME= history
RESTART_FILENAME= restart_flow
VOLUME_FILENAME= flow
SURFACE_FILENAME= surface_flow
OUTPUT_WRT_FREQ= {iterations}
SCREEN_OUTPUT= (INNER_ITER,RMS_PRESSURE,RMS_VELOCITY-X,RMS_VELOCITY-Y,RMS_VELOCITY-Z,DRAG)
HISTORY_OUTPUT= (ITER,RMS_RES,AERO_COEFF)
OUTPUT_FILES= (RESTART_ASCII,PARAVIEW,SURFACE_PARAVIEW_ASCII)
VOLUME_OUTPUT= (COORDINATES,SOLUTION,PRIMITIVE)
'''
    (root/'case.cfg').write_text(config)


def file_hashes(root):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(root).iterdir()) if p.is_file()}


def read_numeric_csv(path):
    with path.open() as stream:
        reader = csv.reader(stream)
        headers = [value.strip().strip('"') for value in next(reader, [])]
        if not headers:
            raise ValueError(f"Empty CSV: {path}")
        if len(set(headers)) != len(headers):
            raise ValueError(f"Duplicate CSV columns: {path}")
        rows = []
        for line, values in enumerate(reader, start=2):
            if len(values) != len(headers):
                raise ValueError(f"Incomplete CSV row: {path}:{line}")
            row = dict(zip(headers, map(float, values)))
            if not all(math.isfinite(value) for value in row.values()):
                raise ValueError(f"Nonfinite CSV row: {path}:{line}")
            rows.append(row)
        if not rows:
            raise ValueError(f"No numerical rows: {path}")
        return rows


def check_point_coverage(points, n):
    nx, ny, nz = n//2, n, n//4
    count = (nx+1)*(ny+1)*(nz+1)
    if len(points) != count:
        raise ValueError(f'Expected {count} mesh points in restart output')
    ids = {row['PointID'] for row in points}
    if ids != set(range(count)):
        raise ValueError('Missing, duplicated, or invalid PointID in restart output')
    for row in points:
        point_id = int(row['PointID'])
        k, rem = divmod(point_id, (nx+1)*(ny+1))
        j, i = divmod(rem, nx+1)
        if any(abs(row[axis]-ref) > 1e-12
               for axis, ref in zip(('x','y','z'), (i/nx,j/ny,k/nz))):
            raise ValueError('Restart coordinates do not cover the generated mesh')


def assess(root, gap_cells=None):
    root = Path(root)
    history = read_numeric_csv(root / 'history.csv')
    points = read_numeric_csv(root / 'restart_flow.csv')
    if gap_cells is not None:
        check_point_coverage(points, gap_cells)
    residuals = {name: history[-1][name]
                 for name in ('rms[P]', 'rms[U]', 'rms[V]', 'rms[W]')}
    error = max(abs(row['Velocity_x'] - 6 * row['y'] * (1-row['y'])) / 1.5
                for row in points)
    transverse = max(math.hypot(row['Velocity_y'], row['Velocity_z']) for row in points)
    force = history[-1]['CFx'] * history[-1]['RefForce']
    force_error = abs(force - 1.2) / 1.2
    return {
        'iterations': int(history[-1]['Inner_Iter']),
        'point_count': len(points),
        'residuals_log10': residuals,
        'residual_gate_passed': all(v < -10 for v in residuals.values()),
        'profile_max_error_over_umax': error,
        'profile_reference_tolerance': .02,
        'profile_reference_passed': error <= .02,
        'maximum_transverse_velocity_m_s': transverse,
        'transverse_reference_tolerance_m_s': .03,
        'transverse_reference_passed': transverse <= .03,
        'wall_force_x_N': force,
        'wall_force_reference_N': 1.2,
        'wall_force_relative_error': force_error,
        'wall_force_reference_tolerance': .02,
        'wall_force_reference_passed': force_error <= .02,
        'files_sha256': file_hashes(root),
    }


def acceptance(cases):
    """Every mesh must converge; the finest mesh must meet BOTH accuracy gates."""
    if not cases:
        return False
    return (all(not c.get('error') and c.get('returncode') == 0
                and c.get('residual_gate_passed') and c.get('profile_reference_passed')
                and c.get('transverse_reference_passed')
                for c in cases)
            and cases[-1].get('wall_force_reference_passed') is True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--su2', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--grids', type=int, nargs='+', default=[8,16,32,64],
                        help='Increasing wall-gap cell counts (default: 8 16 32 64)')
    parser.add_argument('--iterations', type=int, default=5000)
    parser.add_argument('--timeout', type=float, default=300)
    parser.add_argument('--cfl', type=float, default=100)
    args = parser.parse_args(argv)
    if any(n < 8 or n % 4 for n in args.grids) or sorted(set(args.grids)) != args.grids:
        parser.error('Use increasing unique grid sizes >=8 divisible by 4')
    if (args.iterations < 1 or not math.isfinite(args.timeout) or args.timeout <= 0
            or not math.isfinite(args.cfl) or args.cfl <= 0):
        parser.error('Iteration, timeout, and CFL budgets must be finite and positive')
    executable = args.su2.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        'schema_version': 1,
        'benchmark': 'periodic_laminar_plane_poiseuille_3d',
        'solver': str(executable),
        'solver_sha256': hashlib.sha256(executable.read_bytes()).hexdigest(),
        'platform': platform.platform(),
        'configuration': {'gap_cells': args.grids, 'iterations_cap': args.iterations,
                          'timeout_seconds_per_case': args.timeout, 'cfl': args.cfl,
                          'threads': 2, 'domain_m': [1,1,1], 'density_kg_m3': 1,
                          'viscosity_Pa_s': .1, 'body_acceleration_m_s2': [1.2,0,0],
                          'initial_velocity_m_s': [1,0,0]},
        'reference': 'u=6*y*(1-y) m/s; total wall force=1.2 N',
        'acceptance_rule': 'All cases residual+profile+transverse pass; finest case wall-force pass',
        'physical_validation': 'not_established',
        'cases': [],
    }
    for n in args.grids:
        root = args.output / f'gap-{n}'
        build(root, n//2, n, n//4, args.iterations, args.cfl)
        item = {'gap_cells': n, 'volume_cells': (n//2)*n*(n//4),
                'relative_directory': root.name}
        start = time.monotonic()
        try:
            with (root / 'solver.log').open('w') as log:
                result = subprocess.run([str(executable), 'case.cfg', '-t', '2'],
                                        cwd=root, stdout=log, stderr=subprocess.STDOUT,
                                        timeout=args.timeout)
            item['returncode'] = result.returncode
            if result.returncode != 0:
                raise ValueError('Solver returned nonzero; inspect retained solver.log')
            item.update(assess(root, n))
        except (OSError, ValueError, KeyError, StopIteration, subprocess.TimeoutExpired) as exc:
            item['error'] = str(exc)
        item['seconds'] = time.monotonic() - start
        item['files_sha256'] = file_hashes(root)
        report['cases'].append(item)
        # An interrupted campaign cannot retain a successful partial status.
        report['complete'] = len(report['cases']) == len(args.grids)
        report['acceptance_passed'] = report['complete'] and acceptance(report['cases'])
        (args.output / 'campaign.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        print(json.dumps(item, allow_nan=False), flush=True)
    return 0 if report['acceptance_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())


