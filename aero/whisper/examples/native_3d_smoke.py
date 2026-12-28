"""Reproduce a coarse 3D integration demonstration, never an aero benchmark.

python examples/native_3d_smoke.py NEW_FOLDER [--execute PATH_TO_SU2_CFD] [--sweep]
Gmsh is externally installed; no solver, geometry or result is downloaded.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from whisper.preparation import ExternalFlowRecipe, prepare_3d
from whisper.service import solve_prepared
from whisper.sweeps import AngleSweep, prepare_sweep, run_sweep


def build_mesh(root: Path):
    import gmsh
    root.mkdir(parents=True, exist_ok=False)
    source = root / 'sphere.step'
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber('General.Terminal', 0)
        gmsh.option.setString('Geometry.OCCTargetUnit', 'MM')
        # The STEP writer uses millimetres; the mesh worker imports to metres.
        gmsh.model.occ.addSphere(0, 0, 0, 500)
        gmsh.model.occ.synchronize()
        gmsh.write(str(source))
    finally:
        gmsh.finalize()
    if os.name == 'nt':
        # OCC 7.8 writes the two metadata records in reverse order. Put only
        # this generated fixture in Part 21 order before capture. Keep DATA intact.
        header, schema = source.read_bytes().split(b'FILE_SCHEMA', 1)
        if header.index(b'FILE_NAME') < header.index(b'FILE_DESCRIPTION'):
            prefix, name_and_description = header.split(b'FILE_NAME', 1)
            name, description = name_and_description.split(b'FILE_DESCRIPTION', 1)
            source.write_bytes(prefix + b'FILE_DESCRIPTION' + description +
                               b'FILE_NAME' + name + b'FILE_SCHEMA' + schema)
    settings = dict(body_size_mm=200, minimum_size_mm=100, farfield_size_mm=800,
        refinement_distance_mm=1000, upstream_lengths=1, downstream_lengths=2,
        lateral_lengths=1, vertical_lengths=1, curvature_points=8,
        distance_sampling=10, max_seconds=120 if os.name == 'nt' else 30)
    (root / 'mesh-settings.json').write_text(json.dumps(settings), encoding='utf-8')
    command = [sys.executable, '-m', 'whisper.cli', 'mesh3d', str(source),
               '--settings', str(root / 'mesh-settings.json'), '--output', str(root / 'mesh')]
    if os.name == 'nt':
        # The Windows owner retains its receipt separately from the exported mesh.
        command.extend(['--evidence-dir', str(root / 'mesh-evidence')])
    with (root / 'mesh-launch.log').open('w', encoding='utf-8') as log:
        # Inventory, staging and receipt checks can each outlast the small
        # mesh job under CPU load. Keep the worker's own 120 s limit intact.
        timeout = settings['max_seconds'] + (600 if os.name == 'nt' else 10)
        subprocess.run(command, check=True, timeout=timeout, stdout=log, stderr=subprocess.STDOUT)
    mesh = root / 'mesh/mesh.su2'
    case = dict(case_id='sphere-smoke', geometry=dict(uri='mesh/mesh.su2',
        sha256=hashlib.sha256(mesh.read_bytes()).hexdigest(), length_unit='m',
        coordinates=dict(forward='-x', up='+z'), boundary_names=['aircraft']),
        reference=dict(area_m2=math.pi*.25, length_m=1, moment_center_m=[0, 0, 0]),
        atmosphere=dict(altitude_m=0, pressure_pa=101325, temperature_k=288.15,
            density_kg_m3=101325/(287.058*288.15), dynamic_viscosity_pa_s=1.7894e-5),
        flow=dict(mach=.3, angle_of_attack_deg=2, sideslip_deg=3),
        fidelity=2, backend='su2', physics_recipe='integration-smoke-only')
    path = root / 'case.json'
    path.write_text(json.dumps(case, indent=2), encoding='utf-8')
    return path


def prepare_profile(case, root, solver, turbulence):
    return prepare_3d(case, ExternalFlowRecipe(solver=solver, turbulence=turbulence,
        walls=['aircraft'], farfield=['farfield'], iterations=15, cfl=1), root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--execute', help='Explicit installed SU2 executable; otherwise prepare only')
    parser.add_argument('--sweep', action='store_true', help='Also prepare a three-angle Euler study; execute only with --execute')
    args = parser.parse_args()
    root = args.output.resolve()
    case = build_mesh(root)
    for solver, turbulence in [('EULER', 'SA'), ('RANS', 'SA'), ('RANS', 'SST')]:
        name = solver.lower() + '-' + turbulence.lower()
        prepared = prepare_profile(case, root / name, solver, turbulence)
        print('PREPARED:', prepared)
        if args.execute:
            run = root / (name + '-run')
            outcome = solve_prepared(prepared, run, executable=args.execute, timeout_seconds=60)
            print(name, outcome.execution.status.value, outcome.result.status.value)
    if args.sweep:
        study = prepare_sweep(case, ExternalFlowRecipe(walls=['aircraft'], farfield=['farfield'],
            iterations=15, cfl=1), AngleSweep(alpha_deg=[-2, 0, 2]), root / 'angle-study')
        print('PREPARED SWEEP:', study)
        if args.execute:
            report = run_sweep(study, root / 'angle-runs', executable=args.execute, timeout_seconds=60)
            print('Sweep executions completed:', report['all_executions_completed'])
            print('Sweep numerical checks passed:', report['all_numerical_checks_passed'])
    print('Coarse 15-iteration integration demonstration: no convergence or physical validation is claimed.')


if __name__ == '__main__':
    main()
