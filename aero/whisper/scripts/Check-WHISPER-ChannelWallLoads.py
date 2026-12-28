"""Reconcile the native channel's saved SU2 wall surface with its history force.

Requires wall_loads + wall_surface (#997/#1001) and a usable pvpython runtime.
The coefficient-to-Pa conversion is specific to Run-WHISPER-NativeChannel.py.
"""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import tempfile

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workbench-source', type=Path,
                        default=Path(__file__).resolve().parents[1]/'src'/'whisper'/'workbench')
    args = parser.parse_args()
    # pvpython owns VTK; avoid importing unrelated application dependencies.
    def load(name):
        spec = importlib.util.spec_from_file_location(name, args.workbench_source/(name+'.py'))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    wall_loads, wall_surface = load('wall_loads'), load('wall_surface')
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'facets.csv'
        receipt = wall_surface.extract_surface(
            args.case/'surface_flow.vtk', path, pressure_field='Pressure',
            association='POINTS', shear_field='Skin_Friction_Coefficient')
        facets, _ = wall_loads.read_facets(path)
        # SU2 INC_NONDIM=DIMENSIONAL, rho=1, velocity reference=(1,0,0).
        qref = .5 * 1.0 * 1.0**2
        for facet in facets:
            for key in wall_loads.SHEAR:
                facet[key] *= qref
            expected = 1.0 if abs(facet['cy_m']) < 1e-12 else -1.0
            if abs(facet['cy_m']) > 1e-12 and abs(facet['cy_m']-1) > 1e-12:
                raise ValueError('Surface contains non-wall facets')
            if abs(facet['nx']) > 1e-12 or abs(facet['ny']-expected) > 1e-12 or abs(facet['nz']) > 1e-12:
                raise ValueError('Unexpected wall winding; cannot declare body-outward normals')
        with (args.case/'history.csv').open() as stream:
            history = list(csv.DictReader(stream, skipinitialspace=True))
        last = {k.strip(): float(v) for k,v in history[-1].items()}
        solver = tuple(last[key]*last['RefForce'] for key in ('CFx','CFy','CFz'))
        report = wall_loads.integrate(facets, normals='body_outward', solver_force_n=solver)
        report['extraction'] = receipt
        report['shear_conversion'] = dict(from_field='Skin_Friction_Coefficient',
                                          qref_pa=qref, density_kg_m3=1,
                                          reference_velocity_m_s=1)
        report['reconciliation_tolerance_relative'] = 1e-5
        report['reconciliation_passed'] = report['force_comparison']['relative_difference_norm'] <= 1e-5
        report['analytical_force_reference_n'] = 1.2
        report['analytical_force_relative_error'] = abs(report['force_n'][0]-1.2)/1.2
        report['physical_validation'] = 'not_established'
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report['reconciliation_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
