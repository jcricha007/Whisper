"""Opt-in real STEP → Gmsh → SU2 workflow smoke; no numerical qualification."""
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess

import pytest

from whisper.workbench.cfd_mesh3d import Mesh3dSettings, generate_step_mesh, validate_mesh_result
from whisper.workbench.cfd_run3d import build_run3d_case
from whisper.workbench.cfd_transfer import write_3d_case


_PARAVIEW_READER = '''
import json
from pathlib import Path
import sys

import numpy as np
from paraview import servermanager, simple
from vtkmodules.util.numpy_support import vtk_to_numpy

case = Path(sys.argv[1])
expected_fields = {'Density': 1, 'Momentum': 3, 'Energy': 1, 'Pressure': 1,
                   'Temperature': 1, 'Mach': 1, 'Pressure_Coefficient': 1,
                   'Velocity': 3}
report = {'status': 'passed', 'version': str(simple.GetParaViewVersion()),
          'scope': 'native_data_read_only_no_render_or_embedded_viewer', 'datasets': {}}
for name in ('flow.vtu', 'surface_flow.vtk'):
    reader = simple.OpenDataFile(str(case / name))
    assert reader is not None, name
    try:
        reader.UpdatePipeline()
        data = servermanager.Fetch(reader)
        points, cells = data.GetNumberOfPoints(), data.GetNumberOfCells()
        assert points > 0 and cells > 0, (name, points, cells)
        assert np.isfinite(vtk_to_numpy(data.GetPoints().GetData())).all(), name
        arrays = data.GetPointData()
        fields = {}
        for field, components in expected_fields.items():
            array = arrays.GetArray(field)
            assert array is not None, (name, field)
            assert array.GetNumberOfComponents() == components, (name, field)
            assert array.GetNumberOfTuples() == points, (name, field)
            assert np.isfinite(vtk_to_numpy(array)).all(), (name, field)
            fields[field] = components
        report['datasets'][name] = {'points': points, 'cells': cells, 'point_fields': fields}
    finally:
        simple.Delete(reader)
(case / 'paraview-read.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
'''


def _read_solver_history(path):
    with path.open(encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream, skipinitialspace=True)
        columns = {key.strip().strip('"') for key in (reader.fieldnames or [])}
        required = {'Inner_Iter', 'rms[Rho]', 'rms[RhoU]', 'rms[RhoV]',
                    'rms[RhoW]', 'rms[RhoE]', 'CD', 'CL', 'CSF'}
        assert required <= columns, f'Missing history columns: {sorted(required - columns)}'
        rows = [{key.strip().strip('"'): float(value) for key, value in row.items()}
                for row in reader]
    assert len(rows) >= 2, 'Solver must produce at least two iteration records'
    assert all(math.isfinite(value) for row in rows for value in row.values()), 'Nonfinite history value'
    iterations = [row['Inner_Iter'] for row in rows]
    assert all(value >= 0 and value.is_integer() for value in iterations), 'Invalid iteration counter'
    assert all(a < b for a, b in zip(iterations, iterations[1:])), 'Iteration counter did not advance'
    return rows


@pytest.mark.skipif(not os.environ.get('WHISPER_TEST_SU2'), reason='Set WHISPER_TEST_SU2 to opt into the native STEP workflow')
def test_native_step_to_su2_sphere(tmp_path):
    """Exercise production import/mesh/case code, then invoke SU2 directly."""
    assert importlib.util.find_spec('gmsh') is not None, 'Install the existing CFD extra (Gmsh)'
    import gmsh
    executable = Path(os.environ['WHISPER_TEST_SU2']).resolve()
    assert executable.is_file(), 'WHISPER_TEST_SU2 must identify the installed SU2_CFD executable'
    source = tmp_path / 'sphere_mm.step'
    gmsh.initialize([], readConfigFiles=False, interruptible=False)
    try:
        gmsh.model.add('whisper_native_sphere')
        gmsh.model.occ.addSphere(0, 0, 0, 100)
        gmsh.model.occ.synchronize()
        gmsh.write(str(source))
    finally:
        gmsh.finalize()
    settings = Mesh3dSettings(upstream_lengths=2, downstream_lengths=3, lateral_lengths=2,
        vertical_lengths=2, body_size_mm=40, minimum_size_mm=10, farfield_size_mm=120,
        refinement_distance_mm=100, curvature_points=16, threads=2, wall_marker='sphere')
    result = generate_step_mesh(source, tmp_path/'mesh', settings, job_id='native-sphere', read_config_files=False)
    validate_mesh_result(result)
    assert result['reference_length_m'] == pytest.approx(.2, abs=1e-5), 'STEP millimetres were not converted to metres'
    assert result['minimum_signed_quality'] > 0
    assert set(result['topology']['markers']) == {'sphere', 'farfield'}
    assert result['topology']['nodes'] > 0 and result['topology']['cells'] > 0
    mesh = Path(result['mesh_path'])
    config, audit = build_run3d_case(mesh, {'REF_AREA': str(math.pi*.1**2), 'REF_LENGTH': '.2',
        'MACH_NUMBER': '.3', 'AOA': '0', 'ITER': '150', 'CFL_NUMBER': '1', 'OUTPUT_WRT_FREQ': '150'},
        walls=['sphere'], farfield=['farfield'], symmetry=[])
    case = write_3d_case(tmp_path/'case', mesh, config, audit)
    before = hashlib.sha256((case.parent/'mesh.su2').read_bytes()).hexdigest()
    config_sha256 = hashlib.sha256(case.read_bytes()).hexdigest()
    with (case.parent/'solver.log').open('w', encoding='utf-8') as log:
        completed = subprocess.run([str(executable), '-t', '2', case.name], cwd=case.parent,
                                   stdout=log, stderr=subprocess.STDOUT, timeout=180)
    assert completed.returncode == 0, (case.parent/'solver.log').read_text(errors='replace')[-5000:]
    products = ('history.csv', 'flow.vtu', 'surface_flow.vtk', 'surface_flow.csv', 'restart_flow.dat')
    for product in products:
        assert (case.parent/product).is_file() and (case.parent/product).stat().st_size > 0, product
    assert hashlib.sha256((case.parent/'mesh.su2').read_bytes()).hexdigest() == before
    assert hashlib.sha256(case.read_bytes()).hexdigest() == config_sha256, 'Executed configuration changed'
    rows = _read_solver_history(case.parent/'history.csv')
    final = rows[-1]
    paraview_read = {'status': 'not_run', 'reason': 'WHISPER_TEST_PVPYTHON was not set; output format validity unverified'}
    if os.environ.get('WHISPER_TEST_PVPYTHON'):
        pvpython = Path(os.environ['WHISPER_TEST_PVPYTHON']).resolve()
        assert pvpython.is_file(), 'WHISPER_TEST_PVPYTHON must identify the installed pvpython executable'
        reader_script = tmp_path/'read_outputs.py'
        reader_script.write_text(_PARAVIEW_READER, encoding='utf-8')
        with (case.parent/'paraview-read.log').open('w', encoding='utf-8') as log:
            read = subprocess.run([str(pvpython), str(reader_script), str(case.parent)],
                                  stdout=log, stderr=subprocess.STDOUT, timeout=60)
        assert read.returncode == 0, (case.parent/'paraview-read.log').read_text(errors='replace')[-5000:]
        paraview_read = json.loads((case.parent/'paraview-read.json').read_text(encoding='utf-8'))
        volume = paraview_read['datasets']['flow.vtu']
        assert volume['points'] == result['topology']['nodes']
        assert volume['cells'] == result['topology']['cells']
        assert paraview_read['datasets']['surface_flow.vtk']['cells'] == result['topology']['markers']['sphere']
    with executable.open('rb') as binary:
        executable_sha256 = hashlib.file_digest(binary, 'sha256').hexdigest()
    report = {'scope': 'native_workflow_smoke_only', 'platform': os.name,
              'mesh': result, 'iterations_written': len(rows), 'final_history': final,
              'convergence': 'not_assessed', 'physical_validation': 'not_assessed',
              'runner_lifecycle': 'not_exercised_direct_subprocess',
              'paraview_read': paraview_read,
              'solver_returncode': completed.returncode,
              'solver_sha256': executable_sha256,
              'config_sha256': config_sha256,
              'output_sha256': {p: hashlib.sha256((case.parent/p).read_bytes()).hexdigest() for p in products}}
    (tmp_path/'native-workflow.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
