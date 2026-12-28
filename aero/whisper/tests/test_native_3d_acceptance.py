"""Opt-in real Gmsh/SU2 3D startup acceptance; not numerical validation."""
import importlib.util
import os
from pathlib import Path

import pytest

from whisper.adapters.su2 import execute_su2
from whisper.evidence import verify_execution
from whisper.su2_results import write_su2_result

pytestmark = pytest.mark.skipif(not os.environ.get('WHISPER_NATIVE_SU2'),
    reason='Set WHISPER_NATIVE_SU2 to an installed SU2_CFD executable for real 3D startup checks')


@pytest.fixture(scope='module')
def reference(tmp_path_factory):
    pytest.importorskip('gmsh')
    path = Path(__file__).parents[1] / 'examples/native_3d_smoke.py'
    spec = importlib.util.spec_from_file_location('whisper_smoke', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root = tmp_path_factory.mktemp('native3d') / 'reference'
    case = module.build_mesh(root)
    if os.name == 'nt':
        assert (root/'mesh-evidence'/'mesh_receipt.json').is_file()
        assert (root/'mesh'/'mesh.su2').read_bytes() == (root/'mesh-evidence'/'outputs'/'mesh.su2').read_bytes()
    return module, case, root


@pytest.mark.parametrize('solver,turbulence', [('EULER', 'SA'), ('RANS', 'SA'), ('RANS', 'SST')])
def test_generated_spatial_case_runs_and_retains_six_coefficients(reference, solver, turbulence):
    example, case, root = reference
    name = solver.lower() + '-' + turbulence.lower()
    prepared = example.prepare_profile(case, root/name, solver, turbulence)
    run = root / (name + '-run')
    if os.name == 'nt':
        from whisper.service import solve_prepared
        record = solve_prepared(prepared,run,executable=os.environ['WHISPER_NATIVE_SU2'],timeout_seconds=60).execution
    else:
        record = execute_su2(case_path=prepared/'case.json', native_case=prepared/'native',
            config='case.cfg', output_directory=run, executable=os.environ['WHISPER_NATIVE_SU2'], timeout_seconds=60)
    assert record.return_code == 0
    assert record.executable_sha256
    result = write_su2_result(run, run/'result.json')
    assert verify_execution(run)['passed']
    assert result.provenance['dimension'] == 3
    assert all(value is not None for value in result.coefficients.model_dump().values())
    assert result.status.value == 'incomplete'
    assert not next(g.passed for g in result.quality_gates if g.name == 'minimum_history_rows')
    if solver == 'RANS':
        field = 'rms_tke' if turbulence == 'SST' else 'rms_nu_tilde'
        assert field in {g.name for g in result.quality_gates}


def test_real_canonical_service_and_angle_sweep_keep_incomplete_points(reference):
    from whisper.service import solve_prepared
    from whisper.preparation import ExternalFlowRecipe
    from whisper.sweeps import AngleSweep, prepare_sweep, run_sweep, assess_sweep
    example, case, root = reference
    prepared = example.prepare_profile(case, root / 'service-euler', 'EULER', 'SA')
    outcome = solve_prepared(prepared, root / 'service-run',
        executable=os.environ['WHISPER_NATIVE_SU2'], timeout_seconds=60)
    assert outcome.summary.execution.value == 'completed'
    assert outcome.summary.numerical_checks == 'failed'
    assert outcome.summary.physical_validation == 'not_assessed'
    study = prepare_sweep(case, ExternalFlowRecipe(walls=['aircraft'], farfield=['farfield'],
        iterations=15, cfl=1), AngleSweep(alpha_deg=[-2, 0, 2]), root / 'sweep')
    report = run_sweep(study, root / 'sweep-runs', executable=os.environ['WHISPER_NATIVE_SU2'], timeout_seconds=60)
    assert report['all_executions_completed']
    assert not report['all_numerical_checks_passed']
    assert report['physical_validation'] == 'not_assessed'
    assert len(report['points']) == 3
    assert all(point['integrity'] == 'passed' for point in report['points'])
    assert assess_sweep(study, root / 'sweep-runs') == report
