"""Acceptance-policy tests; these fixtures are not evidence of a CFD solve."""
import csv
import importlib.util
from pathlib import Path

import pytest


SOURCE = Path(__file__).parents[1] / 'scripts' / 'Run-WHISPER-NativeChannel.py'
spec = importlib.util.spec_from_file_location('native_channel_runner', SOURCE)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def case(**changes):
    result = dict(returncode=0, residual_gate_passed=True,
                  profile_reference_passed=True, transverse_reference_passed=True,
                  wall_force_reference_passed=True)
    return {**result, **changes}


@pytest.mark.parametrize('change', [dict(returncode=1), dict(error='timed out'),
                                  dict(residual_gate_passed=False),
                                  dict(profile_reference_passed=False),
                                  dict(transverse_reference_passed=False),
                                  dict(wall_force_reference_passed=False)])
def test_finest_must_pass_every_gate(change):
    assert not runner.acceptance([case(), case(**change)])


def test_coarse_force_miss_is_retained_but_finest_is_required():
    assert runner.acceptance([case(wall_force_reference_passed=False), case()])
    assert not runner.acceptance([case(residual_gate_passed=False), case()])
    assert not runner.acceptance([])


@pytest.mark.parametrize('content', ['', 'x,y\n', 'x,y\n1\n',
                                     'x,y\n1,nan\n', 'x,y\n1,inf\n',
                                     'x,x\n1,2\n'])
def test_corrupt_csv_cannot_pass(tmp_path, content):
    path = tmp_path / 'data.csv'
    path.write_text(content)
    with pytest.raises(ValueError):
        runner.read_numeric_csv(path)


def points(n=8):
    return [dict(PointID=i+(n//2+1)*(j+(n+1)*k), x=i/(n//2), y=j/n, z=k/(n//4))
            for k in range(n//4+1) for j in range(n+1) for i in range(n//2+1)]


def test_point_coverage_rejects_duplicate_missing_or_displaced_nodes():
    rows = points()
    runner.check_point_coverage(rows, 8)
    with pytest.raises(ValueError, match='Expected'):
        runner.check_point_coverage(rows[:-1], 8)
    duplicate = rows[:-1] + [rows[0]]
    with pytest.raises(ValueError, match='PointID'):
        runner.check_point_coverage(duplicate, 8)
    rows[-1] = {**rows[-1], 'y': .5}
    with pytest.raises(ValueError, match='coordinates'):
        runner.check_point_coverage(rows, 8)


def test_assessment_keeps_profile_and_force_independent(tmp_path):
    # Analytic fixture exercises arithmetic and policy, never the native solver.
    rows = [{**row, 'Velocity_x':6*row['y']*(1-row['y']),
             'Velocity_y':0, 'Velocity_z':0} for row in points()]
    with (tmp_path/'restart_flow.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (tmp_path/'history.csv').write_text(
        'Inner_Iter,rms[P],rms[U],rms[V],rms[W],CFx,RefForce\n'
        '100,-11,-11,-11,-11,2.1,0.5\n')
    result = runner.assess(tmp_path, 8)
    assert result['residual_gate_passed']
    assert result['profile_reference_passed']
    assert result['profile_max_error_over_umax'] == 0
    assert result['wall_force_x_N'] == pytest.approx(1.05)
    assert result['wall_force_relative_error'] == pytest.approx(.125)
    assert not result['wall_force_reference_passed']


def test_mesh_is_3d_and_case_starts_from_uniform_velocity(tmp_path):
    runner.build(tmp_path)
    mesh = (tmp_path/'mesh.su2').read_text()
    config = (tmp_path/'case.cfg').read_text()
    assert 'NDIME= 3\nNELEM= 64\n' in mesh
    assert 'NPOIN= 135\n' in mesh
    assert 'NMARK= 4\n' in mesh
    assert 'INC_VELOCITY_INIT= ( 1.0, 0.0, 0.0 )' in config
    assert 'RESTART_SOL= NO' in config
    assert 'SOLVER= INC_NAVIER_STOKES' in config
    # Every element uses eight distinct points inside the generated mesh.
    elements = mesh.split('NELEM= 64\n', 1)[1].split('NPOIN=', 1)[0].splitlines()
    for element in elements:
        values = list(map(int, element.split()))
        assert values[0] == 12
        assert len(set(values[1:9])) == 8
        assert all(0 <= value < 135 for value in values[1:9])


@pytest.mark.parametrize('grids', [['8','8'], ['16','8'], ['7'], ['10']])
def test_invalid_grid_sequence_rejected_before_solver(tmp_path, grids):
    with pytest.raises(SystemExit) as caught:
        runner.main(['--su2', 'missing', '--output', str(tmp_path/'output'),
                     '--grids', *grids])
    assert caught.value.code == 2
    assert not (tmp_path/'output').exists()
