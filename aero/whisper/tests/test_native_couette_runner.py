"""Guard the numerical acceptance policy; synthetic fixtures are not solver evidence."""
import copy
import importlib.util
import math
from pathlib import Path

import pytest


def load(name):
    root = Path(__file__).parents[1]
    source = root / 'scripts' / name
    if not source.exists():  # Standalone development checkout.
        source = root / name
    spec = importlib.util.spec_from_file_location(name.replace('-', '_'), source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = load('Run-WHISPER-NativeCouette.py')
reader = load('Check-WHISPER-CouetteWallShear.py')
GATES = ('residual_gate_passed', 'profile_reference_passed', 'transverse_reference_passed',
         'wall_shear_reference_passed', 'net_force_reference_passed',
         'surface_history_reconciliation_passed')


@pytest.mark.parametrize('gate', GATES)
def test_every_mesh_requires_every_gate(gate):
    good = dict(returncode=0, **{key: True for key in GATES})
    assert runner.acceptance([good, good, good])
    assert not runner.acceptance([{**good, gate: False}, good, good])
    assert not runner.acceptance([good, {**good, gate: False}, good])
    assert not runner.acceptance([good, good, {**good, gate: False}])


def test_incomplete_failed_or_timed_out_campaign_cannot_pass():
    good = dict(returncode=0, **{key: True for key in GATES})
    assert not runner.acceptance([])
    assert not runner.acceptance([{**good, 'returncode': 1}])
    assert not runner.acceptance([{**good, 'error': 'timeout'}])


def surface():
    return {'walls': {name: {'area_m2': 1, 'cells': 8, 'force_n': [sign*.1, 0, 0],
                            'relative_vector_error': 0}
                      for name, sign in (('bottom', 1), ('top', -1))},
            'net_force_n': [0, 0, 0]}


def test_zero_net_cannot_hide_wrong_signed_wall_shear():
    report = surface()
    report['walls']['bottom']['force_n'][0] = -.2
    report['walls']['top']['force_n'][0] = .2
    measured = runner.reassess_surface(report, 8)
    assert measured['net_force_n'] == [0, 0, 0]
    assert all(w['relative_vector_error'] == pytest.approx(3) for w in measured['walls'].values())


@pytest.mark.parametrize('bad', [{}, {'bottom': {}}, {'bottom': {}, 'top': {}, 'extra': {}}])
def test_exactly_two_walls_required(bad):
    with pytest.raises(ValueError, match='exactly'):
        runner.reassess_surface({'walls': bad}, 8)


@pytest.mark.parametrize('key,value', [('force_n', [math.nan,0,0]), ('force_n', [1,2]),
                                      ('area_m2', math.inf), ('area_m2', .9), ('cells', 7)])
def test_invalid_wall_measurements_cannot_pass(key, value):
    report = surface()
    report['walls']['top'][key] = value
    with pytest.raises(ValueError):
        runner.reassess_surface(report, 8)


def wall_fixture():
    points = [(x,y,z) for y in (0,1) for x,z in ((0,0),(1,0),(1,1),(0,1))]
    cells = [[0,1,2,3], [4,5,6,7]]
    coefficients = [(0.2,0,0)]*4 + [(-0.2,0,0)]*4
    return points, cells, coefficients


def test_signed_quad_integration_matches_analytic_wall_forces():
    report = reader.integrate(*wall_fixture(), nx=1, nz=1)
    assert report['walls']['bottom']['force_n'] == pytest.approx([.1,0,0])
    assert report['walls']['top']['force_n'] == pytest.approx([-.1,0,0])
    assert report['net_force_n'] == pytest.approx([0,0,0])


@pytest.mark.parametrize('cells', [[[0,1,2,3]], [[0,1,2,3], [0,1,2,3]],
                                 [[0,2,1,3], [4,5,6,7]], [[0,1,2,9], [4,5,6,7]]])
def test_incomplete_duplicate_crossed_or_invalid_faces_rejected(cells):
    points, _, values = wall_fixture()
    with pytest.raises(ValueError):
        reader.integrate(points, cells, values, nx=1, nz=1)


def test_nonfinite_or_offgrid_surface_rejected():
    points, cells, values = wall_fixture()
    for coordinate in (math.nan, -.01, .1):
        bad = copy.copy(points)
        bad[0] = (coordinate, 0, 0)
        with pytest.raises(ValueError):
            reader.integrate(bad, cells, values, nx=1, nz=1)


@pytest.mark.parametrize('content', ['', 'x,y\n', 'x,y\n1\n', 'x,y\n1,nan\n',
                                     'x,y\n1,inf\n', 'x,x\n1,2\n'])
def test_corrupt_csv_rejected(tmp_path, content):
    path = tmp_path/'data.csv'
    path.write_text(content)
    with pytest.raises(ValueError):
        runner.read_numeric_csv(path)


def test_mesh_and_config_have_two_periodic_pairs_and_one_moving_wall(tmp_path):
    runner.build(tmp_path)
    mesh, cfg = (tmp_path/'mesh.su2').read_text(), (tmp_path/'case.cfg').read_text()
    assert 'NDIME= 3\nNELEM= 64\n' in mesh and 'NPOIN= 135\n' in mesh
    assert 'NMARK= 6\n' in mesh
    for name in ('top', 'bottom', 'span_in', 'span_out', 'periodic_in', 'periodic_out'):
        assert f'MARKER_TAG= {name}\n' in mesh
    assert 'SURFACE_MOVEMENT= MOVING_WALL' in cfg
    assert 'MARKER_MOVING= ( top )' in cfg
    assert 'SURFACE_TRANSLATION_RATE= 1.0 0.0 0.0' in cfg
    assert 'BODY_FORCE= NO' in cfg
    assert 'INC_VELOCITY_INIT= ( 1.0, 0.0, 0.0 )' in cfg
    assert 'RESTART_SOL= NO' in cfg


@pytest.mark.parametrize('grids', [['8','8'], ['16','8'], ['7'], ['10']])
def test_invalid_grid_sequence_rejected_before_solver(tmp_path, grids):
    with pytest.raises(SystemExit) as caught:
        runner.main(['--su2','missing','--pvpython','missing','--output',str(tmp_path/'output'),
                     '--grids',*grids])
    assert caught.value.code == 2
    assert not (tmp_path/'output').exists()
