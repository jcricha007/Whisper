from pathlib import Path
import subprocess
import sys
import threading
import time
import pytest

from whisper.workbench.cfd_layer_generate import (LayerMeshSettings, _quality,
    _configure_mesh_dictionary, _mesh_parameters, _run, _surface, generate_layer_mesh)


@pytest.mark.parametrize('changes', [dict(count=0), dict(count=2.5), dict(first_layer_m=float('nan')),
    dict(first_layer_m=0), dict(expansion=3), dict(surface_level=7), dict(unit='auto')])
def test_settings_fail_before_running(changes):
    with pytest.raises(ValueError):
        LayerMeshSettings(**changes).validate()


def test_existing_destination_not_replaced(tmp_path):
    source = tmp_path / 'body.stl'; source.write_text('solid body\nendsolid body')
    output = tmp_path / 'existing'; output.mkdir()
    keep = output / 'keep'; keep.write_text('original')
    with pytest.raises(ValueError, match='never replaced'):
        generate_layer_mesh(source, output)
    assert keep.read_text() == 'original'


def test_full_check_failure_overrides_positive_quality_numbers():
    value = _quality('cells: 164176\nNumber of regions: 1\nMin volume = 0.0001.\n'
        'Mesh non-orthogonality Max: 30\nMax skewness = 0.5\nFailed 1 mesh checks.\n')
    assert not value['mesh_ok']
    assert value['min_volume_m3'] > 0


@pytest.mark.skipif(not sys.platform.startswith('linux'),
                    reason='Native OpenCFD process-group cancellation is Linux-only')
def test_cancellation_terminates_owned_process_and_retains_log(tmp_path):
    cancel = threading.Event()
    timer = threading.Timer(.15, cancel.set); timer.start()
    started = time.monotonic()
    try:
        with pytest.raises(InterruptedError):
            _run([sys.executable, '-u', '-c', 'import time; print("started"); time.sleep(60)'],
                 tmp_path / 'stage.log', cancel, time.monotonic() + 10)
    finally:
        timer.cancel()
    assert time.monotonic() - started < 5
    assert 'started' in (tmp_path / 'stage.log').read_text()


def test_stl_units_and_closed_surface_checks(tmp_path):
    trimesh = pytest.importorskip('trimesh')
    source = tmp_path / 'body.stl'
    trimesh.creation.box(extents=(1000, 1000, 1000)).export(source)
    result = _surface(source, tmp_path / 'model.stl', LayerMeshSettings(unit='mm'))
    assert result['bbox_m'] == [[-.5, -.5, -.5], [.5, .5, .5]]
    open_mesh = trimesh.creation.box(); open_mesh.update_faces(list(range(10)))
    open_mesh.export(source)
    with pytest.raises(ValueError, match='closed'):
        _surface(source, tmp_path / 'bad.stl', LayerMeshSettings())


def test_uniform_grid_is_geometry_derived_and_disables_surface_refinement():
    model = {'bbox_m': [[-.5, -.5, -.5], [.5, .5, .5]], 'frontal_area_m2': 1}
    params = _mesh_parameters(model, LayerMeshSettings(refinement='uniform'))
    assert [params['n' + axis] for axis in 'xyz'] == ['140', '60', '60']
    assert params['surfMin'] == params['surfMax'] == params['featLevel'] == '0'
    scaled = {'bbox_m': [[-1, -1, -1], [1, 1, 1]], 'frontal_area_m2': 4}
    second = _mesh_parameters(scaled, LayerMeshSettings(refinement='uniform'))
    assert second['base_cell'] == 2 * params['base_cell']
    assert second['nx'] == params['nx']


def test_uniform_background_cell_budget_fails_before_blockmesh():
    model = {'bbox_m': [[-.5, -.5, -.5], [.5, .5, .5]], 'frontal_area_m2': 1}
    with pytest.raises(ValueError, match='2,000,000'):
        _mesh_parameters(model, LayerMeshSettings(refinement='uniform', uniform_cells_per_body_length=40))
    params = _mesh_parameters(model, LayerMeshSettings(refinement='uniform', uniform_cells_per_body_length=40,
        max_cells=40_000_000))
    assert params['background_cells'] == 32_256_000
    assert params['maxGlobalCells'] == '40000000'


@pytest.mark.parametrize('budget', [0, -1, 1.5, float('inf'), True, 2**31])
def test_background_budget_is_an_explicit_positive_integer(budget):
    with pytest.raises(ValueError, match='budget'):
        LayerMeshSettings(max_cells=budget).validate()


def test_requested_layer_count_is_not_silently_clamped_by_vendor_defaults():
    model = {'bbox_m': [[-.5, -.5, -.5], [.5, .5, .5]], 'frontal_area_m2': 1}
    params = _mesh_parameters(model, LayerMeshSettings(count=20))
    assert 'nSurfaceLayers 20;' in params['layerEntries']


def test_native_dictionary_honors_raised_budget_and_uniform_mode(tmp_path):
    from whisper.slipstream import backend
    model = {'bbox_m': [[-.5, -.5, -.5], [.5, .5, .5]], 'frontal_area_m2': 1}
    settings = LayerMeshSettings(refinement='uniform', max_cells=40_000_000)
    case = tmp_path / 'case'
    backend('foamcase').generate_case(case, _mesh_parameters(model, settings))
    _configure_mesh_dictionary(case, settings)
    text = (case / 'system/snappyHexMeshDict').read_text()
    assert 'maxLocalCells 40000000;' in text
    assert 'maxGlobalCells  40000000;' in text
    assert 'levels ((1E15 0));' in text
    assert 'nSurfaceLayers 3;' in text
