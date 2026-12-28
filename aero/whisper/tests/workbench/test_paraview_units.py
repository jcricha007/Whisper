from whisper.workbench.paraview_units import field_units
from whisper.workbench.paraview_view_state import validate_state, save_state, load_state
import pytest


def test_units_require_explicit_dimensional_si_case(tmp_path):
    path = tmp_path / 'surface_flow.vtk'
    assert field_units(path, 'Mach') == 'dimensionless'
    assert field_units(path, 'Pressure') == 'units unspecified'
    config = tmp_path / 'case.cfg'
    config.write_text('SOLVER= EULER\nSYSTEM_MEASUREMENTS= SI\nREF_DIMENSIONALIZATION= DIMENSIONAL\n')
    assert field_units(path, 'Pressure') == 'Pa'
    assert field_units(path, 'Velocity') == 'm/s'
    assert field_units(path, 'Density') == 'kg/m^3'
    assert field_units(path, 'Temperature') == 'K'
    assert field_units(path, 'Unfamiliar_Array') == 'units unspecified'
    config.write_text(config.read_text().replace('= SI', '= US'))
    assert field_units(path, 'Pressure') == 'units unspecified'
    config.write_text(config.read_text().replace('= US', '= SI').replace('= DIMENSIONAL', '= FREESTREAM_VEL_EQ_ONE'))
    assert field_units(path, 'Pressure') == 'units unspecified'


def test_pan_presets_remain_backward_compatible(tmp_path):
    assert validate_state({'schema_version': 1})['pan'] == [0, 0]
    state = validate_state({'schema_version': 1, 'pan': [.2, -.3]})
    path = tmp_path / 'view.json'
    save_state(path, state)
    assert load_state(path) == state


@pytest.mark.parametrize('pan', [[float('nan'), 0], [0, float('inf')], [11, 0], [True, 0], [0], '0,0'])
def test_invalid_pan_is_rejected(pan):
    with pytest.raises(ValueError):
        validate_state({'schema_version': 1, 'pan': pan})
