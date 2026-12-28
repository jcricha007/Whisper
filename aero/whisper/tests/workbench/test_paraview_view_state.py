import math
import pytest
from whisper.workbench.paraview_view_state import validate_state, load_state, save_state


def test_view_state_round_trip_preserves_field_association_camera_and_time(tmp_path):
    state = validate_state(dict(schema_version=1, field=['CELLS','Pressure'], mode='Clip Y',
                                slice=23, yaw=130, pitch=-30, zoom=2, color_range=[-10,100], time=2.5))
    path = tmp_path/'view.json'
    save_state(path, state)
    assert load_state(path) == state


@pytest.mark.parametrize('change', [{'schema_version':2}, {'mode':'ExecuteScript'}, {'zoom':0},
    {'pitch':90}, {'slice':101}, {'color_range':[1,1]}, {'color_range':[math.nan,2]},
    {'field':['FIELD','Pressure']}, {'field':['POINTS','']}, {'time':math.inf}])
def test_invalid_preset_rejected(change):
    with pytest.raises(ValueError):
        validate_state(dict(schema_version=1, **{k:v for k,v in change.items() if k!='schema_version'}) if 'schema_version' not in change else change)


def test_large_preset_rejected(tmp_path):
    path=tmp_path/'view.json'
    path.write_text(' '*65537)
    with pytest.raises(ValueError, match='64 KiB'):
        load_state(path)
