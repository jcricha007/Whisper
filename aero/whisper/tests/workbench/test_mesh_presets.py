from dataclasses import asdict

import pytest

from test_cfd_study_setup import root, ui
from whisper.workbench.mesh_presets import NAMES, presets, matching_preset


@pytest.mark.parametrize('dimension', [2, 3])
def test_all_presets_are_valid_and_progressively_finer(dimension):
    if dimension == 3:
        from whisper.workbench.cfd_mesh3d import Mesh3dSettings as Settings, validate_settings
        from whisper.mesh_capsule import validate_mesh_request
        key = 'body_size_mm'
    else:
        from whisper.workbench.cfd_mesh import MeshSettings as Settings, validate_settings
        key = 'airfoil_size_fraction'
    previous = float('inf')
    for name, values in presets(dimension).items():
        settings = Settings(**values)
        validate_settings(settings)
        assert values[key] < previous
        previous = values[key]
        assert matching_preset(asdict(settings), dimension) == name
        if dimension == 3:
            validate_mesh_request(dict(protocol=1, operation='mesh3d', job_id='a'*32,
                source_sha256='b'*64, settings=asdict(settings)), 'b'*64)


def test_standalone_presets_edit_save_restore(ui, tmp_path):
    from whisper.workbench.cfd_session import (
        capture_session, read_session, restore_session, validate_session, write_session,
    )

    # The fixture constructs the widget directly. Mirror the desktop launcher's
    # switch to the 3D workbench before editing its mesh settings.
    ui.dimension.set("3D")
    ui._refresh_tabs()
    assert ui.dimension.get() == "3D"
    frame = ui.mesh3d_frame
    frame.source.set("")
    frame.settings["wall_marker"].set("my_aircraft")
    frame.preset_bar.selection.set(NAMES[2])
    frame.preset_bar.apply()
    assert frame.collect_settings().body_size_mm == 10
    assert frame.settings["wall_marker"].get() == "my_aircraft"
    frame.settings["body_size_mm"].set("12.3456789")
    assert frame.preset_bar.selection.get() == "Custom"
    assert frame.process is None
    path = tmp_path / "preset.whisper-cfd"
    assert write_session(path, capture_session(ui)) == []
    frame.settings["body_size_mm"].set("90")
    restore_session(ui, validate_session(ui, read_session(path)))
    assert ui.mesh3d_frame.settings["body_size_mm"].get() == "12.3456789"
    assert ui.mesh3d_frame.preset_bar.selection.get() == "Custom"
    ui.dimension.set("2D")
    ui._refresh_tabs()
    ui.mesh_preset_bar.selection.set(NAMES[0])
    ui.mesh_preset_bar.apply()
    assert ui.values["airfoil_size_fraction"].get() == "0.01"
    ui.values["airfoil_size_fraction"].set("0.0123456789")
    assert ui.mesh_preset_bar.selection.get() == "Custom"
