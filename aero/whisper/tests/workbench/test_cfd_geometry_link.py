"""Manual geometry linking and portable retention, without desktop windows."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from whisper.workbench.cfd_geometry_link import link_step


class Variable:
    def __init__(self, value=''):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


@pytest.fixture
def workspace(tmp_path):
    source = tmp_path / 'Raven CFD.step'
    source.write_bytes(b'ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\nENDSEC;\nEND-ISO-10303-21;')
    old_mesh = tmp_path / 'saved.su2'
    old_mesh.write_bytes(b'previous mesh remains on disk')
    drafts = SimpleNamespace(path=old_mesh, settings={'body_size_mm': '4'},
        result={'old': True}, sha256='old', saved_path=old_mesh,
        owner=object(), work=object())
    mesh = dict(source=Variable('previous.step'), body_size_mm=Variable('4'))
    run = dict(mesh=Variable(str(old_mesh)), MACH_NUMBER=Variable('0.8'))
    frame = SimpleNamespace(process=None, latest_result=drafts.result,
        refresh_buttons=Mock(), message=Variable(), source=mesh['source'])
    host = SimpleNamespace(session_busy=False, _session_loading_allowed=lambda: True,
        dimension=Variable('3D'), _refresh_tabs=Mock(), mesh3d_frame=frame,
        _mesh3d_variables=mesh, _run3d_variables=run,
        _run3d_config_path='previous.cfg', _mesh3d_last_result=drafts.result,
        _skyfall_geometry_binding='old-helix-revision', _mesh_drafts={'3d': drafts},
        status=Variable(), notebook=SimpleNamespace(select=Mock()), mesh_tab=object(),
        home_frame=SimpleNamespace(show_step=Mock()))
    return host, source, old_mesh


@pytest.mark.parametrize('same_path', [False, True])
def test_link_clears_active_mesh_but_retains_settings_and_files(workspace, same_path):
    host, source, old_mesh = workspace
    if same_path:
        host._mesh3d_variables['source'].set(str(source))
    owner = host._mesh_drafts['3d'].owner
    assert link_step(host, source)
    assert host._mesh3d_variables['source'].get() == str(source.resolve())
    assert host._mesh3d_variables['body_size_mm'].get() == '4'
    assert host._run3d_variables['MACH_NUMBER'].get() == '0.8'
    assert host._run3d_variables['mesh'].get() == ''
    assert host._run3d_config_path is host._mesh3d_last_result is None
    assert host._skyfall_geometry_binding is None
    assert host._mesh_drafts['3d'].path is host.mesh3d_frame.latest_result is None
    assert host._mesh_drafts['3d'].owner is owner
    assert old_mesh.read_bytes() == b'previous mesh remains on disk'
    host._refresh_tabs.assert_not_called()
    host.mesh3d_frame.refresh_buttons.assert_called_once()
    host.notebook.select.assert_called_once_with(host.home_frame)
    host.home_frame.show_step.assert_called_once_with(source.resolve())


def test_link_from_2d_opens_3d_form(workspace):
    host, source, _ = workspace
    host.dimension.set('2D')
    assert link_step(host, source)
    assert host.dimension.get() == '3D'
    host._refresh_tabs.assert_called_once()


@pytest.mark.parametrize('failure', ['missing', 'extension', 'pointer', 'header', 'saving', 'meshing', 'solving'])
def test_refused_link_preserves_current_setup(workspace, failure):
    host, source, old_mesh = workspace
    if failure == 'missing':
        source = source.with_name('missing.step')
    elif failure == 'extension':
        source = old_mesh
    elif failure == 'pointer':
        source.write_bytes(b'version https://git-lfs.github.com/spec/v1\n')
    elif failure == 'header':
        source.write_bytes(b'Not a STEP file')
    elif failure == 'saving':
        host.session_busy = True
    elif failure == 'meshing':
        host.mesh3d_frame.process = object()
    elif failure == 'solving':
        host._session_loading_allowed = lambda: False
    if failure == 'solving':
        assert not link_step(host, source)
    else:
        with pytest.raises((ValueError, OSError)):
            link_step(host, source)
    assert host._mesh3d_variables['source'].get() == 'previous.step'
    assert host._run3d_variables['mesh'].get() == str(old_mesh)
    assert host._mesh_drafts['3d'].path == old_mesh
    host.notebook.select.assert_not_called()


@pytest.mark.parametrize('entry', ['home', 'mesh'])
@pytest.mark.parametrize('cancel', [False, True])
def test_both_pickers_use_manual_link(workspace, monkeypatch, entry, cancel):
    from whisper.workbench import workflow_ui, cfd_mesh3d_ui
    host, source, old_mesh = workspace
    monkeypatch.setattr(workflow_ui.filedialog, 'askopenfilename',
                        lambda **kw: '' if cancel else str(source))
    if entry == 'home':
        panel = SimpleNamespace(host=host, message=Variable())
        panel.handoff = lambda path: workflow_ui.AirframeHome.handoff(panel, path)
        workflow_ui.AirframeHome.choose_step(panel)
    else:
        panel = SimpleNamespace(host=host, embedding=None, _error=Mock())
        cfd_mesh3d_ui.Mesh3dFrame.choose_source(panel)
        panel._error.assert_not_called()
    assert host._mesh3d_variables['source'].get() == ('previous.step' if cancel else str(source))
    assert host._run3d_variables['mesh'].get() == (str(old_mesh) if cancel else '')


def test_linked_step_survives_portable_save_when_original_changes(workspace, tmp_path):
    from whisper.workbench.cfd_session import (FORMAT, MESH3D_DEFAULTS,
        write_session, read_session, prepare_inputs)
    host, source, _ = workspace
    assert link_step(host, source)
    original = source.read_bytes()
    # Exercise the native session serializer used inside the shared document.
    payload = dict(format=FORMAT, version=1, assets={}, state=dict(
        mesh={'airfoil_file': ''}, run={'run_mesh_path': '', 'run_config_path': ''},
        mesh3d=dict(MESH3D_DEFAULTS, source=host._mesh3d_variables['source'].get()),
        run3d={'mesh': ''}, run3d_case='', plot={'path': ''}))
    session = tmp_path / 'saved.whisper-cfd'
    assert write_session(session, payload) == []
    source.write_bytes(b'new export at the same path')
    restored, missing = prepare_inputs(session, read_session(session))
    selected = Path(restored['state']['mesh3d']['source'])
    assert not missing and selected != source
    assert selected.read_bytes() == original
    assert source.read_bytes() == b'new export at the same path'
