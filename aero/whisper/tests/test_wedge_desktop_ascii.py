"""Desktop routing tests use manufactured data unless explicitly opted in."""
import json
import os
import sys
import threading

import pytest

from whisper import wedge
from whisper.wedge_desktop import WedgeSession
from test_wedge_workspace import wedge_case, desktop, pump
from test_wedge_ascii import ascii_case


def test_session_ascii_run_reopens_and_replays(tmp_path, ascii_case):
    _, package, executable = ascii_case
    session = WedgeSession()
    session.open_package(package)
    result = session.run(executable, tmp_path/'run', mesh_format='SU2')
    assert result['execution']['mesh_format'] == 'SU2'
    assert result['report'] == wedge.replay_wedge(tmp_path/'run')
    assert WedgeSession().open_run(tmp_path/'run') == result


def test_desktop_explicit_format_and_offline_reopen(tmp_path, ascii_case, desktop, monkeypatch):
    _, package, executable = ascii_case
    root, frame = desktop
    assert frame.wedge_mesh_format.get() == 'CGNS'
    frame.wedge_session.open_package(package)
    frame.wedge_executable.set(str(executable))
    frame.wedge_mesh_format.set('SU2')
    monkeypatch.setattr('tkinter.filedialog.asksaveasfilename', lambda **kw: str(tmp_path/'run'))
    frame.run_wedge()
    pump(root, frame)
    result = json.loads(frame.details.get('1.0','end'))
    assert result['execution']['mesh_format'] == 'SU2'
    assert result['report'] == wedge.replay_wedge(tmp_path/'run')
    # A new-run selection does not override the recorded format of a sealed run.
    frame.wedge_mesh_format.set('CGNS')
    monkeypatch.setitem(sys.modules, 'vtk', None)
    monkeypatch.setattr(wedge, 'run_process', lambda **kw: pytest.fail('offline solver call'))
    monkeypatch.setattr('tkinter.filedialog.askdirectory', lambda **kw: str(tmp_path/'run'))
    frame.open_wedge_run()
    pump(root, frame)
    assert json.loads(frame.details.get('1.0','end')) == result


def test_desktop_invalid_format_before_output(tmp_path, wedge_case, desktop, monkeypatch):
    _, package, executable = wedge_case
    _, frame = desktop
    frame.wedge_session.open_package(package)
    frame.wedge_executable.set(str(executable))
    frame.wedge_mesh_format.set('auto')
    monkeypatch.setattr('tkinter.filedialog.asksaveasfilename', lambda **kw: pytest.fail('invalid format opened chooser'))
    frame.run_wedge()
    assert 'Select CGNS or SU2' in frame.message.get()
    assert not frame.running


def test_desktop_missing_vtk_does_not_fall_back(tmp_path, wedge_case, desktop, monkeypatch):
    _, package, executable = wedge_case
    root, frame = desktop
    frame.wedge_session.open_package(package)
    frame.wedge_executable.set(str(executable))
    frame.wedge_mesh_format.set('SU2')
    monkeypatch.setitem(sys.modules, 'vtk', None)
    monkeypatch.setattr('tkinter.filedialog.asksaveasfilename', lambda **kw: str(tmp_path/'run'))
    monkeypatch.setattr(wedge, 'run_process', lambda **kw: pytest.fail('fallback solver call'))
    frame.run_wedge()
    pump(root, frame)
    assert 'VTK' in frame.message.get() and 'Stopped:' in frame.message.get()
    assert not (tmp_path/'run').exists()
    assert frame.wedge_session.run_path is None


def test_desktop_cancelled_chooser_preserves_format(tmp_path, wedge_case, desktop, monkeypatch):
    _, package, executable = wedge_case
    _, frame = desktop
    frame.wedge_session.open_package(package)
    frame.wedge_executable.set(str(executable))
    frame.wedge_mesh_format.set('SU2')
    monkeypatch.setattr('tkinter.filedialog.asksaveasfilename', lambda **kw: '')
    frame.run_wedge()
    assert not frame.running and frame.wedge_mesh_format.get() == 'SU2'
    assert frame.wedge_session.package_path == package


def test_desktop_format_is_snapshotted_before_worker(tmp_path, wedge_case, desktop, monkeypatch):
    _, package, executable = wedge_case
    root, frame = desktop
    frame.wedge_session.open_package(package)
    frame.wedge_executable.set(str(executable))
    frame.wedge_mesh_format.set('SU2')
    entered, release = threading.Event(), threading.Event()
    formats = []
    def run(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        formats.append(kwargs['mesh_format'])
        raise ValueError('bounded routing fixture finished')
    monkeypatch.setattr(frame.wedge_session, 'run', run)
    outputs = []
    monkeypatch.setattr('tkinter.filedialog.asksaveasfilename', lambda **kw: outputs.append(1) or str(tmp_path/'run'))
    try:
        frame.run_wedge()
        assert entered.wait(3)
        frame.wedge_mesh_format.set('CGNS')
        frame.run_wedge()
    finally:
        release.set()
    pump(root, frame)
    assert formats == ['SU2'] and outputs == [1]


def test_native_desktop_ascii_opt_in(tmp_path, desktop, monkeypatch):
    mesh = os.environ.get('WHISPER_ASCII_WEDGE_MESH')
    executable = os.environ.get('WHISPER_ASCII_WEDGE_EXECUTABLE')
    if not mesh or not executable:
        pytest.skip('Explicit native ASCII wedge executable and pinned mesh required')
    root, frame = desktop
    outputs = iter([str(tmp_path/'package'), str(tmp_path/'run')])
    monkeypatch.setattr('tkinter.filedialog.askopenfilename', lambda **kw: mesh)
    monkeypatch.setattr('tkinter.filedialog.asksaveasfilename', lambda **kw: next(outputs))
    frame.prepare_wedge()
    pump(root, frame)
    frame.wedge_mesh_format.set('SU2')
    frame.wedge_executable.set(executable)
    frame.run_wedge()
    pump(root, frame, timeout=120)
    result = json.loads(frame.details.get('1.0','end'))
    assert result['status'] == 'passed'
    assert result['execution']['mesh_format'] == 'SU2'
    assert result['physical_validation'] == 'not_assessed'
    assert result['report'] == wedge.replay_wedge(tmp_path/'run')
