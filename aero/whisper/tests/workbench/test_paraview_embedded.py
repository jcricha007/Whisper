import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from whisper.workbench import paraview_embedded as embedded


def test_explicit_installation_wins_over_path(tmp_path, monkeypatch):
    executable = tmp_path / 'ParaView with spaces' / 'bin' / 'pvpython.exe'
    executable.parent.mkdir(parents=True)
    executable.touch()
    monkeypatch.setattr(embedded.shutil, 'which', lambda _: '/another/pvpython')
    assert embedded.find_pvpython(str(executable.with_name('paraview.exe'))) == str(executable)
    assert embedded.find_pvpython(str(executable)) == str(executable)


def test_invalid_explicit_installation_does_not_silently_fall_back(tmp_path, monkeypatch):
    monkeypatch.setattr(embedded.shutil, 'which', lambda _: '/another/pvpython')
    with pytest.raises(ValueError, match='no pvpython'):
        embedded.find_pvpython(str(tmp_path / 'paraview.exe'))


def test_path_discovery(monkeypatch):
    monkeypatch.setattr(embedded.shutil, 'which', lambda name: '/bin/pvpython' if name == 'pvpython' else None)
    assert embedded.find_pvpython() == '/bin/pvpython'


@pytest.fixture
def renderer(tmp_path, monkeypatch):
    script = tmp_path / 'fake_renderer.py'
    script.write_text('''import json, sys
print('unrelated library diagnostic', flush=True)
for line in sys.stdin:
    request = json.loads(line)
    print('WHISPER_FRAME ' + json.dumps(request), flush=True)
''')
    popen = subprocess.Popen
    commands = []
    def start(command, **kwargs):
        commands.append(command)
        return popen([sys.executable, '-u', str(script)], **kwargs)
    monkeypatch.setattr(embedded.subprocess, 'Popen', start)
    instance = embedded.ParaViewRenderer('/installation with spaces/pvpython')
    yield instance, commands
    instance.close()
    instance.process.wait(timeout=10)
    deadline = time.monotonic() + 10
    while instance.directory.exists() and time.monotonic() < deadline:
        time.sleep(.01)
    assert not instance.directory.exists()


def test_requests_are_json_and_renderer_is_reused(renderer, tmp_path):
    instance, commands = renderer
    path = tmp_path / "a unicode café and space.vtu"
    path.touch()
    first = instance.submit(path, field=['CELLS', 'Pressure'], mode='Slice X')
    reply = instance.events.get(timeout=10)
    assert reply['id'] == first
    assert reply['path'] == str(path.resolve())
    assert reply['field'] == ['CELLS', 'Pressure']
    second = instance.submit(path, field=['POINTS', 'Pressure'])
    assert instance.events.get(timeout=10)['id'] == second == first + 1
    assert len(commands) == 1
    assert commands[0][0] == '/installation with spaces/pvpython'


def test_non_dataset_and_missing_file_rejected(renderer, tmp_path):
    instance, _ = renderer
    path = tmp_path / 'history.csv'
    path.touch()
    for selected in (path, tmp_path / 'missing.vtu'):
        with pytest.raises(ValueError, match='existing CFD field dataset'):
            instance.submit(selected)


def test_stop_is_idempotent_and_rejects_requests(renderer, tmp_path):
    instance, _ = renderer
    path = tmp_path / 'flow.vtu'
    path.touch()
    instance.close()
    instance.close()
    with pytest.raises(ValueError, match='no longer running'):
        instance.submit(path)


def test_spawn_failure_removes_temporary_directory(tmp_path, monkeypatch):
    directory = tmp_path / 'scratch'
    directory.mkdir()
    monkeypatch.setattr(embedded.tempfile, 'mkdtemp', lambda **_: str(directory))
    def fail(*args, **kwargs):
        raise OSError('cannot start')
    monkeypatch.setattr(embedded.subprocess, 'Popen', fail)
    with pytest.raises(OSError, match='cannot start'):
        embedded.ParaViewRenderer('missing')
    assert not directory.exists()


@pytest.mark.skipif(not os.environ.get('WHISPER_TEST_PVPYTHON'), reason='Set WHISPER_TEST_PVPYTHON to test native ParaView')
def test_native_pipeline_and_associations(tmp_path):
    """Real readers/filters; screenshot rendering is separately opt-in for a display host."""
    worker = Path(embedded.__file__).with_name('paraview_worker.py')
    script = tmp_path / 'native_check.py'
    data = tmp_path / 'flow.vtu'
    script.write_text(f'''import runpy
from paraview import simple as pv
wave = pv.Wavelet(WholeExtent=[-2,2,-2,2,-2,2])
points = pv.Calculator(Input=wave, ResultArrayName='Pressure', Function='RTData')
vectors = pv.Calculator(Input=points, ResultArrayName='Velocity', Function='iHat')
cells = pv.PointDatatoCellData(Input=vectors, PassPointData=1)
volume = pv.Tetrahedralize(Input=cells)
pv.SaveData({str(data)!r}, proxy=volume)
if not {bool(os.environ.get('WHISPER_TEST_PV_RENDER'))!r}:
    def check(filename, view, **kwargs):
        assert pv.GetActiveSource().GetDataInformation().GetNumberOfPoints() > 0
        if filename.endswith('6.png'):
            lut = pv.GetColorTransferFunction('Pressure')
            assert lut.RGBPoints[0] == 10 and lut.RGBPoints[-4] == 300
    pv.SaveScreenshot = check
runpy.run_path({str(worker)!r}, run_name='__main__')
''')
    requests = [dict(id=1, path=str(data)),
                dict(id=2, path=str(data), field=['POINTS', 'Pressure'], mode='Slice X'),
                dict(id=3, path=str(data), field=['CELLS', 'Pressure'], mode='Mesh edges'),
                dict(id=4, path=str(data), field=['CELLS', 'missing']),
                dict(id=5, path=str(data), field=['CELLS', 'Pressure'], mode='Slice Z'),
                dict(id=6, path=str(data), field=['POINTS', 'Pressure'], mode='Clip Y', color_range=[10, 300]),
                dict(id=7, path=str(data), field=['POINTS','Pressure'], probe=[0,0,0]),
                dict(id=8, path=str(data), field=['POINTS','Velocity'], mode='Streamlines', seed=[0,0,0], radius=.1, length=2),
                dict(id=9, path=str(data), field=['POINTS','Pressure'], size=[1680, 570]),
                dict(id=10, path=str(data), size=[0, 600])]
    result = subprocess.run([os.environ['WHISPER_TEST_PVPYTHON'], '--force-offscreen-rendering', str(script), str(tmp_path)],
                            input=''.join(json.dumps(r)+'\n' for r in requests), capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stderr[-4000:]
    replies = [json.loads(line.removeprefix('WHISPER_FRAME ')) for line in result.stdout.splitlines() if line.startswith('WHISPER_FRAME ')]
    assert len(replies) == 10
    assert replies[6]['probe']['valid']
    assert 'Pressure' in replies[6]['probe']['values']
    assert replies[5]['color_range'] == [10,300]
    for reply in (replies[0], replies[1], replies[2], replies[4], replies[5], replies[6], replies[7]):
        assert 'error' not in reply, reply
        fields = {(f['association'], f['name']) for f in reply['fields']}
        assert {('POINTS', 'Pressure'), ('CELLS', 'Pressure')} <= fields
        if os.environ.get('WHISPER_TEST_PV_RENDER'):
            assert Path(reply['image']).read_bytes().startswith(b'\x89PNG')
    assert 'unavailable' in replies[3]['error']
    assert 'error' not in replies[8], replies[8]
    assert 'Render size' in replies[9]['error']
    if os.environ.get('WHISPER_TEST_PV_RENDER'):
        import struct
        png = Path(replies[8]['image']).read_bytes()
        assert struct.unpack('>II', png[16:24]) == (1680, 570)


def test_ui_timeout_closes_renderer_without_blocking_tk():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from whisper.workbench.paraview_embedded_ui import ParaViewFrame
    panel = SimpleNamespace(timer='timer', renderer=SimpleNamespace(events=embedded.queue.Queue()),
                            started=time.monotonic()-121, stop=Mock(), message=Mock(), after=Mock())
    ParaViewFrame._poll(panel)
    panel.stop.assert_called_once()
    assert 'timed out' in panel.message.set.call_args.args[0]
    panel.after.assert_not_called()


def test_ui_discards_reply_for_a_different_request():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from whisper.workbench.paraview_embedded_ui import ParaViewFrame
    events = embedded.queue.Queue()
    events.put({'id': 3})
    panel = SimpleNamespace(timer=None, renderer=SimpleNamespace(events=events), pending=4,
                            _poll=Mock(), after=Mock(return_value='next'))
    ParaViewFrame._poll(panel)
    assert panel.timer == 'next'
    assert panel.pending == 4


def test_ui_renderer_error_stops_and_reports():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from whisper.workbench.paraview_embedded_ui import ParaViewFrame
    events = embedded.queue.Queue()
    events.put({'error': 'No OpenGL context'})
    panel = SimpleNamespace(timer=None, renderer=SimpleNamespace(events=events), stop=Mock(), message=Mock())
    ParaViewFrame._poll(panel)
    panel.stop.assert_called_once()
    panel.message.set.assert_called_once_with('No OpenGL context')


def test_renderer_protocol_rejects_non_object_and_handles_diagnostic_encoding(tmp_path, monkeypatch):
    script = tmp_path / 'diagnostic.py'
    script.write_text("import sys\nsys.stdout.buffer.write(b'non UTF8 diagnostic \\xff\\nWHISPER_FRAME []\\n')\nsys.stdout.buffer.flush()\n")
    popen = subprocess.Popen
    monkeypatch.setattr(embedded.subprocess, 'Popen', lambda command, **kwargs: popen([sys.executable, str(script)], **kwargs))
    renderer = embedded.ParaViewRenderer('pvpython')
    try:
        assert 'Invalid response' in renderer.events.get(timeout=10)['error']
    finally:
        renderer.close()
        renderer.process.wait(timeout=10)
