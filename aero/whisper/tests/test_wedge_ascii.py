"""Fake-run format/replay tests are not CFD validation."""
import hashlib
import json
import os
import shutil
import sys
import pytest
from typer.testing import CliRunner
from whisper import wedge, wedge_ascii
from whisper.cli import app
from test_wedge_workspace import wedge_case, reseal

@pytest.fixture
def ascii_case(wedge_case, monkeypatch):
    data = b'fake ASCII orchestration fixture\n'
    monkeypatch.setattr(wedge_ascii, 'transcribe_pinned_wedge', lambda _: data)
    monkeypatch.setattr(wedge_ascii, 'ASCII_BYTES', len(data))
    monkeypatch.setattr(wedge_ascii, 'ASCII_SHA256', hashlib.sha256(data).hexdigest())
    return wedge_case

def test_ascii_cli_relocation_offline(tmp_path, ascii_case, monkeypatch):
    _, package, exe = ascii_case
    out = tmp_path/'run'
    result = CliRunner().invoke(app, ['wedge','run',str(package),'--executable',str(exe),'--output',str(out),'--mesh-format','SU2'])
    assert result.exit_code == 0, result.output
    record = json.loads((out/'execution.json').read_text())
    assert record['schema_version'] == '1.1' and record['mesh_format'] == 'SU2'
    assert (out/'inputs/wedge.cfg').read_text() == wedge.config_text()
    assert (out/'wedge.cfg').read_text() == wedge._runtime_config('SU2')
    report = wedge.replay_wedge(out)
    shutil.rmtree(package)
    moved = tmp_path/'moved'; out.rename(moved)
    monkeypatch.setitem(sys.modules, 'vtk', None)
    monkeypatch.setattr(wedge, 'run_process', lambda **_: pytest.fail('offline solver call'))
    assert wedge.replay_wedge(moved) == report

@pytest.mark.parametrize('mutation',['mesh','config','original','format','schema','missing'])
def test_resealed_ascii_substitution_rejected(tmp_path, ascii_case, mutation):
    _, package, exe = ascii_case
    out = tmp_path/'run'; wedge.run_wedge(package,exe,out,mesh_format='SU2')
    if mutation == 'mesh': (out/wedge_ascii.ASCII_FILENAME).write_bytes(b'altered')
    elif mutation == 'config': (out/'wedge.cfg').write_text(wedge.config_text())
    elif mutation == 'original': (out/'mesh_wedge_inv.cgns').write_bytes(b'altered')
    elif mutation == 'missing': (out/wedge_ascii.ASCII_FILENAME).unlink()
    else:
        record = json.loads((out/'execution.json').read_text())
        record['mesh_format' if mutation == 'format' else 'schema_version'] = 'CGNS' if mutation == 'format' else '1.0'
        (out/'execution.json').write_text(json.dumps(record))
    reseal(out)
    with pytest.raises((ValueError,OSError)): wedge.inspect_wedge(out)

def test_legacy_record_unchanged(tmp_path,wedge_case):
    _,package,exe = wedge_case
    out=tmp_path/'run'; wedge.run_wedge(package,exe,out)
    record=json.loads((out/'execution.json').read_text())
    assert record['schema_version']=='1.0' and 'mesh_format' not in record
    assert wedge.replay_wedge(out)['status']=='passed'

def test_invalid_format_before_output(tmp_path):
    with pytest.raises(ValueError,match='format'): wedge.run_wedge(tmp_path,tmp_path,tmp_path/'out',mesh_format='auto')
    assert not (tmp_path/'out').exists()

def test_missing_vtk_before_output(tmp_path,wedge_case,monkeypatch):
    _,package,exe=wedge_case
    monkeypatch.setitem(sys.modules,'vtk',None)
    with pytest.raises(ValueError,match='VTK'): wedge.run_wedge(package,exe,tmp_path/'out',mesh_format='SU2')
    assert not (tmp_path/'out').exists()

def test_unpinned_source(tmp_path):
    mesh=tmp_path/'bad.cgns';mesh.write_bytes(b'bad')
    with pytest.raises(ValueError,match='pinned'): wedge_ascii.transcribe_pinned_wedge(mesh)

def test_native_transcription_opt_in():
    mesh=os.environ.get('WHISPER_ASCII_WEDGE_MESH')
    if not mesh: pytest.skip('Pinned CGNS mesh opt-in required')
    data=wedge_ascii.transcribe_pinned_wedge(mesh)
    assert len(data)==wedge_ascii.ASCII_BYTES and b'\r' not in data
    assert hashlib.sha256(data).hexdigest()==wedge_ascii.ASCII_SHA256

def test_native_ascii_run_opt_in(tmp_path):
    mesh=os.environ.get('WHISPER_ASCII_WEDGE_MESH');exe=os.environ.get('WHISPER_ASCII_WEDGE_EXECUTABLE')
    if not mesh or not exe: pytest.skip('Native ASCII wedge opt-in required')
    package=tmp_path/'package';out=tmp_path/'run'
    wedge.prepare_wedge(mesh,package)
    result=wedge.run_wedge(package,exe,out,mesh_format='SU2')
    assert result['status']=='passed' and all(result['checks'].values())
    assert wedge.replay_wedge(out)==result

def test_startup_probe_uses_streamed_process_control(tmp_path, monkeypatch, capsys):
    import importlib.util
    from pathlib import Path
    from whisper.execution import ProcessOutcome
    from whisper.models import ExecutionStatus
    spec=importlib.util.spec_from_file_location('wedge_probe',Path(__file__).parents[1]/'scripts/diagnose-su2-wedge.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    exe=tmp_path/'solver';exe.write_bytes(b'fixture')
    out=tmp_path/'out';calls=[]
    def run(**kwargs):
        calls.append(kwargs)
        kwargs['stdout_path'].write_bytes(b'fixture stdout')
        kwargs['stderr_path'].write_bytes(b'')
        return ProcessOutcome(ExecutionStatus.TIMED_OUT,-9,20.1,True)
    monkeypatch.setattr(module,'run_process',run)
    monkeypatch.setattr(sys,'argv',['probe',str(exe),'--output',str(out)])
    module.main()
    report=json.loads(capsys.readouterr().out)
    assert len(calls)==3 and all(c['timeout_seconds']==20 for c in calls)
    assert all(c['command'][-2:]==['-t','1'] for c in calls)
    assert all(c['timed_out'] for c in report['cases'])
    assert report['executable_sha256_before']==report['executable_sha256_after']
    with pytest.raises(FileExistsError): module.main()
    assert len(calls)==3
