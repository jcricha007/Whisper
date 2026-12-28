"""Manufactured evidence exercises orchestration, never physical CFD validity."""
import json
import os
import shutil
import threading
from pathlib import Path

import pytest
from typer.testing import CliRunner

from whisper import wedge
from whisper.cli import app
from whisper.execution import ProcessOutcome
from whisper.models import ExecutionStatus
from whisper.qualification.capture import digest, seal
from whisper.qualification.workspace import create_workspace, import_workspace_artifact, workspace_status
from whisper.wedge_desktop import WedgeSession
from test_wedge import field, history


@pytest.fixture
def wedge_case(tmp_path, monkeypatch):
    mesh = tmp_path/'fixture.cgns'
    mesh.write_bytes(b'fixture, not CGNS'.ljust(180224, b' '))
    monkeypatch.setattr(wedge, 'MESH_SHA256', digest(mesh))
    package = tmp_path/'package'
    wedge.prepare_wedge(mesh, package)
    executable = tmp_path/'SU2_CFD'
    executable.write_bytes(b'manufactured executable identity')

    def execute(*, command, working_directory, stdout_path, stderr_path, **kwargs):
        stdout_path.write_text('SU2 v8.5.0\nsoftware fixture\n')
        stderr_path.write_text('')
        if '--help' not in command:
            field(working_directory/'restart_flow.csv')
            history(working_directory/'history.csv')
        return ProcessOutcome(ExecutionStatus.COMPLETED, 0, .1, False)

    monkeypatch.setattr(wedge, 'run_process', execute)
    return mesh, package, executable


def reseal(root, kind='supersonic-wedge-run'):
    (root/'receipt.json').unlink()
    seal(root, kind)


def test_session_cli_workspace_relocation_and_replay(tmp_path, wedge_case, monkeypatch):
    _, package, executable = wedge_case
    session = WedgeSession()
    prepared = session.open_package(package)
    runner = CliRunner()
    cli = runner.invoke(app, ['wedge','inspect',str(package)])
    assert cli.exit_code == 0 and json.loads(cli.output) == prepared
    result = session.run(executable, tmp_path/'run', threads=1, timeout_seconds=30)
    assert result['status'] == 'passed' and result['execution']['threads'] == 1
    assert result['execution']['timeout_seconds'] == 30
    assert result['report'] == wedge.replay_wedge(tmp_path/'run')
    root = tmp_path/'workspace'
    create_workspace(root)
    import_workspace_artifact(root, package, 'prepared')
    state = import_workspace_artifact(root, tmp_path/'run', 'solution')
    assert state['items'][1]['summary'] == result
    # Replay must not consult the original source or invoke an installed solver.
    shutil.rmtree(package);shutil.rmtree(tmp_path/'run');executable.unlink()
    monkeypatch.setattr(wedge,'run_process',lambda **kw:pytest.fail('offline inspection launched a process'))
    root.rename(tmp_path/'moved')
    assert workspace_status(tmp_path/'moved') == state
    copied = tmp_path/'moved/imports/solution/attempt-001/artifact'
    assert WedgeSession().open_run(copied) == result
    assert wedge.replay_wedge(copied) == result['report']
    cli = runner.invoke(app, ['wedge','inspect',str(copied)])
    assert cli.exit_code == 0 and json.loads(cli.output) == result


def test_wrong_kind_or_invalid_open_preserves_selection(tmp_path, wedge_case):
    _, package, executable = wedge_case
    session = WedgeSession();session.open_package(package)
    session.run(executable,tmp_path/'run')
    selected = session.package_path,session.run_path
    for method, path in [(session.open_package,tmp_path/'run'),(session.open_run,package),
                         (session.open_package,tmp_path/'missing')]:
        with pytest.raises((ValueError,OSError)):method(path)
        assert (session.package_path,session.run_path) == selected


def test_numerical_failure_retained_and_cli_nonzero(tmp_path, wedge_case):
    _, package, executable = wedge_case
    root = tmp_path/'run';wedge.run_wedge(package,executable,root)
    history(root/'history.csv',final=-2)
    (root/'report.json').write_text(json.dumps(wedge.assess_native(root)))
    reseal(root)
    result = wedge.inspect_wedge(root)
    assert result['integrity'] == 'passed' and result['status'] == 'failed'
    assert result['report']['checks']['numerical_convergence'] is False
    assert wedge.replay_wedge(root) == result['report']
    cli = CliRunner().invoke(app,['wedge','inspect',str(root)])
    assert cli.exit_code == 3 and json.loads(cli.output) == result
    create_workspace(tmp_path/'workspace')
    state = import_workspace_artifact(tmp_path/'workspace',root,'failed-criteria')
    assert state['status'] == 'ready'  # import succeeded; scientific checks did not
    assert state['items'][0]['summary']['report']['status'] == 'failed'


@pytest.mark.parametrize('outcome',[
    ProcessOutcome(ExecutionStatus.CANCELLED,-9,.1,False),
    ProcessOutcome(ExecutionStatus.TIMED_OUT,-9,.1,True),
    ProcessOutcome(ExecutionStatus.FAILED,7,.1,False)])
def test_incomplete_execution_is_inspectable_but_not_a_comparison(tmp_path,wedge_case,monkeypatch,outcome):
    _,package,executable = wedge_case
    normal = wedge.run_process
    cancel = threading.Event()
    def execute(**kw):
        if '--help' in kw['command']:return normal(**kw)
        assert kw['cancel'] is cancel
        kw['stdout_path'].write_text('retained partial solver output')
        kw['stderr_path'].write_text('')
        return outcome
    monkeypatch.setattr(wedge,'run_process',execute)
    session = WedgeSession();session.open_package(package)
    result = session.run(executable,tmp_path/'run',cancel=cancel)
    assert result['execution']['status'] == outcome.status.value
    assert result['status'] == 'blocked' and result['physical_validation'] == 'not_assessed'
    with pytest.raises(ValueError,match='Incomplete'):wedge.replay_wedge(tmp_path/'run')
    assert CliRunner().invoke(app,['wedge','inspect',str(tmp_path/'run')]).exit_code == 2
    create_workspace(tmp_path/'workspace')
    state = import_workspace_artifact(tmp_path/'workspace',tmp_path/'run','incomplete')
    assert state['items'][0]['summary'] == result
    assert (tmp_path/'workspace/imports/incomplete/attempt-001/artifact/solver.stdout').read_text() == 'retained partial solver output'


def test_completed_but_unmeasurable_fields_remain_blocked(tmp_path,wedge_case):
    _,package,executable = wedge_case
    root = tmp_path/'run';wedge.run_wedge(package,executable,root)
    field(root/'restart_flow.csv',uniform=True)
    with pytest.raises(ValueError) as error:wedge.assess_native(root)
    (root/'report.json').write_text(json.dumps({'status':'blocked','reason':str(error.value),'physical_validation':'not_assessed'}))
    reseal(root)
    assert wedge.inspect_wedge(root)['status'] == 'blocked'
    with pytest.raises(ValueError):wedge.replay_wedge(root)


@pytest.mark.parametrize('mutation',['report','record','inputs','version'])
def test_resealed_inconsistent_evidence_rejected(tmp_path,wedge_case,mutation):
    _,package,executable = wedge_case
    root = tmp_path/'run';wedge.run_wedge(package,executable,root)
    if mutation == 'report':
        report = json.loads((root/'report.json').read_text());report['measured']['pressure_ratio'] = 42
        (root/'report.json').write_text(json.dumps(report))
    elif mutation == 'record':
        record = json.loads((root/'execution.json').read_text());record['timed_out'] = True
        (root/'execution.json').write_text(json.dumps(record))
    elif mutation == 'inputs':
        (root/'wedge.cfg').write_text('different input')
    else:
        (root/'version.stdout').write_text('SU2 v8.5.0 substituted')
    reseal(root)
    with pytest.raises(ValueError):wedge.inspect_wedge(root)
    create_workspace(tmp_path/'workspace')
    result = import_workspace_artifact(tmp_path/'workspace',root,'corrupt')
    assert result['status'] == 'failed' and result['items'][0]['summary'] is None


def test_source_changed_after_selection_rechecked_and_old_result_not_returned(tmp_path,wedge_case):
    _,package,executable = wedge_case
    session = WedgeSession();session.open_package(package)
    (package/'wedge.cfg').write_text('changed')
    with pytest.raises(ValueError):session.run(executable,tmp_path/'output')
    assert not (tmp_path/'output').exists() and session.run_path is None


def test_preflight_failure_preserves_selected_run_and_output(tmp_path,wedge_case):
    _,package,executable = wedge_case
    session = WedgeSession();session.open_package(package)
    result = session.run(executable,tmp_path/'run')
    with pytest.raises(ValueError,match='Requested output'):
        session.run(executable,tmp_path/'run',threads=3)
    assert session.inspect_run() == result


def test_rerun_cannot_modify_parent_sealed_capture(tmp_path,wedge_case):
    mesh,package,executable = wedge_case
    session = WedgeSession();session.open_package(package)
    result = session.run(executable,tmp_path/'run')
    with pytest.raises(ValueError,match='inside an existing sealed capture'):
        session.run(executable,tmp_path/'run/retry')
    with pytest.raises(ValueError,match='inside an existing sealed capture'):
        wedge.prepare_wedge(mesh,tmp_path/'run/another-package')
    assert session.inspect_run() == result
    assert not (tmp_path/'run/retry').exists()


def test_partial_version_failure_is_not_imported_as_a_sealed_run(tmp_path,wedge_case,monkeypatch):
    _,package,executable = wedge_case
    def fail(**kw):
        kw['stdout_path'].write_text('different version');kw['stderr_path'].write_text('retained')
        return ProcessOutcome(ExecutionStatus.FAILED,1,.1,False)
    monkeypatch.setattr(wedge,'run_process',fail)
    session = WedgeSession();session.open_package(package)
    with pytest.raises(ValueError,match='partial files are retained'):
        session.run(executable,tmp_path/'partial')
    assert (tmp_path/'partial/version.stderr').read_text() == 'retained'
    assert session.run_path is None
    with pytest.raises(OSError):wedge.inspect_wedge(tmp_path/'partial')


@pytest.fixture
def desktop():
    import gc
    import tkinter as tk
    from types import SimpleNamespace
    from whisper.workbench.qualification_ui import QualificationFrame
    try:root = tk.Tk()
    except tk.TclError as exc:pytest.skip('Desktop display is required: '+str(exc))
    root.geometry('1000x800')
    frame = QualificationFrame(root, SimpleNamespace());frame.pack(fill='both',expand=True)
    try:yield root,frame
    finally:
        frame.destroy()
        if getattr(frame,'worker',None) is not None:frame.worker.join(5)
        root.destroy()
        del frame,root
        gc.collect()


def pump(root,frame,timeout=8):
    import time
    end = time.monotonic()+timeout
    while frame.running and time.monotonic() < end:
        root.update();time.sleep(.01)
    assert not frame.running


def test_desktop_prepare_run_reopen_and_clear_failure(tmp_path,wedge_case,desktop,monkeypatch):
    mesh,_,executable = wedge_case
    root,frame = desktop
    outputs = iter([str(tmp_path/'ui-package'),str(tmp_path/'ui-run')])
    monkeypatch.setattr('tkinter.filedialog.asksaveasfilename',lambda **kw:next(outputs))
    monkeypatch.setattr('tkinter.filedialog.askopenfilename',lambda **kw:str(mesh))
    frame.prepare_wedge();pump(root,frame)
    assert 'No solver run performed' in frame.message.get()
    frame.wedge_executable.set(str(executable))
    frame.wedge_threads.set('1');frame.wedge_timeout.set('30')
    frame.run_wedge();pump(root,frame)
    result = json.loads(frame.details.get('1.0','end'))
    assert result == wedge.inspect_wedge(tmp_path/'ui-run')
    assert 'Analytical checks: passed' in frame.message.get()
    assert result['execution']['threads'] == 1
    monkeypatch.setattr('tkinter.filedialog.askdirectory',lambda **kw:str(tmp_path/'ui-run'))
    frame.open_wedge_run();pump(root,frame)
    assert str(tmp_path/'ui-run') in frame.wedge_label.get()
    # Failed Open clears displayed results but retains the last valid selection.
    monkeypatch.setattr('tkinter.filedialog.askdirectory',lambda **kw:str(tmp_path/'missing'))
    frame.open_wedge_run();pump(root,frame)
    assert frame.wedge_session.run_path == tmp_path/'ui-run'
    assert 'Stopped:' in frame.message.get()
    assert '"measured"' not in frame.details.get('1.0','end')
    frame.inspect_wedge_run();pump(root,frame)
    assert json.loads(frame.details.get('1.0','end')) == result


def test_desktop_run_requires_selection_and_valid_budget_before_output(tmp_path,wedge_case,desktop,monkeypatch):
    _,package,executable = wedge_case
    _,frame = desktop
    def unexpected(**kw):pytest.fail('preflight opened output dialog')
    monkeypatch.setattr('tkinter.filedialog.asksaveasfilename',unexpected)
    frame.run_wedge();assert 'package first' in frame.message.get()
    frame.wedge_session.open_package(package)
    frame.run_wedge();assert 'executable first' in frame.message.get()
    frame.wedge_executable.set(str(executable))
    for invalid in ('nan','inf','901','0','-1','junk'):
        frame.wedge_timeout.set(invalid);frame.run_wedge()
        assert 'at most 900' in frame.message.get() and not frame.running


def test_desktop_duplicate_run_and_stop_share_owned_cancel(tmp_path,wedge_case,desktop,monkeypatch):
    _,package,executable = wedge_case
    root,frame = desktop
    frame.wedge_session.open_package(package);frame.wedge_executable.set(str(executable))
    outputs=[]
    monkeypatch.setattr('tkinter.filedialog.asksaveasfilename',lambda **kw:outputs.append(1) or str(tmp_path/'run'))
    normal = wedge.run_process
    entered = threading.Event()
    def execute(**kw):
        if '--help' in kw['command']:return normal(**kw)
        entered.set();assert kw['cancel'].wait(5)
        kw['stdout_path'].write_text('partial');kw['stderr_path'].write_text('')
        return ProcessOutcome(ExecutionStatus.CANCELLED,-9,.1,False)
    monkeypatch.setattr(wedge,'run_process',execute)
    frame.run_wedge();assert entered.wait(3)
    frame.run_wedge();frame.prepare_wedge();frame.select_wedge_solver()
    assert outputs == [1]
    frame.stop_active();pump(root,frame)
    assert 'Execution: cancelled' in frame.message.get()
    assert 'Analytical checks: blocked' in frame.message.get()
    assert (tmp_path/'run/receipt.json').is_file()


def test_native_desktop_wedge_opt_in(tmp_path,desktop,monkeypatch):
    executable=os.environ.get('WHISPER_WEDGE_SU2_EXECUTABLE')
    mesh=os.environ.get('WHISPER_WEDGE_MESH')
    if not executable or not mesh:pytest.skip('Explicit installed SU2 8.5.0 and pinned wedge mesh required')
    root,frame = desktop
    outputs=iter([str(tmp_path/'package'),str(tmp_path/'native-run')])
    monkeypatch.setattr('tkinter.filedialog.asksaveasfilename',lambda **kw:next(outputs))
    monkeypatch.setattr('tkinter.filedialog.askopenfilename',lambda **kw:mesh)
    frame.prepare_wedge();pump(root,frame)
    frame.wedge_executable.set(executable);frame.run_wedge();pump(root,frame,timeout=120)
    result=json.loads(frame.details.get('1.0','end'))
    assert result['status']=='passed' and result['physical_validation']=='not_assessed'
    assert result['report']==wedge.replay_wedge(tmp_path/'native-run')
    create_workspace(tmp_path/'workspace')
    state=import_workspace_artifact(tmp_path/'workspace',tmp_path/'native-run','native-wedge')
    shutil.rmtree(tmp_path/'package');shutil.rmtree(tmp_path/'native-run')
    (tmp_path/'workspace').rename(tmp_path/'relocated')
    assert workspace_status(tmp_path/'relocated')==state
