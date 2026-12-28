import importlib.util
import json
from pathlib import Path
import sys

import pytest

path = Path(__file__).parents[1] / 'scripts/Run-WHISPER-DesktopAcceptance.py'
spec = importlib.util.spec_from_file_location('desktop_acceptance_runner', path)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


@pytest.mark.parametrize('contents,passed', [
    ('<testsuites><testsuite><testcase/></testsuite></testsuites>', True),
    ('<testsuite><testcase><skipped/></testcase></testsuite>', False),
    ('<testsuite><testcase><failure/></testcase></testsuite>', False),
    ('<testsuite><testcase><error/></testcase></testsuite>', False),
    ('<testsuite/>', False),
    ('<testsuite errors="1"><testcase/></testsuite>', False),
])
def test_junit_never_accepts_skips_empty_or_failures(tmp_path, contents, passed):
    path = tmp_path/'results.xml'
    path.write_text(contents)
    assert runner.junit_status(path)['passed'] == passed


def test_failed_stage_keeps_log_and_exit_code(tmp_path):
    import os
    report = runner.run_stage('failure', [sys.executable, '-c', 'print("failure diagnostic"); raise SystemExit(7)'],
                              cwd=tmp_path, output=tmp_path, environment=dict(os.environ), timeout=5)
    assert not report['passed'] and report['returncode'] == 7
    assert 'failure diagnostic' in (tmp_path/'failure.log').read_text()


def test_invalid_checkout_still_writes_failure_evidence(tmp_path, monkeypatch):
    def fail(*args):
        raise ValueError('wrong commit')
    monkeypatch.setattr(runner, 'validate_checkout', fail)
    output = tmp_path/'evidence'
    code = runner.main(['--checkout', str(tmp_path), '--expected-head', 'abc',
                        '--pvpython', sys.executable, '--output', str(output)])
    assert code == 1
    report = json.loads((output/'acceptance.json').read_text())
    assert not report['passed'] and report['error'] == 'wrong commit'


def test_executable_identity_changes_when_file_changes(tmp_path):
    exe = tmp_path/'executable'
    exe.write_bytes(b'first')
    first = runner.identity(exe)
    exe.write_bytes(b'second')
    assert runner.identity(exe)['sha256'] != first['sha256']


def test_missing_saved_result_is_reported_before_launch(tmp_path, monkeypatch):
    monkeypatch.delenv('WHISPER_TEST_RESULT', raising=False)
    monkeypatch.setattr(runner, 'validate_checkout', lambda *args: 'abc')
    monkeypatch.setattr(runner, 'run_stage', lambda *a, **kw: pytest.fail('unexpected stage'))
    output = tmp_path/'report'
    code = runner.main(['--checkout', str(tmp_path), '--expected-head', 'abc',
                        '--pvpython', sys.executable, '--output', str(output)])
    report = json.loads((output/'acceptance.json').read_text())
    assert code == 1 and not report['passed'] and '--result' in report['error']
    assert report['stages'] == []


@pytest.mark.parametrize('from_env,mutate', [(True, False), (False, False), (False, True)])
def test_viewer_input_is_explicit_and_stable(tmp_path, monkeypatch, from_env, mutate):
    monkeypatch.setattr(runner, 'validate_checkout', lambda *args: 'abc')
    volume = tmp_path/'flow data.vtu'
    volume.write_bytes(b'original')
    expected = runner.identity(volume)
    output = tmp_path/'report'
    monkeypatch.setenv('WHISPER_TEST_RESULT', str(volume if from_env else tmp_path/'old.vtu'))
    monkeypatch.setenv('WHISPER_TEST_RESULT_FIELD', 'Velocity' if from_env else 'Old')

    def stage(name, arguments, *, environment, **kwargs):
        if name == 'desktop':
            assert environment['WHISPER_TEST_RESULT'] == str(volume.resolve())
            assert environment['WHISPER_TEST_RESULT_FIELD'] == 'Velocity'
            (output/'desktop.xml').write_text('<testsuite><testcase/></testsuite>')
            if mutate:
                volume.write_bytes(b'changed')
        return {'name': name, 'passed': True}

    monkeypatch.setattr(runner, 'run_stage', stage)
    args = ['--checkout', str(tmp_path), '--expected-head', 'abc',
            '--pvpython', sys.executable, '--output', str(output)]
    if not from_env:
        args.extend(['--result', str(volume), '--result-field', 'Velocity'])
    assert runner.main(args) == int(mutate)
    report = json.loads((output/'acceptance.json').read_text())
    assert report['viewer_input'] == expected and report['viewer_field'] == 'Velocity'
    assert report['passed'] is (not mutate)
    assert report['stages'][-1]['passed'] is (not mutate)
