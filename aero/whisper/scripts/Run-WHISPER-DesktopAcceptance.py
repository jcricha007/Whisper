"""Fail-closed desktop/native acceptance runner; execute with WHISPER's Python.

This runner never installs software or changes the checkout. It requires an
explicit reviewed commit and writes fresh, per-stage evidence. A passing test
process with skipped tests is not an accepted desktop/native run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import xml.etree.ElementTree as ET


REQUIRED_TESTS = [
    'tests/workbench/test_paraview_embedded.py',
    'tests/workbench/test_paraview_desktop.py',
    'tests/qualification/test_basic_benchmarks.py',
]


def junit_status(path):
    root = ET.parse(path).getroot()
    cases = list(root.iter('testcase'))
    if not cases:
        return {'passed': False, 'tests': 0, 'reason': 'No test cases recorded'}
    skipped = sum(case.find('skipped') is not None for case in cases)
    failed = sum(case.find('failure') is not None or case.find('error') is not None for case in cases)
    suite_errors = sum(int(node.get('errors', '0')) for node in root.iter('testsuite'))
    return {'passed': not (skipped or failed or suite_errors), 'tests': len(cases),
            'skipped': skipped, 'failed': failed, 'suite_errors': suite_errors}


def identity(path):
    path = Path(path).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError(f'Expected a regular file: {path}')
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return {'path': str(path), 'sha256': digest.hexdigest()}


def validate_checkout(checkout, expected_head):
    actual = subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != expected_head:
        raise ValueError(f'Checkout HEAD {actual} differs from expected {expected_head}')
    dirty = subprocess.check_output(['git', '-C', str(checkout), 'status', '--porcelain', '--untracked-files=no'], text=True)
    if dirty.strip():
        raise ValueError('Tracked checkout files are modified; use a clean reviewed checkout')
    for test in REQUIRED_TESTS:
        if not (checkout / 'aero/whisper' / test).is_file():
            raise ValueError(f'Required test missing: {test}; include the viewer and acceptance changes')
    return actual


def run_stage(name, arguments, *, cwd, output, environment, timeout):
    log_path = output / f'{name}.log'
    start = time.monotonic()
    timed_out = False
    with log_path.open('w', encoding='utf-8') as log:
        process = subprocess.Popen(arguments, cwd=cwd, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=os.name != 'nt',
                                   creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == 'nt' else 0)
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            if os.name == 'nt':
                subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], stdout=log, stderr=log, timeout=30)
            else:
                import signal
                os.killpg(process.pid, signal.SIGKILL)
            code = process.wait(timeout=30)
    return {'name': name, 'command': arguments, 'returncode': code, 'timed_out': timed_out,
            'seconds': time.monotonic()-start, 'log': log_path.name, 'passed': code == 0 and not timed_out}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkout', type=Path, required=True)
    parser.add_argument('--expected-head', required=True)
    parser.add_argument('--pvpython', type=Path, required=True)
    parser.add_argument('--result', type=Path, default=os.environ.get('WHISPER_TEST_RESULT') or None,
                        help='Saved solver volume for the embedded viewer (or WHISPER_TEST_RESULT)')
    parser.add_argument('--result-field', default=os.environ.get('WHISPER_TEST_RESULT_FIELD', 'Pressure'),
                        help='Point field to render from the saved volume (default: Pressure)')
    parser.add_argument('--su2', type=Path, help='Also require real Gmsh/SU2 startup checks')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--timeout', type=int, default=1800)
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error('Timeout must be positive')
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    report = {'schema_version': 1, 'platform': platform.platform(), 'stages': [], 'passed': False,
              'native_solver_requested': args.su2 is not None, 'numerical_validation': 'not_established',
              'physical_validation': 'not_established'}
    try:
        report['checkout_head'] = validate_checkout(args.checkout, args.expected_head)
        report['python'] = identity(sys.executable)
        report['pvpython'] = identity(args.pvpython)
        if not args.result:
            raise ValueError('Supply --result or WHISPER_TEST_RESULT with a saved solver volume for the desktop test.')
        if not args.result_field.strip():
            raise ValueError('Choose a nonempty point field with --result-field.')
        report['viewer_input'] = identity(args.result)
        report['viewer_field'] = args.result_field
        if args.su2:
            report['su2'] = identity(args.su2)
        environment = dict(os.environ, WHISPER_TEST_PVPYTHON=report['pvpython']['path'],
                           WHISPER_TEST_RESULT=report['viewer_input']['path'],
                           WHISPER_TEST_RESULT_FIELD=report['viewer_field'],
                           WHISPER_TEST_PV_RENDER='1', WHISPER_TEST_PV_DESKTOP='1')
        if args.su2:
            environment['WHISPER_NATIVE_SU2'] = report['su2']['path']
        cwd = args.checkout.resolve() / 'aero/whisper'
        preflight = 'import tkinter as tk; root=tk.Tk(); root.update(); root.destroy(); import pytest'
        if args.su2:
            preflight += '; import gmsh; gmsh.initialize(); gmsh.finalize()'
        stage = run_stage('preflight', [sys.executable, '-c', preflight], cwd=cwd, output=args.output,
                          environment=environment, timeout=60)
        report['stages'].append(stage)
        if not stage['passed']:
            raise ValueError('Required desktop/runtime preflight failed; see preflight.log')
        suites = [('desktop', REQUIRED_TESTS)]
        if args.su2:
            suites.append(('native_3d', ['tests/test_native_3d_acceptance.py']))
        for name, tests in suites:
            junit = args.output / f'{name}.xml'
            command = [sys.executable, '-m', 'pytest', *tests, '-v', f'--junitxml={junit}']
            if os.name == 'nt':
                # Leave native Tcl/Gmsh handles on the stage log during Python output capture.
                command.append('--capture=sys')
            stage = run_stage(name, command, cwd=cwd, output=args.output, environment=environment, timeout=args.timeout)
            report['stages'].append(stage)
            if junit.is_file():
                stage['junit'] = junit_status(junit)
                stage['passed'] = stage['passed'] and stage['junit']['passed']
            else:
                stage['passed'] = False
                stage['error'] = 'JUnit evidence missing'
            if not stage['passed']:
                raise ValueError(f'{name} failed or skipped required checks; see {name}.log and {name}.xml')
            if name == 'desktop' and identity(args.result) != report['viewer_input']:
                stage['passed'] = False
                raise ValueError('Saved solver volume changed during desktop acceptance.')
        report['passed'] = True
    except Exception as exc:
        report['error'] = str(exc)
    finally:
        (args.output / 'acceptance.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps({'passed': report['passed'], 'report': str(args.output / 'acceptance.json')}))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
