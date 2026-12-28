"""Exercise the real owner lifecycle with fake Windows primitives, no solver."""
import io
import time
from hashlib import sha256

import pytest
from oxcart_owned_process import serial_su2 as api


@pytest.fixture
def launch(tmp_path, monkeypatch):
    root = tmp_path / 'run'
    root.mkdir()
    executable = tmp_path / 'SU2_CFD.exe'
    executable.write_bytes(b'test image')
    trace = {}

    class Pin:
        def __init__(self, path): pass
        def close(self): trace['pin_closed'] = True

    class Job:
        def __init__(self, limits, active_process_limit):
            trace.update(limits=limits, process_limit=active_process_limit)
            self.handle = 1
        def verify_launcher(self, process): trace['verified'] = True
        def active_processes(self): return 0
        def terminate(self): trace['terminated'] = True
        def close(self): self.handle = None

    class Process:
        def __init__(self, arguments, **kwargs):
            trace.update(arguments=arguments, environment=kwargs['environment'])
            self.stdout = io.BytesIO(b'SU2 output\n')
            self.stderr = io.BytesIO()
            self.stdin = io.BytesIO()
            self.active = False
        def resume(self):
            trace['resumed'] = True
            self.active = trace.get('keep_running', False)
        def poll(self):
            if trace.get('terminated'): self.active = False
            return None if self.active else 0
        def wait(self, timeout): return self.poll()
        def close(self): trace['process_closed'] = True

    monkeypatch.setattr(api, '_windows_available', lambda: True)
    monkeypatch.setattr(api, '_RuntimePin', Pin)
    monkeypatch.setattr(api, '_WindowsJob', Job)
    monkeypatch.setattr(api, 'SuspendedProcess', Process)
    def start(**kwargs):
        return api.OwnedSu2Process(executable, sha256(executable.read_bytes()).hexdigest(),
                                   root, root/'stdout.log', root/'stderr.log', **kwargs)
    return start, trace


def finish(owner):
    assert owner._done.wait(5), owner.status
    owner.close()
    return owner.termination


@pytest.mark.parametrize('threads', [1, 2, 8, 256])
def test_thread_command_environment_and_cpu_budget(launch, monkeypatch, threads):
    start, trace = launch
    monkeypatch.setenv('OMP_NUM_THREADS', '99')
    monkeypatch.setenv('OMP_THREAD_LIMIT', '1')
    monkeypatch.setenv('OMP_NESTED', 'TRUE')
    facts = finish(start(threads=threads))
    assert facts['status'] == 'completed' and facts['cleanup_verified']
    assert trace['process_limit'] == 1
    assert trace['limits'].cpu_seconds == api.MAX_SECONDS * threads
    assert trace['arguments'][1:] == ['case.cfg'] + (['--threads', str(threads)] if threads > 1 else [])
    environment = trace['environment']
    assert environment['OMP_NUM_THREADS'] == environment['OMP_THREAD_LIMIT'] == str(threads)
    assert environment['OMP_DYNAMIC'] == 'FALSE'
    assert 'OMP_NESTED' not in environment
    assert environment['OPENBLAS_NUM_THREADS'] == environment['MKL_NUM_THREADS'] == '1'
    assert environment.get('OMP_DISPLAY_ENV') == ('VERBOSE' if threads > 1 else None)
    assert trace['verified'] and trace['process_closed'] and trace['pin_closed']


@pytest.mark.parametrize('threads', [True, False, 0, -1, 257, 2.0, '8', None])
def test_invalid_threads_never_create_process(launch, threads):
    start, trace = launch
    with pytest.raises(ValueError, match='OpenMP threads'): start(threads=threads)
    assert not trace


def test_probe_uses_selected_environment_with_fixed_command_and_cpu_budget(launch):
    start, trace = launch
    assert finish(start(probe=True, timeout_seconds=5, threads=4))['status'] == 'completed'
    assert trace['arguments'][1:] == ['--help']
    assert trace['environment']['OMP_NUM_THREADS'] == '4'
    assert trace['environment']['OMP_DISPLAY_ENV'] == 'VERBOSE'
    assert trace['limits'].cpu_seconds == 5


def test_explicit_cpu_budget_is_not_multiplied(launch):
    start, trace = launch
    finish(start(threads=8, limits=api.Su2ProcessLimits(cpu_seconds=42)))
    assert trace['limits'].cpu_seconds == 42


@pytest.mark.parametrize('action', ['cancel', 'timeout', 'guard'])
def test_openmp_cleanup_paths(launch, action):
    start, trace = launch
    trace['keep_running'] = True
    def guard(): raise ValueError('changed input')
    owner = start(threads=4, timeout_seconds=.1 if action == 'timeout' else 5,
                  pre_resume=guard if action == 'guard' else None)
    if action == 'cancel':
        deadline = time.monotonic() + 2
        while not trace.get('resumed') and time.monotonic() < deadline: time.sleep(.005)
        owner.cancel()
    facts = finish(owner)
    assert facts['status'] == {'cancel': 'cancelled', 'timeout': 'timed_out', 'guard': 'blocked'}[action]
    assert facts['cleanup_verified'] and trace['process_closed'] and trace['pin_closed']
    if action == 'guard': assert 'resumed' not in trace
    else: assert trace['terminated']


def test_openmp_package_contract(monkeypatch):
    import oxcart_owned_process as package
    package.require_openmp_compatible()
    monkeypatch.setattr(package, '__version__', '0.3.0')
    package.require_high_capacity()
    with pytest.raises(RuntimeError): package.require_openmp_compatible()
    monkeypatch.setattr(package, '__version__', '0.3.1')
    monkeypatch.setattr(package, 'OPENMP_API_VERSION', True)
    with pytest.raises(RuntimeError): package.require_openmp_compatible()
