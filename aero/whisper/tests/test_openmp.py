"""OpenMP launch selection and retained evidence, without native execution."""
import json
import pytest
from whisper.openmp import verify_openmp_environment
from whisper.owned_su2 import _runtime
from whisper.legacy_capsule import inspect_capsule
from whisper import legacy_owned_run as run
from test_legacy_owned_run import saved, execute, diagnostics


@pytest.mark.parametrize('threads', [1, 2, 4, 8, 256])
def test_runtime_diagnostic_parser(threads):
    verify_openmp_environment(diagnostics(threads), threads)


@pytest.mark.parametrize('raw', [b'', b'--threads 8', diagnostics(1),
    diagnostics(8).replace(b'FALSE', b'TRUE'),
    diagnostics(8).replace(b'OMP_THREAD_LIMIT', b'UNRELATED'),
    diagnostics(8).replace(b"OMP_NUM_THREADS = '8'", b"OMP_NUM_THREADS = '8,4'"),
    diagnostics(8) + diagnostics(2),
    diagnostics(8).replace(b"_OPENMP = '201511'", b"_OPENMP = '201511'\n_OPENMP = '201511'")])
def test_serial_missing_mismatched_or_ambiguous_diagnostics_refuse(raw):
    with pytest.raises(ValueError): verify_openmp_environment(raw, 8)


@pytest.mark.parametrize('threads', [2, 4, 8, 256])
def test_openmp_capsule_roundtrip_and_canonical_boundary(saved, tmp_path, threads):
    result = execute(saved, tmp_path, threads=threads)
    output = tmp_path/'capsule'
    runtime = json.loads((output/'runtime.json').read_bytes())
    assert runtime['mode'] == 'native-windows-openmp'
    assert runtime['environment']['OMP_NUM_THREADS'] == str(threads)
    assert runtime['environment']['OMP_THREAD_LIMIT'] == str(threads)
    assert saved[3].launches[0]['probe'] and saved[3].launches[0]['threads'] == threads
    assert saved[3].launches[1]['threads'] == threads
    assert inspect_capsule(output)['integrity'] == 'passed'
    assert run.retry_saved_capsule(output) == result
    assert saved[2] == [True, False]  # inspection/retry did not relaunch
    with pytest.raises(ValueError): _runtime(runtime)  # canonical serial profile unchanged
    with pytest.raises(ValueError): _runtime(runtime, threads=threads+1)


@pytest.mark.parametrize('threads', [True, False, 0, -1, 257, '8', 2.0, None])
def test_bad_threads_refuse_before_probe(saved, tmp_path, threads):
    with pytest.raises(ValueError): execute(saved, tmp_path, threads=threads)
    assert saved[2] == []
    assert not (tmp_path/'capsule').exists()


def test_old_package_refuses_before_probe(saved, tmp_path, monkeypatch):
    import oxcart_owned_process as package
    monkeypatch.setattr(package, '__version__', '0.3.0')
    with pytest.raises(RuntimeError, match='matching oxcart-owned-process 0.3.1'):
        execute(saved, tmp_path, threads=4)
    assert saved[2] == [] and not (tmp_path/'capsule').exists()


def test_help_without_threads_refuses_before_staging(saved, tmp_path, monkeypatch):
    class Owner(saved[3]):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.stdout = self.stdout.split(b'\n')[0]
    monkeypatch.setattr(run, 'owner_api', lambda: Owner)
    with pytest.raises(ValueError, match='does not advertise --threads'):
        execute(saved, tmp_path, threads=4)
    assert saved[2] == [True] and not (tmp_path/'capsule').exists()


def test_non_openmp_build_cannot_publish_success(saved, tmp_path, monkeypatch):
    class Owner(saved[3]):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.stderr = b''
            args[4].write_bytes(b'')
    monkeypatch.setattr(run, 'owner_api', lambda: Owner)
    with pytest.raises(ValueError, match='OpenMP runtime was not confirmed'):
        execute(saved, tmp_path, threads=4)
    output = tmp_path/'capsule'
    assert saved[2] == [True] and not output.exists()


def test_thread_count_tampering_invalidates_receipt(saved, tmp_path):
    execute(saved, tmp_path, threads=4)
    output = tmp_path/'capsule'
    runtime = json.loads((output/'runtime.json').read_bytes())
    runtime['environment']['OMP_NUM_THREADS'] = '8'
    (output/'runtime.json').write_text(json.dumps(runtime))
    with pytest.raises(ValueError): inspect_capsule(output)


def test_solve_missing_runtime_evidence_cannot_finalize(saved, tmp_path, monkeypatch):
    class Owner(saved[3]):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if not kwargs.get('probe'):
                self.stderr = b''
                args[4].write_bytes(b'')
    monkeypatch.setattr(run, 'owner_api', lambda: Owner)
    with pytest.raises(ValueError, match='OpenMP runtime was not confirmed'):
        execute(saved, tmp_path, threads=4)
    output = tmp_path/'capsule'
    assert (output/'terminal.json').exists() and not (output/'receipt.json').exists()
    assert inspect_capsule(output)['integrity'] != 'passed'
