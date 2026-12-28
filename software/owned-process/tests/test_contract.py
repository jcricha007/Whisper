from pathlib import Path
import inspect
import pytest
import oxcart_owned_process as package
from oxcart_owned_process.log_capture import read_owned_log


def test_version_refusal(monkeypatch):
    package.require_compatible()
    monkeypatch.setattr(package, 'API_VERSION', True)
    with pytest.raises(RuntimeError): package.require_compatible()
    monkeypatch.setattr(package, 'API_VERSION', 1)
    monkeypatch.setattr(package, '__version__', '0.4.0')
    with pytest.raises(RuntimeError): package.require_compatible()


def test_capacity_version_refusal(monkeypatch):
    package.require_high_capacity()
    monkeypatch.setattr(package, '__version__', '0.2.0')
    package.require_mesh_compatible()
    with pytest.raises(RuntimeError): package.require_high_capacity()


def test_independent_imports_and_policy():
    from oxcart_owned_process.windows_job import WindowsJob
    from oxcart_owned_process.serial_su2 import OwnedSu2Process
    assert inspect.signature(WindowsJob).parameters['active_process_limit'].default == 2
    root=Path(package.__file__).parent
    for path in root.glob('*.py'):
        source=path.read_text()
        assert 'from skyfall' not in source and 'from whisper' not in source
    assert 'active_process_limit=1' in inspect.getsource(OwnedSu2Process)


def test_log_bounds(tmp_path):
    path = tmp_path / "stdout.log"
    path.write_bytes(b"hello")
    assert read_owned_log(path, 5) == b"hello"
    with pytest.raises(ValueError):
        read_owned_log(path, 4)


def test_log_rejects_multiple_links_before_open(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from oxcart_owned_process import log_capture

    metadata = SimpleNamespace(st_nlink=2, st_size=5)
    monkeypatch.setattr(log_capture, "_admit_local", lambda path, require_file: (path, metadata))
    with pytest.raises(ValueError, match="hardlinks"):
        read_owned_log(tmp_path / "stdout.log", 5)


def test_log_rejects_real_hardlink(tmp_path):
    path = tmp_path / "stdout.log"
    path.write_bytes(b"hello")
    link = tmp_path / "other.log"
    try:
        link.hardlink_to(path)
    except PermissionError as exc:
        if getattr(exc, "winerror", None) != 5:
            raise
        pytest.skip("Windows denied permission to create the hardlink fixture")
    with pytest.raises(ValueError):
        read_owned_log(path, 5)
