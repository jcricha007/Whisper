"""Real Git checkout tests for byte-identified bundled examples."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from whisper.adapters.neuralfoil import SectionRequest, screen_section
from whisper.geometry import qualify_geometry
from whisper.validation import load_case, sha256_file


SOURCE = Path(__file__).resolve().parents[1]
PREFIX = Path('aero/whisper')
PINNED = ['examples/geometry/unit_tetrahedron.stl',
          'examples/section_screening/naca0012.dat']
INPUTS = PINNED + ['examples/minimal_case.json',
                   'examples/section_screening/request.json']


def git(root: Path, *args: str) -> None:
    executable = shutil.which('git')
    if executable is None:
        pytest.skip('Git is required for the Windows checkout integration test.')
    env = dict(os.environ, GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=os.devnull)
    for key in ['GIT_DIR', 'GIT_WORK_TREE', 'GIT_INDEX_FILE', 'GIT_COMMON_DIR']:
        env.pop(key, None)
    subprocess.run([executable, '-C', str(root), *args], env=env,
                   check=True, capture_output=True, text=True, timeout=15)


def repository(tmp_path: Path, *, attributes: bool) -> Path:
    root = tmp_path / 'checkout'
    root.mkdir()
    git(root, 'init', '--quiet')
    git(root, 'config', 'core.autocrlf', 'true')
    git(root, 'config', 'core.eol', 'crlf')
    for name in INPUTS + (['.gitattributes'] if attributes else []):
        destination = root / PREFIX / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((SOURCE / name).read_bytes())
    git(root, 'add', '--', PREFIX.as_posix())
    git(root, '-c', 'user.name=Whisper test', '-c', 'user.email=whisper-test@example.invalid',
        'commit', '--quiet', '--no-gpg-sign', '--no-verify', '-m', 'Checkout fixture')
    for name in INPUTS + (['.gitattributes'] if attributes else []):
        (root / PREFIX / name).unlink()
    git(root, 'checkout-index', '--all', '--force')
    return root


def assert_requests_match(root: Path) -> None:
    whisper = root / PREFIX
    case_path = whisper / 'examples/minimal_case.json'
    assert qualify_geometry(load_case(case_path), case_path).passed
    request = SectionRequest.model_validate_json(
        (whisper / 'examples/section_screening/request.json').read_text())
    assert sha256_file(whisper / PINNED[1]) == request.airfoil_sha256
    for name in PINNED:
        assert b'\r\n' not in (whisper / name).read_bytes()


def test_windows_style_fresh_git_checkout_preserves_pinned_example_bytes(tmp_path):
    assert_requests_match(repository(tmp_path, attributes=True))


def test_windows_checkout_preserves_entire_slipstream_snapshot(tmp_path):
    import json
    from whisper.slipstream import VENDOR,verify_vendor
    receipt=verify_vendor()
    root=tmp_path/'component-checkout';root.mkdir()
    git(root,'init','--quiet');git(root,'config','core.autocrlf','true')
    target=root/PREFIX/'src/whisper/_vendor/slipstream'
    for name in receipt['files']:
        path=target/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes((VENDOR/name).read_bytes())
    (root/PREFIX/'.gitattributes').write_bytes((SOURCE/'.gitattributes').read_bytes())
    git(root,'add','--',PREFIX.as_posix())
    for name in receipt['files']:(target/name).unlink()
    git(root,'checkout-index','--all','--force')
    assert all(sha256_file(target/name)==sha for name,sha in receipt['files'].items())


def refresh_clean_examples(root: Path) -> None:
    """Recreate only unchanged tracked examples; do not rely on Git rewriting them."""
    paths = [(PREFIX / name).as_posix() for name in PINNED]
    git(root, 'diff', '--quiet', '--', *paths)
    git(root, 'diff', '--cached', '--quiet', '--', *paths)
    for name in PINNED:
        (root / PREFIX / name).unlink()
    git(root, 'checkout-index', '--force', '--', *paths)


def test_existing_crlf_checkout_can_refresh_only_clean_pinned_examples(tmp_path):
    root = repository(tmp_path, attributes=False)
    assert all(b'\r\n' in (root / PREFIX / name).read_bytes() for name in PINNED)
    assert not qualify_geometry(load_case(root / PREFIX / 'examples/minimal_case.json'),
                                root / PREFIX / 'examples/minimal_case.json').passed
    attributes = root / PREFIX / '.gitattributes'
    attributes.write_bytes((SOURCE / '.gitattributes').read_bytes())
    git(root, 'add', '--', (PREFIX / '.gitattributes').as_posix())
    unrelated = root / PREFIX / 'examples/minimal_case.json'
    before = unrelated.read_bytes()
    refresh_clean_examples(root)
    assert unrelated.read_bytes() == before
    assert_requests_match(root)


@pytest.mark.parametrize('staged', [False, True])
def test_example_refresh_preserves_local_content_edits(tmp_path, staged):
    root = repository(tmp_path, attributes=True)
    edited = root / PREFIX / PINNED[1]
    edited.write_bytes(edited.read_bytes() + b'\nuser geometry edit\n')
    if staged:
        git(root, 'add', '--', (PREFIX / PINNED[1]).as_posix())
    before = {name: (root / PREFIX / name).read_bytes() for name in INPUTS}
    with pytest.raises(subprocess.CalledProcessError):
        refresh_clean_examples(root)
    assert {name: (root / PREFIX / name).read_bytes() for name in INPUTS} == before


def test_runtime_identity_checks_still_reject_changed_newline_bytes(tmp_path):
    root = repository(tmp_path, attributes=True)
    for name in PINNED:
        path = root / PREFIX / name
        path.write_bytes(path.read_bytes().replace(b'\n', b'\r\n'))
    case_path = root / PREFIX / 'examples/minimal_case.json'
    assert not qualify_geometry(load_case(case_path), case_path).passed
    request = SectionRequest.model_validate_json(
        (root / PREFIX / 'examples/section_screening/request.json').read_text())
    output = tmp_path / 'must-not-start'
    with pytest.raises(ValueError, match='SHA-256'):
        screen_section(root / PREFIX / PINNED[1], request, output)
    assert not output.exists()
