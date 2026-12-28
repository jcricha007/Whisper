"""Pinned OXCART airframe preview and explicit full STEP intake."""
import hashlib
import json
from importlib.resources import files
from pathlib import Path


def sample_preview():
    return json.loads(files('whisper').joinpath('resources/vulcan-preview.json').read_text(encoding='utf-8'))


def sample_mesh_settings():
    """Explicit Vulcan geometry-resolution preset; not a wall-resolved RANS mesh."""
    from .workbench.cfd_mesh3d import Mesh3dSettings
    return Mesh3dSettings(body_size_mm=10., refine_narrow_features=True,
                          narrow_feature_size_mm=1., feature_transition_mm=50.,
                          algorithm_3d=10)


def find_sample_step(start=None):
    preview = sample_preview()
    for anchor in (Path(start or Path.cwd()).absolute(), Path(__file__).absolute().parent):
        for parent in (anchor, *anchor.parents):
            candidate = parent / preview['step_path']
            if candidate.is_file():
                return candidate
    return None


def validate_sample_step(path):
    path = Path(path).absolute()
    if path.is_symlink() or not path.is_file():
        raise ValueError('Select the full local Vulcan CFD STEP file.')
    preview = sample_preview()
    with path.open('rb') as stream:
        if stream.read(128).startswith(b'version https://git-lfs.github.com/spec/'):
            relative = Path(preview['step_path'])
            parts = len(relative.parts)
            checkout = (path.parents[parts - 1]
                        if path.parts[-parts:] == relative.parts else None)
            location = (" -C '" + str(checkout).replace("'", "''") + "'"
                        if checkout is not None else '')
            raise ValueError(
                'The Vulcan CAD download is missing; this file is a Git LFS pointer. '
                'Run this in PowerShell' + (':' if checkout is not None else ' from your OXCART checkout:')
                + '\ngit' + location + " lfs pull --include='" + preview['step_path']
                + "' --exclude= origin\nThen select the downloaded STEP again.")
        stream.seek(0)
        checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
    if path.stat().st_size != preview['step_bytes'] or checksum != preview['step_sha256']:
        raise ValueError('STEP identity differs from pinned Vulcan Rev 001. Use Mesh to import other geometry explicitly.')
    return path
