"""Explicit STEP selection with a display preview and no analysis mesh."""
from pathlib import Path


def link_step(host, path):
    """Select geometry and retire active mesh reuse, retaining setup and files.

    Even reselecting the same path invalidates its mesh: HELIX may have exported
    new bytes to that filename. Geometry qualification remains a mesher task.
    """
    if getattr(host, 'session_busy', False):
        raise ValueError('Wait for saving or opening the session to finish.')
    if not host._session_loading_allowed():
        return False
    frame = getattr(host, 'mesh3d_frame', None)
    if frame is not None and frame.process is not None:
        raise ValueError('Wait for the active mesh operation to finish.')
    path = Path(path).expanduser().resolve()
    if path.suffix.lower() not in {'.step', '.stp'} or not path.is_file():
        raise ValueError('Select an existing CFD STEP file exported from HELIX.')
    with path.open('rb') as stream:
        header = stream.read(256).removeprefix(b'\xef\xbb\xbf').lstrip()
    if header.startswith(b'version https://git-lfs.github.com/spec/'):
        raise ValueError('This is a Git LFS pointer. Hydrate the STEP file before linking it.')
    if not header.startswith(b'ISO-10303-21;'):
        raise ValueError('The selected file does not contain a STEP header.')
    if host.dimension.get() != '3D':
        host.dimension.set('3D')
        host._refresh_tabs()
    host._mesh3d_variables['source'].set(str(path))
    host._run3d_variables['mesh'].set('')
    host._run3d_config_path = None
    host._mesh3d_last_result = None
    host._skyfall_geometry_binding = None
    drafts = getattr(host, '_mesh_drafts', {}).get('3d')
    if drafts is not None:
        # Keep owned files for normal cleanup and leave saved meshes on disk.
        drafts.path = drafts.settings = drafts.result = drafts.sha256 = drafts.saved_path = None
    frame = host.mesh3d_frame
    frame.latest_result = None
    frame.refresh_buttons()
    notice = f'Linked CFD STEP: {path.name}. Generate a new mesh before running CFD.'
    from .cfd_helix_references import apply_step_references
    try:
        if apply_step_references(host, path):
            notice += ' Force and moment references filled from HELIX.'
        else:
            notice += ' Re-export from HELIX to include automatic force and moment references.'
    except (OSError, ValueError) as exc:
        notice += f' Reference fields unchanged: {exc}'
    frame.message.set(notice)
    host.status.set(notice)
    host.notebook.select(host.home_frame)
    host.home_frame.show_step(path)
    return True
