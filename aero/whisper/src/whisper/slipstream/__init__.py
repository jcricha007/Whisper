"""Pinned Slipstream workbench, hosted and reviewed by Whisper."""
from pathlib import Path

UPSTREAM_COMMIT='11a127cfa138ca7a73b39753df79719809ca4c9b'
VENDOR=Path(__file__).resolve().parents[1]/'_vendor/slipstream'

def backend(name):
    """Load stock relative imports in a private namespace, never a global `app`."""
    import importlib.util
    import importlib
    import sys
    package='whisper._slipstream_backend'
    if package not in sys.modules:
        spec=importlib.util.spec_from_file_location(package,VENDOR/'backend/app/__init__.py',
            submodule_search_locations=[str(VENDOR/'backend/app')])
        module=importlib.util.module_from_spec(spec);sys.modules[package]=module;spec.loader.exec_module(module)
    return importlib.import_module(package+'.'+name)

def verify_vendor():
    import hashlib
    import json
    receipt=json.loads((VENDOR/'SNAPSHOT.json').read_text())
    for name,expected in receipt['files'].items():
        p=VENDOR/name
        if p.is_symlink() or hashlib.sha256(p.read_bytes()).hexdigest()!=expected:
            raise ValueError('Pinned Slipstream component changed: '+name)
    if receipt['upstream_commit']!=UPSTREAM_COMMIT: raise ValueError('Unexpected Slipstream snapshot.')
    return receipt
