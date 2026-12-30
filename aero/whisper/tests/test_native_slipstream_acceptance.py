"""Opt-in real OpenCFD acceptance; short smoke runs never validate accuracy."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import pytest


def test_real_slipstream_surface_fields_reuse_and_archive(tmp_path):
    runtime=os.environ.get('WHISPER_NATIVE_OPENFOAM')
    if not runtime or os.name=='nt':pytest.skip('Set WHISPER_NATIVE_OPENFOAM to a Linux OpenCFD v2612 root (run inside WSL on Windows).')
    pytest.importorskip('trimesh')
    # A separate process keeps the stock backend singleton out of other tests.
    script=Path(__file__).parents[1]/'examples/native_slipstream_smoke.py'
    result=subprocess.run([sys.executable,str(script),'--root',runtime,'--output',str(tmp_path/'smoke')],capture_output=True,text=True,timeout=900)
    assert result.returncode==0,result.stdout+'\n'+result.stderr
    receipt=json.loads((tmp_path/'smoke/acceptance.json').read_text())
    assert receipt['mesh_reuse'] and receipt['archive_integrity']=='passed'
    assert receipt['physical_validation']=='not_assessed'
