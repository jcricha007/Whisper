"""Opt-in-free Windows owner tests using trusted Python only, never Gmsh.

The deliberately tiny runtime plan tests containment/handshake, not production
runtime-factory provenance. Production admission additionally captures dependencies.
"""
import os
from pathlib import Path
import sys
import threading
import time
from hashlib import sha256
import pytest
from oxcart_owned_process.mesh_process import MeshLaunchPlan,OwnedMeshProcess

pytestmark=pytest.mark.skipif(os.name!='nt',reason='Actual Windows Job/pipe test')


def make_plan(tmp_path,mode='normal'):
    root=tmp_path/'owned';root.mkdir()
    gate=b'{}\n';(root/'gate.json').write_bytes(gate);gh=sha256(gate).hexdigest()
    hello="{'protocol':1,'pid':os.getpid(),'gate_sha256':"+repr(gh)+"}"
    if mode=='malformed':hello="{'protocol':True,'pid':os.getpid(),'gate_sha256':"+repr(gh)+"}"
    code="import os,sys,json,time\nprint(json.dumps("+hello+"),flush=True)\nif sys.stdin.buffer.readline(4)!=b'GO\\n':raise SystemExit(9)\nprint('owned Python gate passed',flush=True)\n"
    if mode=='sleep':code+='time.sleep(60)\n'
    raw=code.encode();(root/'bootstrap.py').write_bytes(raw)
    executable=Path(sys.executable)
    return MeshLaunchPlan(str(root),str(executable),sha256(executable.read_bytes()).hexdigest(),gh,sha256(raw).hexdigest(),())


def finish(owner,seconds=20):
    until=time.monotonic()+seconds
    while not owner.finished and time.monotonic()<until:time.sleep(.01)
    if not owner.finished:
        owner.cancel()
        until=time.monotonic()+20
        while not owner.finished and time.monotonic()<until:time.sleep(.01)
        pytest.fail('Owner did not finish within expected test window; exact cancellation requested')
    owner.close();return owner.termination


def test_actual_redirector_pipe_gate_and_cleanup(tmp_path):
    owner=OwnedMeshProcess(make_plan(tmp_path),timeout_seconds=10)
    facts=finish(owner)
    assert facts['status']=='completed' and facts['return_code']==0
    assert facts['root_exited'] and facts['cleanup_verified'] and facts['runtime_unchanged']
    assert b'owned Python gate passed' in owner.stdout


def test_actual_malformed_ready_no_import_permission(tmp_path):
    owner=OwnedMeshProcess(make_plan(tmp_path,'malformed'),timeout_seconds=10)
    facts=finish(owner)
    assert facts['status']=='failed' and facts['cleanup_verified'] and facts['root_exited']
    assert b'owned Python gate passed' not in owner.stdout


def test_actual_cancel_at_import_gate(tmp_path):
    ready=threading.Event();release=threading.Event()
    def guard():
        ready.set()
        if not release.wait(10):raise RuntimeError('Test gate not released')
    owner=OwnedMeshProcess(make_plan(tmp_path,'sleep'),timeout_seconds=10,pre_import=guard)
    try:
        assert ready.wait(10)
        owner.cancel()
    finally:release.set()
    facts=finish(owner)
    assert facts['status']=='cancelled' and facts['cleanup_verified'] and facts['root_exited']
    assert b'owned Python gate passed' not in owner.stdout


def test_actual_timeout_after_gate(tmp_path):
    owner=OwnedMeshProcess(make_plan(tmp_path,'sleep'),timeout_seconds=2)
    facts=finish(owner)
    assert facts['status']=='timed_out' and facts['timed_out']
    assert facts['cleanup_verified'] and facts['root_exited']
    assert b'owned Python gate passed' in owner.stdout
