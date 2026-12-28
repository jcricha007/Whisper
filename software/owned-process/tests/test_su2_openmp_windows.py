"""Native Windows Job lifecycle with a harmless threaded Python child."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import pytest
from oxcart_owned_process.serial_su2 import OwnedSu2Process

pytestmark = pytest.mark.skipif(os.name != 'nt', reason='Native Windows Job test')


@pytest.mark.parametrize('action', ['complete', 'cancel', 'timeout'])
def test_threaded_native_job_cleanup(tmp_path, action):
    # A Windows venv executable is a launcher that creates a second process;
    # the owner deliberately permits only one process. Use CPython itself.
    executable = Path(getattr(sys, '_base_executable', sys.executable)).resolve()
    digest = hashlib.sha256(executable.read_bytes()).hexdigest()
    delay = .05 if action == 'complete' else 60
    (tmp_path/'case.cfg').write_text(
        'import json, os, threading, time\n'
        'count = int(os.environ["OMP_NUM_THREADS"])\n'
        f'workers = [threading.Thread(target=time.sleep, args=({delay},)) for _ in range(count)]\n'
        'for worker in workers: worker.start()\n'
        'print(json.dumps({"workers": len(workers), "limit": os.environ["OMP_THREAD_LIMIT"], '
        '"dynamic": os.environ["OMP_DYNAMIC"]}), flush=True)\n'
        'for worker in workers: worker.join()\n', encoding='utf-8')
    owner = OwnedSu2Process(executable,digest,tmp_path,tmp_path/'stdout.log',tmp_path/'stderr.log',
                           threads=4,timeout_seconds=2 if action == 'timeout' else 15)
    try:
        if action == 'cancel':
            deadline = time.monotonic()+5
            while owner.status.state == 'starting' and time.monotonic() < deadline: time.sleep(.01)
            assert owner.status.state == 'running'
            owner.cancel()
        deadline = time.monotonic()+20
        while not owner.finished and time.monotonic() < deadline: time.sleep(.02)
        assert owner.finished, owner.status
        facts = owner.termination
        assert facts['cleanup_verified'] and facts['root_exited'] and facts['executable_unchanged']
        assert facts['status'] == {'complete':'completed','cancel':'cancelled','timeout':'timed_out'}[action]
        if action == 'complete':
            assert json.loads(owner.stdout) == {'workers':4,'limit':'4','dynamic':'FALSE'}
    finally:
        owner.cancel()
        deadline = time.monotonic()+10
        while not owner.finished and time.monotonic() < deadline: time.sleep(.02)
        if owner.finished: owner.close()
