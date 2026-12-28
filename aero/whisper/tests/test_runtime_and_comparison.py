import os
from synthetic_su2_evidence import synthetic_run
"""Behavioral checks for cancellation, bundle replay and compatible comparisons."""
import json
import sys
import threading
from pathlib import Path

import pytest

from whisper.adapters.su2 import execute_su2
from whisper.comparison import compare_runs
from whisper.execution import run_process


def test_cancellation_stops_owned_runtime_and_preserves_logs(tmp_path):
    marker = tmp_path / 'ready'
    script = tmp_path / 'slow.py'
    script.write_text("from pathlib import Path\nimport time\nPath('ready').write_text('running')\ntime.sleep(30)\n")
    cancel = threading.Event()
    outcome = []
    worker = threading.Thread(target=lambda: outcome.append(run_process(command=[sys.executable, str(script)],
        working_directory=tmp_path, stdout_path=tmp_path/'out.log', stderr_path=tmp_path/'err.log',
        timeout_seconds=10, cancel=cancel)))
    worker.start()
    import time
    deadline = time.monotonic() + 3
    while not marker.exists() and time.monotonic() < deadline:
        time.sleep(.01)
    assert marker.exists()
    cancel.set()
    worker.join(3)
    assert not worker.is_alive()
    assert outcome[0].status.value == 'cancelled'
    assert not outcome[0].timed_out
    assert (tmp_path/'out.log').exists() and (tmp_path/'err.log').exists()


@pytest.mark.parametrize('seconds', [float('nan'), float('inf'), 0, -1])
def test_invalid_timeout_never_starts_a_process(tmp_path, seconds):
    with pytest.raises(ValueError, match='positive'):
        run_process(command=[sys.executable, '-c', 'raise SystemExit(99)'], working_directory=tmp_path,
            stdout_path=tmp_path/'out.log', stderr_path=tmp_path/'err.log', timeout_seconds=seconds)
    assert not (tmp_path/'out.log').exists()


def run_fixture(su2_case, root):
    case, native, config = su2_case
    if os.name == 'nt': synthetic_run(case,native,config,root)
    else: execute_su2(case_path=case, native_case=native, config=config, output_directory=root)
    return root


def test_comparison_reassesses_instead_of_trusting_saved_result(su2_case, tmp_path):
    first = run_fixture(su2_case, tmp_path/'one')
    second = run_fixture(su2_case, tmp_path/'two')
    (second/'result.json').write_text('{"made_up":true}')
    result = compare_runs([first, second])
    assert result['validation_status'] == 'unassessed'
    assert result['runs'][1]['delta_from_first']['lift'] == 0
    with pytest.raises(ValueError, match='same run'): compare_runs([first, first])
    (second/'native_case/history.csv').write_text('tampered')
    with pytest.raises(ValueError, match='integrity'): compare_runs([first, second])


def test_comparison_rejects_incompatible_reference_normalization(su2_case, tmp_path):
    first = run_fixture(su2_case, tmp_path/'one')
    case, _, _ = su2_case
    data = json.loads(case.read_text())
    data['reference']['area_m2'] = 2
    case.write_text(json.dumps(data))
    second = run_fixture(su2_case, tmp_path/'two')
    with pytest.raises(ValueError, match='different flow'): compare_runs([first, second])
