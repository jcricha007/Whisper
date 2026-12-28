"""Inert checks for the project evidence pane's live-log polling."""
import json
import queue
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from whisper.workbench.project_ui import ProjectFrame


@pytest.mark.parametrize("newline", ("\n", "\r\n"))
def test_unchanged_live_log_does_not_rewrite_text(tmp_path, newline):
    run = tmp_path / "run"
    run.mkdir()
    log = run / "stdout.log"
    log.write_text("captured evidence", encoding="utf-8")
    pane = SimpleNamespace(
        closed=False, running=True, active_job=tmp_path,
        events=queue.Queue(), details=Mock(), message=Mock(),
        after=Mock(), poll=Mock(), on_task_success=None,
        _rendered_log_tail=None, project=Mock(), _task_folder="fixture",
        project_entry=Mock(), project_browse=Mock(),
    )
    pane.project.get.return_value = "fixture"
    pane._set_project_busy = partial(ProjectFrame._set_project_busy, pane)
    ProjectFrame.poll(pane)
    for _ in range(20):
        ProjectFrame.poll(pane)

    pane.details.delete.assert_called_once_with("1.0", "end")
    pane.details.insert.assert_called_once_with("end", "captured evidence")
    assert pane.after.call_count == 21

    updated_tail = f"captured evidence{newline}new line"
    log.write_bytes(updated_tail.encode("utf-8"))
    ProjectFrame.poll(pane)
    assert pane.details.insert.call_args_list == [
        call("end", "captured evidence"),
        call("end", updated_tail),
    ]

    finished = {"status": "complete"}
    pane.events.put(("done", finished))
    ProjectFrame.poll(pane)
    assert pane.details.insert.call_args == call("end", json.dumps(finished, indent=2))
    assert pane._rendered_log_tail is None

    # A new run can produce exactly the previous tail, but must still
    # replace the completed evidence report once it starts.
    pane._task_folder = pane.project.get()
    pane._set_project_busy(True)
    ProjectFrame.poll(pane)
    assert pane.details.insert.call_args == call("end", updated_tail)
