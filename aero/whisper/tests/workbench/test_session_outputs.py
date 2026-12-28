"""Session identity across native WHISPER results."""
import hashlib
import json

import pytest

from test_cfd_study_setup import root, ui
from test_session_identity import case
from whisper.workbench.cfd_session import (
    capture_session, prepare_inputs, read_session, restore_session, validate_session, write_session,
)


def pin(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("role", ["execution", "receipt"])
@pytest.mark.parametrize("name", ["history.csv", "flow.vtu", "surface_flow.csv", "surface_flow.vtk"])
def test_save_and_reopen_refuse_changed_outputs(ui, tmp_path, role, name):
    native = tmp_path / "native_case"
    native.mkdir()
    for filename in ("flow.vtu", "surface_flow.csv", "surface_flow.vtk", "mesh.su2"):
        (native / filename).write_bytes(b"sample")
    (native / "case.cfg").write_text("MACH_NUMBER=0.4\n")
    (native / "history.csv").write_text("Iteration,CL,CD\n0,0.11,0.02\n1,0.12,0.02\n")
    files = {"native_case/" + p.name: pin(p) for p in native.iterdir()}
    if role == "execution":
        record = dict(backend="su2", schema_version="1.2",
                      output_artifacts=[dict(path=k, sha256=v) for k, v in files.items()])
    else:
        record = dict(kind="whisper-legacy-capsule-receipt", evidence_sha256=files)
    (tmp_path / (role + ".json")).write_text(json.dumps(record))
    case(ui, native)
    session = tmp_path / "saved.whisper-cfd"
    write_session(session, capture_session(ui))
    saved = pin(session)
    (native / name).write_bytes(b"replaced")
    with pytest.raises(ValueError, match="evidence changed"):
        write_session(session, capture_session(ui))
    assert saved == pin(session)
    state, missing = prepare_inputs(session, validate_session(ui, read_session(session)))
    assert not missing and not state["state"]["plot"]["path"]
    assert "changed" in state["restore_notice"]
    restore_session(ui, state)
    assert ui.view_table_frame.table is None
