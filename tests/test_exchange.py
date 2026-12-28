"""Transfer checks use generated sessions and never require a user's models."""
import hashlib
import json
import struct
import subprocess
import tkinter as tk
from uuid import uuid4
from zipfile import ZipFile

import pytest

from whisper.exchange import import_skyfall, inspect_session
from whisper.portable import BRIDGE, transfer
from whisper.workbench.cfd_session import capture_session, write_session, read_session
from whisper.workbench.cfd_ui import CfdUI

requires_bridge = pytest.mark.skipif(not BRIDGE.is_file(), reason="Build the VALINOR helper first")


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    folder = tmp_path_factory.mktemp("exchange")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk display unavailable")
    root.withdraw()
    try:
        ui = CfdUI(root)
        ui.dimension.set("3D")
        ui._refresh_tabs()
        ui.mesh3d_frame.source.set("")
        source = folder / "wing.dat"
        source.write_bytes(b"Test\n1 0\n.5 .1\n0 0\n.5 -.1\n1 0\n")
        ui.airfoil_file.set(str(source))
        path = folder / "Case.whisper-cfd"
        assert write_session(path, capture_session(ui)) == []
        source.unlink()
        return path
    finally:
        root.destroy()


def packet(path, entries, *, corrupt=None):
    rows = {}
    with ZipFile(path, "w") as archive:
        for key, data in entries.items():
            h = hashlib.sha256(data).hexdigest()
            rows[key] = {"sha256": h, "size": len(data)}
            archive.writestr("payload/" + h, data if key != corrupt else b"x" * len(data))
        archive.writestr("manifest.json", json.dumps({"format": "skyfall-project", "version": 1, "entries": rows}))
    return path


def suite(tmp_path, saved, *, corrupt=None):
    workspace = packet(tmp_path / "workspace.skyfall", {"native": saved.read_bytes(),
                       "draft.mesh3d": b"separate", "binding": b"null"}, corrupt=corrupt)
    index = json.dumps({"id": str(uuid4()), "name": "Example", "version": 1}).encode()
    return packet(tmp_path / "suite.skyfall", {"suite.index": index, "suite.native.whisper": workspace.read_bytes(),
                  "other": b"preserve"}, corrupt=corrupt)


def test_native_bytes_and_draft_warning(saved, tmp_path):
    source = suite(tmp_path, saved)
    before = source.read_bytes()
    output = tmp_path / "copy.whisper-cfd"
    info = import_skyfall(source, output)
    assert info["separate_mesh_draft"] and info["source"] == "suite"
    assert output.read_bytes() == saved.read_bytes() and source.read_bytes() == before
    assert info["dimension"] == "3D" and info["inputs"]["airfoil"] > 0
    assert info["conditions"]["solver"] == "EULER"
    assert info["conditions"]["mach"] == pytest.approx(.3)
    assert "wing.dat" not in json.dumps(info) and str(saved.parent) not in json.dumps(info)
    assert read_session(output)["assets"] == read_session(saved)["assets"]
    with pytest.raises(FileExistsError):
        import_skyfall(source, output)
    assert import_skyfall(tmp_path / "workspace.skyfall", tmp_path / "packet.whisper-cfd")["source"] == "workspace"


@pytest.mark.parametrize("record", ["other", "native", "binding", "draft.mesh3d", "suite.native.whisper"])
def test_checks_entire_envelope(saved, tmp_path, record):
    dest = tmp_path / "bad.whisper-cfd"
    with pytest.raises(ValueError, match="integrity"):
        import_skyfall(suite(tmp_path, saved, corrupt=record), dest)
    assert not dest.exists()


def test_cannot_open_unrelated_or_malformed_documents(tmp_path, saved):
    target = tmp_path / "copy.whisper-cfd"
    with pytest.raises(ValueError, match="No saved"):
        import_skyfall(packet(tmp_path / "other.skyfall", {"other": b"nothing"}), target)
    with ZipFile(saved) as src, ZipFile(tmp_path / "bad.whisper-cfd", "w") as dst:
        dst.writestr("session.json", src.read("session.json"))
        dst.writestr("inputs/airfoil", b"changed")
    with pytest.raises(ValueError, match="integrity"):
        inspect_session(tmp_path / "bad.whisper-cfd")
    with ZipFile(tmp_path / "duplicate.whisper-cfd", "w") as dst:
        dst.writestr("session.json", b'{"version":1,"version":2}')
    with pytest.raises(ValueError, match="Duplicate"):
        inspect_session(tmp_path / "duplicate.whisper-cfd")
    with ZipFile(tmp_path / "traversal.whisper-cfd", "w") as dst:
        dst.writestr("session.json", json.dumps(read_session(saved)))
        dst.writestr("../outside", b"no")
    with pytest.raises(ValueError, match="unreferenced"):
        inspect_session(tmp_path / "traversal.whisper-cfd")
    assert not target.exists() and not (tmp_path.parent / "outside").exists()


def test_no_helper_recovery(tmp_path, monkeypatch):
    monkeypatch.setattr("whisper.portable.BRIDGE", tmp_path / "missing.exe")
    with pytest.raises(ValueError, match="Build"):
        transfer("list", project=tmp_path / "project.valinor")


def test_summary_excludes_drafts_paths_and_nonfinite_values(tmp_path, saved):
    target = tmp_path / "draft.whisper-cfd"
    metadata = read_session(saved)
    metadata["state"]["run3d"].update(MACH_NUMBER="NaN", AOA="unfinished", SOLVER="project label")
    metadata["state"]["plot"]["path"] = "secret-folder/result.csv"
    with ZipFile(saved) as src, ZipFile(target, "w") as output:
        output.writestr("inputs/airfoil", src.read("inputs/airfoil"))
        output.writestr("session.json", json.dumps(metadata))
    info = inspect_session(target)
    assert info["linked"] == ["result"]
    assert set(info["conditions"]) == {"temperature_k"}
    assert "secret-folder" not in json.dumps(info)


@requires_bridge
def test_project_history_and_stale_selection(tmp_path, saved):
    p, q, r = [tmp_path / (name + ".valinor") for name in "pqr"]
    first = transfer("create", session=saved, destination=p)
    a = transfer("list", project=p)
    new = tmp_path / saved.name
    with ZipFile(saved) as src, ZipFile(new, "w") as dst:
        data = read_session(saved)
        data["state"]["mesh3d"]["body_size_mm"] = "8.125"
        dst.writestr("session.json", json.dumps(data))
        dst.writestr("inputs/airfoil", src.read("inputs/airfoil"))
    second = transfer("revise", project=p, session=new, destination=q, expected=a["snapshot"], document=first["document"])
    assert second["sequence"] == 1 and second["document"] == first["document"]
    b = transfer("list", project=q)
    assert b["project"] == a["project"] and len(b["history"]) == 1
    with pytest.raises(ValueError, match="changed"):
        transfer("add", project=q, session=new, destination=r, expected=a["snapshot"])
    assert not r.exists()
    original = tmp_path / "original.whisper-cfd"
    transfer("extract", project=q, destination=original, expected=b["snapshot"], revision=b["history"][0]["id"])
    assert original.read_bytes() == saved.read_bytes()
    transfer("add", project=q, session=saved, destination=r, expected=b["snapshot"])
    c = transfer("list", project=r)
    assert len(c["documents"]) == 2 and len(c["history"]) == 2
    assert c["documents"][0]["name"] == c["documents"][1]["name"]
    output = tmp_path / "restored.whisper-cfd"
    with pytest.raises(ValueError, match="Select one"):
        transfer("extract", project=r, destination=output, expected=c["snapshot"])
    transfer("extract", project=r, destination=output, document=first["document"], expected=c["snapshot"])
    assert output.read_bytes() == new.read_bytes()
    with pytest.raises(FileExistsError):
        transfer("create", session=saved, destination=r)
    assert transfer("list", project=p) == a
    p.with_name(p.name + "-wal").touch()
    with pytest.raises(ValueError, match="Companion"):
        transfer("list", project=p)


@requires_bridge
def test_real_wire_rejects_edits(saved):
    doc = str(uuid4())
    summary = json.dumps(inspect_session(saved))
    def request(n, kind, text):
        msg = dict(Protocol=1, App="whisper.cfd", Release="0.17.0", Request=n, Kind=kind,
                   Sequence=0, Document="00000000-0000-0000-0000-000000000000" if n == 1 else doc, Value=None)
        if n != 1:
            msg["Value"] = dict(Text=text, Start=0, End=0, Scroll=0)
        data = json.dumps(msg).encode()
        return struct.pack("<I", len(data)) + data

    stream = request(1, "Hello", "") + request(2, "OpenDocument", summary) + request(3, "Checkpoint", summary)
    def run(data):
        return subprocess.run([str(BRIDGE), "--review"], input=data, capture_output=True, timeout=30)
    result = run(stream)
    assert result.returncode == 0, result.stderr
    payload = result.stdout
    for kind in ("Ready", "State", "State"):
        size, = struct.unpack("<I", payload[:4])
        value = json.loads(payload[4:4+size])
        assert value["Kind"] == kind and value["Sequence"] == 0
        if kind == "State":
            assert value["Value"]["Text"] == summary and value["Document"] == doc
        payload = payload[size+4:]
    assert not payload
    assert run(stream + request(4, "Checkpoint", "changed")).returncode != 0
    assert run(stream + request(6, "Checkpoint", summary)).returncode != 0


def test_menus_and_copy_window(tmp_path, monkeypatch, saved):
    import time
    from whisper.workbench import exchange_ui

    root = tk.Tk()
    root.withdraw()
    try:
        ui = CfdUI(root)
        bar = tk.Menu(root, tearoff=False)
        called = []
        exchange_ui.install(ui, bar, lambda: called.append(True))
        assert [bar.entrycget(i, "label") for i in range(3)] == ["Project", "Analysis", "Cases"]
        analysis = root.nametowidget(bar.entrycget(1, "menu"))
        cases = root.nametowidget(bar.entrycget(2, "menu"))
        cases.invoke(0)
        assert called == [True]
        analysis.invoke(1)
        assert ui.dimension.get() == "3D"
        ui.session_busy = True
        for menu in (analysis, cases):
            root.tk.call(menu.cget("postcommand"))
            assert menu.entrycget(0, "state") == "disabled"
        assert analysis.entrycget(1, "label") == "3D analysis (active)"
        ui.session_busy = False
        popup = exchange_ui.Copies(root)
        popup.withdraw()
        output = tmp_path / "FromSuite.whisper-cfd"
        inputs = iter([suite(tmp_path, saved), output])
        monkeypatch.setattr(popup, "pick", lambda *a, **kw: next(inputs))
        popup.import_copy()
        assert popup.busy and all(b.instate(["disabled"]) for b in popup.buttons)
        deadline = time.monotonic() + 60
        while popup.busy and time.monotonic() < deadline:
            root.update()
            time.sleep(.01)
        assert not popup.busy and output.read_bytes() == saved.read_bytes()
        assert "draft mesh" in popup.message.get()
        assert ui.dimension.get() == "3D"
        popup.close()
    finally:
        root.destroy()


@requires_bridge
def test_history_selection_is_read_only(saved, tmp_path):
    from whisper.workbench.exchange_ui import Copies
    first, second = tmp_path / "One.valinor", tmp_path / "Two.valinor"
    created = transfer("create", session=saved, destination=first)
    transfer("add", project=first, session=saved, destination=second, expected=created["snapshot"])
    root = tk.Tk()
    root.withdraw()
    try:
        popup = Copies(root)
        popup.withdraw()
        popup.task = lambda work, done: (done(work()), popup.controls())
        popup.load(second, None)
        assert len(popup.items.get_children()) == 2
        popup.versions.current(1)
        popup.choose_version(None)
        assert len(popup.items.get_children()) == 1
        popup.items.selection_set(created["document"])
        popup.controls()
        assert popup.buttons[3].instate(["!disabled"])
        assert all(button.instate(["disabled"]) for button in popup.buttons[4:])
    finally:
        root.destroy()
