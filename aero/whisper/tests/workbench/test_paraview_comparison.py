"""The comparison heading must describe both rendered frames."""
from copy import deepcopy
import os
import time
import tkinter as tk
from tkinter import ttk

import pytest

from whisper.workbench.paraview_comparison import comparison_status
from whisper.workbench.paraview_view_state import validate_state


def pair():
    state = validate_state(dict(schema_version=1, field=["POINTS", "Pressure"],
                                color_range=[0, 200000], time=2.))
    frame = dict(field=state["field"], mode="Surface", color_range=state["color_range"],
                 time=2., times=[0., 2.], units="Pa",
                 fields=[dict(association="POINTS", name="Pressure", units="Pa", components=1)])
    return state, frame


@pytest.mark.parametrize("change", ["time", "steady", "unknown", "units", "camera", "association",
                                     "components", "automatic", "missing", "duplicate", "pending"])
def test_comparison_rejects_mismatched_rendered_evidence(change):
    state, frame = pair()
    left = state, frame
    assert comparison_status(state, left, left).startswith("Matched")
    other, rendered = deepcopy(left)
    if change == "time":
        rendered["time"] = 0.
    elif change == "steady":
        rendered["times"] = []
    elif change in {"unknown", "units"}:
        rendered["units"] = rendered["fields"][0]["units"] = "Pa s" if change == "units" else "units unspecified"
    elif change == "camera":
        other["yaw"] += 5
    elif change == "association":
        rendered["field"] = ["CELLS", "Pressure"]
    elif change == "components":
        rendered["fields"][0]["components"] = 3
    elif change == "automatic":
        rendered["color_range"] = None
    elif change == "missing":
        rendered["fields"] = []
    elif change == "duplicate":
        rendered["fields"] *= 2
    right = None if change == "pending" else (other, rendered)
    assert comparison_status(state, left, right).startswith("Unverified")


@pytest.mark.skipif(os.environ.get("WHISPER_TEST_PV_DESKTOP") != "1", reason="ParaView desktop opt-in")
def test_real_comparison_checks_both_panes_and_clears_on_view_change(tmp_path, monkeypatch):
    from test_paraview_desktop import couette_fixture

    (tmp_path / "case.cfg").write_text("SOLVER= EULER\nSYSTEM_MEASUREMENTS= SI\nREF_DIMENSIONALIZATION= DIMENSIONAL\n")
    a = couette_fixture(tmp_path / "a.vtu")
    b = couette_fixture(tmp_path / "b.vtu")
    _compare_su2_pressure(a, b, monkeypatch, tmp_path)


def test_native_solution_pair(tmp_path, monkeypatch):
    from pathlib import Path

    if not os.environ.get("WHISPER_NATIVE_PAIR") or os.environ.get("WHISPER_TEST_PV_DESKTOP") != "1":
        pytest.skip("Opt into native pair comparison with ParaView.")
    root = Path(os.environ["WHISPER_NATIVE_PAIR"])
    a, b = [root / k / "pressure/source/native_case/flow.vtu" for k in ("nativeA", "nativeB")]
    assert a.read_bytes() != b.read_bytes()
    _compare_su2_pressure(a, b, monkeypatch, tmp_path)


def _compare_su2_pressure(a, b, monkeypatch, tmp_path):
    from test_paraview_desktop import wait_for_frame
    from whisper.workbench.paraview_embedded_ui import ParaViewFrame

    monkeypatch.setattr("tkinter.filedialog.askopenfilename", lambda **kw: str(b))
    root = tk.Tk()
    try:
        panel = ParaViewFrame(root, lambda: os.environ["WHISPER_TEST_PVPYTHON"])
        panel.pack(fill="both", expand=True)
        root.update()
        panel.load(a)
        wait_for_frame(root, panel)
        panel.field_box.current(panel.fields.index(["POINTS", "Pressure"]))
        panel.fixed_range.set(True)
        panel.range_min.set("100000")
        panel.range_max.set("102000")
        window = panel.compare()
        label = next(w for w in window.winfo_children() if isinstance(w, ttk.Label))
        panes = next(w for w in window.winfo_children() if isinstance(w, ttk.Panedwindow))
        left, right = panes.winfo_children()
        deadline = time.monotonic() + 120
        while not label.cget("text").startswith("Matched") and time.monotonic() < deadline:
            root.update()
            time.sleep(.02)
        assert "Pressure [Pa]" in label.cget("text"), (label.cget("text"), left.message.get(), right.message.get())
        from whisper.workbench.paraview_comparison import verify_sources
        from whisper.workbench.paraview_view_state import load_state
        record = tmp_path / "comparison.json"
        monkeypatch.setattr("tkinter.filedialog.asksaveasfilename", lambda **kw: str(record))
        export = next(w for w in window.winfo_children() if isinstance(w, ttk.Button))
        assert "disabled" not in export.state()
        export.invoke()
        assert record.exists(), label.cget("text")
        assert verify_sources(record, a, b) == load_state(record) == left.displayed_frame[0]
        right.yaw += 15
        right.render()
        assert label.cget("text").startswith("Unverified")
        assert "disabled" in export.state()
    finally:
        root.destroy()


def _pinned_pair(tmp_path):
    from whisper.workbench.paraview_sources import pin, revision
    state, frame = pair()
    pairs = []
    for name in ("a", "b"):
        path = tmp_path / name / "native_case/flow.vtu"
        path.parent.mkdir(parents=True)
        path.write_bytes(name.encode())
        path.with_name("case.cfg").write_text("SOLVER= EULER")
        pairs.append((state, dict(frame, path=str(path), source_pin=pin(path), source_revision=revision(path))))
    return state, pairs


@pytest.mark.parametrize("change", ["volume", "config", "missing", "reversed"])
def test_comparison_records_both_revisions_and_order(tmp_path, change):
    from pathlib import Path
    from whisper.workbench.paraview_comparison import save_comparison, verify_sources
    state, pairs = _pinned_pair(tmp_path)
    a, b = (Path(f["path"]) for _, f in pairs)
    output = tmp_path / "pair.json"
    save_comparison(output, state, *pairs)
    assert str(tmp_path) not in output.read_text()
    assert verify_sources(output, a, b) == state
    with pytest.raises(FileExistsError):
        save_comparison(output, state, *pairs)
    with pytest.raises(ValueError, match="outside"):
        save_comparison(a.parent / "compare.json", state, *pairs)
    if change == "volume":
        a.write_bytes(b"new revision")
    elif change == "config":
        b.with_name("case.cfg").write_text("SYSTEM_MEASUREMENTS= US")
    elif change == "missing":
        a.unlink()
    else:
        a, b = b, a
    with pytest.raises(ValueError):
        verify_sources(output, a, b)
    if change != "reversed":
        assert comparison_status(state, *pairs).startswith("Unverified")
        with pytest.raises(ValueError, match="Unverified"):
            save_comparison(tmp_path / "new.json", state, *pairs)
