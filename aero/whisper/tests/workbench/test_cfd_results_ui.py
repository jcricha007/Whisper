"""Exercise the actual Tk results panel, asynchronous loads and View integration."""

import csv
from pathlib import Path
import time
import tkinter as tk

import pytest

from whisper.workbench.cfd_results import CHORD_AXIS, SAMPLE_AXIS, read_result_table
from whisper.workbench.cfd_results_ui import PAGE_SIZE, ResultTableFrame
from test_cfd_results import EXAMPLE


@pytest.fixture(scope="module")
def root():
    try:
        window = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    window.withdraw()
    yield window
    window.destroy()


@pytest.fixture(autouse=True)
def clean_widgets(root):
    yield
    for child in root.winfo_children():
        child.destroy()
    root.update()


def wait_for(root, predicate):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        root.update()
        if predicate():
            return
        time.sleep(.02)
    pytest.fail("Results viewer did not complete the requested update.")


def make_file(tmp_path, name="history.csv", text=EXAMPLE):
    path = tmp_path / name
    path.write_text(text)
    return path


def test_async_load_metrics_presets_custom_columns_and_reload(root, tmp_path):
    frame = ResultTableFrame(root)
    frame.pack(fill="both", expand=True)
    path = make_file(tmp_path)
    frame.load(path)
    wait_for(root, lambda: frame.table is not None)
    assert "CL: 0.07214494" in frame.metric_text.get()
    assert frame.selected_columns() == ["CD", "CL"]
    assert len(frame.chart.chart.series) == 2
    assert frame.stats_tree.item(frame.stats_tree.get_children()[0], "values")[0] == "CD"
    frame.preset.set("Residuals")
    frame._select_preset()
    assert frame.chart.chart.y_label == "log10 residual (as written)"
    assert len(frame.chart.chart.series) == 6
    frame.window.set("0")
    frame.redraw()
    assert "positive whole number" in frame.message.get()
    frame.window.set("1")
    frame.redraw()
    old_table = frame.table
    path.write_text(EXAMPLE + EXAMPLE.splitlines()[-1] + "\n")
    frame.reload()
    wait_for(root, lambda: frame.table is not old_table)
    assert len(frame.table.rows) == 3
    assert frame.selected_columns() == list(frame.table.headers[3:9])


def test_transient_sampling_pagination_and_raw_data(root, tmp_path):
    text = "Time_Iter,Inner_Iter,CL,CD\n" + "".join(f"{step},{inner},{step / 100},.01\n"
                                                       for step in range(PAGE_SIZE + 5) for inner in (0, 1))
    frame = ResultTableFrame(root)
    frame._accept_table(read_result_table(make_file(tmp_path, text=text)))
    assert frame.endpoints.get() and len(frame.indices) == PAGE_SIZE + 5
    assert frame.axis.get() == "Time_Iter"
    frame._set_page(0)
    assert len(frame.data_tree.get_children()) == PAGE_SIZE
    frame._set_page(1)
    assert len(frame.data_tree.get_children()) == 5
    frame.endpoints.set(False)
    frame._sampling_changed()
    assert len(frame.indices) == 2 * (PAGE_SIZE + 5)
    assert frame.axis.get() == SAMPLE_AXIS


def test_selection_changes_and_destroy_ignore_pending_workers(root, tmp_path):
    frame = ResultTableFrame(root)
    first = make_file(tmp_path)
    second = make_file(tmp_path, "table.csv", "Mach,Pressure\n.8,101325\n")
    frame.load(first)
    frame.load(second)
    wait_for(root, lambda: frame.table is not None)
    assert frame.table.path == second
    frame.load(first, force=True)
    frame.clear("Field dataset selected")
    root.update()
    assert frame.table is None and not frame._loading
    frame.live.set(True)
    frame._toggle_live()
    assert frame._live_id is not None
    frame.destroy()
    root.update()


def test_hover_finds_recorded_values_across_missing_samples(root, tmp_path):
    frame = ResultTableFrame(root)
    frame.pack(fill="both", expand=True)
    frame._accept_table(read_result_table(make_file(tmp_path, text="Iter,CL,CD\n0,.4,.01\n1,nan,.02\n2,.6,.03\n")))
    frame.columns.selection_clear(0, "end")
    frame.columns.selection_set(list(frame.table.numeric).index("CL"))
    frame.redraw()
    root.update()
    pixel_x, pixel_y = frame.chart._axes.transData.transform((2., .6))
    nearest = frame.chart._nearest(pixel_x, pixel_y)
    assert nearest[:3] == (2., .6, "CL")


def test_auto_refresh_follows_new_rows_and_stops_when_disabled(root, tmp_path):
    frame = ResultTableFrame(root)
    path = make_file(tmp_path)
    frame.load(path)
    wait_for(root, lambda: frame.table is not None)
    frame.live.set(True)
    frame._toggle_live()
    path.write_text(EXAMPLE + EXAMPLE.splitlines()[-1] + "\n")
    wait_for(root, lambda: len(frame.table.rows) == 3)
    frame.live.set(False)
    frame._toggle_live()
    assert frame._live_id is None


def test_exports_include_all_selected_rows_and_preserve_source(root, tmp_path, monkeypatch):
    frame = ResultTableFrame(root)
    source = make_file(tmp_path)
    frame._accept_table(read_result_table(source))
    output = tmp_path / "export.csv"
    monkeypatch.setattr("whisper.workbench.cfd_results_ui.filedialog.asksaveasfilename", lambda **_kw: str(output))
    frame.export_data()
    with output.open(newline="") as stream:
        rows = list(csv.reader(stream))
    assert len(rows) == 3 and rows[0][-1] == "L/D (computed)"
    frame.export_statistics()
    assert "Std_dev" in output.read_text()
    errors = []
    monkeypatch.setattr("whisper.workbench.cfd_results_ui.messagebox.showerror", lambda *args, **_kw: errors.append(args))
    monkeypatch.setattr("whisper.workbench.cfd_results_ui.filedialog.asksaveasfilename", lambda **_kw: str(source))
    frame.export_data()
    assert errors and "preserve" in errors[0][1]
    assert source.read_text() == EXAMPLE


def test_full_view_tab_selects_history_preserves_selection_and_supports_3d(root, tmp_path):
    from whisper.workbench.cfd_ui import CfdUI
    ui = CfdUI(root, standalone=False)
    history = make_file(tmp_path)
    (tmp_path / "flow.vtu").write_text("dummy field dataset")
    ui.view_case_directory.set(str(tmp_path))
    ui._refresh_view_results()
    wait_for(root, lambda: ui.view_table_frame.table is not None)
    assert ui._selected_view_result() == history
    ui.view_filter.set("Tables")
    ui._refresh_view_results()
    assert ui._selected_view_result() == history
    ui.dimension.set("3D")
    ui._refresh_tabs()
    wait_for(root, lambda: ui.view_table_frame.table is not None)
    assert ui.view_table_frame.table.path == history
    ui.view_case_directory.set("")
    ui._refresh_view_results()
    assert ui.view_table_frame.table is None


def test_wall_distribution_chord_axis_hover_full_summary_and_exports(root, tmp_path, monkeypatch):
    from test_cfd_yplus import surface_text
    path = make_file(tmp_path, "surface_flow.vtk", surface_text((90., *([1.] * 200))))
    frame = ResultTableFrame(root)
    frame.pack(fill="both", expand=True)
    frame.load(path)
    wait_for(root, lambda: frame.table is not None)
    assert frame.preset.get() == "Wall y+" and frame.axis.get() == CHORD_AXIS
    assert frame.selected_columns() == ["Y_Plus"]
    assert "max 90" in frame.metric_text.get() and "201/201" in frame.metric_text.get()
    assert frame.window.get() == "201" and str(frame.window_entry.cget("state")) == "disabled"
    assert frame.chart.chart.x_label == CHORD_AXIS and frame.chart.chart.series[0].x[-1] == 1
    assert frame.chart._axes.lines[0].get_linestyle() == "None"
    frame.chord_origin.set("1")
    frame.chord_length.set("8")
    frame.redraw()
    root.update()
    pixel_x, pixel_y = frame.chart._axes.transData.transform((.125, 90.))
    assert frame.chart._nearest(pixel_x, pixel_y)[:3] == (.125, 90., "Y_Plus")
    frame.reload()
    previous = frame.table
    wait_for(root, lambda: frame.table is not previous)
    assert frame.chord_origin.get() == "1" and frame.chord_length.get() == "8"
    target = tmp_path / "chord.csv"
    monkeypatch.setattr("whisper.workbench.cfd_results_ui.filedialog.asksaveasfilename", lambda **_kw: str(target))
    frame.export_data()
    with target.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 201 and float(rows[0][CHORD_AXIS]) == .125
    frame.chord_length.set("0")
    frame.redraw()
    assert "positive chord" in frame.message.get()
    frame._accept_table(read_result_table(make_file(tmp_path)))
    assert str(frame.window_entry.cget("state")) == "normal" and frame.window.get() == "100"
    assert not frame.chord_controls.winfo_ismapped()


@pytest.mark.parametrize("dimension", ["2D", "3D"])
def test_view_wall_button_finds_custom_surface_even_with_tables_filter(root, tmp_path, dimension):
    from whisper.workbench.cfd_ui import CfdUI
    from test_cfd_yplus import surface_text
    ui = CfdUI(root, standalone=False)
    ui.dimension.set(dimension)
    ui._refresh_tabs()
    ui.run_values["SURFACE_FILENAME"].set("wing_wall")
    make_file(tmp_path)
    path = make_file(tmp_path, "wing_wall_00002.vtk", surface_text())
    ui.view_case_directory.set(str(tmp_path))
    ui.view_filter.set("Tables")
    ui._refresh_view_results()
    wait_for(root, lambda: ui.view_table_frame.table is not None)
    assert ui.view_table_frame.table.path.name == "history.csv"
    ui._view_wall_y_plus()
    wait_for(root, lambda: ui.view_table_frame.table is not None and ui.view_table_frame.table.path == path)
    assert ui.view_table_frame.axis.get() == CHORD_AXIS
    assert "max 9" in ui.view_table_frame.metric_text.get()


def test_wall_mode_reports_missing_data_and_preserves_mode_on_reload(root, tmp_path):
    frame = ResultTableFrame(root)
    frame.load(make_file(tmp_path), wall_only=True)
    wait_for(root, lambda: not frame._loading)
    assert frame.table is None and "no y+ field" in frame.message.get()
    frame.reload()
    wait_for(root, lambda: not frame._loading)
    assert frame.table is None and "no y+ field" in frame.message.get()
    frame.load(frame.path, wall_only=False)
    wait_for(root, lambda: frame.table is not None)
    assert frame.preset.get() == "Lift and drag"


@pytest.mark.parametrize("dimension", ["2D", "3D"])
def test_wall_button_reads_existing_volume_output_with_surface_csv(root, tmp_path, dimension):
    from whisper.workbench.cfd_ui import CfdUI
    from test_cfd_wall_vtu import make_volume
    path, _csv = make_volume(tmp_path)
    make_file(tmp_path)
    ui = CfdUI(root, standalone=False)
    ui.dimension.set(dimension)
    ui._refresh_tabs()
    ui.view_case_directory.set(str(tmp_path))
    ui.view_filter.set("Tables")
    ui._refresh_view_results()
    wait_for(root, lambda: ui.view_table_frame.table is not None)
    ui._view_wall_y_plus()
    wait_for(root, lambda: ui.view_table_frame.table is not None and ui.view_table_frame.table.path == path)
    assert "max 4" in ui.view_table_frame.metric_text.get()
    assert ui.view_table_frame.axis.get() == CHORD_AXIS


def test_volume_wall_view_refreshes_surface_dependency_and_protects_it(root, tmp_path, monkeypatch):
    from test_cfd_wall_vtu import make_volume
    path, csv = make_volume(tmp_path)
    frame = ResultTableFrame(root)
    frame.load(path)
    wait_for(root, lambda: frame.table is not None)
    old = frame.table
    frame.load(path)
    assert not frame._loading  # Both input signatures are cached.
    csv.write_text('PointID,x,y\n1,.5,.1\n3,0,0\n')
    frame.load(path)
    wait_for(root, lambda: frame.table is not old)
    assert len(frame.table.rows) == 2
    errors = []
    monkeypatch.setattr("whisper.workbench.cfd_results_ui.messagebox.showerror", lambda *args, **_kw: errors.append(args))
    monkeypatch.setattr("whisper.workbench.cfd_results_ui.filedialog.asksaveasfilename", lambda **_kw: str(csv))
    frame.export_data()
    assert errors and "preserve the surface source" in errors[0][1]
    assert csv.read_text() == 'PointID,x,y\n1,.5,.1\n3,0,0\n'
