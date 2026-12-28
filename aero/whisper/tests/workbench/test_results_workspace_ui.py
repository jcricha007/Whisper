"""Desktop regressions for the Results page's navigation and source ownership."""
import hashlib
import os
from pathlib import Path
import time
import tkinter as tk

import pytest

from whisper.workbench.cfd_ui import CfdUI


pytestmark = pytest.mark.skipif(os.environ.get("WHISPER_TEST_RESULTS_DESKTOP") != "1",
                               reason="Set WHISPER_TEST_RESULTS_DESKTOP=1 on a desktop host")


def wait(root, predicate):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        root.update()
        if predicate():
            return
        time.sleep(.02)
    pytest.fail("Results update did not finish")


@pytest.fixture(scope="module")
def desktop():
    root = tk.Tk()
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture
def host(desktop):
    root = tk.Toplevel(desktop)
    root.geometry("1400x900")
    errors = []
    desktop.report_callback_exception = lambda *args: errors.append(args)
    ui = CfdUI(root, standalone=False)
    ui.notebook.select(ui.view_tab)
    try:
        yield root, ui
        root.update()
        assert not errors, errors
    finally:
        root.destroy()


def case(ui, root, folder, solver="EULER"):
    folder.mkdir(exist_ok=True)
    (folder / "case.cfg").write_text(f"SOLVER= {solver}\n")
    (folder / "terminal.json").write_text('{"status":"completed"}')
    path = folder / "history.csv"
    path.write_text('Inner_Iter,rms[Rho],CL,CD\n0,-3,.1,.01\n1,-4,.11,.02\n')
    ui.view_case_directory.set(str(folder))
    ui._refresh_view_results()
    wait(root, lambda: ui.view_table_frame.table is not None)
    return path


def test_flat_tabs_refresh_exports_and_external_file(host, tmp_path, monkeypatch):
    root, ui = host
    history = case(ui, root, tmp_path / "case")
    work, panel, tabs = ui.results_workspace, ui.view_table_frame, ui.view_result_tabs
    assert [tabs.tab(tab, "text") for tab in tabs.tabs()] == ["Plots", "3D Fields", "Statistics", "Data table"]
    assert "Execution: completed" in work.context.get()
    assert "Convergence: not assessed" in work.context.get()
    initial_height = panel.chart.frame.winfo_height()
    panel._toggle_details()
    root.update()
    assert panel.result_details.winfo_viewable()
    assert panel.metric_text.get()
    assert panel.chart.frame.winfo_height() < initial_height
    panel._toggle_details()
    root.update()
    assert not panel.result_details.winfo_manager()
    assert not panel.selector.winfo_manager()
    assert not panel.endpoint_check.winfo_manager()
    assert str(work.files) in work.panes.panes()
    work.toggle_files()
    assert str(work.files) not in work.panes.panes()
    work.toggle_files()
    panel.preset.set("Custom columns")
    panel._select_preset()
    assert panel.selector.winfo_manager() == "pack"
    panel.preset.set("Lift and drag")
    panel._select_preset()
    tabs.select(panel.stats_tab)
    root.update()
    assert ui._selected_view_result() == history
    assert panel.window_entry.winfo_viewable()
    panel.window.set("1")
    panel.window_entry.event_generate("<Return>")
    root.update()
    before = panel.table
    history.write_text(history.read_text() + '2,-5,.12,.03\n')
    new_file = history.with_name("history_extra.csv")
    new_file.write_text("x,y\n1,2\n")
    work.refresh()
    wait(root, lambda: panel.table is not before and len(panel.table.rows) == 3)
    assert new_file in ui.view_result_paths.values()
    assert panel.window.get() == "1"
    assert tabs.select() == str(panel.stats_tab)
    work._export_state()
    assert work.export_menu.entrycget(0, "state") == "normal"
    assert work.export_menu.entrycget(3, "state") == "disabled"
    export = tmp_path / "export.csv"
    monkeypatch.setattr("whisper.workbench.cfd_results_ui.filedialog.asksaveasfilename", lambda **kw: str(export))
    panel.export_data()
    assert export.is_file() and ".12" in export.read_text()
    external = tmp_path / "external.csv"
    external.write_text("Inner_Iter,CL,CD\n0,.2,.02\n")
    monkeypatch.setattr("whisper.workbench.results_workspace_ui.filedialog.askopenfilename", lambda **kw: str(external))
    work.add_result()
    wait(root, lambda: panel.table is not None and panel.table.path == external)
    work.refresh()
    wait(root, lambda: not panel._loading)
    assert external in ui.view_result_paths.values()
    assert ui._selected_view_result() == panel.table.path == external
    work.viewer_settings()
    root.update()
    assert work.settings_window.winfo_exists()
    work.settings_window.destroy()
    # A bad case must not leave the previous case's chart/status on screen.
    ui.view_case_directory.set(str(tmp_path / "missing-case"))
    ui._refresh_view_results(show_errors=False)
    assert panel.table is None
    assert ui.view_embedded_frame.path is None
    assert work.source.get() == "No result selected"
    assert not work.context.get()


def test_unavailable_wall_analysis_preserves_plot_and_selected_source(host, tmp_path):
    root, ui = host
    history = case(ui, root, tmp_path)
    work, panel = ui.results_workspace, ui.view_table_frame
    table, chart = panel.table, panel.chart.chart
    ui._view_wall_y_plus()
    assert panel.table is table and panel.chart.chart is chart
    assert "Euler" in work.notice.get()
    assert ui._selected_view_result() == history
    # A case whose model is unknown must still preserve the plot if the
    # actual dataset lacks y+, rather than replace it with a blank chart.
    (tmp_path / "case.cfg").unlink()
    (tmp_path / "surface_flow.vtk").write_text("not a valid VTK file")
    ui._refresh_view_results()
    wait(root, lambda: not panel._loading)
    table, chart = panel.table, panel.chart.chart
    ui._view_wall_y_plus()
    wait(root, lambda: not panel._loading)
    assert panel.table is table and panel.chart.chart is chart
    assert panel.path == ui._selected_view_result() == history
    assert "Previous result retained" in panel.message.get()


def test_wall_analysis_commits_source_only_after_success(host, tmp_path):
    from test_cfd_yplus import surface_text
    root, ui = host
    history = case(ui, root, tmp_path, "RANS")
    wall = tmp_path / "surface_flow.vtk"
    wall.write_text(surface_text())
    ui.view_filter.set("Tables")
    ui._refresh_view_results()
    ui._view_wall_y_plus()
    assert ui._selected_view_result() == history
    wait(root, lambda: ui.view_table_frame.table is not None and ui.view_table_frame.table.path == wall)
    root.update()
    assert ui._selected_view_result() == wall
    assert ui.view_result_tabs.select() == str(ui.view_table_frame)
    assert "surface_flow.vtk" in ui.results_workspace.source.get()
    assert ui.view_embedded_frame.renderer is None
    assert ui.view_table_frame.chart.chart.series
    assert "max 9" in ui.view_table_frame.metric_text.get()


def test_saved_raven_history_is_read_only_and_euler_wall_action_preserves_it(host):
    configured = os.environ.get("WHISPER_TEST_RESULT_CASE")
    if not configured:
        pytest.skip("Set WHISPER_TEST_RESULT_CASE to a saved Euler case")
    root, ui = host
    folder = Path(configured)
    history = folder / "history.csv"
    original = hashlib.sha256(history.read_bytes()).hexdigest()
    ui.view_case_directory.set(str(folder))
    ui._refresh_view_results()
    wait(root, lambda: ui.view_table_frame.table is not None)
    table = ui.view_table_frame.table
    assert table.path == history and len(table.rows) > 100
    assert len(ui.view_table_frame.chart.chart.series) >= 2
    ui._view_wall_y_plus()
    assert ui.view_table_frame.table is table
    assert ui._selected_view_result() == history
    assert "Euler" in ui.results_workspace.notice.get()
    assert hashlib.sha256(history.read_bytes()).hexdigest() == original
