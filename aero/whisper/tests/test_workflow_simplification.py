"""Real Tk interaction checks for mesh settings, routing and backend separation."""
import tkinter as tk
import pytest


@pytest.fixture
def ui():
    from whisper.workbench.cfd_ui import CfdUI
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    errors = []
    root.report_callback_exception = lambda *args: errors.append(args)
    root.geometry("1180x800")
    host = CfdUI(root)
    host.dimension.set("3D")
    host._refresh_tabs()
    host.notebook.select(host.mesh_tab)
    root.update()
    yield root, host
    root.destroy()
    assert not errors


def test_secondary_navigation_reveals_current_page(ui):
    root, host = ui
    frame, toggle = host.navigation_groups["VERIFY & COMPARE"]
    assert not frame.winfo_manager()
    host.notebook.select(host.qualification_frame)
    root.update()
    assert frame.winfo_viewable()
    assert host.workspace_layout.workflow.get() == "Benchmarks & studies"
    toggle.invoke(); root.update()
    assert not frame.winfo_manager()
    host.notebook.select(host.mesh_tab); root.update()
    host.notebook.select(host.qualification_frame); root.update()
    assert frame.winfo_viewable()


def test_parameter_studies_share_analyze_settings_and_remove_solver_tools_duplicate(ui):
    root, host = ui
    from whisper.workbench.workflow_ui import open_parameter_study
    assert host.supersonic_frame is None
    assert 'SOLVER TOOLS' not in host.navigation_groups
    host.notebook.select(host.slipstream_frame); root.update()
    assert host.analysis_solver.get() == 'OpenFOAM'
    assert not host.navigation_buttons[str(host.run_tab)].winfo_manager()
    assert host.slipstream_frame.viewer.winfo_viewable()
    frame = host.run3d_frame
    frame.inputs['REF_AREA'].set('2.41')
    frame.inputs['REF_LENGTH'].set('1.22')
    frame.inputs['CFL_NUMBER'].set('1.7')
    open_parameter_study(host); root.update()
    controls = frame.study_controls
    assert host.notebook.select() == str(host.run_tab)
    assert controls.mode.get() == 'Parameter study'
    assert frame.run_button.cget('text') == 'Prepare study…'
    controls.speed.set('.8,1.01,2')
    controls.alpha.set('-2,0,2')
    assert controls.summary.get().startswith('9 point(s)')
    controls.speed.set('')
    assert controls.speed.get() == ''  # Editing must not refill a cleared entry.
    controls.mode.set('Single case'); root.update()
    assert frame.run_button.cget('text') == 'Run SU2_CFD'
    assert not controls.matrix.winfo_manager()
    assert frame.case_snapshot()['inputs']['REF_AREA'] == '2.41'
    assert frame.case_snapshot()['inputs']['CFL_NUMBER'] == '1.7'


def test_study_mode_reflows_and_keeps_shared_references(ui):
    root, host = ui
    frame = host.run3d_frame
    host.notebook.select(host.run_tab)
    controls = frame.study_controls
    controls.mode.set('Parameter study')
    controls.speed.set('1.2,2.4')
    for width in (1800, 800, 1180):
        root.geometry(f'{width}x800'); root.update()
        page = frame.parameter_pages['Case & execution']
        assert page.canvas.bbox('all')[2] <= page.canvas.winfo_width() + 1
        assert controls.selector.winfo_viewable()
    frame.inputs['SOLVER'].set('INC_RANS'); root.update()
    assert controls.axis == 'INC_SPEED'
    assert controls.speed.get() == frame.inputs['INC_SPEED'].get()
    assert controls.speed_row.label.cget('text') == 'Speed values (m/s)'


def test_advanced_mesh_controls_preserve_unsaved_values(ui):
    from whisper.branding import BACKGROUND
    root, host = ui
    frame = host.mesh3d_frame
    frame.settings["edge_size_mm"].set("1.234")
    groups = {"Geometry": ("Files", "Air domain", "Boundary & volume names"),
              "Refinement": ("Mesh resolution", "Edges & curvature", "Thin features", "Near-wall layers"),
              "Quality & limits": ("Meshing & quality", "Resource limits")}
    assert frame.parameter_canvas.cget("background") == BACKGROUND
    assert not hasattr(frame, "advanced_button")
    for width in (1800, 800, 1180):
        root.geometry(f"{width}x800")
        frame.tabs.select(frame.console_tab); root.update()
        for page, sections in groups.items():
            frame.tabs.select(frame.parameter_pages[page]); root.update()
            assert all(frame.sections[name].winfo_viewable() for name in sections)
            canvas = frame.parameter_pages[page].canvas
            assert canvas.bbox("all")[2] <= canvas.winfo_width() + 1
            assert canvas.bbox("all")[3] == frame.parameter_pages[page].form.winfo_reqheight()
        assert not frame.field_rows["edge_size_mm"].winfo_manager()
    assert frame.settings["edge_size_mm"].get() == "1.234"


def test_salome_selection_hides_gmsh_actions_and_rebuild_keeps_draft(ui):
    root, host = ui
    frame = host.mesh3d_frame
    frame.tabs.select(frame.salome_frame); root.update()
    assert not frame.start_button.winfo_viewable()
    assert frame.salome_frame.export_button.winfo_viewable()
    assert not frame.message_label.winfo_viewable()
    assert not frame.preset_bar.winfo_viewable()
    frame.salome_frame.values["body_size_mm"].set("17.5")
    frame.salome_frame.values["chordal_error_mm"].set("0.002")
    frame.salome_frame.values["thin_ring_size_mm"].set("1.0")
    frame.tabs.select(frame.console_tab); root.update()
    assert frame.start_button.winfo_viewable()
    assert frame.preset_bar.winfo_viewable()
    host.dimension.set("2D"); host._refresh_tabs(); root.update()
    host.dimension.set("3D"); host._refresh_tabs(); root.update()
    assert host.mesh3d_frame.salome_frame.values["body_size_mm"].get() == "17.5"
    assert host.mesh3d_frame.salome_frame.collect().chordal_error_mm == 0.002
    assert host.mesh3d_frame.salome_frame.collect().thin_ring_size_mm == 1.0
    assert str(host.mesh3d_frame.start_button.cget("style")).startswith("Whisper.")


def test_active_mesher_keeps_cancel_reachable(ui):
    root, host = ui
    frame = host.mesh3d_frame
    frame.process = object()
    try:
        frame.tabs.select(frame.salome_frame); root.update()
        assert frame.tabs.select() == str(frame.console_tab)
        assert frame.cancel_button.winfo_viewable()
    finally:
        frame.process = None


def test_layout_disclosure_and_salome_fit_compact_window(ui):
    from whisper.branding import BACKGROUND
    root, host = ui
    shell = host.workspace_layout
    assert not shell.sizing.winfo_manager()
    shell.layout_button.invoke(); root.update()
    assert shell.sizing.winfo_viewable()
    shell.layout_button.invoke(); root.update()
    mesh = host.mesh3d_frame
    mesh.tabs.select(mesh.salome_frame)
    salome = mesh.salome_frame
    assert not hasattr(salome, "options_button")
    assert salome.parameter_canvas.cget("background") == BACKGROUND
    for geometry in ("1050x720", "1180x800"):
        root.geometry(geometry); root.update()
        assert salome.options.winfo_viewable()
        assert salome.parameter_canvas.winfo_height() > 50
        for button in (salome.export_button, salome.inspect_button):
            assert button.winfo_viewable()
            assert button.winfo_rootx() + button.winfo_width() <= root.winfo_rootx() + root.winfo_width()
            assert button.winfo_rooty() + button.winfo_height() < root.winfo_rooty() + root.winfo_height()
    root.geometry("1050x720"); root.update()
    canvas = salome.parameter_canvas
    canvas.yview_moveto(0)
    before = {key: variable.get() for key, variable in salome.values.items()}
    salome.options.winfo_children()[0].event_generate("<MouseWheel>", delta=-120)
    root.update()
    assert canvas.yview()[0] > 0
    canvas.yview_moveto(1); root.update()
    last_field = salome.options.winfo_children()[-1]
    assert last_field.winfo_rooty() + last_field.winfo_height() <= canvas.winfo_rooty() + canvas.winfo_height()
    assert before == {key: variable.get() for key, variable in salome.values.items()}
