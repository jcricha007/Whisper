"""Real Tk tests for workspace-local file selection and path retirement."""
from test_cfd_study_setup import root, ui
from whisper.workbench import cfd_session
from whisper.workbench.plate_ui import PlatePane
from whisper.workbench.project_setup_ui import SetupDialog
from whisper.workbench.supersonic_ui import SupersonicFrame
from whisper.workbench.wing_flow_ui import WingFlowPane
from whisper.workbench.wing_flow_study_ui import WingFlowStudyPane
from whisper.workbench.wing_study_ui import WingStudyPane
from whisper.workbench.wing_ui import WingPane
from whisper.workbench.workspace_paths import offer_wing_mesh


def pane(ui, kind):
    return next(p for p in ui.qualification_frame.benchmark_notebook.winfo_children()
                if isinstance(p, kind))


def test_typed_and_browsed_executables_are_shared_in_both_directions(ui, monkeypatch):
    plate = pane(ui, PlatePane)
    ui.run_su2_executable.set("solver path A")
    assert ui.qualification_frame.wedge_executable.get() == plate.exe.get() == "solver path A"
    monkeypatch.setattr("tkinter.filedialog.askopenfilename", lambda **kw: "solver path B")
    plate.choose_solver()
    assert ui.project_frame.executable.get() == ui.run_su2_executable.get() == "solver path B"
    ui.qualification_frame.wedge_executable.set("")
    assert not plate.exe.get() and not ui.run_su2_executable.get()
    assert ui.view_paraview_executable.get() != "solver path B"


def test_mesh_and_case_parent_survive_dimension_changes_and_restore(ui, root):
    ui.transfer_frame.mesh.set("from transfer.su2")
    ui.transfer_frame.output.set("case folder")
    ui.dimension.set("3D")
    ui._refresh_tabs()
    assert ui.run3d_frame.mesh.get() == "from transfer.su2"
    assert ui.run3d_frame.output.get() == "case folder"
    ui.run3d_frame.mesh.set("saved.su2")
    assert ui.transfer_frame.mesh.get() == "saved.su2"
    assert not ui.run_mesh_path.get()
    payload = cfd_session.capture_session(ui)
    ui.transfer_frame.mesh.set("other.su2")
    cfd_session.restore_session(ui, payload)
    assert ui.run3d_frame.mesh is ui.transfer_frame.mesh
    assert ui.transfer_frame.mesh.get() == "saved.su2"
    ui.transfer_frame.mesh.set("")
    assert not ui.run3d_frame.mesh.get()


def test_mesh_edits_invalidate_dialog_confirmations_and_release_traces(ui, root):
    mesh = ui.transfer_frame.mesh
    before = mesh.trace_info()
    mesh.set("initial.su2")
    dialog = SetupDialog(ui.project_frame)
    legacy = SupersonicFrame(root, ui)
    assert dialog.values["mesh"].get() == legacy.variables["mesh"].get() == "initial.su2"
    dialog.confirm.set(True)
    legacy.frame_confirmed.set(True)
    legacy.viscous_reviewed.set(True)
    mesh.set("replacement.su2")
    assert not any(v.get() for v in (dialog.confirm, legacy.frame_confirmed, legacy.viscous_reviewed))
    legacy.destroy()
    dialog.destroy()
    assert mesh.trace_info() == before


def test_study_workspace_shares_only_matching_folders(ui):
    ui.study_frame.output.set("results")
    assert ui.mesh_study_frame.output.get() == "results"
    ui.mesh_study_frame.output.set("other")
    assert ui.study_frame.output.get() == "other"
    payload = cfd_session.capture_session(ui)
    payload["state"]["studies"]["mesh_study_frame"]["output"] = "separate"
    cfd_session.restore_session(ui, payload)
    ui.study_frame.output.set("edited")
    assert ui.mesh_study_frame.output.get() == "separate"
    assert ui.transfer_frame.output.get() != "edited"


def test_m6_fields_are_shared_between_mesh_and_flow_studies_only(ui, root):
    pane(ui, WingPane).runtime.set("/opt/openfoam")
    assert pane(ui, WingStudyPane).runtime.get() == "/opt/openfoam"
    flow = pane(ui, WingFlowPane)
    study = WingFlowStudyPane(root, ui.qualification_frame)
    offer_wing_mesh(ui.qualification_frame, "mesh capture")
    assert flow.source.get() == study.source.get() == "mesh capture"
    study.source.set("different capture")
    offer_wing_mesh(ui.qualification_frame, "late export")
    assert flow.source.get() == "different capture"
    assert not ui.transfer_frame.mesh.get()
    study.destroy()


def test_saved_airfoil_mesh_fills_only_an_empty_2d_run(ui, tmp_path, monkeypatch):
    from whisper.workbench.cfd_mesh import MeshSettings
    progress = ui.mesh_progress
    mesh = progress.drafts.begin() / "mesh.su2"
    mesh.write_text("saved airfoil data")
    progress.drafts.promote(mesh, MeshSettings(), mesh.name)
    progress.destination = tmp_path / "default.su2"
    saved = tmp_path / "saved.su2"
    monkeypatch.setattr("tkinter.filedialog.asksaveasfilename", lambda **kw: str(saved))
    active = ui.notebook.select()
    progress.save_mesh()
    assert ui.run_mesh_path.get() == str(saved.resolve())
    assert ui.notebook.select() == active and ui.run_process is None
    assert not ui.transfer_frame.mesh.get()
