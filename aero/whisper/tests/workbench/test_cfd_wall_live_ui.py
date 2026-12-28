"""Run-pane wall plots update in the background and retain readable snapshots."""

import os
import subprocess
import threading

import pytest

from whisper.workbench.cfd_results import CHORD_AXIS
from whisper.workbench.cfd_study_live_ui import RunIterationsFrame
from whisper.workbench.cfd_wall_live_ui import LiveWallYPlusFrame
from test_cfd_results_ui import root, clean_widgets, wait_for
from test_cfd_yplus import surface_text
from test_cfd_wall_vtu import make_volume
from test_cfd_models import native_mesh


CONFIG = {"SOLVER": "RANS", "OUTPUT_FILES": "(SURFACE_PARAVIEW_ASCII)", "OUTPUT_WRT_FREQ": "50"}


def refresh_and_wait(root, frame):
    frame.last_scan = 0
    frame.refresh_snapshot()
    wait_for(root, lambda: not frame._loading)


def test_live_updates_preserve_chord_and_last_complete_plot(root, tmp_path):
    frame = LiveWallYPlusFrame(root)
    path = tmp_path / "surface_flow.vtk"
    path.write_text(surface_text())
    frame.watch(tmp_path, CONFIG)
    refresh_and_wait(root, frame)
    assert frame.table is None  # Existing output belongs to the previous run.
    path.write_text(surface_text((1, 2, 3, 10)))
    refresh_and_wait(root, frame)
    assert frame.axis.get() == CHORD_AXIS and "max 10" in frame.metric_text.get()
    assert "50" in frame.snapshot_note.get() and "Early y+" in frame.snapshot_note.get()
    frame.chord_origin.set("1")
    frame.chord_length.set("4")
    previous = frame.table
    path.write_text(surface_text((1, 2, 3, 99)).rsplit("99", 1)[0])
    refresh_and_wait(root, frame)
    assert frame.table is previous
    assert "previous saved snapshot" in frame.message.get()
    path.write_text(surface_text((2, 3, 4, 20)))
    refresh_and_wait(root, frame)
    assert "max 20" in frame.metric_text.get()
    assert (frame.chord_origin.get(), frame.chord_length.get()) == ("1", "4")
    assert not frame.load_button.winfo_manager() and not frame.live_check.winfo_manager()


def test_transient_files_and_case_switch_do_not_mix_results(root, tmp_path):
    frame = LiveWallYPlusFrame(root)
    frame.watch(tmp_path, CONFIG)
    first = tmp_path / "surface_flow_00001.vtk"
    first.write_text(surface_text((1, 2, 3, 11)))
    refresh_and_wait(root, frame)
    frame.chord_length.set("9")
    second = tmp_path / "surface_flow_00002.vtk"
    second.write_text(surface_text((2, 3, 4, 22)))
    refresh_and_wait(root, frame)
    assert frame.table.path == second and frame.chord_length.get() == "9"
    assert "max 22" in frame.metric_text.get()
    frame.watch(tmp_path, CONFIG)
    assert frame.table is None
    refresh_and_wait(root, frame)
    assert frame.table is None


def test_hidden_tab_loads_final_output_and_keeps_existing_flow_display(root, tmp_path):
    viewer = RunIterationsFrame(root)
    viewer.start(tmp_path / "case.cfg", CONFIG)
    wall = tmp_path / "surface_flow.vtk"
    wall.write_text(surface_text())
    (tmp_path / "history.csv").write_text("Inner_Iter,CL,CD,rms[Rho]\n0,.1,.01,-4\n")
    viewer.finish("Completed")
    wait_for(root, lambda: viewer.wall_frame.table is not None)
    assert len(viewer.axes) == 3 and viewer.reader.rows[-1]["cl"] == .1
    assert viewer.axes[2].get_ylabel() == "Force (N)"
    assert viewer.wall_frame.table.path == wall
    assert viewer.live_tabs.tab(viewer.wall_frame, "text") == "Wall y+"
    viewer.start(tmp_path / "case.cfg", CONFIG)
    assert viewer.wall_frame.table is None


def test_run_watcher_uses_volume_and_matching_surface_mask(root, tmp_path):
    viewer = RunIterationsFrame(root)
    viewer.start(tmp_path / "case.cfg", {"SOLVER": "RANS", "OUTPUT_FILES": "(PARAVIEW,SURFACE_CSV)"})
    volume, _csv = make_volume(tmp_path)
    refresh_and_wait(root, viewer.wall_frame)
    assert viewer.wall_frame.table.path == volume
    assert "max 4" in viewer.wall_frame.metric_text.get()


def test_read_failure_retries_when_file_stamp_is_unchanged(root, tmp_path, monkeypatch):
    from whisper.workbench import cfd_wall_live
    frame = LiveWallYPlusFrame(root)
    frame.watch(tmp_path, CONFIG)
    (tmp_path / "surface_flow.vtk").write_text(surface_text())
    with monkeypatch.context() as blocked:
        def unavailable(_path):
            raise PermissionError("Solver has the file open")
        blocked.setattr(cfd_wall_live, "read_wall_snapshot", unavailable)
        refresh_and_wait(root, frame)
    assert frame.table is None
    refresh_and_wait(root, frame)
    assert frame.table is not None


def test_completion_queues_final_snapshot_behind_in_progress_read(root, tmp_path, monkeypatch):
    from whisper.workbench import cfd_wall_live
    viewer = RunIterationsFrame(root)
    viewer.start(tmp_path / "case.cfg", CONFIG)
    first = tmp_path / "surface_flow_00001.vtk"
    first.write_text(surface_text())
    entered, release = threading.Event(), threading.Event()
    read = cfd_wall_live.read_wall_snapshot

    def delayed(path):
        if path == first:
            entered.set()
            assert release.wait(timeout=5)
        return read(path)

    monkeypatch.setattr(cfd_wall_live, "read_wall_snapshot", delayed)
    viewer.wall_frame.refresh_snapshot()
    assert entered.wait(timeout=5)
    final = tmp_path / "surface_flow_00002.vtk"
    final.write_text(surface_text((1, 2, 3, 44)))
    try:
        viewer.finish("Completed")
        assert viewer.wall_frame._final_pending
    finally:
        release.set()
    wait_for(root, lambda: viewer.wall_frame.table is not None and viewer.wall_frame.table.path == final)
    assert "max 44" in viewer.wall_frame.metric_text.get()


@pytest.mark.parametrize("config,reason", [
    ({"SOLVER": "EULER"}, "inviscid"),
    ({"SOLVER": "RANS", "OUTPUT_FILES": "(RESTART,PARAVIEW)"}, "Enable surface output"),
    ({"SOLVER": "RANS", "OUTPUT_FILES": "(SURFACE_PARAVIEW,SURFACE_CSV)"}, "Enable surface output"),
])
def test_unavailable_configuration_explains_required_action(root, tmp_path, config, reason):
    frame = LiveWallYPlusFrame(root)
    frame.watch(tmp_path, config)
    assert frame.watcher is None and reason in frame.message.get()


@pytest.mark.skipif(not os.environ.get("WHISPER_TEST_SU2"), reason="Native SU2 not configured")
def test_visible_wall_tab_updates_before_native_solver_finishes(root, native_mesh):
    from whisper.workbench.cfd_run import DEFAULT_CONFIG, parse_config, update_config
    folder, _settings = native_mesh
    path = folder / "live_wall.cfg"
    text = update_config(DEFAULT_CONFIG, {
        "SOLVER": "RANS", "KIND_TURB_MODEL": "SST", "INIT_OPTION": "REYNOLDS",
        "REYNOLDS_NUMBER": "1000000", "REYNOLDS_LENGTH": "1",
        "MARKER_EULER": "(NONE)", "MARKER_HEATFLUX": "(airfoil, 0.0)",
        "CONV_NUM_METHOD_FLOW": "ROE", "MUSCL_FLOW": "YES", "CFL_NUMBER": "1",
        "MACH_NUMBER": ".1", "AOA": "4", "ITER": "100000", "CONV_STARTITER": "100001",
        "OUTPUT_FILES": "(SURFACE_PARAVIEW_ASCII)", "OUTPUT_WRT_FREQ": "100",
        "SURFACE_FILENAME": "live_wall", "VOLUME_OUTPUT": "(COORDINATES,PRIMITIVE)",
    })
    path.write_text(text)
    viewer = RunIterationsFrame(root)
    viewer.pack(fill="both", expand=True)
    viewer.start(path, parse_config(text))
    viewer.live_tabs.select(viewer.wall_frame)
    root.geometry("1280x900")
    root.deiconify()
    try:
        with (folder / "native-live.log").open("w") as log:
            process = subprocess.Popen([os.environ["WHISPER_TEST_SU2"], "--threads", "1", str(path)],
                cwd=folder, stdout=log, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                # The normal 250 ms Run-pane timer drives this load. No finish()
                # or manual refresh is involved, and SU2 is still calculating.
                wait_for(root, lambda: viewer.wall_frame.table is not None or process.poll() is not None)
                assert process.poll() is None, (folder / "native-live.log").read_text()
                assert viewer.wall_frame.table is not None
                assert len(viewer.wall_frame.table.rows) > 10
                assert viewer.wall_frame.table.spatial
                assert "Valid y+ points" in viewer.wall_frame.metric_text.get()
            finally:
                if process.poll() is None:
                    process.terminate()
                process.wait(timeout=10)
    finally:
        root.withdraw()
