"""3D STEP meshing, isolated-worker and success-only Run handoff checks."""
from dataclasses import asdict, replace
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import subprocess
import time
import unittest
from unittest.mock import Mock, patch

from whisper.workbench.cfd_mesh3d import (Mesh3dSettings, domain_bounds, generate_step_mesh, is_farfield_surface,
                               validate_mesh_result, validate_settings, worker_command)
from whisper.workbench.cfd_mesh3d_ui import Mesh3dFrame
from whisper.workbench.cfd_mesh_drafts import MeshDraftStore
from whisper.workbench.cfd_run3d_ui import Run3dFrame
from whisper.workbench.cfd_transfer import digest, inspect_3d_mesh
from test_cfd_transfer import MESH


class Variable:
    def __init__(self, value):
        self.value = value
    def get(self):
        return self.value
    def set(self, value):
        self.value = value


class Mesh3dTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.mesh = self.root / "mesh.su2"
        self.mesh.write_text(MESH)
        self.settings = Mesh3dSettings(farfield_marker="outer")
        self.result = {"status": "completed", "job_id": "current", "mesh_path": str(self.mesh),
                       "mesh_sha256": digest(self.mesh), "settings": asdict(self.settings), "topology": inspect_3d_mesh(self.mesh)}

    def test_domain_scaling_and_outer_face_classification(self):
        bounds, length = domain_bounds((0, -1, 0, 1, 1, .2), self.settings)
        self.assertEqual(length, 2)
        self.assertEqual(bounds, (-6, -7, -6, 13, 7, 6.2))
        self.assertTrue(is_farfield_surface((-6, -7, -6, -6, 7, 6.2), bounds, 1e-6))
        self.assertFalse(is_farfield_surface((0, -1, 0, 1, 1, .2), bounds, 1e-6))
        for settings in (replace(self.settings, wall_marker="NONE"), replace(self.settings, minimum_quality=-1),
                         replace(self.settings, max_nodes=0), replace(self.settings, farfield_size_mm=1.0)):
            with self.assertRaises(ValueError):
                validate_settings(settings)

    def test_default_budget_is_admitted_by_windows_mesher(self):
        from whisper.mesh_capsule import validate_mesh_request
        settings = Mesh3dSettings()
        validate_mesh_request(dict(protocol=1, operation='mesh3d', job_id='default',
            source_sha256='a'*64, settings=asdict(settings)), 'a'*64)
        self.assertEqual(settings.curvature_points, 60)

    def frame(self):
        return SimpleNamespace(mesh=Variable("previous-good.su2"), walls=Variable("old-wall"),
            farfield=Variable("old-farfield"), symmetry=Variable("old-symmetry"), output=Variable("chosen-case-folder"),
            prepared={"old": True}, config_path="old-case.cfg", host=SimpleNamespace(_run3d_config_path="old-case.cfg"),
            message=Mock(), inputs={"REF_AREA": Variable("1.2")})

    def test_success_populates_mesh_and_markers_without_changing_physics(self):
        frame = self.frame()
        Run3dFrame.accept_generated_mesh(frame, self.result, expected_job_id="current", expected_previous_mesh="previous-good.su2")
        self.assertEqual(frame.mesh.get(), str(self.mesh.resolve()))
        self.assertEqual(frame.walls.get(), "aircraft")
        self.assertEqual(frame.farfield.get(), "outer")
        self.assertEqual(frame.symmetry.get(), "")
        self.assertEqual(frame.inputs["REF_AREA"].get(), "1.2")
        self.assertEqual(frame.output.get(), "chosen-case-folder")
        self.assertIsNone(frame.config_path)
        self.assertIsNone(frame.host._run3d_config_path)

    def test_failed_stale_changed_and_user_replaced_meshes_preserve_good_run_state(self):
        for changes in ({"status": "failed"}, {"job_id": "stale"}, {"mesh_sha256": "wrong"},
                        {"mesh_path": str(self.root / "missing.su2")}, {"topology": {}}):
            frame = self.frame()
            with self.subTest(changes=changes), self.assertRaises((ValueError, OSError)):
                Run3dFrame.accept_generated_mesh(frame, dict(self.result, **changes), expected_job_id="current")
            self.assertEqual(frame.mesh.get(), "previous-good.su2")
            self.assertEqual(frame.config_path, "old-case.cfg")
            self.assertEqual(frame.walls.get(), "old-wall")
        frame = self.frame()
        with self.assertRaises(ValueError):
            Run3dFrame.accept_generated_mesh(frame, self.result, expected_previous_mesh="selection-at-start.su2")
        self.assertEqual(frame.mesh.get(), "previous-good.su2")

    def test_source_and_frozen_worker_commands(self):
        path = self.root / "request.json"
        with patch("whisper.workbench.cfd_mesh3d.sys.frozen", False, create=True):
            self.assertIn("whisper.workbench.cfd_mesh3d", worker_command(path))
        with patch("whisper.workbench.cfd_mesh3d.sys.frozen", True, create=True):
            self.assertEqual(worker_command(path)[1:], ["--mesh3d-worker", str(path)])
        launcher_path = Path(__file__).resolve().parents[1] / "packaging" / "whisper_launcher.py"
        spec = importlib.util.spec_from_file_location("mesh_launcher_test", launcher_path)
        launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(launcher)
        with patch("sys.argv", ["app.exe", "--mesh3d-worker", str(path)]), patch("whisper.workbench.cfd_mesh3d.main", return_value=0) as main:
            self.assertEqual(launcher.main(), 0)
            main.assert_called_once_with([str(path)])

    def test_completion_handoff_and_cancel_poll_without_solver(self):
        (self.root / "result.json").write_text(json.dumps(self.result))
        for cancelled, result, exit_code, ready in ((False, self.result, 0, True),
                (True, self.result, 0, False), (False, {"status": "failed", "reason": "Bad CAD"}, 1, False),
                (False, dict(self.result, job_id="stale"), 0, False)):
            (self.root / "result.json").write_text(json.dumps(result))
            process = Mock()
            process.poll.return_value = exit_code
            host = SimpleNamespace(run_process=process, run3d_frame=Mock(), notebook=Mock(), run_tab=object())
            frame = SimpleNamespace(directory=self.root, process=process, append=Mock(), bar=Mock(), cancel_button=Mock(), host=host,
                started=time.monotonic(), captured_settings=self.settings, cancelled=cancelled,
                message=Variable(""), start_button=Mock(), job_id="current", previous_run_mesh="previous-good.su2",
                drafts=MeshDraftStore("3d"), refresh_buttons=Mock())
            try:
                if exit_code != 0:
                    raise ValueError(result["reason"])
                snapshot = validate_mesh_result(result, expected_job_id="current")
                outcome = (result, snapshot, None)
            except ValueError as exc:
                outcome = (None, None, str(exc))
            Mesh3dFrame.complete(frame, outcome)
            self.assertFalse(host.run3d_frame.apply_generated_mesh.called)
            self.assertFalse(host.notebook.select.called)
            self.assertEqual(frame.drafts.path is not None, ready)
            self.assertIsNone(host.run_process)


@unittest.skipUnless(importlib.util.find_spec("gmsh"), "Gmsh is not installed; no dependency install performed")
class RealGmshMesh3dTests(unittest.TestCase):
    def test_small_real_solid_step_to_su2_in_metres(self):
        import gmsh
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "solid.step"
            gmsh.initialize(interruptible=False)
            try:
                gmsh.option.setNumber("General.Terminal", 0)
                gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
                gmsh.model.add("closed_box_mm")
                gmsh.model.occ.addBox(0, 0, 0, 1000, 200, 100)
                gmsh.model.occ.synchronize()
                gmsh.write(str(source))
            finally:
                gmsh.finalize()
            settings = Mesh3dSettings(upstream_lengths=.5, downstream_lengths=.5, lateral_lengths=.5, vertical_lengths=.5,
                body_size_mm=150.0, farfield_size_mm=600.0, curvature_points=8, distance_sampling=5,
                max_nodes=10000, max_cells=40000, max_seconds=30)
            events = []
            result = generate_step_mesh(source, root / "generated", settings, job_id="real", emit=events.append)
            path, _, topology = validate_mesh_result(result, expected_job_id="real")
            self.assertEqual(topology["dimension"], 3)
            self.assertEqual(set(topology["markers"]), {"aircraft", "farfield"})
            self.assertLess(topology["cells"], 40000)
            self.assertAlmostEqual(result["body_bounds_m"][3] - result["body_bounds_m"][0], 1, places=5)
            self.assertGreater(result["minimum_signed_quality"], 0)
            self.assertTrue(path.is_file())
            self.assertTrue(any("tetrahedral" in event["stage"] for event in events))
            print(f"Real 3D test mesh: {topology['nodes']} nodes, {topology['cells']} tetrahedra, min signed quality {result['minimum_signed_quality']:.3f}")
            worker_folder = root / "worker"
            worker_folder.mkdir()
            request_path = worker_folder / "request.json"
            request_path.write_text(json.dumps({"source": str(source), "settings": asdict(settings), "job_id": "worker"}))
            environment = os.environ.copy()
            environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src") + os.pathsep + environment.get("PYTHONPATH", "")
            completed = subprocess.run(worker_command(request_path), cwd=worker_folder, env=environment,
                capture_output=True, text=True, timeout=30, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("Info", completed.stdout)
            self.assertIn("Meshing", completed.stdout)
            worker_result = json.loads((worker_folder / "result.json").read_text())
            validate_mesh_result(worker_result, expected_job_id="worker")
            self.assertTrue((worker_folder / "events.jsonl").is_file())
            with self.assertRaises(ValueError):
                generate_step_mesh(source, root / "generated", settings, job_id="overwrite")
            with self.assertRaises(RuntimeError):
                generate_step_mesh(source, root / "limited", replace(settings, max_nodes=1), job_id="limit")
            self.assertFalse((root / "limited" / "mesh.su2").exists())

    def test_open_surface_step_is_rejected_without_mesh_output(self):
        import gmsh
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "open_surface.step"
            gmsh.initialize(interruptible=False)
            try:
                gmsh.option.setNumber("General.Terminal", 0)
                gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
                gmsh.model.add("surface_only")
                gmsh.model.occ.addRectangle(0, 0, 0, 1000, 200)
                gmsh.model.occ.synchronize()
                gmsh.write(str(source))
            finally:
                gmsh.finalize()
            original = digest(source)
            with self.assertRaises(Exception):
                generate_step_mesh(source, root / "rejected", Mesh3dSettings(), job_id="open")
            self.assertFalse((root / "rejected" / "mesh.su2").exists())
            self.assertEqual(digest(source), original)


class HiddenMesh3dUiTests(unittest.TestCase):
    def setUp(self):
        import tkinter as tk
        from tkinter import ttk
        try:
            self.root = tk.Tk()
            self.root.withdraw()
        except tk.TclError as exc:
            self.skipTest(f"Tk unavailable: {exc}")
        self.addCleanup(self.root.destroy)
        notebook = ttk.Notebook(self.root)
        mesh_tab, run_tab = ttk.Frame(notebook), ttk.Frame(notebook)
        notebook.add(mesh_tab, text="Mesh")
        notebook.add(run_tab, text="Run")
        self.host = SimpleNamespace(container=self.root, notebook=notebook, run_tab=run_tab, run_process=None,
            _optimization_running=lambda: False, _choose_executable=Mock(),
            run_su2_executable=tk.StringVar(self.root, "SU2_CFD"), run_mpi_executable=tk.StringVar(self.root, "mpiexec"),
            run_execution_mode=tk.StringVar(self.root, "serial"), run_processes=tk.StringVar(self.root, "2"),
            run_openmp_enabled=tk.BooleanVar(self.root, False), run_threads=tk.StringVar(self.root, "4"))
        self.host.run3d_frame = Run3dFrame(run_tab, self.host)
        self.frame = Mesh3dFrame(mesh_tab, self.host)

    def test_every_mesh_parameter_has_working_help_without_changing_inputs(self):
        from whisper.workbench.cfd_3d_help import MESH3D_HELP
        expected = (set(asdict(Mesh3dSettings())) - {"layer_geometry_policy"}) | {"source", "output"}
        self.assertEqual(set(self.frame.help_buttons), expected)
        before = {key: var.get() for key, var in self.frame.settings.items()}
        with patch("whisper.workbench.cfd_mesh3d_ui.messagebox.showinfo") as show:
            for key, button in self.frame.help_buttons.items():
                with self.subTest(parameter=key):
                    button.invoke()
                    self.assertEqual(show.call_args.args, ("3D mesh setting help", MESH3D_HELP[key]))
                    self.assertIs(show.call_args.kwargs["parent"], self.frame)
        self.assertEqual(before, {key: var.get() for key, var in self.frame.settings.items()})
        self.assertEqual(self.frame.optimize.get(), True)
        source = self.frame.field_rows["source"]
        help_button = self.frame.help_buttons["source"]
        self.assertIs(help_button.master, source.title)
        self.assertEqual(help_button.winfo_manager(), "pack")
        self.assertIs(source.browse.master, source.controls)
        self.assertNotEqual(source.browse.grid_info()["column"], source.widget.grid_info()["column"])

    def test_feature_options_hide_and_restore_typed_settings_and_drafts(self):
        for key in self.frame.feature_visibility:
            self.assertFalse(self.frame.field_rows[key].winfo_manager())
        self.frame.settings["edge_size_mm"].set("unfinished")
        self.assertFalse(self.frame.collect_settings().refine_edges)
        self.frame.settings["refine_edges"].set(True)
        self.assertTrue(self.frame.field_rows["edge_size_mm"].winfo_manager())
        self.assertTrue(self.frame.field_rows["feature_transition_mm"].winfo_manager())
        self.frame.settings["edge_size_mm"].set(".5")
        self.assertEqual(self.frame.collect_settings().edge_size_mm, .5)
        self.assertIs(self.frame.collect_settings().refine_edges, True)
        self.frame.settings["refine_edges"].set(False)
        self.assertEqual(self.frame.settings["edge_size_mm"].get(), ".5")
        self.assertFalse(self.frame.field_rows["feature_transition_mm"].winfo_manager())
        self.frame.settings["refine_narrow_features"].set(True)
        self.assertTrue(self.frame.field_rows["narrow_feature_width_mm"].winfo_manager())
        self.assertTrue(self.frame.field_rows["feature_transition_mm"].winfo_manager())
        self.assertIs(self.frame.collect_settings().refine_narrow_features, True)


    @unittest.skipIf(os.name == "nt", "Legacy Popen start is POSIX-only; owned Windows STEP controls have dedicated lifecycle tests.")
    def test_new_mesh_ui_start_snapshots_inputs_and_locks_shared_execution_mock_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "solid.step"
            source.write_text("Mock CAD file; worker launch is mocked")
            self.frame.source.set(str(source))
            self.frame.output.set(str(root))
            self.frame.settings["layer_mode"].set("tetrahedra")
            self.frame.settings["layer_geometry_policy"].set("checked_cad")
            self.host.run3d_frame.mesh.set("previous-good.su2")
            self.frame.after = Mock()
            with patch("whisper.workbench.cfd_mesh3d_ui.importlib.util.find_spec", return_value=True), patch("whisper.workbench.cfd_mesh3d_ui.subprocess.Popen") as spawn:
                spawn.return_value.poll.return_value = 0
                self.frame.start()
                spawn.assert_called_once()
                self.assertIs(self.host.run_process, spawn.return_value)
                self.assertEqual(self.frame.previous_run_mesh, "previous-good.su2")
                captured = json.loads((self.frame.directory / "request.json").read_text())
                self.assertEqual(captured["settings"], asdict(self.frame.collect_settings()))
                self.assertEqual(captured["job_id"], self.frame.job_id)
                self.assertEqual(self.host.run3d_frame.mesh.get(), "previous-good.su2")
                self.assertTrue(self.frame.start_button.instate(["disabled"]))
                self.frame.cancel()


    def test_all_mesh_lengths_are_mm_and_only_domain_padding_uses_L(self):
        self.assertNotIn("layer_geometry_policy", self.frame.field_rows)
        self.assertEqual(self.frame.collect_settings().layer_geometry_policy, "gmsh")
        for key in ("body_size_mm", "farfield_size_mm", "refinement_distance_mm",
                    "first_layer_height_mm", "layer_total_thickness_mm"):
            self.assertIn("(mm)", self.frame.field_rows[key].label.cget("text"))
        for key in ("upstream_lengths", "downstream_lengths", "lateral_lengths", "vertical_lengths"):
            self.assertIn("(L)", self.frame.field_rows[key].label.cget("text"))

    def test_partial_air_mesh_can_be_inspected_but_is_not_marked_ready_for_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = self.frame.drafts.begin()
            mesh = directory / "mesh.su2"
            mesh.write_text(MESH)
            settings = Mesh3dSettings(farfield_marker="outer")
            result = dict(status="incomplete", job_id="partial", mesh_path=str(mesh),
                mesh_sha256=digest(mesh), settings=asdict(settings), topology=inspect_3d_mesh(mesh),
                reason="Gmsh left the fluid core unmeshed.")
            snapshot = validate_mesh_result(result, allow_incomplete=True)
            self.frame.complete((result, snapshot, None))
            self.assertIn("Incomplete fluid mesh", self.frame.message.get())
            self.assertFalse(self.frame.preview_button.instate(["disabled"]))
            self.assertFalse(self.frame.save_button.instate(["disabled"]))
            self.frame.drafts.save(Path(temporary)/"partial.su2")
            self.frame.refresh_buttons()
            self.assertTrue(self.frame.load_button.instate(["disabled"]))
            before = self.host.run3d_frame.mesh.get()
            with patch.object(self.frame, "_error") as error:
                self.frame.use_latest()
                error.assert_called_once()
            self.assertEqual(self.host.run3d_frame.mesh.get(), before)

    def test_wheel_scrolls_over_parameters_without_editing_choices_or_other_panels(self):
        from tkinter import ttk
        self.root.attributes("-alpha", 0)
        self.root.geometry("900x300")
        self.host.notebook.pack(fill="both", expand=True)
        self.frame.pack(fill="both", expand=True)
        self.root.deiconify()
        self.root.update()
        before = {key: variable.get() for key, variable in self.frame.settings.items()}
        pages = (("Geometry", (self.frame.field_rows["source"].label,)),
                 ("Refinement", (self.frame.field_rows["body_size_mm"].widget, self.frame.help_buttons["body_size_mm"])),
                 ("Quality & limits", (self.frame.field_rows["algorithm_3d"].widget,)))
        for title, controls in pages:
            page = self.frame.parameter_pages[title]
            self.frame.tabs.select(page)
            self.root.update()
            canvas = page.canvas
            for widget in controls:
                canvas.yview_moveto(0)
                self.root.update()
                widget.event_generate("<MouseWheel>", delta=-120)
                self.root.update()
                down = canvas.yview()[0]
                self.assertGreater(down, 0)
                widget.event_generate("<MouseWheel>", delta=120)
                self.root.update()
                self.assertLess(canvas.yview()[0], down)
        self.assertEqual(before, {key: variable.get() for key, variable in self.frame.settings.items()})
        canvas.yview_moveto(.5)
        positions = {title: page.canvas.yview() for title, page in self.frame.parameter_pages.items()}
        unrelated = ttk.Entry(self.root)
        unrelated.pack()
        self.root.update()
        unrelated.event_generate("<MouseWheel>", delta=-120)
        self.root.update()
        self.assertEqual({title: page.canvas.yview() for title, page in self.frame.parameter_pages.items()}, positions)
        self.root.withdraw()

    def test_saving_completed_mesh_fills_empty_run_without_switching_pages(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            path = directory / "mesh.su2"
            path.write_text(MESH)
            settings = Mesh3dSettings(farfield_marker="outer")
            result = {"status": "completed", "job_id": "current", "mesh_path": str(path),
                      "mesh_sha256": digest(path), "settings": asdict(settings), "topology": inspect_3d_mesh(path)}
            (directory / "result.json").write_text(json.dumps(result))
            self.frame.directory = directory
            self.frame.started = time.monotonic()
            self.frame.captured_settings = settings
            self.frame.job_id = "current"
            self.frame.previous_run_mesh = ""
            self.frame.event_offset = self.frame.log_offset = 0
            self.frame.process = Mock()
            self.frame.process.poll.return_value = 0
            self.host.run_process = self.frame.process
            self.frame.poll()
            deadline = time.monotonic() + 10
            while self.frame.process is not None and time.monotonic() < deadline:
                self.host.container.winfo_toplevel().update()
                time.sleep(.01)
            self.assertIsNone(self.frame.process)
            self.assertEqual(self.host.run3d_frame.mesh.get(), "")
            self.assertNotEqual(self.host.notebook.select(), str(self.host.run_tab))
            self.assertTrue(self.frame.load_button.instate(["disabled"]))
            with patch.object(self.frame, "_error") as error:
                self.frame.use_latest()
                error.assert_called_once()
            saved = directory / "chosen.su2"
            with patch("whisper.workbench.cfd_mesh3d_ui.filedialog.asksaveasfilename", return_value=str(saved)):
                self.frame.save_mesh()
            self.assertEqual(self.host.run3d_frame.mesh.get(), str(saved.resolve()))
            self.assertNotEqual(self.host.notebook.select(), str(self.host.run_tab))
            self.assertEqual(saved.read_text(), MESH)
            self.frame.use_latest()
            self.assertEqual(self.host.run3d_frame.mesh.get(), str(saved.resolve()))
            self.assertEqual(self.host.run3d_frame.walls.get(), "aircraft")
            self.assertEqual(self.host.run3d_frame.farfield.get(), "outer")
            self.assertEqual(self.host.run3d_frame.output.get(), str(saved.parent.resolve()))
            self.assertEqual(self.host.notebook.select(), str(self.host.run_tab))
            self.assertIsNone(self.host.run_process)


if __name__ == "__main__":
    unittest.main()
