"""Standalone 3D generation and new Run tab tests; never execute SU2."""
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from whisper.workbench.cfd_run import parse_config
from whisper.workbench.cfd_run3d import build_run3d_case, read_design_references, suggest_boundary_assignments
from whisper.workbench.cfd_transfer import write_3d_case
from whisper.workbench.cfd_run3d_ui import Run3dFrame
from whisper.workbench.cfd_transfer_ui import TransferFrame
from test_cfd_transfer import MESH


class Standalone3dTests(unittest.TestCase):
    def test_design_import_reads_saved_reference_area_and_mac(self):
        path = self.root / "design.yaml"
        path.write_text("wing: {reference_area_m2: 0.33, mean_aerodynamic_chord_m: 0.5693088615370226}")
        self.assertEqual(read_design_references(path), {"REF_AREA": "0.33", "REF_LENGTH": "0.5693088615370226"})

    def test_design_import_rejects_missing_invalid_and_unsafe_yaml(self):
        path = self.root / "design.yaml"
        for text in ("[]", "wing: []", "wing: {}", "wing: [", "!!python/object:danger {}",
                     "wing: {reference_area_m2: 1, mean_aerodynamic_chord_m: 0}",
                     "wing: {reference_area_m2: .nan, mean_aerodynamic_chord_m: 1}",
                     "wing: {reference_area_m2: true, mean_aerodynamic_chord_m: 1}",
                     "wing: {reference_area_m2: 1, mean_aerodynamic_chord_m: .inf}"):
            with self.subTest(text=text):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    read_design_references(path)

    def test_marker_suggestions_preserve_names_and_leave_unknown_roles_unassigned(self):
        assignments, unknown = suggest_boundary_assignments(
            ["Aircraft", "wing-left", "FAR_FIELD", "outer", "Symmetry_Y", "surface7", "outer_wall"])
        self.assertEqual(assignments, {"wall": ["Aircraft", "wing-left"],
                                      "farfield": ["FAR_FIELD", "outer"], "symmetry": ["Symmetry_Y"]})
        self.assertEqual(unknown, ["surface7", "outer_wall"])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.mesh = self.root / "wing mesh.su2"
        self.mesh.write_text(MESH)
        self.inputs = {"REF_AREA": "1.2", "REF_LENGTH": ".7"}

    def build(self, **options):
        inputs = dict(self.inputs, **options.pop("inputs", {}))
        return build_run3d_case(self.mesh, inputs, walls=["aircraft"], farfield=["outer"], symmetry=[], **options)

    def test_euler_has_no_2d_or_calibration_dependency(self):
        text, audit = self.build()
        cfg = parse_config(text)
        self.assertEqual(cfg["SOLVER"], "EULER")
        self.assertEqual(cfg["KIND_TURB_MODEL"], "NONE")
        self.assertEqual(cfg["MARKER_EULER"], "( aircraft )")
        self.assertEqual(cfg["MARKER_HEATFLUX"], "( NONE )")
        self.assertEqual(cfg["INIT_OPTION"], "TD_CONDITIONS")
        self.assertEqual(cfg["REF_AREA"], "1.2")
        self.assertNotIn("REYNOLDS_NUMBER", cfg)
        self.assertNotIn("source_profile", audit)
        self.assertEqual(audit["kind"], "whisper_3d_case")
        folder = self.root / "standalone"
        write_3d_case(folder, self.mesh, text, audit)
        self.assertTrue((folder / "case.json").is_file())
        self.assertFalse((folder / "transfer.json").exists())

    def test_rans_reynolds_and_sst_inputs_and_isothermal_wall(self):
        text, audit = self.build(inputs={"SOLVER": "RANS", "KIND_TURB_MODEL": "SST", "REYNOLDS_LENGTH": ".7",
                                        "FREESTREAM_TURBULENCEINTENSITY": ".02", "SIDESLIP_ANGLE": "3"},
                                 wall_mode="isothermal", wall_temperature="300")
        cfg = parse_config(text)
        self.assertEqual(cfg["INIT_OPTION"], "REYNOLDS")
        self.assertNotIn("FREESTREAM_PRESSURE", cfg)
        self.assertEqual(cfg["REYNOLDS_LENGTH"], "0.7")
        self.assertEqual(cfg["FREESTREAM_TURBULENCEINTENSITY"], "0.02")
        self.assertEqual(cfg["MARKER_ISOTHERMAL"], "( aircraft, 300 )")
        self.assertNotIn("FREESTREAM_NU_FACTOR", cfg)
        self.assertTrue(any("pressure input is inactive" in value for value in audit["warnings"]))

    def test_laminar_td_conditions_and_output_selection(self):
        text, _ = self.build(inputs={"SOLVER": "NAVIER_STOKES", "INIT_OPTION": "TD_CONDITIONS",
                                    "FREESTREAM_PRESSURE": "85000", "CONV_NUM_METHOD_FLOW": "JST"},
                             output_fields=False, output_surface=True, output_restart=False)
        cfg = parse_config(text)
        self.assertEqual(cfg["MARKER_HEATFLUX"], "( aircraft, 0.0 )")
        self.assertEqual(cfg["MUSCL_FLOW"], "NO")
        self.assertEqual(cfg["FREESTREAM_PRESSURE"], "85000")
        self.assertNotIn("REYNOLDS_NUMBER", cfg)
        self.assertEqual(cfg["OUTPUT_FILES"], "( SURFACE_PARAVIEW_ASCII, SURFACE_CSV )")
        self.assertEqual(cfg["HISTORY_WRT_FREQ_INNER"], "1")

    def test_incompressible_sst_transition_submits_only_active_inputs(self):
        text, audit = self.build(inputs={"SOLVER": "INC_RANS", "KIND_TURB_MODEL": "SST",
            "KIND_TRANS_MODEL": "LM", "INC_SPEED": "25", "AOA": "5", "SIDESLIP_ANGLE": "3",
            "CONV_NUM_METHOD_FLOW": "FDS", "MACH_NUMBER": "", "REYNOLDS_LENGTH": "",
            "GAMMA_VALUE": "", "FREESTREAM_TEMPERATURE": ""})
        cfg = parse_config(text)
        self.assertEqual(cfg["KIND_TRANS_MODEL"], "LM")
        self.assertEqual(cfg["SST_OPTIONS"], "V2003m")
        self.assertEqual(cfg["LM_OPTIONS"], "MENTER_LANGTRY")
        self.assertIn("RMS_PRESSURE", cfg["CONV_FIELD"])
        self.assertIn("RMS_RE_THETA_T", cfg["CONV_FIELD"])
        self.assertEqual(cfg["INC_ENERGY_EQUATION"], "NO")
        self.assertNotIn("MACH_NUMBER", cfg)
        self.assertNotIn("REYNOLDS_NUMBER", cfg)
        self.assertNotIn("INC_SPEED", cfg)
        self.assertNotIn("SA_OPTIONS", cfg)
        self.assertNotIn("MACH_NUMBER", audit["settings"])
        self.assertFalse(any(value is None for value in audit["settings"].values()))
        from whisper.workbench.cfd_models import velocity_state
        speed, alpha = velocity_state(cfg, ndim=3)
        self.assertAlmostEqual(speed, 25)
        self.assertAlmostEqual(alpha, 5)

    def test_jst_mat_parameters_and_inactive_upwind_values(self):
        text, audit = self.build(inputs={"CONV_NUM_METHOD_FLOW": "JST_MAT",
            "JST_SENSOR_COEFF": "(.3,.01)", "ENTROPY_FIX_COEFF": ".1",
            "CENTRAL_JACOBIAN_FIX_FACTOR": "8", "MUSCL_FLOW": "invalid inactive value",
            "SLOPE_LIMITER_FLOW": "invalid inactive limiter"})
        cfg = parse_config(text)
        self.assertEqual(cfg["CONV_NUM_METHOD_FLOW"], "JST_MAT")
        self.assertEqual(cfg["JST_SENSOR_COEFF"], "( 0.3, 0.01 )")
        self.assertEqual(cfg["ENTROPY_FIX_COEFF"], "0.1")
        self.assertEqual(cfg["CENTRAL_JACOBIAN_FIX_FACTOR"], "8")
        self.assertEqual(cfg["MUSCL_FLOW"], "NO")
        self.assertNotIn("SLOPE_LIMITER_FLOW", cfg)
        self.assertEqual(audit["settings"]["ENTROPY_FIX_COEFF"], "0.1")
        text, _ = self.build(inputs={"CONV_NUM_METHOD_FLOW": "JST_MAT",
            "TIME_DISCRE_FLOW": "RUNGE-KUTTA_EXPLICIT", "CENTRAL_JACOBIAN_FIX_FACTOR": "invalid inactive value"})
        self.assertNotIn("CENTRAL_JACOBIAN_FIX_FACTOR", parse_config(text))
        with self.assertRaisesRegex(ValueError, "FDS or JST"):
            self.build(inputs={"SOLVER": "INC_RANS", "CONV_NUM_METHOD_FLOW": "JST_MAT"})

    def test_sa_negative_and_ideal_gas(self):
        text, _ = self.build(inputs={"SOLVER": "RANS", "KIND_TURB_MODEL": "SA", "SA_OPTIONS": "NEGATIVE",
                                    "REYNOLDS_LENGTH": ".7", "FLUID_MODEL": "IDEAL_GAS", "GAMMA_VALUE": "1.3", "GAS_CONSTANT": "300"})
        cfg = parse_config(text)
        self.assertEqual(cfg["SA_OPTIONS"], "NEGATIVE")
        self.assertEqual(cfg["GAMMA_VALUE"], "1.3")
        self.assertEqual(cfg["GAS_CONSTANT"], "300")

    def test_turbulence_controls_reach_3d_case_and_audit_with_jst_mat(self):
        text, audit = self.build(inputs={"SOLVER": "RANS", "KIND_TURB_MODEL": "SST", "KIND_TRANS_MODEL": "LM",
            "REYNOLDS_LENGTH": ".7", "CONV_NUM_METHOD_FLOW": "JST_MAT", "MUSCL_TURB": "YES",
            "SLOPE_LIMITER_TURB": "NISHIKAWA_R5", "MUSCL_KAPPA_TURB": "-.5", "CFL_REDUCTION_TURB": ".6"})
        cfg = parse_config(text)
        self.assertEqual(cfg["MUSCL_FLOW"], "NO")
        self.assertEqual(cfg["MUSCL_TURB"], "YES")
        self.assertEqual(cfg["SLOPE_LIMITER_TURB"], "NISHIKAWA_R5")
        self.assertEqual(cfg["MUSCL_KAPPA_TURB"], "-0.5")
        self.assertEqual(audit["settings"]["CFL_REDUCTION_TURB"], "0.6")
        self.assertEqual(cfg["TIME_DISCRE_TURB"], "EULER_IMPLICIT")
        text, _ = self.build(inputs={"SOLVER": "INC_RANS", "CONV_NUM_METHOD_FLOW": "FDS",
                                     "CONV_NUM_METHOD_TURB": "BOUNDED_SCALAR"})
        self.assertEqual(parse_config(text)["CONV_NUM_METHOD_TURB"], "BOUNDED_SCALAR")
        with self.assertRaisesRegex(ValueError, "CONV_NUM_METHOD_TURB"):
            self.build(inputs={"SOLVER": "INC_RANS", "KIND_TURB_MODEL": "SST", "KIND_TRANS_MODEL": "LM",
                               "CONV_NUM_METHOD_FLOW": "FDS", "CONV_NUM_METHOD_TURB": "BOUNDED_SCALAR"})

    def test_inactive_transport_controls_are_omitted_and_active_inputs_validated(self):
        from whisper.workbench.cfd_numerics import TURB_NUMERICS_DEFAULTS
        text, audit = self.build(inputs=dict.fromkeys(TURB_NUMERICS_DEFAULTS, "invalid inactive value"))
        self.assertFalse(TURB_NUMERICS_DEFAULTS.keys() & parse_config(text).keys())
        self.assertFalse(TURB_NUMERICS_DEFAULTS.keys() & audit["settings"].keys())
        text, _ = self.build(inputs={"SOLVER": "RANS", "REYNOLDS_LENGTH": ".7", "MUSCL_TURB": "NO",
                                    "SLOPE_LIMITER_TURB": "invalid inactive limiter", "MUSCL_KAPPA_TURB": "nan"})
        self.assertNotIn("SLOPE_LIMITER_TURB", parse_config(text))
        for key, value in (("CONV_NUM_METHOD_TURB", "BOUNDED_SCALAR"), ("MUSCL_KAPPA_TURB", "-1.01"),
                           ("CFL_REDUCTION_TURB", "-1"), ("SLOPE_LIMITER_TURB", "VAN_ALBADA_EDGE")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                self.build(inputs={"SOLVER": "RANS", "REYNOLDS_LENGTH": ".7", "MUSCL_TURB": "YES", key: value})

    def test_rejects_incomplete_inputs_invalid_values_and_injected_keys(self):
        for inputs in ({"REF_AREA": ""}, {"SOLVER": "RANS", "REYNOLDS_LENGTH": ""},
                       {"MACH_NUMBER": "nan"}, {"CFL_NUMBER": "-1"}, {"ITER": "1.5"},
                       {"CONV_RESIDUAL_MINVAL": "1"}, {"REF_AREA": "1\nSOLVER=EULER"},
                       {"MESH_FILENAME": "old2d.su2"}, {"FLUID_MODEL": "IDEAL_GAS", "GAMMA_VALUE": "1"},
                       {"SOLVER": "RANS", "KIND_TURB_MODEL": "SST", "REYNOLDS_LENGTH": "1", "FREESTREAM_TURBULENCEINTENSITY": "5"}):
            with self.subTest(inputs=inputs), self.assertRaises(ValueError):
                self.build(inputs=inputs)
        with self.assertRaises(ValueError):
            self.build(output_fields=False, output_surface=False, output_restart=False)
        self.mesh.write_text(MESH.replace("NDIME= 3", "NDIME= 2"))
        with self.assertRaises(ValueError):
            self.build()

    def test_generate_and_run_never_launches_a_stale_case_after_save_failure(self):
        path = self.root / "old.cfg"
        frame = SimpleNamespace(host=SimpleNamespace(_optimization_running=lambda: False, run_process=None),
                                config_path=path, save_case=Mock(), run_case=Mock(), _error=Mock())
        Run3dFrame.generate_and_run(frame)
        frame.run_case.assert_not_called()
        new_path = self.root / "new.cfg"
        frame.save_case.side_effect = lambda: setattr(frame, "config_path", new_path)
        Run3dFrame.generate_and_run(frame)
        frame.run_case.assert_called_once()
        frame.host.run_process = object()
        Run3dFrame.generate_and_run(frame)
        frame._error.assert_called_once()

    @unittest.skipIf(os.name == 'nt', 'Legacy unowned positive route is POSIX-only; Windows replacement: test_legacy_owned_run UI/refusal tests.')
    def test_standalone_saved_case_executes_through_shared_helper_mock_only(self):
        text, audit = self.build()
        path = write_3d_case(self.root / "run", self.mesh, text, audit)
        variable = lambda value: SimpleNamespace(get=lambda: value)
        host = SimpleNamespace(_optimization_running=lambda: False, run_process=None,
            _resolved_executable=lambda value: value, run_su2_executable=variable("SU2_CFD"),
            run_execution_mode=variable("serial"), run_mpi_executable=variable(""), run_processes=variable("2"),
            run_openmp_enabled=variable(True), run_threads=variable("3"))
        frame = SimpleNamespace(host=host, config_path=path, manifest_name="case.json", message=Mock(),
                                console=Mock(), events=Mock(), after=Mock(), poll=Mock(), _error=Mock())
        with patch("whisper.workbench.cfd_transfer_ui.subprocess.Popen") as launch, patch("whisper.workbench.cfd_transfer_ui.threading.Thread"):
            TransferFrame.run_case(frame)
            launch.assert_called_once()
            self.assertEqual(launch.call_args.args[0], ["SU2_CFD", "--threads", "3", "case.cfg"])
            self.assertEqual(launch.call_args.kwargs["cwd"], path.parent)
            frame._error.assert_not_called()


class HiddenRun3dUiTests(unittest.TestCase):
    def setUp(self):
        import tkinter as tk
        try:
            self.root = tk.Tk()
            self.root.withdraw()
        except tk.TclError as exc:
            self.skipTest(f"Tk unavailable: {exc}")
        self.addCleanup(self.root.destroy)
        self.host = SimpleNamespace(container=self.root, run_process=None, _optimization_running=lambda: False,
            _resolved_executable=lambda value: value,
            run_su2_executable=tk.StringVar(self.root, "SU2_CFD"), run_mpi_executable=tk.StringVar(self.root, "mpiexec"),
            run_execution_mode=tk.StringVar(self.root, "serial"), run_processes=tk.StringVar(self.root, "2"),
            run_openmp_enabled=tk.BooleanVar(self.root, False), run_threads=tk.StringVar(self.root, "4"),
            _choose_executable=Mock())
        self.frame = Run3dFrame(self.root, self.host)

    def test_import_design_button_updates_only_area_and_length(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "design.yml"
            path.write_text("wing: {reference_area_m2: 0.33, mean_aerodynamic_chord_m: 0.57}")
            before = {key: variable.get() for key, variable in self.frame.inputs.items()}
            saved_case = Path(directory) / "saved-case.cfg"
            self.frame.config_path = saved_case
            self.frame.prepared = object()
            with patch("whisper.workbench.cfd_run3d_ui.filedialog.askopenfilename", return_value=str(path)):
                self.frame.import_design_button.invoke()
            expected = dict(before, REF_AREA="0.33", REF_LENGTH="0.57")
            self.assertEqual({key: variable.get() for key, variable in self.frame.inputs.items()}, expected)
            self.assertIsNone(self.frame.prepared)
            self.assertEqual(self.frame.config_path, saved_case)
            path.write_text("wing: {reference_area_m2: 12}")
            with patch("whisper.workbench.cfd_run3d_ui.filedialog.askopenfilename", return_value=str(path)), patch.object(self.frame, "_error") as error:
                self.frame.import_design_button.invoke()
                error.assert_called_once()
            self.assertEqual({key: variable.get() for key, variable in self.frame.inputs.items()}, expected)
            with patch("whisper.workbench.cfd_run3d_ui.filedialog.askopenfilename", return_value=""), patch.object(self.frame, "_error") as error:
                self.frame.import_design_button.invoke()
                error.assert_not_called()
            self.assertEqual({key: variable.get() for key, variable in self.frame.inputs.items()}, expected)

    def test_wheel_scrolls_all_run_pages_without_changing_parameters(self):
        from tkinter import ttk
        self.root.attributes("-alpha", 0)
        self.root.geometry("900x400")
        self.frame.pack(fill="both", expand=True)
        self.root.deiconify()
        self.root.update()
        before = {key: variable.get() for key, variable in self.frame.inputs.items()}
        pages = (
            ("Case & execution", (self.frame.field_rows["mesh"].label,
                                  self.frame.field_rows["walls"].widget,
                                  self.frame.widgets["execution_mode"],
                                  self.frame.help_buttons["mesh"])),
            ("Physics & references", (self.frame.widgets["SOLVER"],)),
            ("Numerics", (self.frame.widgets["CONV_NUM_METHOD_FLOW"],)),
            ("Convergence & output", (self.frame.widgets["CONV_FIELD"],)),
        )
        for title, controls in pages:
            canvas = self.frame.parameter_canvases[title]
            self.frame.tabs.select(canvas.master)
            self.root.update()
            for widget in (canvas, *controls):
                with self.subTest(page=title, widget=widget.winfo_class()):
                    canvas.yview_moveto(0)
                    self.root.update()
                    widget.event_generate("<MouseWheel>", delta=-120)
                    self.root.update()
                    down = canvas.yview()[0]
                    self.assertGreater(down, 0)
                    widget.event_generate("<MouseWheel>", delta=120)
                    self.root.update()
                    self.assertLess(canvas.yview()[0], down)
        self.assertEqual(before, {key: variable.get() for key, variable in self.frame.inputs.items()})
        positions = {title: canvas.yview() for title, canvas in self.frame.parameter_canvases.items()}
        unrelated = ttk.Entry(self.root)
        unrelated.pack()
        self.root.update()
        unrelated.event_generate("<MouseWheel>", delta=-120)
        self.root.update()
        self.assertEqual(positions, {title: canvas.yview() for title, canvas in self.frame.parameter_canvases.items()})
        self.root.withdraw()

    def test_browse_autofills_markers_and_run_button_saves_and_launches_current_form(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mesh.su2"
            path.write_text(MESH)
            with patch("whisper.workbench.cfd_run3d_ui.filedialog.askopenfilename", return_value=str(path)):
                self.frame.choose_mesh()
            self.assertEqual(self.frame.walls.get(), "aircraft")
            self.assertEqual(self.frame.farfield.get(), "outer")
            self.assertEqual(self.frame.symmetry.get(), "")
            self.assertEqual(Path(self.frame.output.get()), path.parent)
            self.frame.inputs["REF_AREA"].set("1.2")
            self.frame.inputs["REF_LENGTH"].set(".7")
            self.assertEqual(self.frame.run_button.cget("text"), "Run SU2_CFD")
            with patch("whisper.workbench.cfd_transfer_ui.subprocess.Popen") as launch, patch("whisper.workbench.cfd_transfer_ui.threading.Thread"), patch.object(self.frame,"_run_owned_case") as owned_dispatch:
                self.frame.run_button.invoke()
                self.assertTrue(self.frame.config_path.is_file())
                if os.name == 'nt':
                    owned_dispatch.assert_called_once()
                    launch.assert_not_called()
                else:
                    owned_dispatch.assert_not_called()
                    launch.assert_called_once()
                    self.assertEqual(launch.call_args.kwargs["cwd"], self.frame.config_path.parent)
                self.assertEqual(self.frame.display_tabs.select(), str(self.frame.live_tab))
            self.frame.process = None
            self.host.run_process = None

    def test_mesh_load_failures_preserve_previous_boundary_assignments(self):
        self.frame.mesh.set("previous.su2")
        self.frame.walls.set("previous-wall")
        with patch.object(self.frame, "_error") as error:
            self.frame.autofill_markers(Path("missing-mesh.su2"))
            error.assert_called_once()
        self.assertEqual(self.frame.mesh.get(), "previous.su2")
        self.assertEqual(self.frame.walls.get(), "previous-wall")

    def test_load_saved_mesh_uses_validated_handoff_and_blocks_busy_host(self):
        drafts = SimpleNamespace(saved=Mock(return_value=Path("saved.su2")), result={"status": "completed"})
        self.host._mesh_drafts = {"3d": drafts}
        with patch.object(self.frame, "accept_generated_mesh") as accept:
            self.frame.load_saved_mesh()
            accept.assert_called_once_with({"status": "completed", "mesh_path": "saved.su2"})
            self.host.run_process = object()
            with patch.object(self.frame, "_error") as error:
                self.frame.load_saved_mesh()
                error.assert_called_once()
            self.assertEqual(accept.call_count, 1)
        self.host.run_process = None

    def test_open_case_folder_uses_saved_snapshot_directory(self):
        self.frame.config_path = Path("saved-case") / "case.cfg"
        with patch("whisper.workbench.cfd_run3d_ui.os.name", "nt"), patch("whisper.workbench.cfd_run3d_ui.os.startfile", create=True) as open_folder:
            self.frame.open_case_folder()
            open_folder.assert_called_once_with(str(self.frame.config_path.resolve().parent))

    def test_help_covers_run_parameters_and_nested_controls_without_changing_case(self):
        from whisper.workbench.cfd_3d_help import RUN3D_HELP
        expected = (set(self.frame.widgets) - {"ITER"}) | set(self.frame.time_controls.widgets) | {
            "mesh", "output", "walls", "farfield", "symmetry", "su2_executable", "mpi_executable",
            "execution_mode", "processes", "openmp_enabled", "threads", "INIT_OPTION", "TIME_DOMAIN",
            "output_fields", "output_surface", "output_restart"}
        self.assertEqual(set(self.frame.help_buttons), expected)
        before = {key: var.get() for key, var in self.frame.inputs.items()}
        with patch("whisper.workbench.cfd_run3d_ui.messagebox.showinfo") as show:
            for key, button in self.frame.help_buttons.items():
                with self.subTest(parameter=key):
                    button.invoke()
                    self.assertEqual(show.call_args.args, ("3D run setting help", RUN3D_HELP[key]))
                    self.assertIs(show.call_args.kwargs["parent"], self.frame)
        self.assertEqual(before, {key: var.get() for key, var in self.frame.inputs.items()})
        # Inapplicable settings and their help are hidden together.
        self.assertTrue(self.frame.widgets["KIND_TURB_MODEL"].instate(["disabled"]))
        self.assertFalse(self.frame.field_rows["KIND_TURB_MODEL"].winfo_manager())
        self.assertIn("+Z", RUN3D_HELP["AOA"])
        self.assertNotIn("unit-span", RUN3D_HELP["REF_AREA"])

    def test_sections_hide_irrelevant_fields_and_retain_values(self):
        def visible(key):
            return bool(self.frame.field_rows[key].winfo_manager())
        self.assertFalse(visible("KIND_TURB_MODEL"))
        self.assertFalse(self.frame.sections["Turbulence & transition"].winfo_manager())
        self.assertFalse(visible("wall_mode"))
        self.assertFalse(visible("mpi_executable"))
        self.host.run_execution_mode.set("MPI")
        self.assertTrue(visible("mpi_executable"))
        self.assertTrue(visible("processes"))
        self.host.run_execution_mode.set("serial")
        self.assertFalse(visible("processes"))
        self.assertFalse(self.frame.openmp_controls.thread_row.winfo_manager())
        self.host.run_openmp_enabled.set(True)
        self.assertTrue(self.frame.openmp_controls.thread_row.winfo_manager())
        self.frame.inputs["SOLVER"].set("RANS")
        self.assertTrue(visible("KIND_TURB_MODEL"))
        self.assertTrue(visible("SA_OPTIONS"))
        self.assertFalse(visible("SST_OPTIONS"))
        self.frame.inputs["KIND_TURB_MODEL"].set("SST")
        self.assertFalse(visible("SA_OPTIONS"))
        self.assertTrue(visible("KIND_TRANS_MODEL"))
        self.frame.inputs["FREESTREAM_TURBULENCEINTENSITY"].set(".012")
        self.frame.inputs["SOLVER"].set("EULER")
        self.assertFalse(visible("FREESTREAM_TURBULENCEINTENSITY"))
        self.frame.inputs["SOLVER"].set("RANS")
        self.assertEqual(self.frame.inputs["FREESTREAM_TURBULENCEINTENSITY"].get(), ".012")
        self.assertTrue(visible("REYNOLDS_NUMBER"))
        self.assertFalse(visible("FREESTREAM_PRESSURE"))
        self.frame.inputs["INIT_OPTION"].set("TD_CONDITIONS")
        self.assertFalse(visible("REYNOLDS_NUMBER"))
        self.assertTrue(visible("FREESTREAM_PRESSURE"))
        self.assertFalse(visible("GAMMA_VALUE"))
        self.frame.inputs["FLUID_MODEL"].set("IDEAL_GAS")
        self.assertTrue(visible("GAMMA_VALUE"))
        self.assertFalse(visible("wall_temperature"))
        self.frame.wall_mode.set("isothermal")
        self.assertTrue(visible("wall_temperature"))
        self.frame.inputs["SOLVER"].set("INC_RANS")
        self.assertFalse(visible("wall_mode"))
        self.assertFalse(visible("MACH_NUMBER"))
        self.assertTrue(visible("INC_SPEED"))
        self.frame.inputs["SOLVER"].set("EULER")
        self.frame.inputs["CONV_NUM_METHOD_FLOW"].set("JST_MAT")
        self.assertTrue(visible("JST_SENSOR_COEFF"))
        self.assertFalse(visible("MUSCL_FLOW"))
        self.frame.inputs["CONV_NUM_METHOD_FLOW"].set("ROE")
        self.assertFalse(visible("JST_SENSOR_COEFF"))
        self.assertTrue(visible("MUSCL_FLOW"))
        self.frame.inputs["TIME_DISCRE_FLOW"].set("RUNGE-KUTTA_EXPLICIT")
        self.assertFalse(visible("LINEAR_SOLVER"))
        self.frame.inputs["CONV_FIELD"].set("DRAG")
        self.assertFalse(visible("CONV_RESIDUAL_MINVAL"))
        self.assertTrue(visible("CONV_CAUCHY_EPS"))
        self.frame.stop_values["mode"].set("Accuracy targets")
        self.assertFalse(self.frame.sections["SU2 convergence criteria"].winfo_manager())
        self.frame.inputs["TIME_DOMAIN"].set("YES")
        self.assertTrue(self.frame.sections["SU2 convergence criteria"].winfo_manager())
        self.assertFalse(self.frame.stop_controls.field_rows["maximum"].winfo_manager())
        self.assertTrue(self.frame.time_controls.fields.winfo_manager())
        self.assertFalse(self.frame.time_controls.field_rows["CONV_WINDOW_FIELD"].winfo_manager())
        self.frame.inputs["WINDOW_CAUCHY_CRIT"].set("YES")
        self.assertTrue(self.frame.time_controls.field_rows["CONV_WINDOW_FIELD"].winfo_manager())

    def test_hidden_invalid_numerics_do_not_block_case_review(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mesh.su2"
            path.write_text(MESH)
            self.frame.mesh.set(str(path))
            self.frame.walls.set("aircraft")
            self.frame.farfield.set("outer")
            self.frame.inputs["REF_AREA"].set("1.2")
            self.frame.inputs["REF_LENGTH"].set(".7")
            self.frame.inputs["TIME_DISCRE_FLOW"].set("RUNGE-KUTTA_EXPLICIT")
            self.frame.inputs["LINEAR_SOLVER_ERROR"].set("unfinished edit")
            self.assertFalse(self.frame.field_rows["LINEAR_SOLVER_ERROR"].winfo_manager())
            self.assertTrue(self.frame.review())
            self.assertEqual(self.frame.inputs["LINEAR_SOLVER_ERROR"].get(), "unfinished edit")
            self.frame.inputs["TIME_DISCRE_FLOW"].set("EULER_IMPLICIT")
            self.assertTrue(self.frame.field_rows["LINEAR_SOLVER_ERROR"].winfo_manager())
            with patch("whisper.workbench.cfd_run3d_ui.messagebox.showerror"):
                self.assertFalse(self.frame.review())

    def test_resize_preserves_inactive_settings_and_generated_configuration(self):
        """Reflow must not reactivate fields omitted from the solver configuration."""
        self.root.attributes("-alpha", 0)
        self.frame.pack(fill="both", expand=True)
        self.root.deiconify()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mesh.su2"
            path.write_text(MESH)
            self.frame.mesh.set(str(path))
            self.frame.walls.set("aircraft")
            self.frame.farfield.set("outer")
            self.frame.inputs["REF_AREA"].set("1.2")
            self.frame.inputs["REF_LENGTH"].set(".7")
            self.frame.inputs["TIME_DISCRE_FLOW"].set("RUNGE-KUTTA_EXPLICIT")
            self.frame.inputs["LINEAR_SOLVER_ERROR"].set("unfinished edit")
            self.frame.inputs["FREESTREAM_TURBULENCEINTENSITY"].set("unfinished edit")
            self.assertTrue(self.frame.review())
            expected = self.frame.prepared[0]
            before = {key: variable.get() for key, variable in self.frame.inputs.items()}
            for width, height in ((1600, 800), (700, 400), (1600, 800), (1600, 500)):
                self.root.geometry(f"{width}x{height}")
                for title, canvas in self.frame.parameter_canvases.items():
                    with self.subTest(size=(width, height), page=title):
                        self.frame.tabs.select(canvas.master)
                        self.root.update()
                        self.assertFalse(self.frame.sections["Turbulence & transition"].winfo_manager())
                        self.assertFalse(self.frame.sections["Wall conditions"].winfo_manager())
                        self.assertFalse(self.frame.field_rows["mpi_executable"].winfo_manager())
                        self.assertFalse(self.frame.field_rows["LINEAR_SOLVER_ERROR"].winfo_manager())
                        self.assertLessEqual(canvas.bbox("all")[2], canvas.winfo_width()+1)
                        # Shrinking only the height must not retain a tall blank scroll area.
                        page = self.frame.parameter_pages[title]
                        self.assertEqual(canvas.bbox("all")[3], page.form.winfo_reqheight())
                self.assertTrue(self.frame.review())
                self.assertEqual(expected, self.frame.prepared[0])
                self.assertEqual(before, {key: variable.get() for key, variable in self.frame.inputs.items()})
            self.assertIsNone(self.frame.process)

    def test_help_stays_beside_titles_in_sections(self):
        for key, field in self.frame.field_rows.items():
            with self.subTest(parameter=key):
                self.assertIs(self.frame.help_buttons[key].master, field.title)
                self.assertEqual(self.frame.help_buttons[key].winfo_manager(), "pack")
        self.assertEqual(len(self.frame.sections), 12)

    def test_new_run_ui_initializes_without_any_profile_and_disables_inactive_fields(self):
        self.assertFalse(hasattr(self.frame, "profile"))
        self.assertTrue(self.frame.widgets["REYNOLDS_LENGTH"].instate(["disabled"]))
        self.frame.inputs["SOLVER"].set("RANS")
        self.frame.inputs["KIND_TURB_MODEL"].set("SST")
        self.frame._update_fields()
        self.assertTrue(self.frame.widgets["REYNOLDS_LENGTH"].instate(["!disabled"]))
        self.assertTrue(self.frame.widgets["FREESTREAM_PRESSURE"].instate(["disabled"]))
        self.assertTrue(self.frame.widgets["FREESTREAM_TURBULENCEINTENSITY"].instate(["!disabled"]))
        self.assertTrue(self.frame.widgets["FREESTREAM_NU_FACTOR"].instate(["disabled"]))

    def test_jst_mat_selection_updates_applicable_fields(self):
        selector = self.frame.widgets["CONV_NUM_METHOD_FLOW"]
        self.assertIn("JST_MAT", selector.cget("values"))
        self.frame.inputs["CONV_NUM_METHOD_FLOW"].set("JST_MAT")
        selector.event_generate("<<ComboboxSelected>>")
        for key in ("JST_SENSOR_COEFF", "ENTROPY_FIX_COEFF", "CENTRAL_JACOBIAN_FIX_FACTOR"):
            self.assertTrue(self.frame.widgets[key].instate(["!disabled"]))
        for key in ("MUSCL_FLOW", "SLOPE_LIMITER_FLOW"):
            self.assertTrue(self.frame.widgets[key].instate(["disabled"]))
        self.frame.inputs["TIME_DISCRE_FLOW"].set("RUNGE-KUTTA_EXPLICIT")
        self.frame.widgets["TIME_DISCRE_FLOW"].event_generate("<<ComboboxSelected>>")
        self.assertTrue(self.frame.widgets["CENTRAL_JACOBIAN_FIX_FACTOR"].instate(["disabled"]))
        self.frame.inputs["SOLVER"].set("INC_RANS")
        self.frame._update_fields()
        self.assertNotIn("JST_MAT", selector.cget("values"))
        self.assertEqual(self.frame.inputs["CONV_NUM_METHOD_FLOW"].get(), "FDS")

    def test_new_ui_review_builds_3d_case_directly_and_preserves_form_across_recreation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mesh.su2"
            path.write_text(MESH)
            self.frame.mesh.set(str(path))
            self.frame.walls.set("aircraft")
            self.frame.farfield.set("outer")
            self.frame.inputs["REF_AREA"].set("1.2")
            self.frame.inputs["REF_LENGTH"].set(".7")
            for key, value in {"SOLVER": "RANS", "KIND_TURB_MODEL": "SST", "KIND_TRANS_MODEL": "LM",
                               "REYNOLDS_LENGTH": ".7", "CONV_NUM_METHOD_FLOW": "JST_MAT",
                               "MUSCL_TURB": "YES", "SLOPE_LIMITER_TURB": "VENKATAKRISHNAN"}.items():
                self.frame.inputs[key].set(value)
            self.frame._update_fields()
            self.assertTrue(self.frame.review())
            self.assertEqual(self.frame.prepared[1]["kind"], "whisper_3d_case")
            self.assertEqual(self.frame.tabs.select(), str(self.frame.console_tab))
            self.frame.output.set(folder)
            self.frame.save_case()
            saved = self.frame.config_path
            self.assertTrue(saved.is_file())
            self.assertEqual(parse_config(saved.read_text())["MUSCL_TURB"], "YES")
            self.assertEqual(parse_config(saved.read_text())["SLOPE_LIMITER_TURB"], "VENKATAKRISHNAN")
            self.assertTrue((saved.parent / "case.json").is_file())
            self.assertFalse((saved.parent / "transfer.json").exists())
            self.frame.destroy()
            self.frame = Run3dFrame(self.root, self.host)
            self.assertEqual(self.frame.inputs["REF_AREA"].get(), "1.2")
            self.assertEqual(self.frame.config_path, saved)

    def test_transport_controls_update_and_persist_when_3d_form_is_recreated(self):
        self.assertTrue(self.frame.widgets["MUSCL_TURB"].instate(["disabled"]))
        self.frame.inputs["SOLVER"].set("RANS")
        self.frame.widgets["SOLVER"].event_generate("<<ComboboxSelected>>")
        self.assertTrue(self.frame.widgets["MUSCL_TURB"].instate(["!disabled"]))
        self.assertTrue(self.frame.widgets["SLOPE_LIMITER_TURB"].instate(["disabled"]))
        self.frame.inputs["CONV_NUM_METHOD_FLOW"].set("JST_MAT")
        self.frame.inputs["MUSCL_TURB"].set("YES")
        self.frame.widgets["MUSCL_TURB"].event_generate("<<ComboboxSelected>>")
        self.assertTrue(self.frame.widgets["SLOPE_LIMITER_TURB"].instate(["!disabled"]))
        self.assertTrue(self.frame.widgets["MUSCL_KAPPA_TURB"].instate(["!disabled"]))
        self.frame.inputs["SLOPE_LIMITER_TURB"].set("VENKATAKRISHNAN_WANG")
        self.frame.destroy()
        self.frame = Run3dFrame(self.root, self.host)
        self.assertEqual(self.frame.inputs["MUSCL_TURB"].get(), "YES")
        self.assertEqual(self.frame.inputs["SLOPE_LIMITER_TURB"].get(), "VENKATAKRISHNAN_WANG")
        self.frame.inputs["SOLVER"].set("INC_RANS")
        self.frame._update_fields()
        self.assertIn("BOUNDED_SCALAR", self.frame.widgets["CONV_NUM_METHOD_TURB"].cget("values"))
        self.frame.inputs["CONV_NUM_METHOD_TURB"].set("BOUNDED_SCALAR")
        self.frame.inputs["KIND_TURB_MODEL"].set("SST")
        self.frame.inputs["KIND_TRANS_MODEL"].set("LM")
        self.frame._update_fields()
        self.assertEqual(tuple(self.frame.widgets["CONV_NUM_METHOD_TURB"].cget("values")), ("SCALAR_UPWIND",))
        self.assertEqual(self.frame.inputs["CONV_NUM_METHOD_TURB"].get(), "SCALAR_UPWIND")
        self.frame.inputs["SOLVER"].set("RANS")
        self.frame._update_fields()
        self.assertEqual(self.frame.inputs["CONV_NUM_METHOD_TURB"].get(), "SCALAR_UPWIND")


if __name__ == "__main__":
    unittest.main()
