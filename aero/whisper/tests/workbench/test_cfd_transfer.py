"""Focused transfer contract tests; no solver, Gmsh, GUI or third-party imports."""
import os
import copy
import json
from pathlib import Path
import tempfile
import unittest
import io
import queue
from unittest.mock import Mock, patch
from types import SimpleNamespace

from whisper.workbench.cfd_run import parse_config
from whisper.workbench.cfd_transfer import (TARGET_KEYS, build_3d_case, digest, inspect_3d_mesh,
                                 profile_from_study, read_profile, validate_profile, write_3d_case)


MESH = """NDIME= 3
NELEM= 1
10 0 1 2 3 0
NPOIN= 4
0 0 0 0
1 0 0 1
0 1 0 2
0 0 1 3
NMARK= 2
MARKER_TAG= aircraft
MARKER_ELEMS= 1
5 0 1 2
MARKER_TAG= outer
MARKER_ELEMS= 1
5 1 2 3
"""


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.mesh = self.root / "new product mesh.su2"
        self.mesh.write_text(MESH, encoding="utf-8")
        self.profile = {"schema_version": 1, "kind": "whisper_2d_calibration",
            "model": {"SOLVER": "RANS", "KIND_TURB_MODEL": "SA", "SA_OPTIONS": "NEGATIVE"},
            "numerics": {"CFL_NUMBER": "3", "CONV_NUM_METHOD_FLOW": "ROE"},
            "turbulence": {"FREESTREAM_NU_FACTOR": 4.2},
            "source": {"status": "calibrated_no_holdout", "fit_met": True,
                       "observations": [{"mach": 0.3, "reynolds": 1e6, "alpha": 2}]}}
        self.target = dict(zip(TARGET_KEYS, ["0.5", "5", "0", "280", "2000000", "0.7", "1.2", "0.7", "0.2", "0", "0"]))

    def build(self, **changes):
        options = dict(walls=["aircraft"], farfield=["outer"], symmetry=[],
                       turbulence=None, reuse_reason="Same assumed fully turbulent inflow; separate finite wing.")
        options.update(changes)
        return build_3d_case(self.profile, self.mesh, self.target, **options)

    def test_real_3d_case_replaces_references_and_keeps_provenance(self):
        text, audit = self.build(carry_numerics=True)
        cfg = parse_config(text)
        self.assertEqual(cfg["REF_AREA"], "1.2")
        self.assertEqual(cfg["REYNOLDS_LENGTH"], "0.7")
        self.assertEqual(cfg["MARKER_MONITORING"], "( aircraft )")
        self.assertEqual(cfg["MARKER_HEATFLUX"], "( aircraft, 0.0 )")
        self.assertEqual(cfg["SA_OPTIONS"], "NEGATIVE")
        self.assertEqual(cfg["CFL_NUMBER"], "3")
        self.assertEqual(cfg["FREESTREAM_NU_FACTOR"], "4.2")
        self.assertEqual(audit["validation_status"], "unvalidated_3d")
        self.assertTrue(any("outside source" in warning for warning in audit["warnings"]))
        self.assertNotIn("airfoil", text)

    def test_override_inflow_and_numerics_explicitly(self):
        text, audit = self.build(turbulence={"FREESTREAM_NU_FACTOR": 3}, numerical_overrides={"CFL_NUMBER": "2"}, wall_temperature=300)
        cfg = parse_config(text)
        self.assertEqual(cfg["FREESTREAM_NU_FACTOR"], "3")
        self.assertEqual(cfg["CFL_NUMBER"], "2")
        self.assertEqual(cfg["MARKER_ISOTHERMAL"], "( aircraft, 300 )")
        self.assertEqual(audit["turbulence_policy"], "target_override")
        self.assertEqual(self.profile["turbulence"]["FREESTREAM_NU_FACTOR"], 4.2)

    def test_sst_requires_both_inputs(self):
        self.profile["model"] = {"SOLVER": "RANS", "KIND_TURB_MODEL": "SST"}
        self.profile["turbulence"] = {"FREESTREAM_TURBULENCEINTENSITY": .01, "FREESTREAM_TURB2LAMVISCRATIO": 10}
        self.build()
        with self.assertRaises(ValueError):
            self.build(turbulence={"FREESTREAM_TURBULENCEINTENSITY": .02})
        with self.assertRaises(ValueError):
            self.build(turbulence={"FREESTREAM_TURBULENCEINTENSITY": 5, "FREESTREAM_TURB2LAMVISCRATIO": 10})

    def test_rejects_2d_empty_truncated_and_multizone_meshes(self):
        for text in (MESH.replace("NDIME= 3", "NDIME= 2"), MESH.replace("NELEM= 1", "NELEM= 0"), MESH[:-10], "NZONE= 2\n" + MESH, MESH.replace("10 0 1 2 3 0", "5 0 1 2")):
            with self.subTest(text=text[:30]):
                self.mesh.write_text(text)
                with self.assertRaises(ValueError):
                    inspect_3d_mesh(self.mesh)

    def test_every_boundary_must_be_assigned_once(self):
        for groups in ({"walls": ["airfoil"]}, {"symmetry": ["outer"]}, {"farfield": []}):
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                self.build(**groups)

    def test_rejects_unfit_source_missing_conditions_and_injection(self):
        for status in ("fit_not_met", "validation_failed", "failed", "limit_reached"):
            self.profile["source"]["status"] = status
            with self.assertRaises(ValueError):
                self.build()
        self.profile["source"]["status"] = "calibrated_no_holdout"
        for key in ("REF_AREA", "REYNOLDS_LENGTH", "FREESTREAM_TEMPERATURE"):
            original = self.target[key]
            for value in ("", "nan", "-1"):
                self.target[key] = value
                with self.assertRaises(ValueError):
                    self.build()
            self.target[key] = original
        with self.assertRaises(ValueError):
            self.build(reuse_reason="")
        with self.assertRaises(ValueError):
            self.build(numerical_overrides={"REF_AREA": "999"})
        with self.assertRaises(ValueError):
            self.build(numerical_overrides={"CFL_NUMBER": "3\nREF_AREA=999"})

    def test_new_folder_portability_hashes_and_no_overwrite(self):
        text, audit = self.build()
        source_hash = digest(self.mesh)
        folder = self.root / "case"
        path = write_3d_case(folder, self.mesh, text, audit)
        self.assertEqual(digest(folder / "mesh.su2"), source_hash)
        self.assertEqual(digest(self.mesh), source_hash)
        self.assertEqual(parse_config(path.read_text())["MESH_FILENAME"], "mesh.su2")
        self.assertEqual(json.loads((folder / "transfer.json").read_text())["source_profile"], self.profile)
        with self.assertRaises(FileExistsError):
            write_3d_case(folder, self.mesh, text, audit)
        self.mesh.write_text(MESH + "% changed\n")
        with self.assertRaises(ValueError):
            write_3d_case(self.root / "other", self.mesh, text, audit)

    def test_profile_extracts_fit_not_source_initial_and_preserves_fixed_sst_input(self):
        (self.root / "base.cfg").write_text("SOLVER= RANS\nKIND_TURB_MODEL= SST\nFREESTREAM_TURBULENCEINTENSITY= .01\nFREESTREAM_TURB2LAMVISCRATIO= 10\nMARKER_FAR= ( old2d )\nREF_AREA= .1\nCFL_NUMBER= 3\n")
        (self.root / "airfoil.dat").write_text("source coordinates")
        study = {"mode": "full_pipeline", "observations": [], "metadata": {"experimental_notes": "Measured polar"}}
        report = {"mode": "full_pipeline", "status": "validated", "fit_met": True, "validation_met": True,
                  "parameters": {"FREESTREAM_TURBULENCEINTENSITY": .02}, "mesh_level": 3}
        (self.root / "study.json").write_text(json.dumps(study))
        report_path = self.root / "report.json"
        report_path.write_text(json.dumps(report))
        profile = profile_from_study(report_path)
        self.assertEqual(profile["turbulence"], {"FREESTREAM_TURBULENCEINTENSITY": .02, "FREESTREAM_TURB2LAMVISCRATIO": 10})
        self.assertNotIn("REF_AREA", profile["model"])
        self.assertEqual(profile["source"]["files"]["report.json"], digest(report_path))
        path = self.root / "profile.json"
        path.write_text(json.dumps(profile))
        self.assertEqual(read_profile(path), profile)
        (self.root / "base.cfg").write_text("SOLVER= RANS\nKIND_TURB_MODEL= SST\nFREESTREAM_TURBULENCEINTENSITY= .01\n")
        implicit = profile_from_study(report_path)
        self.assertEqual(implicit["turbulence"]["FREESTREAM_TURB2LAMVISCRATIO"], 10)
        self.assertEqual(implicit["source"]["implicit_turbulence_defaults"], {"FREESTREAM_TURB2LAMVISCRATIO": 10})
        cfg, audit = build_3d_case(implicit, self.mesh, self.target, walls=["aircraft"], farfield=["outer"],
                                 symmetry=[], turbulence=None, reuse_reason="Review solver defaults.")
        self.assertTrue(any("documented SU2 defaults" in value for value in audit["warnings"]))
        report["mode"] = "mesh_only"
        report_path.write_text(json.dumps(report))
        with self.assertRaises(ValueError):
            profile_from_study(report_path)

    @unittest.skipIf(os.name == 'nt', 'Legacy unowned positive route is POSIX-only; Windows replacement: test_legacy_owned_run UI/refusal tests.')
    def test_new_3d_execution_uses_saved_case_and_shared_exclusion_without_running_solver(self):
        from whisper.workbench.cfd_transfer_ui import TransferFrame
        text, audit = self.build()
        cfg_path = write_3d_case(self.root / "product", self.mesh, text, audit)
        variable = lambda value: SimpleNamespace(get=lambda: value)
        host = SimpleNamespace(_optimization_running=lambda: False, run_process=None,
            _resolved_executable=lambda value: value, run_su2_executable=variable("SU2_CFD"),
            run_execution_mode=variable("MPI"), run_mpi_executable=variable("mpiexec"),
            run_processes=variable("2"), run_openmp_enabled=variable(False), run_threads=variable("4"))
        frame = SimpleNamespace(host=host, config_path=cfg_path, console=Mock(), events=Mock(), message=Mock(),
                                after=Mock(), poll=Mock(), _error=Mock())
        with patch("whisper.workbench.cfd_transfer_ui.subprocess.Popen") as launch, patch("whisper.workbench.cfd_transfer_ui.threading.Thread"):
            TransferFrame.run_case(frame)
            launch.assert_called_once()
            args, kwargs = launch.call_args
            self.assertEqual(args[0], ["mpiexec", "-n", "2", "SU2_CFD", "--threads", "1", "case.cfg"])
            self.assertEqual(kwargs["cwd"], cfg_path.parent)
            self.assertIs(host.run_process, launch.return_value)
            frame._error.assert_not_called()
            TransferFrame.run_case(frame)
            self.assertEqual(launch.call_count, 1)  # Second launch excluded.
            frame._error.assert_called_once()
        host.run_process = None
        cfg_path.write_text(text + "% changed\n")
        with patch("whisper.workbench.cfd_transfer_ui.subprocess.Popen") as launch:
            TransferFrame.run_case(frame)
            launch.assert_not_called()

    def test_numerical_overrides_reject_invalid_resource_values(self):
        for key, value in (("CFL_NUMBER", "nan"), ("CFL_NUMBER", "-1"),
                           ("LINEAR_SOLVER_ITER", "0"), ("MGLEVEL", "1.5")):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.build(numerical_overrides={key: value})

    def test_malformed_and_contradictory_profiles_are_rejected_cleanly(self):
        for profile in ([], None, dict(self.profile, model=[]), dict(self.profile, source=[]),
                        dict(self.profile, source={"status": "validated", "fit_met": True, "validation_met": False}),
                        dict(self.profile, source={"status": "calibrated_no_holdout", "fit_met": True, "observations": [None]})):
            with self.subTest(profile=profile), self.assertRaises(ValueError):
                validate_profile(profile)
        for key, value in (("FLUID_MODEL", "VW_GAS"), ("VISCOSITY_MODEL", "POLYNOMIAL_VISCOSITY")):
            model = dict(self.profile["model"], **{key: value})
            with self.assertRaises(ValueError):
                validate_profile(dict(self.profile, model=model))

    def test_mesh_point_and_connectivity_validation(self):
        for text in (MESH.replace("10 0 1 2 3 0", "10 0 1"),
                     MESH.replace("10 0 1 2 3 0", "10 0 1 2 9 0"),
                     MESH.replace("0 0 0 0", "nan 0 0 0"),
                     MESH.replace("0 0 0 0", "0 0"),
                     MESH + "NELEM= 1\n10 0 1 2 3 0\n"):
            self.mesh.write_text(text)
            with self.subTest(text=text[:50]), self.assertRaises(ValueError):
                inspect_3d_mesh(self.mesh)

    def test_output_capture_failure_stops_solver_and_reports_completion(self):
        from whisper.workbench.cfd_transfer_ui import _capture_solver_output, TransferFrame
        process = Mock(stdout=io.StringIO("history output\n"))
        process.wait.return_value = 7
        events = queue.Queue()
        _capture_solver_output(process, self.root / "solver.log", events)
        self.assertEqual(events.get(), "history output\n")
        self.assertEqual(events.get(), 7)
        with patch("whisper.workbench.cfd_transfer_ui._stop_solver") as stop:
            _capture_solver_output(process, self.root / "missing" / "solver.log", events)
            stop.assert_called_once_with(process)
        self.assertIn("capture failed", events.get())
        self.assertEqual(events.get(), 7)
        with patch("whisper.workbench.cfd_transfer_ui._stop_solver") as stop:
            TransferFrame.cancel(SimpleNamespace(process=process))
            stop.assert_called_once_with(process)


if __name__ == "__main__":
    unittest.main()
