"""Compare a local SU2 surface export to a fresh zero-incidence WHISPER RANS run."""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

from whisper.models import AnalysisCase
from whisper.service import run_native_case, write_json
from whisper.validation import sha256_file
from whisper.workbench.cfd_run import update_config
from whisper.workbench.cfd_run3d import build_run3d_case, read_design_references

from grid import recovered_mesh, reference_surface


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", type=Path, help="Design workflow YAML with wing references")
    parser.add_argument("--mach", type=float, required=True, help="Freestream Mach number")
    parser.add_argument("--pressure-pa", type=float, required=True, help="Freestream static pressure (Pa)")
    parser.add_argument("--temperature-k", type=float, required=True, help="Freestream static temperature (K)")
    parser.add_argument("--surface", type=Path, required=True, help="Original surface_flow.vtk")
    parser.add_argument("--output", type=Path, required=True, help="New evidence directory")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--volume", type=Path, help="Original flow.vtu; reuse every volume cell")
    source.add_argument("--step", type=Path, help="Updated aircraft STEP; generate a new WHISPER mesh")
    parser.add_argument("--solver", help="SU2_CFD executable; omit to prepare without solving")
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--timeout", type=int, default=14400, help="Solver wall-clock limit in seconds")
    args = parser.parse_args()
    if (args.volume or args.step) and not args.workflow:
        parser.error("--workflow is required to prepare a CFD run")
    if not all(math.isfinite(x) and x > 0 for x in (args.mach, args.pressure_pa, args.temperature_k)):
        parser.error("freestream Mach, static pressure and temperature must be positive and finite")
    if args.solver and not (args.volume or args.step):
        parser.error("--solver requires --volume or --step")
    if args.iterations <= 0 or args.timeout <= 0:
        parser.error("iterations and timeout must be positive")
    if os.name == "nt" and (args.step or args.solver):
        parser.error("Use Linux/WSL for STEP remeshing or a native solve. "
                     "Windows supports reference integration and --volume preparation.")
    return args


def make_case(native, conditions, mode, refs, iterations):
    pressure = conditions["pressure_pa"]
    temperature = conditions["temperature_k"]
    # Viscosity at the freestream; the CFG uses Sutherland locally.
    mu = 1.716e-5 * (temperature / 273.15) ** 1.5 * (273.15 + 110.4) / (temperature + 110.4)
    mesh = native / "mesh.su2"
    case = AnalysisCase.model_validate(dict(
        case_id="surface-comparison-" + mode,
        geometry=dict(uri="native/mesh.su2", sha256=sha256_file(mesh), length_unit="m",
                      coordinates=dict(forward="-x", up="+z"), boundary_names=["aircraft"]),
        reference=dict(area_m2=float(refs["REF_AREA"]), length_m=float(refs["REF_LENGTH"]),
                       moment_center_m=[0., 0., 0.]),
        # ISA pressure-altitude estimate, informational only. SU2 receives measured p and T.
        atmosphere=dict(altitude_m=44330.77 * (1 - (pressure / 101325) ** 0.190263),
                        pressure_pa=pressure, temperature_k=temperature,
                        density_kg_m3=pressure / (287.058 * temperature), dynamic_viscosity_pa_s=mu),
        flow=dict(mach=conditions["mach"], angle_of_attack_deg=0, sideslip_deg=0),
        backend="su2", fidelity=2, physics_recipe="steady-rans-sa-adiabatic-sutherland",
        metadata=dict(mesh_source=mode, altitude_basis="derived ISA pressure altitude"),
    ))
    settings = dict(refs, SOLVER="RANS", KIND_TURB_MODEL="SA", FLUID_MODEL="IDEAL_GAS",
                    INIT_OPTION="TD_CONDITIONS", GAMMA_VALUE=str(conditions["gamma"]),
                    GAS_CONSTANT="287.058", MACH_NUMBER=str(case.flow.mach),
                    AOA=str(case.flow.angle_of_attack_deg), SIDESLIP_ANGLE=str(case.flow.sideslip_deg),
                    FREESTREAM_PRESSURE=str(pressure), FREESTREAM_TEMPERATURE=str(temperature),
                    ITER=str(iterations), CFL_NUMBER="1")
    cfg, _ = build_run3d_case(mesh, settings, walls=["aircraft"], farfield=["farfield"],
                              symmetry=[], wall_mode="adiabatic")
    cfg = update_config(cfg, dict(VISCOSITY_MODEL="SUTHERLAND", MU_REF="1.716e-5",
                                  MU_T_REF="273.15", SUTHERLAND_CONSTANT="110.4"))
    (native / "case.cfg").write_text(cfg, encoding="utf-8", newline="\n")
    return case


def main():
    args = arguments()
    conditions = dict(mach=args.mach, pressure_pa=args.pressure_pa,
                      temperature_k=args.temperature_k, gamma=1.4)
    surface_hash = sha256_file(args.surface)
    points, triangles, loads = reference_surface(args.surface, conditions)
    if surface_hash != sha256_file(args.surface):
        raise ValueError("The surface export changed while reading the reference.")
    loads.update(source_sha256=surface_hash, conditions=conditions)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "reference-loads.json", loads)
    if not (args.volume or args.step):
        print(json.dumps(loads, indent=2))
        return 0
    workflow_hash = sha256_file(args.workflow)
    refs = read_design_references(args.workflow)
    if workflow_hash != sha256_file(args.workflow):
        raise ValueError("The workflow changed while reading the reference dimensions.")
    native = root / "native"
    native.mkdir()
    mesh = native / "mesh.su2"
    if args.volume:
        mode = "exported-grid"
        grid_hash = sha256_file(args.volume)
        evidence = recovered_mesh(args.volume, mesh, points, triangles, conditions)
        if grid_hash != sha256_file(args.volume):
            raise ValueError("The volume export changed while its mesh was being recovered.")
        evidence["source_volume_sha256"] = grid_hash
    else:
        mode = "step-remesh"
        step = root / "aircraft.step"
        step_hash = sha256_file(args.step)
        shutil.copyfile(args.step, step)
        if sha256_file(step) != step_hash:
            raise ValueError("The STEP changed before meshing.")
        subprocess.run([sys.executable, "-m", "whisper.cli", "mesh3d", str(step),
                        "--output", str(root / "mesh-job")], check=True)
        shutil.copyfile(root / "mesh-job" / "mesh.su2", mesh)
        evidence = {"source_step_sha256": step_hash}
    case = make_case(native, conditions, mode, refs, args.iterations)
    case_path = root / "case.json"
    write_json(case_path, case.model_dump(mode="json"))
    write_json(root / "inputs.json", dict(evidence, mode=mode, mesh_sha256=case.geometry.sha256,
               workflow_sha256=workflow_hash, reference_surface_sha256=surface_hash))
    if not args.solver:
        print(f"Prepared {case_path}. No solver was requested.")
        return 0

    outcome = run_native_case(case_path=case_path, native_case=native, config="case.cfg",
                              output_directory=root / "run", executable=args.solver,
                              timeout_seconds=args.timeout)
    coeffs = outcome.result.coefficients
    q_area = (0.5 * conditions["gamma"] * case.atmosphere.pressure_pa
              * case.flow.mach ** 2 * case.reference.area_m2)
    comparisons = {}
    for name, coefficient, target in zip(
        ("drag", "side_force", "lift"), (coeffs.drag, coeffs.side_force, coeffs.lift),
        loads["total_force_xyz_n"], strict=True
    ):
        force = None if coefficient is None else coefficient * q_area
        comparisons[name] = dict(reference_n=target, whisper_n=force,
                                 signed_delta_n=None if force is None else force - target)
    report = dict(mesh_source=mode, execution=outcome.summary.execution.value,
                  integrity=outcome.summary.integrity, numerical_checks=outcome.summary.numerical_checks,
                  forces=comparisons, physical_validation="not_assessed")
    write_json(root / "comparison.json", report)
    print(json.dumps(report, indent=2))
    return 0 if (report["execution"] == "completed" and report["integrity"] == "passed"
                 and report["numerical_checks"] == "passed" and
                 all(row["whisper_n"] is not None for row in comparisons.values())) else 2


if __name__ == "__main__":
    raise SystemExit(main())
