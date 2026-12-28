"""Owned Linux/WSL OpenCFD wing campaign with offline, fail-closed evidence replay."""

import hashlib
import importlib.util
import math
import os
import re
import sys
from pathlib import Path
from typing import Literal
from urllib.request import urlopen

from pydantic import Field, model_validator

from whisper.execution import run_process
from whisper.models import StrictModel
from whisper.service import write_json
from whisper.slipstream.models import FoamRuntime
from whisper.slipstream.runtime import FOAM_EXEC, probe

from .capture import (
    capture_benchmark,
    check_cancel,
    digest,
    fresh,
    local,
    read_json,
    seal,
    verify,
    verify_benchmark,
)
from .openfoam_walls import _coefficient_rows, _mesh_metrics, _residual_rows
from .wing_case import STEP_PATH, STEP_SHA256, STEP_URL, case_files
from .wing_fields import boundary_flux, cp_sections, wall_evidence

KIND = "native-onera-m6-v1"
BENCHMARK = "tmr-onera-m6-2308"
MESH_FILES = ("points", "faces", "owner", "neighbour", "boundary")


class WingPlan(StrictModel):
    runtime: FoamRuntime
    mode: Literal["mesh", "solve"] = "mesh"
    surface_level: int = Field(default=4, ge=4, le=6, strict=True)
    wall_treatment: Literal["wall_resolved", "wall_function"] = "wall_resolved"
    layer_shrinker: Literal["medial_axis", "displacement_laplacian"] = "medial_axis"
    mesh_profile: Literal[
        "baseline", "motion_min_iter2", "shock_wake", "motion_min_iter2_shock_wake",
        "background_medium", "background_fine", "expanded_domain"
    ] = "baseline"
    layer_profile: Literal[
        "baseline", "stack40", "buffer2", "stack40_buffer2",
        "compact20", "strict_quality", "compact20_strict_quality"
    ] = "baseline"
    iterations: int = Field(default=1000, ge=40, le=10000, strict=True)
    stage_timeout_seconds: int = Field(default=3600, ge=1, le=14400, strict=True)


    @model_validator(mode="after")
    def compatible_mesh_profile(self):
        if self.mesh_profile.startswith("motion_min_iter2") and self.layer_shrinker != "displacement_laplacian":
            raise ValueError("The motion profile requires displacement_laplacian.")
        if self.layer_profile != "baseline" and self.wall_treatment != "wall_resolved":
            raise ValueError("Layer profiles require wall_resolved treatment.")
        return self


def _mesh_identity(case):
    return {name: digest(case / "constant/polyMesh" / name) for name in MESH_FILES}


def _flux_history(path):
    rows = {}
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 2:
            raise ValueError("Expected native time and patch phi sum.")
        t, v = map(float, parts)
        if not math.isfinite(t) or not math.isfinite(v) or t in rows:
            raise ValueError("Invalid native flux history.")
        rows[t] = v
    return rows


def history_evidence(case, iterations):
    residuals = _residual_rows((case / "log.rhoSimpleFoam").read_text(errors="replace"))
    _, coeffs = _coefficient_rows(
        (case / "postProcessing/forceCoeffs1/0/coefficient.dat").read_text()
    )
    net = _flux_history(case / "postProcessing/netFlux/0/surfaceFieldValue.dat")
    absolute = _flux_history(
        case / "postProcessing/absoluteFlux/0/surfaceFieldValue.dat"
    )
    times = list(range(1, iterations + 1))
    if (
        [r["iteration"] for r in residuals] != times
        or [r["Time"] for r in coeffs] != times
        or list(net) != times
        or list(absolute) != times
    ):
        raise ValueError(
            "Solver, coefficient and physical flux histories must contain the full identical budget."
        )
    rows = []
    for r, c in zip(residuals, coeffs):
        t = r["iteration"]
        equations = r["equations"]
        if not {"Ux", "Uy", "Uz", "h", "p", "k", "omega"} <= equations.keys():
            raise ValueError("Missing active equation residual.")
        if absolute[t] <= 0 or abs(net[t]) > absolute[t]:
            raise ValueError("Invalid native signed/absolute mass flux.")
        # net = outgoing-incoming, sumMag = outgoing+incoming. Same marker/time.
        incoming = (absolute[t] - net[t]) / 2
        if incoming <= 0:
            raise ValueError("No positive open-boundary incoming mass flux.")
        rows.append(
            {
                "iteration": t,
                "residual": max(equations.values()),
                "cd": c["Cd"],
                "cl": c["Cl"],
                "cm": c["CmPitch"],
                "mass_imbalance_fraction": abs(net[t]) / incoming,
            }
        )
    tail = rows[-40:]
    means = {q: sum(r[q] for r in tail) / len(tail) for q in ("cd", "cl", "cm")}
    gates = {
        "all_equations": max(r["residual"] for r in tail) <= 1e-5,
        "residual_reduction": rows[0]["residual"] > 0
        and max(r["residual"] for r in tail) <= rows[0]["residual"] * 1e-3,
        "physical_mass_balance": max(r["mass_imbalance_fraction"] for r in tail)
        <= 0.001,
        "coefficients_stable": all(
            max(r[q] for r in tail) - min(r[q] for r in tail)
            <= max(1e-6, 0.001 * abs(means[q]))
            for q in means
        ),
    }
    return {
        "gates": gates,
        "passed": all(gates.values()),
        "iterations": len(rows),
        "tail_samples": 40,
        "tail_mean": means,
        "maximum_tail_mass_imbalance_fraction": max(
            r["mass_imbalance_fraction"] for r in tail
        ),
        "maximum_tail_residual": max(r["residual"] for r in tail),
        "rows": rows,
    }


def _assess(root, plan, stages):
    case = root / "case"
    result = {
        "kind": KIND,
        "execution": "incomplete",
        "wall": None,
        "cp": None,
        "history": None,
        "boundary_flux": None,
        "physical_validation": "not_assessed",
        "numerical_qualification": "blocked",
        "grid_study": "not_assessed; snappy local refinement is not automatically a uniform three-grid family",
        "domain_sensitivity": "not_assessed",
        "geometry_difference": "Sharp numerical trailing edge; experiment has a blunt trailing edge.",
        "stages": stages,
        "gates": {},
    }
    succeeded = {
        s["name"]
        for s in stages
        if s["status"] == "completed" and s["return_code"] == 0
    }
    if "checkMesh" not in succeeded:
        return result
    mesh = _mesh_metrics((case / "log.checkMesh").read_text(errors="replace"))
    full = (
        _mesh_metrics((case / "log.checkMesh.full").read_text(errors="replace"))
        if "checkMesh.full" in succeeded
        else None
    )
    result.update(mesh=mesh, extended_mesh_check=full)
    result["gates"]["mesh_quality"] = bool(
        mesh["complete"]
        and mesh["maximum_nonorthogonality_deg"] <= 65
        and mesh["maximum_skewness"] <= 4
    )
    result["gates"]["extended_mesh_quality"] = bool(full and full["complete"])
    solved = "rhoSimpleFoam" in succeeded
    final_time = str(plan.iterations) if solved else None
    failures = {}
    for key, work in [
        (
            "wall",
            lambda: wall_evidence(case, time=final_time, treatment=plan.wall_treatment),
        ),
        ("history", lambda: history_evidence(case, plan.iterations)),
        ("boundary_flux", lambda: boundary_flux(case, final_time)),
        (
            "cp",
            lambda: cp_sections(
                case,
                final_time,
                root / "benchmark",
                case / "constant/triSurface/wing.stl",
            ),
        ),
    ]:
        if key != "wall" and not solved:
            continue
        try:
            result[key] = work()
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            failures[key] = str(exc)
    result["evidence_errors"] = failures
    result["gates"].update(
        full_wall=bool(result["wall"] and result["wall"]["passed"]),
        final_boundary_mass_balance=bool(
            result["boundary_flux"] and result["boundary_flux"]["passed"]
        ),
        flow_convergence=bool(result["history"] and result["history"]["passed"]),
        reference_cp=bool(result["cp"] and result["cp"]["passed"]),
        grid_sensitivity=False,
        domain_sensitivity=False,
    )
    required = {
        "geometry",
        "blockMesh",
        "surfaceFeatureExtract",
        "snappyHexMesh",
        "checkMesh",
        "checkMesh.full",
    }
    if plan.mode == "solve":
        required.add("rhoSimpleFoam")
    result["execution"] = "completed" if required <= succeeded else "incomplete"
    # A successful native run is a screening result until ALL numerical gates pass.
    result["numerical_qualification"] = (
        "passed_within_envelope" if all(result["gates"].values()) else "blocked"
    )
    return result


def acquire_wing(output, plan, *, sources=None, cancel=None, progress=None):
    plan = WingPlan.model_validate(plan)
    if os.name == "nt" or plan.runtime.mode != "native":
        raise ValueError(
            "Run this owned native campaign inside Ubuntu/WSL. Windows can inspect its sealed results."
        )
    for component in ["gmsh", "pyvista"] if plan.mode == "solve" else ["gmsh"]:
        if importlib.util.find_spec(component) is None:
            raise ValueError(
                "Install whisper-cfd[cfd,viewer] before native acquisition; missing "
                + component
            )
    target = Path(output).absolute()
    if any(c.isspace() for c in str(target)):
        raise ValueError("Choose a Linux campaign path without whitespace.")
    if sources and target.resolve().is_relative_to(Path(sources).resolve()):
        raise ValueError("Output must be outside the source mirror.")
    check_cancel(cancel)
    runtime = probe(plan.runtime)
    root = fresh(local(target.parent, target.name))
    case = root / "case"
    case.mkdir()
    write_json(root / "plan.json", plan.model_dump(mode="json"))
    write_json(root / "runtime.json", runtime)
    capture_benchmark(BENCHMARK, root / "benchmark", sources=sources, cancel=cancel)
    stream = (
        local(sources, STEP_PATH).open("rb")
        if sources
        else urlopen(STEP_URL, timeout=30)
    )
    with stream:
        raw = stream.read(2 * 1024**2 + 1)
    if hashlib.sha256(raw).hexdigest() != STEP_SHA256:
        raise ValueError("ONERA STEP digest differs from the reviewed source.")
    (root / "geometry.stp").write_bytes(raw)
    inputs = case_files(
        plan.iterations, plan.surface_level, plan.wall_treatment, plan.layer_shrinker, plan.mesh_profile, plan.layer_profile
    )
    for name, content in inputs.items():
        path = case / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="ascii")
    (case / "constant/triSurface").mkdir()
    stl = case / "constant/triSurface/wing.stl"
    stages = []

    def run(name, args, *, geometry=False):
        check_cancel(cancel)
        if progress:
            progress(name)
        command = (
            [
                sys.executable,
                "-m",
                "whisper.qualification.wing_geometry",
                str(root / "geometry.stp"),
                str(stl),
            ]
            if geometry
            else [
                "bash",
                "--noprofile",
                "--norc",
                "-c",
                FOAM_EXEC,
                "whisper-wing",
                plan.runtime.root,
                *args,
            ]
        )
        log = root / "geometry.stdout" if geometry else case / ("log." + name)
        err = root / "geometry.stderr" if geometry else case / ("stderr." + name)
        outcome = run_process(
            command=command,
            working_directory=case,
            stdout_path=log,
            stderr_path=err,
            timeout_seconds=plan.stage_timeout_seconds,
            cancel=cancel,
        )
        stages.append(
            {
                "name": name,
                "args": args,
                "status": outcome.status.value,
                "return_code": outcome.return_code,
                "timed_out": outcome.timed_out,
                "seconds": outcome.elapsed_seconds,
            }
        )
        write_json(root / "stages.json", stages)
        return outcome.return_code == 0 and outcome.status.value == "completed"

    for name, args in [
        ("geometry", []),
        ("blockMesh", ["blockMesh"]),
        ("surfaceFeatureExtract", ["surfaceFeatureExtract"]),
        ("snappyHexMesh", ["snappyHexMesh", "-overwrite"]),
        ("checkMesh", ["checkMesh"]),
        ("checkMesh.full", ["checkMesh", "-allGeometry", "-allTopology"]),
    ]:
        if not run(name, args, geometry=name == "geometry"):
            break
    else:
        before = _mesh_identity(case)
        write_json(root / "mesh-identity.json", before)
        if (
            plan.mode == "solve"
            and _mesh_metrics((case / "log.checkMesh").read_text())["complete"]
        ):
            run("rhoSimpleFoam", ["rhoSimpleFoam"])
            if before != _mesh_identity(case):
                raise ValueError("Native mesh changed during the solver run.")
    if probe(plan.runtime)["identities"] != runtime["identities"]:
        raise ValueError("OpenCFD runtime changed during acquisition.")
    result = _assess(root, plan, stages)
    write_json(root / "report.json", result)
    seal(root, KIND)
    return result


def inspect_wing(root):
    root = Path(root).absolute()
    verify(root, KIND)
    plan = WingPlan.model_validate(read_json(root / "plan.json"))
    verify_benchmark(root / "benchmark", BENCHMARK)
    if digest(root / "geometry.stp") != STEP_SHA256:
        raise ValueError("Wing source geometry differs from catalog pin.")
    for name, content in case_files(
        plan.iterations, plan.surface_level, plan.wall_treatment, plan.layer_shrinker, plan.mesh_profile, plan.layer_profile
    ).items():
        if (root / "case" / name).read_bytes() != content.encode("ascii"):
            raise ValueError("Native wing recipe changed: " + name)
    stages = read_json(root / "stages.json")
    names = [
        "geometry",
        "blockMesh",
        "surfaceFeatureExtract",
        "snappyHexMesh",
        "checkMesh",
        "checkMesh.full",
        "rhoSimpleFoam",
    ]
    if (
        not stages
        or len(stages) > (7 if plan.mode == "solve" else 6)
        or [s["name"] for s in stages] != names[: len(stages)]
    ):
        raise ValueError("Native stage order changed.")
    arguments = {
        "geometry": [],
        "blockMesh": ["blockMesh"],
        "surfaceFeatureExtract": ["surfaceFeatureExtract"],
        "snappyHexMesh": ["snappyHexMesh", "-overwrite"],
        "checkMesh": ["checkMesh"],
        "checkMesh.full": ["checkMesh", "-allGeometry", "-allTopology"],
        "rhoSimpleFoam": ["rhoSimpleFoam"],
    }
    for stage in stages:
        if stage["args"] != arguments[stage["name"]] or stage["status"] not in {
            "completed",
            "failed",
            "cancelled",
            "timed_out",
        }:
            raise ValueError(
                "Native stage command or state differs from the frozen workflow."
            )
        if (
            (stage["status"] == "completed" and stage["return_code"] != 0)
            or (stage["status"] == "failed" and stage["return_code"] == 0)
            or stage["timed_out"] != (stage["status"] == "timed_out")
        ):
            raise ValueError("Inconsistent native process outcome.")
        if stage["status"] == "completed" and stage["name"] != "geometry":
            log = (root / "case" / ("log." + stage["name"])).read_text(errors="replace")
            if (
                "OPENFOAM=2606" not in log
                or "www.openfoam.com" not in log
                or not re.search(r"^End\s*$", log, re.MULTILINE)
            ):
                raise ValueError(
                    "Completed native stage is missing its OpenCFD version or terminal log evidence."
                )
    runtime = read_json(root / "runtime.json")
    if (
        runtime["runtime"] != plan.runtime.model_dump(mode="json")
        or not runtime["identities"]
    ):
        raise ValueError("Runtime receipt differs from the plan.")
    if (root / "mesh-identity.json").exists() and read_json(
        root / "mesh-identity.json"
    ) != _mesh_identity(root / "case"):
        raise ValueError("Mesh identity differs from the owned generation.")
    if any(s["name"] == "geometry" and s["status"] == "completed" for s in stages):
        geometry = read_json(root / "case/constant/triSurface/wing.json")
        if geometry["source_sha256"] != STEP_SHA256 or geometry["stl_sha256"] != digest(
            root / "case/constant/triSurface/wing.stl"
        ):
            raise ValueError("Gmsh surface is detached from the owned CAD derivation.")
    result = _assess(root, plan, stages)
    if result != read_json(root / "report.json"):
        raise ValueError(
            "Native wing report does not reproduce from the retained evidence."
        )
    return result
