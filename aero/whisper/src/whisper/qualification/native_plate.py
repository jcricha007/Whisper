"""Owned native SU2 plate execution, acquisition and offline evidence review."""

import csv
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import Field
from whisper.execution import run_process
from whisper.models import ExecutionStatus, StrictModel
from whisper.service import write_json
from .capture import (
    capture_benchmark,
    capture_run,
    digest,
    fresh,
    local,
    read_json,
    read_run,
    seal,
    verify,
    verify_benchmark,
)
from .catalog import catalog
from .models import RunRequest
from .plate_fields import STATION_M, csv_text, field_exports, history_export
from .plate_grid import GRIDS, config_text, grid_bytes, mesh_and_metrics, study_grid
from .reference_compare import _interpolate, _reference_rows, compare_reference
from .review import review_run
from .structured_wall import KNOWN, _parse_grid
from .study import review_study, run_study

BENCHMARK = "tmr-flatplate-sa"
KIND = "native-flatplate-suite-v1"
GEOMETRY = "Flat plate from (0,0) to (2,0) metres, unit span.\n"
OBSERVATIONS = [
    dict(
        name="skin-friction",
        quantity="cf",
        native_table="cf",
        reference_asset="FlatPlate/SA/cf_plate.dat",
        reference_zone="CFL3D",
        normalization_scale=0.004,
        maximum_normalized_rmse=0.2,
        maximum_absolute_error=0.003,
        minimum_reference_coordinate_coverage=0.90,
    ),
    dict(
        name="velocity-profile",
        quantity="u_plus",
        native_table="uplus",
        reference_asset="FlatPlate/SA/flatplate_u+y+.dat",
        reference_zone="0.97008",
        normalization_scale=20.0,
        maximum_normalized_rmse=0.15,
        maximum_absolute_error=3.0,
        minimum_reference_coordinate_coverage=0.90,
    ),
]


class PlatePlan(StrictModel):
    recipe: Literal[
        "legacy-farfield", "pressure-outlet", "pressure-outlet-first-order-sa"
    ] = "legacy-farfield"
    mode: Literal["single", "study"] = "single"
    family: Literal["published", "wall-focused"] = "published"
    iterations: int = Field(default=6000, ge=64, le=20000, strict=True)
    timeout_seconds: int = Field(default=600, ge=1, le=2400, strict=True)
    threads: int = Field(default=1, ge=1, le=2, strict=True)

    @property
    def cases(self):
        return ("coarse",) if self.mode == "single" else ("coarse", "medium", "fine", "expanded")


def _level(case):
    return "medium" if case == "expanded" else case


def _inputs(path, plan, case, *, write):
    level = _level(case)
    source = local(path, "source.p2dfmt")
    if source.stat().st_size > 32 * 1024**2:
        raise ValueError("Native source grid exceeds the input bound.")
    raw = source.read_bytes()
    grid = study_grid(raw, level, plan.family, case == "expanded")
    if hashlib.sha256(grid).hexdigest() not in KNOWN:
        raise ValueError("Grid differs from the reviewed construction pin.")
    mesh, metrics, diagnostics = mesh_and_metrics(grid, level)
    expected = {
        "grid.p2dfmt": grid,
        "mesh.su2": mesh,
        "plate.cfg": config_text(plan.iterations, plan.recipe).encode(),
        "geometry.txt": GEOMETRY.encode(),
    }
    for name, data in expected.items():
        if write:
            (path / name).write_bytes(data)
        elif (path / name).read_bytes() != data:
            raise ValueError("Native input differs from the pinned generation: " + name)
    if write:
        write_json(path / "metrics.json", metrics)
        write_json(path / "mesh-diagnostics.json", diagnostics)
    elif metrics != read_json(path / "metrics.json") or diagnostics != read_json(
        path / "mesh-diagnostics.json"
    ):
        raise ValueError("Mesh metrics do not reproduce from the source grid.")
    return _parse_grid(grid)[2], diagnostics


def _request(case, plan, bounds):
    level = _level(case)
    return RunRequest.model_validate(
        dict(
            benchmark=BENCHMARK,
            purpose="solver_evidence",
            producer="WHISPER native SU2 plate acquisition v1",
            export_method="SU2 8.5 point fields to complete structured faces, signed native open-marker mass flux history",
            solver=dict(
                name="SU2",
                version="8.5.0",
                turbulence_model="SA",
                spatial_scheme=(
                    "Roe, unlimited MUSCL flow and turbulence, implicit Euler"
                    if plan.recipe == "legacy-farfield"
                    else "Roe, unlimited MUSCL flow, "
                    + ("first-order" if plan.recipe.endswith("first-order-sa") else "MUSCL")
                    + " SA advection, implicit Euler, Reynolds-matched pressure outlet"
                ),
                formal_order=1 if plan.recipe.endswith("first-order-sa") else 2,
            ),
            conditions={
                **catalog(BENCHMARK)["conditions"],
                "temperature_K": 300.0,
                "iteration_budget": plan.iterations,
            },
            references=dict(length_m=2.0, area_m2=2.0, span_m=1.0, reynolds_length_m=1.0),
            frame="SI metres, +x streamwise, +y wall normal, unit span in z",
            geometry_variant=catalog(BENCHMARK)["geometry_variant"],
            domain_bounds_m=bounds,
            refinement_family="nested TMR " + plan.family,
            refinement_description=f"{level} streamwise and wall-normal spacing on the original domain",
            refined_axes=["x", "y"],
            qoi="SU2 integrated plate drag coefficient CD (+x), reference area 2 m2",
            walls=dict(mesh_family="single_block_structured", required_patches=["viscous_solid"]),
            files=dict(
                geometry="geometry.txt",
                mesh="grid.p2dfmt",
                native_config="plate.cfg",
                mesh_metrics="metrics.json",
                execution="execution.json",
                history="iterations.csv",
                wall_inventory="inventory.csv",
                wall_samples="samples.csv",
            ),
            comparison_tables=dict(
                cf=dict(
                    path="cf-overlap.csv",
                    quantity="cf",
                    coordinate="x_grid_m",
                    extraction_identity="mean endpoint streamwise Cf, unit-span wall-face midpoints",
                ),
                uplus=dict(
                    path="uplus-overlap.csv",
                    quantity="u_plus",
                    coordinate="y_plus",
                    station_x_grid_m=STATION_M,
                    extraction_identity="linear x interpolation at 0.97008 m, local wall rho/mu and streamwise Cf",
                ),
            ),
        )
    )


def _overlap(native_text, benchmark, observation):
    """Publish the entire common support, without extrapolation or fitting."""
    contract = dict(
        coordinate_column=0,
        value_column=1,
        reference_coordinate=("log10_y_plus" if observation["quantity"] == "u_plus" else "x_grid_m"),
    )
    from .reference_compare import ReferenceObservation

    definition = ReferenceObservation.model_validate(observation)
    reference = _reference_rows(
        (benchmark / "references" / definition.reference_asset).read_bytes(), definition, contract
    )
    native = [
        (float(r["coordinate"]), float(r["value"])) for r in csv.DictReader(io.StringIO(native_text))
    ]
    if len(native) < 3 or any(a[0] >= b[0] for a, b in zip(native, native[1:])):
        raise ValueError("Native profile has insufficient or unordered samples.")
    lo, hi = max(native[0][0], reference[0][0]), min(native[-1][0], reference[-1][0])
    if hi <= lo:
        raise ValueError("Native and reference profile supports do not overlap.")
    selected = [
        (lo, _interpolate(native, lo)),
        *(v for v in native if lo < v[0] < hi),
        (hi, _interpolate(native, hi)),
    ]
    return csv_text(["coordinate", "value"], selected)


def _exports(path, points, case, benchmark):
    data = field_exports(path, points, GRIDS[_level(case)][4])
    data["iterations.csv"] = history_export(path / "history.csv")
    for obs in OBSERVATIONS:
        name = obs["native_table"]
        data[name + "-overlap.csv"] = _overlap(data[name + ".csv"], benchmark, obs)
    return data


def _process_record(outcome, command, solver_sha):
    return dict(
        status=outcome.status.value,
        exit_code=outcome.return_code,
        seconds=outcome.elapsed_seconds,
        timed_out=outcome.timed_out,
        command=command,
        solver_sha256=solver_sha,
    )


def _complete_case(path, plan, case, benchmark, *, write):
    points, diagnostics = _inputs(path, plan, case, write=False)
    process = read_json(path / "process.json")
    if process["status"] != "completed" or process["exit_code"] != 0:
        raise ValueError("Native process " + process["status"] + "; inspect solver logs.")
    request = _request(case, plan, diagnostics["bounds"])
    exports = _exports(path, points, case, benchmark)
    execution = dict(exit_code=0, solver_name="SU2", solver_version="8.5.0", command=process["command"])
    if write:
        for name, value in exports.items():
            (path / name).write_bytes(value.encode())
        write_json(path / "execution.json", execution)
        write_json(path / "request.json", request.model_dump(mode="json"))
        capture_run(path / "request.json", path / "capture")
    else:
        for name, value in exports.items():
            if (path / name).read_bytes() != value.encode():
                raise ValueError("Native field/history export does not reproduce: " + name)
        if execution != read_json(path / "execution.json") or request != RunRequest.model_validate(
            read_json(path / "request.json")
        ):
            raise ValueError("Execution or run declaration differs from native acquisition.")
        captured, receipt = read_run(path / "capture")
        for role, name in request.files.model_dump().items():
            if digest(path / name) != receipt["artifacts"][captured.files.model_dump()[role]]:
                raise ValueError("Run capture is detached from native artifact: " + role)
        for key, declaration in request.comparison_tables.items():
            if (
                digest(path / declaration.path)
                != receipt["artifacts"][captured.comparison_tables[key].path]
            ):
                raise ValueError("Comparison table is detached from the native output.")
        if read_json(path / "capture/source-request.json") != request.model_dump(mode="json"):
            raise ValueError("Captured source request differs from the native recipe.")
    review = review_run(path / "capture")
    regions = review["walls"]["regions"]
    return dict(
        case=case,
        status="captured",
        gates=review["gates"],
        iterations=review["iterations"],
        mesh=review["mesh"],
        mesh_diagnostics=diagnostics,
        wall=regions[0],
        failed_wall_regions=[r["region"] for r in regions if not r["passed"]],
        exported_evidence_checks=review["exported_evidence_checks"],
    )


def _run_case(root, plan, case, executable, solver_sha, sources, cancel):
    path = root / "cases" / case
    path.mkdir()
    level = _level(case)
    (path / "source.p2dfmt").write_bytes(grid_bytes(level, sources))
    _inputs(path, plan, case, write=True)
    if digest(executable) != solver_sha:
        raise ValueError("Solver changed after the version probe.")
    command = [str(executable), "plate.cfg", "-t", str(plan.threads)]
    outcome = run_process(
        command=command,
        working_directory=path,
        stdout_path=path / "solver.stdout",
        stderr_path=path / "solver.stderr",
        timeout_seconds=plan.timeout_seconds,
        cancel=cancel,
    )
    write_json(path / "process.json", _process_record(outcome, command, solver_sha))
    if digest(executable) != solver_sha:
        raise ValueError("Solver changed during execution.")
    return _complete_case(path, plan, case, root / "benchmark", write=True)


def _reference(root, case, *, write):
    request = dict(
        benchmark_capture="benchmark", run_capture=f"cases/{case}/capture", observations=OBSERVATIONS
    )
    file = root / f"compare-{case}.json"
    destination = root / f"reference-{case}"
    if write:
        write_json(file, request)
    elif read_json(file) != request:
        raise ValueError("Reference policy differs from the predeclared profile comparison.")
    with TemporaryDirectory() as folder:
        try:
            measured = compare_reference(file, destination if write else Path(folder) / "reference")
        except ValueError as exc:
            if destination.exists():
                raise
            return dict(comparison_checks="unavailable", observations=[], reason=str(exc))
    if not write:
        verify(destination, "reference-comparison")
        if measured != read_json(destination / "report.json"):
            raise ValueError("Reference comparison does not reproduce.")
    return measured


def _nested(coarse, fine):
    if (
        len(fine) != 2 * len(coarse) - 1
        or len(fine[0]) != 2 * len(coarse[0]) - 1
        or any(
            point != fine[2 * j][2 * i] for j, row in enumerate(coarse) for i, point in enumerate(row)
        )
    ):
        raise ValueError(
            "The grid family does not preserve every coarse node under two-axis refinement."
        )


def _points(root, case):
    return _parse_grid((root / "cases" / case / "grid.p2dfmt").read_bytes())[2]


def _assess(root, plan, cases, *, write, cancel=None, stopped=False):
    captures = {r["case"]: r for r in cases if r["status"] == "captured"}
    if stopped:
        return dict(
            kind=KIND,
            execution="cancelled",
            cases=cases,
            references={},
            grid_study=None,
            domain_check=None,
            physical_validation="not_assessed",
        )
    comparisons = {}
    for case, row in captures.items():
        if row["exported_evidence_checks"] != "passed":
            comparisons[case] = dict(status="blocked_by_run_checks")
        else:
            result = _reference(root, case, write=write)
            comparisons[case] = dict(
                status=result["comparison_checks"], observations=result["observations"]
            )
            if "reason" in result:
                comparisons[case]["reason"] = result["reason"]
    study = domain = None
    if plan.mode == "study" and set(GRIDS) <= captures.keys():
        coarse, medium, fine = (_points(root, name) for name in GRIDS)
        _nested(coarse, medium)
        _nested(medium, fine)
        spec = dict(benchmark_capture="benchmark", **{key: f"cases/{key}/capture" for key in GRIDS})
        if write:
            write_json(root / "study-input.json", spec)
            result = run_study(root / "study-input.json", root / "study", cancel=cancel)
        else:
            if read_json(root / "study-input.json") != spec:
                raise ValueError("Three-grid source selection changed.")
            for key in GRIDS:
                if digest(root / "study" / key / "receipt.json") != digest(
                    root / "cases" / key / "capture/receipt.json"
                ):
                    raise ValueError("Grid study capture differs from the measured native case.")
            result = review_study(root / "study", cancel=cancel)
        study = {
            k: result[k]
            for k in (
                "exported_study_checks",
                "admission_gates",
                "gci_gates",
                "inputs_fine_to_coarse",
                "analysis",
            )
        }
    if {"medium", "expanded"} <= captures.keys():
        original = _points(root, "medium")
        enlarged = _points(root, "expanded")
        if len(enlarged) != len(original) + 2 or enlarged[: len(original)] != original:
            raise ValueError("Domain comparison changed the original grid.")
        base, other = captures["medium"], captures["expanded"]
        q0, q1 = [r["iterations"]["qoi_mean"] for r in (base, other)]
        change = abs((q1 - q0) / q0) if abs(q0) > 1e-12 else None
        admitted = all(r["exported_evidence_checks"] == "passed" for r in (base, other))
        passed = admitted and change is not None and change <= 0.01
        domain = dict(
            status=("passed" if passed else "failed") if admitted else "blocked_by_run_checks",
            baseline_cd=q0,
            expanded_cd=q1,
            relative_change=change,
            maximum_relative_change=0.01,
            original_grid_nodes_preserved=True,
            upper_bound_m=[1.0, 1.5],
        )
    return dict(
        kind=KIND,
        execution="completed" if len(captures) == len(plan.cases) else "incomplete",
        cases=cases,
        references=comparisons,
        grid_study=study,
        domain_check=domain,
        physical_validation="not_assessed",
    )


def acquire_plate(output, executable, plan=None, *, sources=None, cancel=None, progress=None):
    plan = PlatePlan.model_validate(plan or {})
    exe = Path(executable).absolute()
    if not exe.is_file():
        raise ValueError("Choose an installed SU2_CFD executable.")
    target = Path(output).absolute()
    if sources and target.resolve().is_relative_to(Path(sources).resolve()):
        raise ValueError("Choose an output folder outside the source mirror.")
    root = fresh(local(target.parent, target.name))
    write_json(root / "plan.json", plan.model_dump())
    capture_benchmark(BENCHMARK, root / "benchmark", sources=sources, cancel=cancel)
    solver_sha = digest(exe)
    probe = run_process(
        command=[str(exe), "--help"],
        working_directory=root,
        stdout_path=root / "version.stdout",
        stderr_path=root / "version.stderr",
        timeout_seconds=10,
        cancel=cancel,
    )
    if probe.status != ExecutionStatus.COMPLETED or "SU2 v8.5.0 " not in (
        root / "version.stdout"
    ).read_text(errors="replace"):
        raise ValueError("This plate recipe requires installed SU2 8.5.0. Version logs are retained.")
    write_json(root / "solver.json", dict(executable=str(exe), sha256=solver_sha, version="8.5.0"))
    (root / "cases").mkdir()
    cases = []
    for case in plan.cases:
        if cancel is not None and cancel.is_set():
            cases.append(dict(case=case, status="cancelled"))
            continue
        if progress:
            progress(case)
        try:
            row = _run_case(root, plan, case, exe, solver_sha, sources, cancel)
        except (OSError, ValueError, OverflowError) as exc:
            row = dict(
                case=case,
                status="cancelled" if cancel and cancel.is_set() else "failed",
                reason=str(exc),
            )
        cases.append(row)
        write_json(root / "progress.json", dict(cases=cases))
    write_json(root / "progress.json", dict(cases=cases))
    try:
        result = _assess(
            root, plan, cases, write=True, cancel=cancel, stopped=bool(cancel and cancel.is_set())
        )
    except ValueError:
        if cancel is None or not cancel.is_set():
            raise
        result = _assess(root, plan, cases, write=True, stopped=True)
    write_json(root / "report.json", result)
    seal(root, KIND)
    return result


def inspect_plate(output):
    root = Path(output).absolute()
    verify(root, KIND)
    plan = PlatePlan.model_validate(read_json(root / "plan.json"))
    verify_benchmark(root / "benchmark", BENCHMARK)
    solver = read_json(root / "solver.json")
    if solver["version"] != "8.5.0" or "SU2 v8.5.0 " not in (root / "version.stdout").read_text(
        errors="replace"
    ):
        raise ValueError("Version probe differs from the admitted solver.")
    recorded = read_json(root / "report.json")
    cases = recorded["cases"]
    if read_json(root / "progress.json") != {"cases": cases} or [r["case"] for r in cases] != list(
        plan.cases
    ):
        raise ValueError("Suite case sequence differs from plan.")
    rebuilt = []
    for row in cases:
        case = row["case"]
        path = root / "cases" / case
        if row["status"] == "captured":
            proc = read_json(path / "process.json")
            if (
                proc["command"] != [solver["executable"], "plate.cfg", "-t", str(plan.threads)]
                or proc["solver_sha256"] != solver["sha256"]
            ):
                raise ValueError("Solver process identity differs from the suite.")
            rebuilt.append(_complete_case(path, plan, case, root / "benchmark", write=False))
        elif row["status"] in ("failed", "cancelled"):
            if (path / "capture/receipt.json").exists():
                try:
                    _complete_case(path, plan, case, root / "benchmark", write=False)
                except (OSError, ValueError, OverflowError):
                    pass
                else:
                    raise ValueError("A captured case was relabelled as failed.")
            rebuilt.append(row)
        else:
            raise ValueError("Inconsistent plate case status.")
    result = _assess(root, plan, rebuilt, write=False, stopped=recorded["execution"] == "cancelled")
    if result != recorded:
        raise ValueError("Plate suite report differs from the retained native evidence.")
    return result


def plot_data(output, case):
    """Reinspect the sealed case before displaying matched native/reference series."""
    root = Path(output).absolute()
    report = inspect_plate(root)
    row = next((r for r in report["cases"] if r["case"] == case and r["status"] == "captured"), None)
    if row is None:
        raise ValueError("Select a case with captured native fields.")
    path = root / "cases" / row["case"]

    def rows(name):
        with (path / name).open(encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    inventory = rows("inventory.csv")
    samples = {r["face_id"]: float(r["y_plus"]) for r in rows("samples.csv")}
    from .reference_compare import ReferenceObservation

    obs = ReferenceObservation.model_validate(OBSERVATIONS[0])
    reference = _reference_rows(
        (root / "benchmark/references" / obs.reference_asset).read_bytes(),
        obs,
        dict(coordinate_column=0, value_column=1, reference_coordinate="x_grid_m"),
    )
    return dict(
        kind="plate-profiles",
        case=case,
        run_checks=row["exported_evidence_checks"],
        cf_reference=reference,
        cf=[(float(r["coordinate"]), float(r["value"])) for r in rows("cf.csv")],
        y_plus=[(float(r["x_over_l"]), samples[r["face_id"]]) for r in inventory],
    )
