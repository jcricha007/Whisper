"""Replayable drag accounting for the pinned native flat-plate recipe."""

import csv
import math
from pathlib import Path
import shutil

from whisper.service import write_json
from .capture import check_cancel, copy_file, digest, fresh, local, read_json, seal, verify
from .native_plate import OBSERVATIONS, PlatePlan, inspect_plate
from .plate_fields import STATION_M, csv_text, read_fields
from .plate_grid import GRIDS
from .reference_compare import ReferenceObservation, _interpolate, _reference_rows
from .review import number
from .structured_wall import _parse_grid

KIND = "native-flatplate-drag-audit-v1"
AREA_M2 = 2.0
# Fixed diagnostic regions in grid metres, not new reference acceptance windows.
REGIONS = (("leading_edge", 0.0, 0.1), ("interior", 0.1, 1.9), ("outlet", 1.9, 2.0))
ABS_CD_TOLERANCE = 1e-9
REL_CD_TOLERANCE = 1e-5  # accommodates legacy VTK's seven significant digits


def integrate(curve, lo, hi, *, absolute=False):
    """Exact integral of the retained piecewise-linear curve on its support."""
    if lo < curve[0][0] or hi > curve[-1][0] or hi < lo:
        raise ValueError("Integration cannot extrapolate beyond measured support.")
    if hi == lo:
        return 0.0
    knots = [
        (lo, _interpolate(curve, lo)),
        *(p for p in curve if lo < p[0] < hi),
        (hi, _interpolate(curve, hi)),
    ]
    pieces = []
    for (x0, y0), (x1, y1) in zip(knots, knots[1:]):
        if absolute and y0 * y1 < 0:
            # Split at the zero crossing. Endpoint absolute trapezoids overestimate this area.
            value = (x1 - x0) * (y0 * y0 + y1 * y1) / (2 * (abs(y0) + abs(y1)))
        else:
            value = (x1 - x0) * (abs(y0) + abs(y1) if absolute else y0 + y1) / 2
        pieces.append(value)
    return math.fsum(pieces)


def reference_error(curve, reference):
    """Locate the same reference-sampled errors used by the existing comparison."""
    lo, hi = max(curve[0][0], reference[0][0]), min(curve[-1][0], reference[-1][0])
    errors = [(x, _interpolate(curve, x) - cf) for x, cf in reference if lo <= x <= hi]
    if len(errors) < 3:
        raise ValueError("Insufficient common reference support for the drag audit.")
    worst = max(errors, key=lambda p: abs(p[1]))
    return dict(
        support_m=[lo, hi],
        samples=len(errors),
        worst_x_m=worst[0],
        signed_error_at_worst=worst[1],
        maximum_absolute_error=abs(worst[1]),
        rmse=math.sqrt(math.fsum(v * v for _, v in errors) / len(errors)),
        errors=errors,
    )


def drag_budget(curve, reference, final_cd, tail_cd):
    """Unit-span straight plate only. Pressure has zero streamwise projected area."""
    if (
        len(curve) < 3
        or curve[0][0] != 0
        or curve[-1][0] != 2
        or any(a[0] >= b[0] for a, b in zip(curve, curve[1:]))
        or not all(math.isfinite(v) for p in curve for v in p)
    ):
        raise ValueError("Drag accounting requires the complete ordered 0–2 m plate.")
    surface_cd = integrate(curve, 0, 2) / AREA_M2
    delta = surface_cd - number(final_cd)
    tolerance = ABS_CD_TOLERANCE + REL_CD_TOLERANCE * abs(final_cd)
    lo, hi = max(curve[0][0], reference[0][0]), min(curve[-1][0], reference[-1][0])
    knots = sorted(
        {lo, hi, *(x for x, _ in curve if lo < x < hi), *(x for x, _ in reference if lo < x < hi)}
    )
    difference = [(x, _interpolate(curve, x) - _interpolate(reference, x)) for x in knots]
    regions = []
    for name, a, b in REGIONS:
        rlo, rhi = max(a, lo), min(b, hi)
        supported = rlo < rhi
        cd = integrate(curve, a, b) / AREA_M2
        regions.append(
            dict(
                name=name,
                bounds_m=[a, b],
                native_cd=cd,
                native_drag_fraction=cd / surface_cd if surface_cd else None,
                reference_support_m=[rlo, rhi] if supported else None,
                reference_coverage_fraction=(rhi - rlo) / (b - a) if supported else 0.0,
                common_support_delta_cd=integrate(difference, rlo, rhi) / AREA_M2 if supported else None,
                absolute_error_integral_cd=integrate(difference, rlo, rhi, absolute=True) / AREA_M2
                if supported
                else None,
            )
        )
    faces, cumulative = [], 0.0
    for i, ((x0, cf0), (x1, cf1)) in enumerate(zip(curve, curve[1:])):
        contribution = (x1 - x0) * (cf0 + cf1) / (2 * AREA_M2)
        cumulative = math.fsum((cumulative, contribution))
        faces.append(
            dict(
                face=i,
                x_start_m=x0,
                x_end_m=x1,
                cf_mean=(cf0 + cf1) / 2,
                delta_cd=contribution,
                cumulative_cd=cumulative,
            )
        )
    return dict(
        surface_cd=surface_cd,
        final_history_cd=final_cd,
        tail_mean_cd=number(tail_cd),
        surface_minus_final_cd=delta,
        surface_minus_tail_cd=surface_cd - tail_cd,
        final_minus_tail_cd=final_cd - tail_cd,
        reconciliation=dict(
            status="passed" if abs(delta) <= tolerance else "failed",
            absolute_cd_tolerance=ABS_CD_TOLERANCE,
            relative_cd_tolerance=REL_CD_TOLERANCE,
            effective_cd_tolerance=tolerance,
        ),
        pressure_cd_from_flat_geometry=0.0,
        reference_area_m2=AREA_M2,
        span_m=1.0,
        regions=regions,
        faces=faces,
    )


def _case(root, item, reference):
    name = item["case"]
    path = root / "cases" / name
    ni, _, points = _parse_grid((path / "grid.p2dfmt").read_bytes())
    first = GRIDS["medium" if name == "expanded" else name][4]
    wall_points = points[0][first:]
    if any(y != 0 for _, y in wall_points):
        raise ValueError("Only the admitted horizontal flat plate supports this force accounting.")
    fields = read_fields(path / "wall.vtk", wall_points, ni, surface=True)
    nodal = [(p[0], cf) for p, cf in zip(wall_points, fields["Skin_Friction_Coefficient"][::3])]
    with (path / "iterations.csv").open(newline="") as stream:
        history = list(csv.DictReader(stream))
    final_cd = number(history[-1]["qoi"])
    budget = drag_budget(nodal, reference, final_cd, item["iterations"]["qoi_mean"])
    with (path / "cf.csv").open(newline="") as stream:
        face_curve = [(number(r["coordinate"]), number(r["value"])) for r in csv.DictReader(stream)]
    return dict(
        case=name,
        cells=item["mesh"]["cells"],
        run_checks=item["exported_evidence_checks"],
        last_iteration=int(history[-1]["iteration"]),
        drag=budget,
        existing_face_comparison=reference_error(face_curve, reference),
        nodal_comparison=reference_error(nodal, reference),
        station=dict(
            x_m=STATION_M,
            native_cf=_interpolate(nodal, STATION_M),
            reference_cf=_interpolate(reference, STATION_M),
        ),
        nodal_cf=nodal,
    )


def _trend(values):
    if len(values) != 3:
        return "requires_three_grids"
    d0, d1 = values[1] - values[0], values[2] - values[1]
    if min(abs(d0), abs(d1)) <= 1e-12 * max(1, *map(abs, values)):
        return "unresolved_difference"
    return "monotonic" if d0 * d1 > 0 else "nonmonotonic"


def _iteration_check(baseline_root, longer_root, baseline, longer):
    short_plan, long_plan = [
        PlatePlan.model_validate(read_json(p / "plan.json")) for p in (baseline_root, longer_root)
    ]
    ignore = {"iterations", "timeout_seconds"}
    if (
        short_plan.model_dump(exclude=ignore) != long_plan.model_dump(exclude=ignore)
        or long_plan.iterations <= short_plan.iterations
        or read_json(baseline_root / "solver.json")["sha256"]
        != read_json(longer_root / "solver.json")["sha256"]
    ):
        raise ValueError(
            "Iteration comparison requires the same solver, family, cases and threads with a larger budget."
        )
    for name in short_plan.cases:
        paths = [p / "cases" / name for p in (baseline_root, longer_root)]
        for filename in ("mesh.su2", "grid.p2dfmt", "source.p2dfmt", "geometry.txt"):
            if digest(paths[0] / filename) != digest(paths[1] / filename):
                raise ValueError("Iteration comparison changed the geometry or grid.")
        configs = [
            tuple(
                line
                for line in (p / "plate.cfg").read_text().splitlines()
                if not line.startswith(("ITER=", "OUTPUT_WRT_FREQ="))
            )
            for p in paths
        ]
        if configs[0] != configs[1]:
            raise ValueError("Iteration comparison changed the frozen solver settings.")
    rows = []
    for a, b in zip(baseline["cases"], longer["cases"]):
        if a["case"] != b["case"]:
            raise ValueError("Iteration comparison case sequence differs.")
        old, new = a["drag"]["tail_mean_cd"], b["drag"]["tail_mean_cd"]
        rows.append(
            dict(
                case=a["case"],
                iterations=[a["last_iteration"], b["last_iteration"]],
                additional_iterations_completed=b["last_iteration"] > a["last_iteration"],
                run_checks=[a["run_checks"], b["run_checks"]],
                tail_cd=[old, new],
                relative_tail_cd_change=abs((new - old) / old) if old else None,
                station_cf_change=b["station"]["native_cf"] - a["station"]["native_cf"],
                region_cd_changes={
                    r["name"]: s["native_cd"] - r["native_cd"]
                    for r, s in zip(a["drag"]["regions"], b["drag"]["regions"])
                },
            )
        )
    return dict(
        kind="same-recipe-iteration-sensitivity",
        requested_budgets=[short_plan.iterations, long_plan.iterations],
        cases=rows,
        qualification="diagnostic_only",
    )


def analyze_plate(root, *, cancel=None):
    """Read-only diagnostic. Existing v1 captures and scientific gates stay unchanged."""
    root = Path(root).absolute()
    source = inspect_plate(root)
    if source["execution"] != "completed":
        raise ValueError("Drag audit requires a completed native plate suite.")
    obs = ReferenceObservation.model_validate(OBSERVATIONS[0])
    reference = _reference_rows(
        (root / "benchmark/references" / obs.reference_asset).read_bytes(),
        obs,
        dict(coordinate_column=0, value_column=1, reference_coordinate="x_grid_m"),
    )
    cases = []
    for item in source["cases"]:
        check_cancel(cancel)
        cases.append(_case(root, item, reference))
    grid = [r for r in cases if r["case"] in GRIDS]
    return dict(
        kind=KIND,
        source_receipt_sha256=digest(root / "receipt.json"),
        plan=read_json(root / "plan.json"),
        cases=cases,
        reference_cf=reference,
        grid_diagnostics=dict(
            cases=[r["case"] for r in grid],
            total_cd_trend=_trend([r["drag"]["tail_mean_cd"] for r in grid]),
            station_cf_trend=_trend([r["station"]["native_cf"] for r in grid]),
            station_x_m=STATION_M,
            station_cf=[r["station"]["native_cf"] for r in grid],
        ),
        original_grid_study=source["grid_study"],
        original_domain_check=source["domain_check"],
        original_reference_checks=source["references"],
        interpretation="Diagnostic accounting only. No automatic cause attribution or new acceptance window.",
        physical_validation="not_assessed",
    )


def _report(root, cancel=None):
    result = analyze_plate(root / "suite", cancel=cancel)
    result["iteration_comparison"] = None
    if (root / "longer").exists():
        longer = analyze_plate(root / "longer", cancel=cancel)
        result["iteration_comparison"] = _iteration_check(
            root / "suite", root / "longer", result, longer
        )
        result["longer_receipt_sha256"] = longer["source_receipt_sha256"]
        result["longer_analysis"] = longer
    return result


def export_plate_audit(suite, output, *, longer=None, cancel=None):
    """Capture verified inputs for portable offline replay, without altering the originals."""
    sources = [Path(p).absolute() for p in (suite, longer) if p is not None]
    target = Path(output).absolute()
    if any(target.resolve().is_relative_to(p.resolve()) for p in sources):
        raise ValueError("Audit output must be outside its input suites.")
    for source in sources:
        inspect_plate(source)
    root = fresh(local(target.parent, target.name))
    for name, source in zip(("suite", "longer"), sources):
        before = digest(source / "receipt.json")
        shutil.copytree(
            source,
            root / name,
            symlinks=True,
            copy_function=lambda src, dst: copy_file(Path(src), Path(dst), cancel),
        )
        verify(root / name)
        if before != digest(root / name / "receipt.json") or before != digest(source / "receipt.json"):
            raise ValueError("Source capture changed during audit capture.")
    report = _report(root, cancel)
    write_json(root / "report.json", report)
    for case in report["cases"]:
        faces = case["drag"]["faces"]
        (root / (case["case"] + "-drag.csv")).write_text(
            csv_text(list(faces[0]), [list(r.values()) for r in faces]), encoding="utf-8", newline=""
        )
    seal(root, KIND)
    return report


def inspect_plate_audit(root):
    root = Path(root).absolute()
    verify(root, KIND)
    report = _report(root)
    # Compare JSON forms because coordinate pairs are tuples in memory and lists on disk.
    import json

    if json.loads(json.dumps(report)) != read_json(root / "report.json"):
        raise ValueError("Drag audit report does not reproduce from native evidence.")
    for case in report["cases"]:
        faces = case["drag"]["faces"]
        expected = csv_text(list(faces[0]), [list(r.values()) for r in faces]).encode()
        if (root / (case["case"] + "-drag.csv")).read_bytes() != expected:
            raise ValueError("Drag contribution table does not reproduce from native evidence.")
    return report
