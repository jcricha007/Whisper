"""Controlled layer-shrinker comparison; mesh screening never earns flow qualification."""

import shutil
from pathlib import Path

from whisper.service import write_json

from .capture import (
    check_cancel,
    copy_file,
    digest,
    fresh,
    local,
    read_json,
    seal,
    verify,
)
from .native_wing import WingPlan, inspect_wing

KIND = "native-wing-mesh-comparison-v1"


def mesh_summary(report):
    """Use every measured span bin and retain unsupported-face failures.

    Layer-only screening deliberately does not require a y+ field, which only
    exists after a solve. The original full-wall gate remains untouched.
    """
    wall = report.get("wall")
    regions = (
        []
        if wall is None
        else [
            {
                "span_bounds": r["span_bounds"],
                "area_m2": r["area_m2"],
                "faces": r["faces"],
                "layer_area_fraction": r["layer_area_fraction"],
            }
            for r in wall["regions"]
        ]
    )
    stages = {
        s["name"]
        for s in report["stages"]
        if s["status"] == "completed" and s["return_code"] == 0
    }
    gates = {
        "mesh_execution": {
            "geometry",
            "blockMesh",
            "surfaceFeatureExtract",
            "snappyHexMesh",
            "checkMesh",
            "checkMesh.full",
        }
        <= stages,
        "mesh_quality": report["gates"].get("mesh_quality", False),
        "extended_mesh_quality": report["gates"].get("extended_mesh_quality", False),
        "complete_wall_census": bool(wall and wall["coverage_complete"]),
        "layers_in_every_span_bin": bool(regions)
        and all(r["area_m2"] > 0 and r["layer_area_fraction"] >= 0.99 for r in regions),
    }
    return {
        "mesh_screening": "passed" if all(gates.values()) else "blocked",
        "gates": gates,
        "minimum_layers": 10,
        "minimum_area_fraction": 0.99,
        "native_wall_faces": None if wall is None else wall["native_wall_faces"],
        "measured_wall_faces": None if wall is None else wall["measured_wall_faces"],
        "unsupported_wall_faces": None
        if wall is None
        else len(wall["geometry_issues"]),
        "regions": regions,
        "mesh": report.get("mesh"),
        "extended_mesh_check": report.get("extended_mesh_check"),
        "source_numerical_qualification": report["numerical_qualification"],
        "evidence_errors": report.get("evidence_errors", {}),
        "y_plus_assessed": bool(
            wall and wall["rows"] and all(r["y_plus"] is not None for r in wall["rows"])
        ),
    }


def _assess(baseline, candidate):
    roots = [Path(baseline), Path(candidate)]
    reports = [inspect_wing(p) for p in roots]
    plans = [WingPlan.model_validate(read_json(p / "plan.json")) for p in roots]
    ignored = {"mode", "iterations", "stage_timeout_seconds", "layer_shrinker"}
    if plans[0].model_dump(exclude=ignored) != plans[1].model_dump(exclude=ignored):
        raise ValueError(
            "Layer comparison requires identical surface level, wall treatment and runtime."
        )
    if plans[0].layer_shrinker == plans[1].layer_shrinker:
        raise ValueError(
            "Choose two different layer shrinkers for this controlled comparison."
        )
    if (
        read_json(roots[0] / "runtime.json")["identities"]
        != read_json(roots[1] / "runtime.json")["identities"]
    ):
        raise ValueError("Layer comparison changed the OpenCFD runtime identity.")
    for name in ("geometry.stp", "case/constant/triSurface/wing.stl"):
        if digest(roots[0] / name) != digest(roots[1] / name):
            raise ValueError("Layer comparison changed source or tessellated geometry.")
    summaries = [mesh_summary(r) for r in reports]
    a, b = summaries
    deltas = []
    if a["regions"] and b["regions"]:
        if [r["span_bounds"] for r in a["regions"]] != [
            r["span_bounds"] for r in b["regions"]
        ]:
            raise ValueError("Layer comparison span bins differ.")
        deltas = [
            {
                "span_bounds": old["span_bounds"],
                "layer_area_fraction_change": new["layer_area_fraction"]
                - old["layer_area_fraction"],
            }
            for old, new in zip(a["regions"], b["regions"])
        ]
    return {
        "kind": KIND,
        "baseline_shrinker": plans[0].layer_shrinker,
        "candidate_shrinker": plans[1].layer_shrinker,
        "baseline": a,
        "candidate": b,
        "span_changes": deltas,
        "numerical_qualification": "blocked",
        "physical_validation": "not_assessed",
        "grid_study": "not_assessed; changing the shrinker is not a grid refinement family",
        "domain_sensitivity": "not_assessed",
        "scope": "Layer-only mesh screening; y+, flow convergence and Cp remain separate source gates.",
    }


def compare_wing_meshes(baseline, candidate, output, *, cancel=None):
    """Copy both complete captures, then recompute using the copied evidence."""
    sources = [Path(p).absolute() for p in (baseline, candidate)]
    target = Path(output).absolute()
    if any(target.resolve().is_relative_to(p.resolve()) for p in sources):
        raise ValueError("Comparison output must be outside both source captures.")
    check_cancel(cancel)
    _assess(*sources)  # reject mismatched or corrupt sources before creating output
    root = fresh(local(target.parent, target.name))
    for source, name in zip(sources, ("baseline", "candidate")):
        before = verify(source)
        check_cancel(cancel)
        shutil.copytree(
            source,
            root / name,
            copy_function=lambda a, b: copy_file(Path(a), Path(b), cancel),
        )
        if verify(source) != before or verify(root / name) != before:
            raise ValueError("Wing evidence changed while copying the comparison.")
    check_cancel(cancel)
    report = _assess(root / "baseline", root / "candidate")
    write_json(root / "report.json", report)
    seal(root, KIND)
    return report


def inspect_wing_mesh_comparison(root):
    root = Path(root).absolute()
    verify(root, KIND)
    report = _assess(root / "baseline", root / "candidate")
    if report != read_json(root / "report.json"):
        raise ValueError(
            "Wing mesh comparison does not reproduce from native evidence."
        )
    return report
