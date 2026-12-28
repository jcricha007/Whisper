"""Replayable, controlled native M6 stack/termination profile screening."""
import hashlib
import json
import math
import re
from pathlib import Path

from whisper.service import write_json
from .capture import digest, local, read_json, seal, verify
from .native_wing import WingPlan, inspect_wing
from .wing_case import LAYER_PROFILES, WALL_RESOLVED_STACK_THICKNESS
from .wing_fields import mesh_data, scalar_field
from .wing_mesh_study import mesh_summary

KIND = "native-m6-layer-profile-screening-v1"


def thickness_summary(capture, report):
    """Native diagnostic fields, area-weighted only over supported wall faces.

    OpenCFD writes both fields dimensionless, even when relativeSizes=false.
    Retain their native names/values; do not infer achieved first-cell height
    or convert this diagnostic into a new acceptance gate.
    """
    wall = report.get("wall")
    if wall is None:
        return {"assessed": False, "reason": "No supported native wall evidence."}
    case = Path(capture)/"case"
    _, _, _, cells, patches = mesh_data(case)
    _, start, count = patches["wing"]
    fields = {}
    for name in ("thickness", "thicknessFraction"):
        _, values = scalar_field(case, "0/"+name, cells, patches,
                                 dimensions="[ 0 0 0 0 0 0 0 ]")
        data = values["wing"]
        if data is None or len(data) != count or any(not math.isfinite(x) or x < 0 for x in data):
            raise ValueError("Invalid native layer thickness field: "+name)
        fields[name] = data
    regions = []
    for region in wall["regions"]:
        lo, hi = region["span_bounds"]
        rows = [r for r in wall["rows"] if lo <= r["eta"] < hi or hi == 1 and r["eta"] == 1]
        area = sum(r["area_m2"] for r in rows)
        entry = {"span_bounds": [lo, hi], "admitted_area": area, "admitted_faces": len(rows)}
        for name, values in fields.items():
            selected = [(values[r["face_id"]-start], r["area_m2"]) for r in rows]
            entry[name] = {
                "minimum": min((v for v, _ in selected), default=None),
                "maximum": max((v for v, _ in selected), default=None),
                "area_weighted_mean": sum(v*a for v, a in selected)/area if area else None,
            }
        regions.append(entry)
    return {
        "assessed": True, "native_fields": ["0/thickness", "0/thicknessFraction"],
        "native_dimensions": "[0 0 0 0 0 0 0]", "relative_sizes": False,
        "requested_first_layer": 1e-6, "requested_total_thickness": WALL_RESOLVED_STACK_THICKNESS,
        "native_wall_faces": count, "unsupported_wall_faces": len(wall["geometry_issues"]),
        "coverage_complete": wall["coverage_complete"], "regions": regions,
        "interpretation": "Native thickness diagnostics on admitted area only; not achieved first-cell height, yPlus or a qualification gate.",
    }


def assess_layer_profiles(root):
    """Recompute all cases; require fixed plans, geometry and actual runtime."""
    root = Path(root).absolute()
    rows = []
    baseline_plan = baseline_geometry = baseline_runtime = None
    for profile in LAYER_PROFILES:
        capture = local(root, profile)
        receipt_identity = digest(local(capture, "receipt.json"))
        report = inspect_wing(capture)
        plan = WingPlan.model_validate(read_json(local(capture, "plan.json")))
        if (plan.layer_profile != profile or plan.mode != "mesh"
                or plan.surface_level != 5 or plan.wall_treatment != "wall_resolved"
                or plan.layer_shrinker != "displacement_laplacian" or plan.mesh_profile != "baseline"):
            raise ValueError("Profile matrix requires the frozen level5 wall-resolved mesh-only plan.")
        fixed = plan.model_dump(mode="json", exclude={"layer_profile"})
        runtime = read_json(local(capture, "runtime.json"))["identities"]
        geometry = digest(local(capture, "case/constant/triSurface/wing.stl"))
        if (not isinstance(runtime, dict) or not runtime
                or not all(isinstance(name, str) and name and isinstance(value, str)
                           and re.fullmatch(r"[0-9a-f]{64}", value)
                           for name, value in runtime.items())):
            raise ValueError("Profile matrix requires native runtime SHA-256 identities.")
        if baseline_plan is None:
            baseline_plan, baseline_geometry, baseline_runtime = fixed, geometry, runtime
        elif fixed != baseline_plan or geometry != baseline_geometry or runtime != baseline_runtime:
            raise ValueError("Profile cases must share fixed plans, derived geometry and runtime identities.")
        summary = mesh_summary(report)
        summary["native_thickness"] = thickness_summary(capture, report)
        summary.update(
            profile=profile, source_receipt_sha256=receipt_identity,
            geometry_sha256=geometry,
            runtime_identity_sha256=hashlib.sha256(
                json.dumps(runtime, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
        )
        verify(capture)
        if digest(local(capture, "receipt.json")) != receipt_identity:
            raise ValueError("Profile capture receipt changed during assessment.")
        rows.append(summary)
    return {
        "kind": KIND, "assessed_cases": len(rows), "planned_cases": len(LAYER_PROFILES),
        "cases": rows, "numerical_qualification": "blocked",
        "physical_validation": "not_assessed",
        "limits": [
            "Requested first-layer and total stack thickness are fixed; native achieved thickness may differ.",
            "No flow solve, solved yPlus, shock-position or load accuracy assessment.",
            "Surface levels, geometry, runtime, quality thresholds and cell cap are fixed; layer count, implied growth distribution and termination vary.",
            "This four-case study is not a systematic grid/domain convergence study.",
        ],
    }


def finalize_layer_profiles(root):
    """Seal a newly acquired matrix only after controlled-case checks."""
    root = Path(root).absolute()
    if (root/"receipt.json").exists():
        raise ValueError("Profile matrix is already sealed; inspect it instead.")
    summary = assess_layer_profiles(root)
    write_json(root/"summary.json", summary)
    seal(root, KIND)
    return summary


def inspect_layer_profiles(root):
    root = Path(root).absolute()
    receipt_identity = digest(local(root, "receipt.json"))
    verify(root, KIND)
    result = assess_layer_profiles(root)
    if result != read_json(local(root, "summary.json")):
        raise ValueError("Profile summary does not reproduce from native captures.")
    verify(root, KIND)
    if digest(local(root, "receipt.json")) != receipt_identity:
        raise ValueError("Profile matrix receipt changed during inspection.")
    return result
