"""Replayable, controlled native M6 motion/region profile screening."""
import hashlib
import json
import re
from pathlib import Path

from whisper.service import write_json
from .capture import digest, local, read_json, seal, verify
from .native_wing import WingPlan, inspect_wing
from .wing_case import MESH_PROFILES
from .wing_mesh_study import mesh_summary

KIND = "native-m6-mesh-profile-screening-v1"


def assess_mesh_profiles(root):
    """Recompute all cases; require fixed plans, geometry and actual runtime."""
    root = Path(root).absolute()
    rows = []
    baseline_plan = baseline_geometry = baseline_runtime = None
    for profile in MESH_PROFILES:
        capture = local(root, profile)
        receipt_identity = digest(local(capture, "receipt.json"))
        report = inspect_wing(capture)
        plan = WingPlan.model_validate(read_json(local(capture, "plan.json")))
        if (plan.mesh_profile != profile or plan.mode != "mesh"
                or plan.surface_level != 5 or plan.wall_treatment != "wall_resolved"
                or plan.layer_shrinker != "displacement_laplacian"):
            raise ValueError("Profile matrix requires the frozen level5 wall-resolved mesh-only plan.")
        fixed = plan.model_dump(mode="json", exclude={"mesh_profile"})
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
        "kind": KIND, "completed_cases": len(rows), "planned_cases": len(MESH_PROFILES),
        "cases": rows, "numerical_qualification": "blocked",
        "physical_validation": "not_assessed",
        "limits": [
            "A priori shock/wake envelopes are not solution-driven adaptation.",
            "No flow solve, solved yPlus, shock-position or load accuracy assessment.",
            "Surface levels, first layer, requested layer count/growth and quality thresholds are fixed.",
            "This four-case study is not a systematic grid/domain convergence study.",
        ],
    }


def finalize_mesh_profiles(root):
    """Seal a newly acquired matrix only after controlled-case checks."""
    root = Path(root).absolute()
    if (root/"receipt.json").exists():
        raise ValueError("Profile matrix is already sealed; inspect it instead.")
    summary = assess_mesh_profiles(root)
    write_json(root/"summary.json", summary)
    seal(root, KIND)
    return summary


def inspect_mesh_profiles(root):
    root = Path(root).absolute()
    receipt_identity = digest(local(root, "receipt.json"))
    verify(root, KIND)
    result = assess_mesh_profiles(root)
    if result != read_json(local(root, "summary.json")):
        raise ValueError("Profile summary does not reproduce from native captures.")
    verify(root, KIND)
    if digest(local(root, "receipt.json")) != receipt_identity:
        raise ValueError("Profile matrix receipt changed during inspection.")
    return result
