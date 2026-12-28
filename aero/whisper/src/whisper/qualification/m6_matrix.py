"""Offline M6 recipe checks and a bounded mesh-to-flow campaign."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

from . import m6_recovery_run as recovery
from . import m6_staged_flow as flow
from . import wing_sensitivity as sensitivity
from .capture import digest, fresh, local, verify
from .wing_case import case_files

LAYERS = "system/snappyHexMeshDict"
GRID = "system/blockMeshDict"


def recipe_audit(root):
    """Render every combination through the same writer used by native acquisition."""
    plans = recovery.definition(root)
    layers, grids, shared = {}, {}, None
    for layer, base in plans.items():
        variants = sensitivity.requests(base)
        if tuple(variants) != sensitivity.PROFILES:
            raise ValueError("Incomplete sensitivity matrix.")
        for grid, plan in variants.items():
            files = case_files(plan.iterations, plan.surface_level, plan.wall_treatment,
                               plan.layer_shrinker, plan.mesh_profile, plan.layer_profile)
            pins = {name: sha256(text.encode("ascii")).hexdigest() for name, text in files.items()}
            for pins_by_key, key, filename in ((layers, layer, LAYERS), (grids, grid, GRID)):
                pin = pins.pop(filename)
                if pins_by_key.setdefault(key, pin) != pin:
                    raise ValueError(f"Uncontrolled {filename} change in {layer}/{grid}.")
            if shared is not None and pins != shared:
                raise ValueError(f"Uncontrolled case input change in {layer}/{grid}.")
            shared = pins
    if (len(layers) != 4 or len(grids) != 4 or len(set(layers.values())) != 4
            or len(set(grids.values())) != 4):
        raise ValueError("Expected four distinct layer and four distinct background recipes.")
    return dict(definition_sha256=digest(local(root, "definition/receipt.json")),
                layer_sha256=layers, grid_sha256=grids, shared_sha256=shared,
                scope="Generated case inputs only. No mesh or numerical credit.")


def stage(source, destination):
    """Copy only the sealed recipe inputs once. Resume using the same native folder."""
    source, destination = Path(source).absolute(), Path(destination).absolute()
    if destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError("Keep the Linux campaign separate from the input workspace.")
    expected = recipe_audit(source)
    if not destination.exists():
        folder = local(source, "definition")
        receipt = verify(folder, recovery.DEFINITION)
        native = fresh(local(destination.parent, destination.name)) / "definition"
        for name in [*receipt["artifacts"], "receipt.json"]:
            target = local(native, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(local(folder, name), target)
    if recipe_audit(destination) != expected or recipe_audit(source) != expected:
        raise ValueError("Recovery definition changed. Preserve the old campaign and use a new folder.")
    return expected


def comparison(matrix):
    rows = {}
    for name, mesh in matrix["meshes"].items():
        regions = mesh.get("regions") or []
        worst = min(regions, key=lambda r: r["layer_area_fraction"], default=None)
        history = mesh.get("layer_history", {})
        first = None
        if history.get("status") == "diagnostic" and history.get("passes"):
            first = history["passes"][0].get("layer_check")
        rows[name] = dict(status=mesh["status"], receipt_sha256=mesh.get("receipt_sha256"),
                          failed_checks=[key for key, passed in mesh.get("checks", {}).items() if not passed],
                          unsupported_faces=mesh.get("unsupported_faces"),
                          worst_span=worst, first_layer_check=first, largest_drop=history.get("largest_drop"))
    return rows


def _select(matrix, rows, profile):
    if matrix["status"] != "screened" or matrix["pending"] or not matrix["selectable"]:
        return None
    # Stable max retains the original recipe order on ties.
    def score(name):
        row = rows[name]
        if row["failed_checks"] or not row["worst_span"] or row["status"] != "eligible":
            raise ValueError("Screening evidence is inconsistent.")
        fraction = row["worst_span"]["layer_area_fraction"]
        if not 0.99 <= fraction <= 1:
            raise ValueError("Invalid minimum span coverage.")
        return fraction
    if profile != "auto":
        if profile not in matrix["selectable"]:
            raise ValueError(f"{profile} did not pass mesh screening.")
        score(profile)
        return profile
    return max(matrix["selectable"], key=score)


def run(root, *, meshes=0, profile=None, operations=0, progress=None):
    """Zero budgets only replay. Flow is opt-in and has a separate ceiling."""
    if type(meshes) is not int or not 0 <= meshes <= 4 or type(operations) is not int or not 0 <= operations <= 11:
        raise ValueError("Use 0 to 4 mesh trials and 0 to 11 flow study operations.")
    audit = recipe_audit(root)
    if profile not in (None, "auto", *audit["layer_sha256"]) or (operations and not profile):
        raise ValueError("Choose an explicit layer profile or auto before advancing flow.")
    matrix = (recovery.advance(root, limit=meshes, progress=progress) if meshes else recovery.review(root))
    rows = comparison(matrix)
    report = dict(status=matrix["status"], recipes=audit, trials=rows, pending=matrix["pending"],
                  selectable=matrix["selectable"], selected=None, study=None,
                  numerical_qualification="blocked", physical_validation="not_assessed")
    if profile:
        selected = _select(matrix, rows, profile)
        if selected is not None:
            report["selected"] = selected
            study = flow.run(root, selected, limit=operations, progress=progress)
            report.update(status=study["status"], study=study)
    if digest(local(root, "definition/receipt.json")) != audit["definition_sha256"]:
        raise ValueError("M6 definition changed during review.")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--meshes", type=int, default=0)
    parser.add_argument("--profile")
    parser.add_argument("--operations", type=int, default=0)
    args = parser.parse_args()
    try:
        report = run(args.workspace, meshes=args.meshes, operations=args.operations, profile=args.profile,
                     progress=lambda message: print(message, file=sys.stderr, flush=True))
        print(json.dumps(report, allow_nan=False, indent=2))
        return 2 if report["status"] == "blocked" else 0
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
