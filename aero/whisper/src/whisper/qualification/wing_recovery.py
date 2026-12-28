"""Reproduce M6 layer losses and prepare an explicit, mesh-only recovery matrix."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from .capture import digest, local, read_json, verify
from .native_wing import inspect_wing, WingPlan, KIND
from .wing_case import RECOVERY_PROFILES
from .wing_fields import mesh_overrides
from .wing_layer_map import layer_map
from .wing_mesh_study import mesh_summary


def plans(plan):
    if plan.mode != "mesh" or plan.layer_profile != "baseline" or plan.wall_treatment != "wall_resolved":
        raise ValueError("Start from a wall-resolved baseline mesh plan.")
    return {key: WingPlan.model_validate({**plan.model_dump(), "layer_profile": key})
            for key in ("baseline", *RECOVERY_PROFILES)}


def _override_report(case):
    result = []
    for name in mesh_overrides(case):
        current = local(case, name)
        base = local(case, "constant/polyMesh/" + current.name.removesuffix(".gz"))
        match = None
        if base.is_file() and not name.endswith(".gz"):
            match = digest(base) == digest(current)
        result.append({"member": name, "sha256": digest(current), "identical_to_constant": match})
    return result


def summarize(root):
    root = Path(root).absolute()
    receipt = verify(root, KIND)
    plan = WingPlan.model_validate(read_json(root / "plan.json"))
    native = inspect_wing(root)
    case = local(root, "case")
    overrides = _override_report(case)
    screen = mesh_summary(native)
    result = dict(source_receipt_sha256=digest(root / "receipt.json"),
                  surface_level=plan.surface_level, shrinker=plan.layer_shrinker,
                  layer_profile=plan.layer_profile, mesh_profile=plan.mesh_profile,
                  screening=screen["mesh_screening"], checks=screen["gates"],
                  overrides=overrides, census=None, extrusion=None, failed_checks=None,
                  errors=native.get("evidence_errors", {}))
    log = local(case, "log.snappyHexMesh")
    if log.is_file():
        counts = re.findall(r"Extruding (\d+) out of (\d+) faces", log.read_text(errors="replace"))
        if counts:
            result["extrusion"] = dict(zip(("final_extruded", "available"), map(int, counts[-1])))
    log = local(case, "log.checkMesh.full")
    if log.is_file():
        result["failed_checks"] = [s.strip() for s in log.read_text(errors="replace").splitlines()
                                   if s.strip().startswith("***")]
    if native["wall"] and not overrides:
        wall = native["wall"]
        locations = layer_map(root)["locations"]
        if locations is None:
            raise ValueError("Wall mesh changed while locating layers.")
        unknown = [row for row in locations if row["layer_count"] is None]
        if len(unknown) + len(wall["rows"]) != wall["native_wall_faces"]:
            raise ValueError("Inconsistent native wall census.")
        result["census"] = dict(
            native_faces=wall["native_wall_faces"], unsupported=len(unknown),
            unsupported_by_zone=dict(Counter(r["span_zone"] for r in unknown)),
            unsupported_aft_candidates=sum(r["aft_edge_candidate"] is True for r in unknown),
            unsupported_reasons=dict(Counter(r["reason"].split(" (")[0] for r in unknown)),
            measured_layers=dict(sorted(Counter(str(r["layer_count"]) for r in wall["rows"]).items())),
            area_fraction_at_least_ten=[dict(span=r["span_bounds"], fraction=r["layer_area_fraction"])
                                        for r in screen["regions"]])
    if verify(root, KIND) != receipt:
        raise ValueError("Capture changed during recovery review.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--prepare", type=Path, help="Write mesh requests from a baseline plan JSON.")
    args = parser.parse_args()
    if args.prepare:
        requests = plans(WingPlan.model_validate(read_json(args.source)))
        args.prepare.mkdir(parents=True, exist_ok=False)
        for name, request in requests.items():
            (args.prepare / (name + ".json")).write_text(request.model_dump_json(indent=2), encoding="utf-8")
    else:
        print(json.dumps(summarize(args.source), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
