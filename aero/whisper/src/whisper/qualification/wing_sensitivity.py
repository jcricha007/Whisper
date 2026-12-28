"""Generate and compare matched M6 background-grid and domain trials."""
import argparse
import json
import math
import re
from pathlib import Path

from .capture import local, read_json, digest, verify
from .native_wing import WingPlan
from .wing_case import SENSITIVITY_PROFILES
from .wing_flow_study import SNAPSHOT, inspect_wing_flow_study

PROFILES = ("baseline", *SENSITIVITY_PROFILES)


def requests(baseline):
    if baseline.mesh_profile != "baseline" or baseline.mode != "mesh":
        raise ValueError("Choose a baseline background mesh plan without a solve.")
    return {key: WingPlan.model_validate({**baseline.model_dump(), "mesh_profile": key}) for key in PROFILES}


def _review(root, profile):
    receipt = verify(root, SNAPSHOT)
    study = inspect_wing_flow_study(root)
    definition = local(root, "definition")
    source = local(definition, "source")
    plan = WingPlan.model_validate(read_json(source / "plan.json"))
    if plan.mesh_profile != profile or plan.mode != "mesh":
        raise ValueError("Unexpected mesh or mode for " + profile)
    runtime = read_json(source / "runtime.json")["identities"]
    if (not isinstance(runtime, dict) or not runtime
            or not all(name and isinstance(pin, str) and re.fullmatch("[0-9a-f]{64}", pin)
                       for name, pin in runtime.items())):
        raise ValueError("Native runtime SHA-256 identities are required.")
    controls = dict(plan=plan.model_dump(exclude={"mesh_profile"}, mode="json"),
                    geometry=digest(source / "case/constant/triSurface/wing.stl"),
                    runtime=runtime, study=read_json(definition / "plan.json"))
    if (study["status"] != "complete" or study["iteration_sensitivity"] != "passed"
            or any(not c["flow"] or c["flow"]["mode"] != "screened_mesh"
                   or c["flow"]["mesh_screening"] != "passed" for c in study["cases"])):
        raise ValueError("Screened and iteration-qualified captures required for " + profile)
    last = study["cases"][-1]
    result = dict(snapshot_sha256=digest(root / "receipt.json"),
                  mesh_receipt_sha256=study["source_receipt_sha256"], iterations=last["iterations"],
                  coefficients=last["flow"]["history"]["tail_mean"])
    if verify(root, SNAPSHOT) != receipt:
        raise ValueError("Study changed during sensitivity review.")
    return controls, result


def _delta(a, b):
    result = {}
    for key in ("cl", "cd", "cm"):
        first, second = a["coefficients"][key], b["coefficients"][key]
        delta = second - first
        if not all(math.isfinite(x) for x in (first, second, delta)):
            raise ValueError("Nonfinite coefficient.")
        result[key] = dict(change=delta, relative_to_first=delta / abs(first) if first else None)
    return result


def compare(root):
    cases = {}
    frozen = None
    for profile in PROFILES:
        controls, case = _review(local(root, profile), profile)
        if frozen is not None and frozen != controls:
            raise ValueError("Geometry, runtime, physics or planned budgets differ.")
        if case["mesh_receipt_sha256"] in {c["mesh_receipt_sha256"] for c in cases.values()}:
            raise ValueError("One mesh capture cannot stand in for multiple backgrounds.")
        frozen = controls
        cases[profile] = case
    return dict(cases=cases, background_grid=[
        _delta(cases["baseline"], cases["background_medium"]),
        _delta(cases["background_medium"], cases["background_fine"])],
        domain=_delta(cases["baseline"], cases["expanded_domain"]),
        scope="Observed coefficient changes only. Local layers are not uniformly scaled.",
        grid_convergence_index="not_assessed", numerical_qualification="blocked",
        physical_validation="not_assessed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--prepare", type=Path)
    args = parser.parse_args()
    if args.prepare:
        plans = requests(WingPlan.model_validate(read_json(args.source)))
        args.prepare.mkdir(parents=True, exist_ok=False)
        for key, plan in plans.items():
            (args.prepare / (key + ".json")).write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    else:
        print(json.dumps(compare(args.source), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
