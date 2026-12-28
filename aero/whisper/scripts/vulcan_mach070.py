"""Run WHISPER's saved Vulcan comparison case and open its in-app results."""
import argparse
import json
from pathlib import Path

from whisper.preparation import ExternalFlowRecipe, prepare_3d, verify_prepared
from whisper.service import solve_prepared
from whisper.validation import sha256_file
from whisper.workbench.cfd_run import parse_config


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def solve(baseline, output, executable):
    source = baseline / "prepared"
    verify_prepared(source)
    case = read_json(source / "case.json")
    mesh = source / case["geometry"]["uri"]
    metadata = read_json(baseline / "fluid" / "mesh_metadata.json")
    from whisper.airframe_sample import sample_preview
    if metadata["source"]["sha256"] != sample_preview()["step_sha256"]:
        raise ValueError("The source geometry must be the pinned Vulcan Rev 001 STEP.")
    if sha256_file(mesh) != metadata["mesh_sha256"]:
        raise ValueError("Prepared mesh differs from the Vulcan fluid mesh receipt.")
    recipe = ExternalFlowRecipe.model_validate(read_json(source / "recipe.json"))
    case["flow"]["mach"] = 0.7
    case["case_id"] = "vulcan-mach070"
    case["geometry"]["uri"] = str(mesh.resolve())
    output.mkdir(parents=True, exist_ok=False)
    input_path = output / "case-input.json"
    input_path.write_text(json.dumps(case, indent=2), encoding="utf-8")
    prepared = prepare_3d(input_path, recipe, output / "prepared")
    previous = parse_config((source / "native/case.cfg").read_text())
    current = parse_config((prepared / "native/case.cfg").read_text())
    if {k for k in previous.keys() | current.keys() if previous.get(k) != current.get(k)} != {"MACH_NUMBER"}:
        raise ValueError("Generated SU2 settings differ from the comparison case in more than Mach.")
    print(f"Solving Vulcan at Mach 0.70. Results folder: {output}", flush=True)
    solve_prepared(prepared, output / "solve", executable=str(executable), timeout_seconds=1800)
    job = read_json(output / "solve/job.json")
    if job["execution"] != "completed" or job["integrity"] != "passed":
        raise RuntimeError(f"WHISPER execution {job['execution']}, integrity {job['integrity']}. See {output / 'solve'}.")
    print(f"WHISPER execution completed. Numerical checks: {job['numerical_checks']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--executable", type=Path)
    parser.add_argument("--solve-only", action="store_true")
    args = parser.parse_args()
    if bool(args.baseline) != bool(args.executable):
        parser.error("Supply both --baseline and --executable for a new solve.")
    if args.solve_only and not args.baseline:
        parser.error("--solve-only requires --baseline and --executable")
    if args.baseline:
        solve(args.baseline.resolve(), args.output.resolve(), args.executable.resolve())
    if not args.solve_only:
        from vulcan_mach070_view import show
        show(args.output.resolve())


if __name__ == "__main__":
    main()
