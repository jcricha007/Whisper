"""Dispatch a prepared M6 workspace to Ubuntu. No solver runs without a budget."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


def _mapped(prefix, path):
    result = subprocess.run([*prefix, "wslpath", "-a", "-u", str(path)],
                            capture_output=True, timeout=30)
    if result.returncode:
        raw = result.stdout + result.stderr
        message = raw.decode("utf-16-le" if b"\0" in raw else "utf-8", "replace").strip()
        raise ValueError(f"WSL could not map {path}. {message[:600]}")
    mapped = result.stdout.decode("utf-8").strip()
    if not mapped.startswith("/") or "\n" in mapped:
        raise ValueError("Expected one absolute WSL path.")
    return mapped


def _options(args):
    options = ["--name", args.name, "--meshes", str(args.meshes), "--operations", str(args.operations)]
    if args.profile:
        options += ["--profile", args.profile]
    if args.setup:
        options.append("--setup")
    if getattr(args, "stage_meshes", None) is not None:
        options += ["--stage-meshes", str(args.stage_meshes)]
    if getattr(args, "transition_meshes", None) is not None:
        options += ["--transition-meshes", str(args.transition_meshes)]
    if getattr(args, "background_meshes", None) is not None:
        options += ["--background-meshes", str(args.background_meshes)]
    return options


def windows(args):
    prefix = ["wsl.exe", "--distribution", args.distribution, "--exec"]
    script = _mapped(prefix, Path(__file__).resolve())
    workspace = _mapped(prefix, args.workspace)
    return subprocess.run([*prefix, "python3", "-I", script, workspace, *_options(args)]).returncode


def _package_files(package):
    for name in ("README.md", "pyproject.toml"):
        yield package / name
    for path in sorted((package / "src/whisper").rglob("*")):
        if "__pycache__" not in path.parts and path.suffix != ".pyc" and path.is_file():
            yield path


def _fingerprint(package):
    files = {p.relative_to(package).as_posix(): sha256(p.read_bytes()).hexdigest()
             for p in _package_files(package)}
    return sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def environment(base, package, setup):
    """Use a dedicated install. A failed or mismatched build cannot be resumed."""
    python = base / "venv/bin/python"
    pin = base / "source.sha256"
    identity = _fingerprint(package)
    if not base.exists():
        if not setup:
            raise ValueError("No dedicated Linux environment yet. Run once with --setup.")
        base.mkdir(parents=True)
        staged = base / "source"
        for path in _package_files(package):
            target = staged / path.relative_to(package)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        if _fingerprint(staged) != identity:
            raise ValueError("WHISPER source changed during setup.")
        subprocess.run([sys.executable, "-I", "-m", "venv", str(base / "venv")], check=True)
        subprocess.run([str(python), "-I", "-m", "pip", "install", "--disable-pip-version-check",
                        str(staged) + "[cfd,viewer]", "gmsh==4.15.2"], check=True)
        pin.write_text(identity, encoding="ascii")
    if not python.is_file() or not pin.is_file() or pin.read_text(encoding="ascii") != identity:
        raise ValueError("Linux setup is incomplete or the source changed. Preserve it and choose a new --name.")
    return python


def _diagnose(path, expected_receipt):
    """Replay a rejected trial without changing its screening decision."""
    from whisper.qualification import wing_recovery
    from whisper.qualification.capture import digest, local
    from whisper.qualification.m6_recovery_run import layer_history

    receipt = local(path, "receipt.json")
    if digest(receipt) != expected_receipt:
        raise ValueError("Mesh receipt changed after screening.")
    history = layer_history(local(path, "case/log.snappyHexMesh"))
    review = wing_recovery.summarize(path)
    if review["source_receipt_sha256"] != expected_receipt or digest(receipt) != expected_receipt:
        raise ValueError("Mesh receipt changed during diagnostics.")
    return dict(extended_check_messages=review["failed_checks"], overrides=review["overrides"],
                evidence_errors=review["errors"], census=review["census"],
                extrusion=review["extrusion"], layer_history=history)


def _print_control(name, record):
    print(name, record["status"], *record.get("extended_check_messages", []))
    if "prediction" in record:
        print("  Determinant failures, predicted / native:",
              record["prediction"]["below_threshold"], "/", record["native_below_threshold"])
        print("  Native minimum:", record["native_minimum"],
              "Full check passed:", record["extended_metrics"]["complete"])
    if record.get("error"):
        print("  Review:", record["error"])
    if record.get("stopped_at"):
        print("  Stopped at:", record["stopped_at"])
    if record.get("overrides"):
        print("  Mesh overrides:", ", ".join(record["overrides"]))
    if "wing_faces" in record:
        print("  Unsupported wall faces:", record["unsupported_faces"], "of", record["wing_faces"])
    if record.get("regions"):
        overall, *bins = record["regions"]
        worst = min(r["fraction"] for r in bins)
        print(f"  Measured ten-layer area {overall['fraction']:.2%}, minimum span bin {worst:.2%}")
    if "cell_sets" in record:
        cells = record["cell_sets"]
        print("  Added cells:", cells["added"], "Touching level changes:", cells["adjacent_to_level_change"])
        for key, counts in cells["failures"].items():
            print(" ", key, "added only / transition only / both / neither:",
                  *(counts[k] for k in ("added_only", "transition_only", "both", "neither")))


def execute(args, base):
    from whisper.qualification import m6_matrix
    from whisper.slipstream.runtime import probe

    work = base / "work"
    print("Linux campaign:", work, flush=True)
    if args.meshes or args.operations:
        import gmsh
        if gmsh.__version__ != "4.15.2":
            raise ValueError("The campaign requires Gmsh 4.15.2.")
        if args.operations:
            import pyvista  # noqa: F401 - load native dependencies before reserving a solve
        probe(m6_matrix.recovery.baseline().runtime)
    m6_matrix.stage(args.workspace, work)
    report = m6_matrix.run(work, meshes=args.meshes, profile=args.profile, operations=args.operations,
                           progress=lambda stage: print(stage, flush=True))
    # Only pay for a second, spatial wall replay during a zero-budget review.
    transition_limit = getattr(args, "transition_meshes", None)
    background_limit = getattr(args, "background_meshes", None)
    if any(limit is not None for limit in (getattr(args, "stage_meshes", None), transition_limit, background_limit)):
        # The isolated interpreter excludes the scripts folder from sys.path.
        import runpy
        study = runpy.run_path(str(Path(__file__).with_name("m6_stage_study.py")))
        if background_limit is not None:
            report["background_study"] = study["run"](work, report, background_limit, background=True)
        elif transition_limit is not None:
            report["transition_study"] = study["run"](work, report, transition_limit, transitions=True)
        else:
            report["stage_study"] = study["run"](work, report, args.stage_meshes)
    elif not args.meshes and not args.operations:
        for profile, row in report["trials"].items():
            if row["status"] == "blocked":
                print("Reviewing retained mesh:", profile, flush=True)
                row["diagnostics"] = _diagnose(work / "meshes" / profile, row["receipt_sha256"])
    report["source_sha256"] = (base / "source.sha256").read_text(encoding="ascii")
    report["linux_workspace"] = str(work)
    raw = json.dumps(report, allow_nan=False, indent=2) + "\n"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    name = f"{args.name}-{stamp}.json"
    for folder in (base, args.workspace):
        with (folder / name).open("x", encoding="utf-8") as output:
            output.write(raw)
    for profile, row in report["trials"].items():
        worst = row["worst_span"]
        coverage = "unavailable"
        if worst:
            lo, hi = worst["span_bounds"]
            coverage = f"{worst['layer_area_fraction']:.2%} over {lo:.0%}-{hi:.0%} semispan"
        print(profile, row["status"], "minimum ten-layer coverage", coverage, ", ".join(row["failed_checks"]))
        details = row.get("diagnostics", {})
        for message in details.get("extended_check_messages") or ():
            print("  checkMesh:", message)
        for override in details.get("overrides", ()):
            match = {True: "identical", False: "different", None: "unknown"}[override["identical_to_constant"]]
            print("  Mesh override:", override["member"], "comparison with constant:", match)
    print("Status:", report["status"], "Selected:", report["selected"] or "none")
    diagnostic = report.get("background_study") or report.get("transition_study") or report.get("stage_study")
    if diagnostic:
        for control, record in diagnostic["cases"].items():
            _print_control(control, record)
        print("Mesh diagnostics only. Original screening decision unchanged.")
    if report["study"]:
        print("Next action:", report["study"]["next_action"] or "review comparison")
    elif report["status"] == "blocked":
        print("No mesh qualified. No flow solve started.")
        if args.meshes or args.operations:
            print("Run the same launcher and workspace without execution budgets for a detailed review.")
    print("Report:", args.workspace / name)
    return 2 if report["status"] == "blocked" else 0


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("workspace", type=Path, help="Directory containing the sealed recovery definition")
    cli.add_argument("--name", default="m6-level5")
    cli.add_argument("--distribution", default="Ubuntu-24.04")
    cli.add_argument("--setup", action="store_true", help="Create a private Linux venv and install WHISPER")
    cli.add_argument("--meshes", type=int, default=0, choices=range(5))
    experiments = cli.add_mutually_exclusive_group()
    experiments.add_argument("--stage-meshes", type=int, choices=range(5),
                             help="Isolate refinement, snapping and layering on a blocked matrix. 0 replays only.")
    experiments.add_argument("--transition-meshes", type=int, choices=range(5),
                             help="Test graded spacing and layer termination independently. 0 replays only.")
    experiments.add_argument("--background-meshes", type=int, choices=range(4),
                             help="Check original and corrected empty grids, then snap only a clean grid. 0 replays.")
    cli.add_argument("--profile", choices=["auto", "baseline", "compact20", "strict_quality", "compact20_strict_quality"])
    cli.add_argument("--operations", type=int, default=0, choices=range(12))
    args = cli.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.name):
        cli.error("Choose a simple campaign name.")
    if args.operations and not args.profile:
        cli.error("--operations requires an explicit --profile or --profile auto")
    limits = (args.stage_meshes, args.transition_meshes, args.background_meshes)
    diagnostic = any(limit is not None for limit in limits)
    if diagnostic and (args.setup or args.profile or args.operations or args.meshes):
        cli.error("Mesh diagnostics require an existing campaign and cannot be combined with setup, meshing or flow")
    args.workspace = args.workspace.resolve()
    if not (args.workspace / "definition/receipt.json").is_file():
        cli.error("Choose the prepared recovery folder with definition/receipt.json.")
    try:
        if os.name == "nt":
            return windows(args)
        if not sys.platform.startswith("linux") or sys.version_info < (3, 12):
            raise ValueError("Use Ubuntu with Python 3.12 or later.")
        base = Path.home() / "whisper-recovery" / args.name
        if any(c.isspace() for c in str(base)):
            raise ValueError("The OpenCFD working path cannot contain spaces.")
        native = args.setup or args.meshes or args.operations or any(limits)
        if native and not Path("/usr/lib/openfoam/openfoam2606/etc/bashrc").is_file():
            raise ValueError("Install OpenCFD 2606 in the selected Ubuntu distribution first.")
        python = environment(base, Path(__file__).resolve().parents[1], args.setup)
        if Path(sys.prefix) != python.parents[1]:
            env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
            env.pop("PYTHONPATH", None)
            env.pop("PYTHONHOME", None)
            return subprocess.run([str(python), "-I", str(Path(__file__).resolve()), str(args.workspace), *_options(args)],
                                  cwd=base, env=env).returncode
        return execute(args, base)
    except (OSError, ValueError, RuntimeError, KeyError, ImportError, subprocess.SubprocessError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
