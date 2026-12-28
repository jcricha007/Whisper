"""Verify the recorded Gmsh controls and optionally check them in OpenCFD 2606."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent / "validation/m6_recovery"
LAUNCH = runpy.run_path(str(HERE / "run_m6_recovery.py"))
COMMANDS = {"convert": ["gmshToFoam", "control.msh"],
            "full": ["checkMesh", "-allGeometry", "-allTopology"]}
TIMEOUTS = {"convert": 15, "full": 30}
JOINED_TIMEOUTS = {"convert": 180, "full": 300}
WINGS = {"joined.msh": "joined-wing", "exterior.msh": "exterior-wing"}


def joined_control(folder, name="joined.msh"):
    expected = json.loads((EVIDENCE / (WINGS[name] + ".json")).read_bytes())
    path = folder / name
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 96 * 1024**2:
        raise ValueError("Missing or invalid joined control.")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected["msh_sha256"]:
        raise ValueError("Joined mesh differs from the recorded Windows export.")
    return {path.name: (expected, raw)}


def _verified_input(folder, case, limit):
    name = case["export"]["file"]
    if not re.fullmatch(r"[a-z0-9_]+\.msh", name):
        raise ValueError("Invalid control name.")
    path = folder / name
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError("Missing or invalid patch file: " + name)
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != case["export"]["sha256"]:
        raise ValueError("Patch differs from the recorded Windows export: " + name)
    return name, raw


def strip_controls(folder, *, tiled=False):
    manifest = "wall-tiles.json" if tiled else "wall-strips.json"
    recorded = json.loads((EVIDENCE / manifest).read_bytes())
    names = {"straight_mid", "transition_mid", "transition_aft", "transition_nose",
             "transition_root_side", "transition_tip_side"}
    if tiled:
        names = {"tiled_" + k for k in names}
        if recorded["tile_shape"] != [16, 8] or recorded["repeats"] != [2, 2]:
            raise ValueError("Unexpected wall tile dimensions.")
    if set(recorded["cases"]) != names:
        raise ValueError("Incomplete strip matrix.")
    cases = {}
    for key, expected in recorded["cases"].items():
        name, raw = _verified_input(folder, expected, 4 * 1024**2)
        transition = key.removeprefix("tiled_").startswith("transition_")
        if tiled and (expected["ten_row_columns"] != 512
                      or expected["seam_faces"] != ([252, 480] if transition else [528, 1056])):
            raise ValueError("Unexpected wall tile connectivity.")
        if name != key + ".msh" or expected["coarsened"] != transition:
            raise ValueError("Strip identity mismatch.")
        cases[name] = (expected, raw)
    return cases


def controls(folder):
    # Read each mesh once. Only the reviewed bytes can reach gmshToFoam.
    recorded = json.loads((EVIDENCE / "wall-patches.json").read_bytes())
    cases = {}
    for profile in (recorded, recorded["level_tail"]):
        for case in profile["patches"].values():
            name, raw = _verified_input(folder, case, 1024**2)
            if name in cases:
                raise ValueError("Duplicate control name.")
            cases[name] = (case, raw)
    if len(cases) != 18:
        raise ValueError("Incomplete wall patch matrix.")
    return cases


def orientation_controls(folder):
    """Compare only the six previously inverted imports, keeping the original mesh bytes."""
    prior = json.loads((EVIDENCE / "wall-patches-native.json").read_bytes())
    if prior["controls_sha256"] != sha256((EVIDENCE / "wall-patches.json").read_bytes()).hexdigest():
        raise ValueError("Orientation control manifest changed.")
    cases = {}
    for name, (expected, raw) in controls(folder).items():
        old = prior["cases"][name]
        if old["msh_sha256"] != expected["export"]["sha256"]:
            raise ValueError("Orientation control differs from the original import.")
        counts = re.findall(r"Number of negative volume cells:\s*(\d+)", "\n".join(old["messages"]))
        if counts:
            count, = counts
            cases[name] = (dict(expected, orientation_baseline=int(count)), raw)
    if len(cases) != 6:
        raise ValueError("Expected six original negative-volume controls.")
    return cases


def compare(case, expected):
    from whisper.qualification.openfoam_walls import _mesh_metrics
    from whisper.qualification.wing_fields import mesh_overrides

    text = (case / "log.full").read_text(errors="replace")
    metrics = _mesh_metrics(text)
    minima = re.findall(r"Cell determinant \(wellposedness\)\s*:\s*minimum:\s*([\deE.+-]+)", text)
    failures = re.findall(r"Cells with small determinant \(< 0\.001\) found, number of cells:\s*(\d+)", text)
    messages = [s.strip() for s in text.splitlines() if s.strip().startswith("***")]
    minimum = float(minima[0]) if len(minima) == 1 else None
    if minimum is not None and not math.isfinite(minimum):
        raise ValueError("Nonfinite native minimum.")
    count, labels = None, set()
    if len(failures) == 1 and not metrics["mesh_ok"] and metrics["cells"]:
        count = int(failures[0])
        check = runpy.run_path(str(HERE / "m6_stage_study.py"))["_cell_set"]
        labels = check(case, "cellDeterminant", metrics["cells"], count)
    elif not failures and metrics["complete"] and not messages and minimum is not None and minimum >= 0.001:
        count = 0
    overrides = mesh_overrides(case)
    if "determinant_estimate" in expected:
        estimate = expected["determinant_estimate"]
        predicted = estimate["prisms_below"] + estimate["tets_below"]
        result = dict(predicted_count=predicted, native_count=count, native_min=minimum,
                      extended_metrics=metrics, messages=messages, overrides=overrides,
                      prediction_matches=False)
        if not overrides and count is not None and metrics["cells"] == expected["total_cells"]:
            inspect = runpy.run_path(str(HERE / "m6_joined_import.py"))["compare"]
            result.update(inspect(case, expected, labels))
            result["prediction_matches"] = (result["partition_matches"] and minimum is not None
                                            and minimum < estimate["threshold"])
        return result
    if "coarsened" in expected:
        predicted, predicted_min = expected["failed"], expected["min_det"]
    else:
        predicted = sum(expected[key] for key in ("failed_interior", "failed_perimeter", "failed_cap"))
        predicted_min = min(expected["min_det"], expected["min_cap_det"])
    matches = (not overrides and count == predicted and metrics["cells"] == expected["hexes"]
               and minimum is not None and math.isclose(minimum, predicted_min, rel_tol=1e-4))
    result = dict(predicted_count=predicted, native_count=count, predicted_min=predicted_min,
                  native_min=minimum, prediction_matches=matches, extended_metrics=metrics,
                  messages=messages, overrides=overrides)
    if "coarsened" in expected:
        volume = metrics["measure_m3"]
        smallest = metrics["minimum_cell_measure_m3"]
        result["volume_matches"] = (volume is not None and smallest is not None and smallest > 0
                                    and math.isclose(volume, expected["volume"], rel_tol=1e-4))
    if "orientation_baseline" in expected:
        volume = metrics["minimum_cell_measure_m3"]
        clean = (volume is not None and volume > 0 and not overrides and metrics["cells"] == expected["hexes"]
                 and not any(re.search("negative cell volume|open cells|boundary openness|incorrectly oriented",
                                       msg, re.I) for msg in messages))
        result.update(previous_negative_volumes=expected["orientation_baseline"],
                      positive_volume_check=clean)
    return result


def _tail(path):
    if not path.is_file():
        return []
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 4096))
        return [line[:300] for line in stream.read(4096).decode("utf8", "replace").splitlines()[-8:]]


def acquire(case, runtime, expected, raw):
    from whisper.execution import run_process
    from whisper.qualification.wing_case import case_files

    (case / "system").mkdir(parents=True)
    (case / "constant").mkdir()
    (case / "control.msh").write_bytes(raw)
    files = case_files(level=5, layer_shrinker="displacement_laplacian")
    for name in ("system/controlDict", "system/fvSchemes", "system/fvSolution"):
        text = files[name]
        if name.endswith("controlDict"):
            text = text.split("functions {")[0].replace("writePrecision 12;", "writePrecision 16;")
        (case / name).write_text(text, encoding="ascii")
    boot = runpy.run_path(str(HERE / "m6_stage_study.py"))["FOAM_EXEC"]
    timeouts = JOINED_TIMEOUTS if "determinant_estimate" in expected else TIMEOUTS
    for stage, command in COMMANDS.items():
        if stage == "convert" and ("orientation_baseline" in expected or "coarsened" in expected):
            command = ["gmshToFoam", "-keepOrientation", "control.msh"]
        log = case / ("log." + stage)
        err = case / ("stderr." + stage)
        outcome = run_process(
            command=["bash", "--noprofile", "--norc", "-c", boot,
                     "whisper-wall-check", runtime.root, *command],
            working_directory=case, stdout_path=log, stderr_path=err,
            timeout_seconds=timeouts[stage])
        text = log.read_text(errors="replace") if log.is_file() else ""
        status = outcome.status.value
        if status == "completed" and outcome.return_code == 0:
            if ("OPENFOAM=2606" in text and "www.openfoam.com" in text
                    and re.search(r"^End\s*$", text, re.M)):
                continue
            status = "incomplete_log"
        return dict(stopped_at=stage, status=status, code=outcome.return_code,
                    timeout_seconds=timeouts[stage], stdout_tail=_tail(log), stderr_tail=_tail(err))
    try:
        return compare(case, expected)
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        return dict(stopped_at="comparison", status="invalid_evidence", error=str(exc),
                    stdout_tail=_tail(log), stderr_tail=_tail(err))


def _batch(work, runtime, cases):
    results = {}
    stopped = None
    for name, (expected, raw) in cases.items():
        if stopped:
            result = dict(status="not_run", stopped_after=stopped)
        else:
            print("Checking", name, flush=True)
            result = acquire(work / Path(name).stem, runtime, expected, raw)
            if "stopped_at" in result:
                stopped = name
                print(name, "stopped at", result["stopped_at"], result["status"],
                      "exit", result.get("code", "unavailable"), flush=True)
                if "error" in result:
                    print(result["error"])
                for stream in ("stderr_tail", "stdout_tail"):
                    for line in result.get(stream, []):
                        print(stream, ascii(line))
                print("Stopped batch. Remaining controls:", len(cases) - len(results) - 1, flush=True)
            else:
                print(name, "predicted / native failures", result["predicted_count"],
                      result["native_count"] if result["native_count"] is not None else "unknown",
                      "prediction matches:", result["prediction_matches"],
                      "extended check passed:", result["extended_metrics"]["complete"], flush=True)
                if not result["prediction_matches"]:
                    print("Native minimum:", result.get("native_min") if result.get("native_min") is not None
                          else "unknown", "mesh overrides:", result.get("overrides") or "none", flush=True)
                if "positive_volume_check" in result:
                    print("Previous negative volumes:", result["previous_negative_volumes"],
                          "positive volume check:", result["positive_volume_check"], flush=True)
                if "volume_matches" in result:
                    print("Strip volume matches:", result["volume_matches"], "minimum determinant:",
                          result["native_min"], flush=True)
                    for message in result["messages"]:
                        print(ascii(message), flush=True)
                if "native_partition" in result:
                    observed = result["native_partition"]
                    print("Prisms / tetrahedra below threshold:", observed["prisms_below"],
                          observed["tets_below"], "partition matches:", result["partition_matches"])
                    print("Prisms below threshold by row:", observed["prisms_below_by_layer"])
                    for message in result["messages"]:
                        print(ascii(message), flush=True)
        identity = expected["msh_sha256"] if name in WINGS else expected["export"]["sha256"]
        results[name] = dict(result, msh_sha256=identity)
    return results


def _comparison_complete(study, cases, results):
    if not cases or cases.keys() != results.keys():
        return False
    for name, row in results.items():
        if not row.get("prediction_matches"):
            return False
        if study == "wall-orientation" and not row.get("positive_volume_check"):
            return False
        if study in ("wall-strips", "wall-tiles"):
            if (not row.get("volume_matches")
                    or row.get("extended_metrics", {}).get("complete") is not cases[name][0]["coarsened"]):
                return False
    return True


def verify_prior_strips(parent):
    """Recheck the original sealed Linux capture if retained on this host."""
    from whisper.qualification.capture import digest, verify

    filename = json.loads((EVIDENCE / "wall-strips-console.json").read_bytes())["source_file"]
    if not re.fullmatch(r"wall-strips-[0-9]{8}T[0-9]{12}Z\.json", filename):
        raise ValueError("Invalid strip capture name.")
    root = parent / Path(filename).stem
    if not root.exists():
        return {"status": "unavailable"}
    report = json.loads((EVIDENCE / "wall-strips-native.json").read_bytes())
    receipt = report.pop("receipt_sha256")
    verify(root, "whisper-m6-wall-strips-v1")
    if (digest(root / "receipt.json") != receipt
            or json.loads((root / "result.json").read_bytes()) != report):
        raise ValueError("Retained strip evidence differs from the Windows report.")
    return {"status": "verified", "receipt_sha256": receipt}


def native(folder, cases):
    from whisper.qualification.capture import digest, fresh, seal
    from whisper.qualification.m6_recovery_run import baseline
    from whisper.slipstream.runtime import probe

    runtime = baseline().runtime
    pin = json.loads((EVIDENCE / "level5-stages.json").read_bytes())["runtime_sha256"]

    def check_runtime():
        data = probe(runtime)["identities"]
        if sha256(json.dumps(data, sort_keys=True).encode()).hexdigest() != pin:
            raise ValueError("OpenCFD identity differs from the native wing controls.")

    check_runtime()
    first = next(iter(cases))
    study = WINGS.get(first, "wall-patches")
    if "orientation_baseline" in cases[first][0]:
        study = "wall-orientation"
    elif "coarsened" in cases[first][0]:
        study = "wall-tiles" if first.startswith("tiled_") else "wall-strips"
    stamp = study + datetime.now(timezone.utc).strftime("-%Y%m%dT%H%M%S%fZ")
    parent = Path.home() / "whisper-recovery"
    if study == "wall-tiles":
        # A missing or damaged older capture does not change the new mesh measurements.
        try:
            prior = verify_prior_strips(parent)
        except (ValueError, OSError, KeyError, RuntimeError) as exc:
            prior = {"status": "invalid"}
            print("Previous capture check failed:", exc, flush=True)
        print("Original strip receipt:", prior["status"], flush=True)
    work = fresh(parent / stamp)
    print("Linux controls:", work, flush=True)
    results = _batch(work, runtime, cases)
    check_runtime()
    manifest = "wall-patches" if study == "wall-orientation" else study
    report = dict(scope="Diagnostic only. No wing admission or flow.", runtime_sha256=pin,
                  controls_sha256=digest(EVIDENCE / (manifest + ".json")),
                  checker_sha256=digest(Path(__file__)), stage_sha256=digest(HERE / "m6_stage_study.py"),
                  cases=results)
    if study in WINGS.values():
        report["partitioner_sha256"] = digest(HERE / "m6_joined_import.py")
    if study == "wall-tiles":
        report["prior_strips"] = prior
    if study in ("wall-orientation", "wall-strips", "wall-tiles"):
        report["conversion_option"] = "-keepOrientation"
    if study == "wall-orientation":
        report["baseline_sha256"] = digest(EVIDENCE / "wall-patches-native.json")
    (work / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    seal(work, "whisper-m6-" + study + "-v1")
    if study == "wall-tiles":
        from whisper.qualification.capture import verify
        verify(work, "whisper-m6-wall-tiles-v1")
        print("Tile capture verified.", flush=True)
    path = folder / (stamp + ".json")
    with path.open("x", encoding="utf8") as output:
        json.dump(dict(report, receipt_sha256=digest(work / "receipt.json")), output, indent=2, allow_nan=False)
    print("Report:", path)
    return 0 if _comparison_complete(study, cases, results) else 2


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, help="The original Windows MSH exports")
    cli.add_argument("--native", action="store_true", help="Import and check the specified controls, without flow")
    wing = cli.add_mutually_exclusive_group()
    wing.add_argument("--joined", action="store_true", help="Check only the original full-wing joined.msh")
    wing.add_argument("--exterior", action="store_true", help="Check only the exterior repair control")
    wing.add_argument("--orientation", action="store_true", help="Retain Gmsh orientation on six coarse controls")
    wing.add_argument("--strips", action="store_true", help="Compare the six pinned M6 strip controls")
    wing.add_argument("--tiles", action="store_true", help="Compare six pinned four-tile controls")
    cli.add_argument("--distribution", default="Ubuntu-24.04")
    args = cli.parse_args(argv)
    folder = args.folder.resolve()
    if args.tiles:
        cases, flags = strip_controls(folder, tiled=True), ["--native", "--tiles"]
    elif args.strips:
        cases, flags = strip_controls(folder), ["--native", "--strips"]
    elif args.orientation:
        cases, flags = orientation_controls(folder), ["--native", "--orientation"]
    elif args.exterior:
        cases, flags = joined_control(folder, "exterior.msh"), ["--native", "--exterior"]
    elif args.joined:
        cases, flags = joined_control(folder), ["--native", "--joined"]
    else:
        cases, flags = controls(folder), ["--native"]
    if not args.native:
        print("Verified inputs for", len(cases), "controls. No OpenCFD commands requested.")
        return 0
    if os.name == "nt":
        prefix = ["wsl.exe", "--distribution", args.distribution, "--exec"]
        mapped = LAUNCH["_mapped"]
        return subprocess.run([*prefix, "python3", "-I", mapped(prefix, Path(__file__).resolve()),
                               mapped(prefix, folder), *flags]).returncode
    if not sys.platform.startswith("linux"):
        cli.error("Use Windows with WSL or the prepared Ubuntu environment.")
    base = Path.home() / "whisper-recovery/m6-level5"
    python = LAUNCH["environment"](base, HERE.parent, False)
    if Path(sys.prefix) != python.parents[1]:
        return subprocess.run([str(python), "-I", str(Path(__file__).resolve()), str(folder), *flags],
                              cwd=base).returncode
    return native(folder, cases)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, ImportError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(f"Wall patch check stopped. {exc}")
