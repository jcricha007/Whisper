"""Measure OpenCFD memory on three wall boxes. Never create or solve a wing."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
MEM = runpy.run_path(str(HERE / "check_m6_memory.py"))
LAUNCH = runpy.run_path(str(HERE / "run_m6_recovery.py"))
PINS = json.loads((MEM["DATA"] / "level5-stages.json").read_bytes())
KIND = "whisper-opencfd-box-memory-v1"
SIZES = (2, 3, 4)
STEPS = 3
EQUATIONS = {"Ux", "Uy", "Uz", "p", "h", "k", "omega"}
# Source the runtime first. One fresh parent per command isolates the
# solver high-water mark from the earlier mesh tools and shell setup.
MEASURE = """
import resource, subprocess, sys
with open(sys.argv[1], "x") as out:
    child = subprocess.run(sys.argv[2:], check=False)
    out.write(str(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss))
sys.exit(child.returncode)
"""


def box(scale):
    from whisper.qualification.wing_case import case_files
    if type(scale) is not int or scale not in SIZES:
        raise ValueError("Unexpected box scale.")
    fields = case_files(iterations=40)
    del fields["system/snappyHexMeshDict"], fields["system/surfaceFeatureExtractDict"]

    def replace(name, old, new):
        if fields[name].count(old) != 1:
            raise ValueError("Unexpected reference dictionary " + name)
        fields[name] = fields[name].replace(old, new)

    name = "system/blockMeshDict"
    replace(name, "(24 10 20)", f"({24*scale} {10*scale} {20*scale})")
    # The existing wall boundary conditions now apply to a flat floor.
    replace(name, "(0 3 2 1)", "")
    replace(name, " farfield {", " wing {type wall; faces ((0 3 2 1));}\n farfield {")
    for key in ("endTime", "writeInterval"):
        replace("system/controlDict", key + " 40;", f"{key} {STEPS};")
    return fields


def mesh_check(text, scale):
    from whisper.qualification.openfoam_walls import _mesh_metrics
    metrics = _mesh_metrics(text)
    if (scale not in SIZES or not metrics["complete"] or metrics["cells"] != 4800 * scale**3
            or re.search(r"(?m)^\s*\*\*\*", text) or not text.rstrip().endswith("End")
            or not math.isclose(metrics["measure_m3"], 600, rel_tol=1e-6)
            or not 0 <= metrics["maximum_nonorthogonality_deg"] < 65):
        raise ValueError("Extended check did not admit the wall box.")
    return metrics


def solver_check(text):
    from whisper.qualification.openfoam_walls import _residual_rows
    rows = _residual_rows(text)
    if (not text.rstrip().endswith("End") or "FOAM FATAL" in text
            or [r["iteration"] for r in rows] != list(range(1, STEPS + 1))
            or any(not EQUATIONS.issubset(r["equations"]) for r in rows)):
        raise ValueError("Incomplete three-step solver profile.")
    return rows


def slopes(samples):
    """Incremental costs for boxes only, never an approved wing size."""
    if [r["cells"] for r in samples] != [4800 * i**3 for i in SIZES]:
        raise ValueError("Incomplete size ladder.")
    if any(type(r["solver_peak_kib"]) is not int or r["solver_peak_kib"] <= 0 for r in samples):
        raise ValueError("Invalid peak.")
    result = []
    for a, b in zip(samples, samples[1:]):
        delta = b["solver_peak_kib"] - a["solver_peak_kib"]
        result.append(1024 * delta / (b["cells"] - a["cells"]) if delta > 0 else None)
    return result


def stage(case, runtime, name, *args):
    from whisper.execution import run_process
    # The archived package predates the fix that shields arguments from bashrc.
    execute = runpy.run_path(str(HERE / "m6_stage_study.py"))["FOAM_EXEC"]
    print(case.name, name, flush=True)
    log, err = case / ("log." + name), case / ("stderr." + name)
    rss = case / ("peak." + name)
    completed = run_process(
        command=["bash", "--noprofile", "--norc", "-c", execute, "box-profile", runtime.root,
                 sys.executable, "-I", "-c", MEASURE, rss.name, name, *args],
        working_directory=case, stdout_path=log, stderr_path=err, timeout_seconds=180)
    if completed.return_code != 0 or completed.timed_out:
        raise ValueError(f"{name} stopped. {log.read_text(errors='replace')[-450:]} "
                         f"{err.read_text(errors='replace')[-450:]}")
    peak = int(rss.read_text())
    if peak <= 0:
        raise ValueError("Missing native process memory.")
    return peak, log.read_text(errors="replace")


def sample(work, scale, runtime):
    from whisper.qualification.capture import digest, fresh
    from whisper.qualification.wing_fields import mesh_overrides
    case = fresh(work / f"box-{scale}")
    for name, raw in box(scale).items():
        path = case / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(raw, encoding="utf8")
    build_peak, _ = stage(case, runtime, "blockMesh")
    check_peak, log = stage(case, runtime, "checkMesh", "-allGeometry", "-allTopology")
    metrics = mesh_check(log, scale)

    def identity():
        if mesh_overrides(case):
            raise ValueError("Unexpected polyMesh override.")
        return {n: digest(case / "constant/polyMesh" / n)
                for n in ("points", "faces", "owner", "neighbour", "boundary")}

    mesh = identity()
    solver_peak, log = stage(case, runtime, "rhoSimpleFoam")
    rows = solver_check(log)
    if identity() != mesh or any(not (case / str(STEPS) / field).is_file()
                                 for field in ("U", "p", "T", "k", "omega")):
        raise ValueError("Changed mesh or missing final fields.")
    print(metrics["cells"], "cells, solver peak KiB", solver_peak, flush=True)
    return dict(cells=metrics["cells"], mesh=mesh, checks=metrics, iterations=len(rows),
                equations=sorted(EQUATIONS), build_peak_kib=build_peak, check_peak_kib=check_peak,
                solver_peak_kib=solver_peak, solver_log_sha256=digest(case / "log.rhoSimpleFoam"))


def acquire(output):
    from whisper.qualification.capture import digest, fresh, seal, verify
    from whisper.qualification.m6_recovery_run import baseline
    from whisper.slipstream.runtime import probe
    runtime = baseline().runtime

    def verify_runtime():
        identity = probe(runtime)["identities"]
        if sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest() != PINS["runtime_sha256"]:
            raise ValueError("Unexpected OpenCFD runtime.")

    verify_runtime()
    stamp = datetime.now(timezone.utc).strftime("box-memory-%Y%m%dT%H%M%S%fZ")
    work = fresh(Path.home() / "whisper-recovery" / stamp)
    print("Isolated Linux workspace", work, flush=True)
    samples = []
    for scale in SIZES:
        guest = MEM["guest"]()
        cap = guest["cgroup_available"]
        if (guest["available"] < 3 * 2**30 or (cap is not None and cap < 3 * 2**30)
                or shutil.disk_usage(work).free < 2 * 2**30):
            raise ValueError("Require 3 GiB available RAM and 2 GiB free storage.")
        samples.append(sample(work, scale, runtime))
    verify_runtime()
    result = dict(scope="Three-step serial wall boxes only. No M6 admission or flow.",
                  source_sha256=PINS["source_sha256"], runtime_sha256=PINS["runtime_sha256"],
                  profiler_sha256=digest(Path(__file__)), samples=samples,
                  incremental_bytes_per_cell=slopes(samples), wing_flow_started=False)
    (work / "profile.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    seal(work, KIND)
    verify(work, KIND)
    path = output / (stamp + ".json")
    with path.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(dict(result, receipt_sha256=digest(work / "receipt.json")), stream,
                  allow_nan=False, indent=2)
        stream.write("\n")
    print("Incremental solver bytes per cell", result["incremental_bytes_per_cell"])
    print("Report", path)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--native-boxes", action="store_true", required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve()
    if os.name == "nt":
        if MEM["windows"]()["available"] < 11 * 2**30:
            raise ValueError("Insufficient Windows memory for box controls and host reserve.")
        prefix = ["wsl.exe", "--distribution", "Ubuntu-24.04", "--exec"]
        paths = [LAUNCH["_mapped"](prefix, p) for p in (script, output)]
        return subprocess.run([*prefix, "python3", "-I", *paths, "--native-boxes"]).returncode
    if sys.platform != "linux":
        parser.error("Use Linux or Windows with Ubuntu-24.04.")
    base = Path.home() / "whisper-recovery/m6-level5"
    source = base / "source"
    if LAUNCH["_fingerprint"](source) != PINS["source_sha256"]:
        raise ValueError("Staged source identity mismatch.")
    python = LAUNCH["environment"](base, source, False)
    if Path(sys.prefix) != python.parents[1]:
        return subprocess.run([str(python), "-I", str(script), str(output), "--native-boxes"],
                              cwd=base).returncode
    return acquire(output)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, ImportError, subprocess.SubprocessError) as exc:
        sys.exit(f"Box profile stopped. {exc}")
