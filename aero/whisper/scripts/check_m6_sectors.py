"""Check the pinned M6 sectors or leading-edge bands offline or in the archived Ubuntu environment."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CHECK = runpy.run_path(str(HERE / "check_m6_wall_patches.py"))
MANIFEST = CHECK["EVIDENCE"] / "wall-sectors.json"
PINS = json.loads((CHECK["EVIDENCE"] / "level5-stages.json").read_bytes())
KIND = "whisper-m6-wall-sectors-v1"


def manifest(modeled, leading_edge=False, skin=None):
    if skin is not None:
        if modeled or leading_edge or skin not in ("main_skin", "both_wings"):
            raise ValueError("Choose one skin control.")
        return MANIFEST.with_name(skin.replace("_", "-") + ".json")
    if leading_edge:
        if modeled:
            raise ValueError("Choose one control family.")
        return MANIFEST.with_name("leading-edge.json")
    return MANIFEST.with_name("wall-function-sectors.json") if modeled else MANIFEST


def controls(folder, *, modeled=False, leading_edge=False):
    report = json.loads(manifest(modeled, leading_edge).read_bytes())
    prefix = "modeled_" if modeled else "sector_"
    columns = 32 if modeled else 1024
    names = {prefix + site for site in ("mid", "nose", "aft", "root_side", "tip_side")}
    if leading_edge:
        names = {"leading_edge", "edge_stress"}
        columns = 560 * 8
        if (report["shape"] != [560, 8] or report["wall_treatment"] != "wall_function"
                or report["full_wing_admitted"] is not False or report["flow_started"] is not False
                or report["spacing_sha256"] != sha256(
                    MANIFEST.with_name("wall-function-spacing.json").read_bytes()).hexdigest()):
            raise ValueError("Unexpected band provenance.")
    if set(report["cases"]) != names:
        raise ValueError("Unexpected set of connected controls.")
    cases = {}
    for key, row in report["cases"].items():
        if leading_edge and (row["passes_local"] is not True or row["hexes"] != 57120
                             or row["seam_faces"] != [7280, 108] or row["outer_faces"] != 560):
            raise ValueError("Incomplete leading-edge band.")
        name, raw = CHECK["_verified_input"](folder, row, (16 if leading_edge else 4) * 1024**2)
        if (name != key + ".msh" or row["hexes"] != row["connected_cells"]
                or row["ten_row_columns"] != columns or row["failed"] or not row["coarsened"]):
            raise ValueError("Unexpected sector identity or connectivity.")
        cases[name] = (row, raw)
    return cases


def skin_case(folder, skin, *, load=False):
    """Read the large export into memory only in the final Linux worker."""
    path = manifest(False, skin=skin)
    report = json.loads(path.read_bytes())
    paired = skin == "both_wings"
    span = 864 if paired else 560
    columns = span * 608
    if (report["mirrored"] is not paired or report["shape"] != [span, 608]
            or report["wall_treatment"] != "wall_function" or report["full_wing_admitted"] is not False
            or report["flow_started"] is not False or set(report["cases"]) != {skin}
            or report["spacing_sha256"] != sha256(
                MANIFEST.with_name("wall-function-spacing.json").read_bytes()).hexdigest()):
        raise ValueError("Unexpected skin provenance.")
    row = report["cases"][skin]
    name = skin + ".msh"
    if (row["export"]["file"] != name or row["hexes"] != columns * 51 // 4
            or row["connected_cells"] != row["hexes"] or row["ten_row_columns"] != columns
            or row["outer_faces"] != columns // 8 or row["failed"] != 0 or not row["coarsened"]
            or row["shared_slab_faces"] != (span // 8 - 1) * 8208
            or (paired and row["root_shared_faces"] != 8208)
            or not 0 < row["export"]["min_jacobian"] or not 0 <= row["max_nonorthogonality"] < 65
            or not row["min_det"] >= .001 or not row["min_weight"] >= .05):
        raise ValueError("Incomplete or invalid skin control.")
    mesh = folder / name
    if mesh.is_symlink() or not mesh.is_file() or mesh.stat().st_size > 1536 * 1024**2:
        raise ValueError("Missing or invalid skin file.")
    raw = b""
    if load:
        raw = mesh.read_bytes()
        fingerprint = sha256(raw)
    else:
        fingerprint = sha256()
        with mesh.open("rb") as stream:
            for block in iter(lambda: stream.read(2**20), b""):
                fingerprint.update(block)
    if fingerprint.hexdigest() != row["export"]["sha256"]:
        raise ValueError("Skin mesh differs from recorded export.")
    return {name: (row, raw)}


def capacity(folder, cases):
    """Conservative planning check for serial import plus the in-memory mesh file."""
    mem = runpy.run_path(str(HERE / "check_m6_memory.py"))
    profile = mem["profile"](mem["DATA"] / "box-memory-native.json", pin=mem["PROFILE_SHA256"])
    (name, (row, _)), = cases.items()
    required = (profile["fixed_bytes"] + row["hexes"] * profile["bytes_per_cell"]
                + (folder / name).stat().st_size)
    if os.name == "nt":
        available = mem["windows"]()["available"] - 8 * mem["GIB"]
    else:
        guest = mem["guest"]()
        available = guest["available"]
        if guest["cgroup_available"] is not None:
            available = min(available, guest["cgroup_available"])
    if available < required:
        raise ValueError(f"Mesh check needs an estimated {required} bytes, available {available}.")


def agrees(cases, results):
    if not cases or results.keys() != cases.keys():
        return False
    for name, (expected, _) in cases.items():
        row = results[name]
        m = row.get("extended_metrics", {})
        angle = m.get("maximum_nonorthogonality_deg")
        if (row.get("msh_sha256") != expected["export"]["sha256"]
                or row.get("prediction_matches") is not True or row.get("volume_matches") is not True
                or row.get("overrides") != [] or row.get("messages") != []
                or m.get("complete") is not True or m.get("mesh_ok") is not True
                or m.get("cells") != expected["hexes"] or row.get("native_count") != 0
                or not isinstance(angle, (float, int)) or not 0 <= angle < 65
                or not math.isclose(angle, expected["max_nonorthogonality"], abs_tol=.05)
                or not isinstance(row.get("native_min"), (float, int)) or row["native_min"] < .001
                or not math.isclose(row["native_min"], expected["min_det"], rel_tol=1e-4)):
            return False
    return True


def native(folder, cases, *, modeled=False, leading_edge=False, skin=None):
    import resource
    from whisper.qualification.capture import digest, fresh, seal, verify
    from whisper.qualification.m6_recovery_run import baseline
    from whisper.slipstream.runtime import probe

    runtime = baseline().runtime

    def check_runtime():
        data = probe(runtime)["identities"]
        if sha256(json.dumps(data, sort_keys=True).encode()).hexdigest() != PINS["runtime_sha256"]:
            raise ValueError("OpenCFD identity changed.")

    check_runtime()
    prefix = "wall-function-sectors-" if modeled else "wall-sectors-"
    kind = "whisper-m6-wall-function-sectors-v1" if modeled else KIND
    if leading_edge:
        prefix, kind = "leading-edge-", "whisper-m6-leading-edge-v1"
    if skin is not None:
        prefix = skin.replace("_", "-") + "-"
        kind = "whisper-m6-" + prefix + "v1"
    stamp = prefix + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    work = fresh(Path.home() / "whisper-recovery" / stamp)
    print("Linux controls:", work, flush=True)
    timeouts = CHECK["TIMEOUTS"].copy()
    try:
        if skin is not None:
            CHECK["TIMEOUTS"].update(convert=900, full=1200)
        results = CHECK["_batch"](work, runtime, cases)
    finally:
        CHECK["TIMEOUTS"].update(timeouts)
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    check_runtime()
    report = dict(scope="Sector imports only. No flow or wing qualification.", cases=results,
                  agrees=agrees(cases, results), child_peak_rss_kib=peak,
                  controls_sha256=digest(manifest(modeled, leading_edge, skin)), runtime_sha256=PINS["runtime_sha256"],
                  source_sha256=PINS["source_sha256"], checker_sha256=digest(Path(__file__)),
                  importer_sha256=digest(HERE / "check_m6_wall_patches.py"),
                  stage_sha256=digest(HERE / "m6_stage_study.py"))
    (work / "result.json").write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf8")
    seal(work, kind)
    verify(work, kind)
    path = folder / (stamp + ".json")
    with path.open("x", encoding="utf8", newline="\n") as handle:
        json.dump(dict(report, receipt_sha256=digest(work / "receipt.json")), handle,
                  allow_nan=False, indent=2)
    print("Report:", path)
    return 0 if report["agrees"] else 2


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--native", action="store_true")
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--wall-function", action="store_true", help="Use the five modeled-wall sectors")
    group.add_argument("--leading-edge", action="store_true", help="Use both modeled leading-edge bands")
    group.add_argument("--main-skin", dest="skin", action="store_const", const="main_skin")
    group.add_argument("--both-wings", dest="skin", action="store_const", const="both_wings")
    cli.add_argument("--distribution", default="Ubuntu-24.04")
    args = cli.parse_args(argv)
    folder = args.folder.resolve()
    cases = (skin_case(folder, args.skin) if args.skin else
             controls(folder, modeled=args.wall_function, leading_edge=args.leading_edge))
    flags = ["--native"]
    if args.wall_function:
        flags.append("--wall-function")
    if args.leading_edge:
        flags.append("--leading-edge")
    if args.skin:
        flags.append("--" + args.skin.replace("_", "-"))
    if not args.native:
        print(f"Verified MSH exports ({len(cases)}). No native check or solve started.")
        return 0
    if args.skin:
        capacity(folder, cases)
    launch = CHECK["LAUNCH"]
    if os.name == "nt":
        prefix = ["wsl.exe", "--distribution", args.distribution, "--exec"]
        mapped = launch["_mapped"]
        return subprocess.run([*prefix, "python3", "-I", mapped(prefix, Path(__file__).resolve()),
                               mapped(prefix, folder), *flags]).returncode
    if sys.platform != "linux":
        cli.error("Use Ubuntu or Windows with WSL.")
    # This tests the historical importer and tools using the original staged package.
    # Never install over the campaign or resume it with an updated WHISPER build.
    base = Path.home() / "whisper-recovery/m6-level5"
    staged = base / "source"
    if launch["_fingerprint"](staged) != PINS["source_sha256"]:
        raise ValueError("Archived Linux package does not match the stage study.")
    python = launch["environment"](base, staged, False)
    if Path(sys.prefix) != python.parents[1]:
        return subprocess.run([str(python), "-I", str(Path(__file__).resolve()), str(folder),
                               *flags], cwd=base).returncode
    if args.skin:
        cases = skin_case(folder, args.skin, load=True)
    return native(folder, cases, modeled=args.wall_function, leading_edge=args.leading_edge, skin=args.skin)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, RuntimeError, ImportError, subprocess.SubprocessError) as exc:
        sys.exit(f"M6 sector check stopped. {exc}")
