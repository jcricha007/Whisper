"""Prepare, advance and replay the four controlled ONERA mesh recovery trials."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import sys

from whisper.execution_campaign import _campaign_lock
from whisper.service import write_json
from .capture import check_cancel, digest, fresh, local, read_json, seal, verify
from .catalog import catalog
from .native_wing import BENCHMARK, KIND, WingPlan, acquire_wing, inspect_wing
from .wing_case import STEP_PATH, STEP_SHA256
from .wing_fields import mesh_overrides
from .wing_mesh_study import mesh_summary
from .wing_recovery import plans

DEFINITION = "whisper-m6-recovery-inputs-v1"


def baseline():
    return WingPlan(runtime={"root": "/usr/lib/openfoam/openfoam2606"}, mode="mesh",
                    layer_shrinker="displacement_laplacian", surface_level=5)


def _assets():
    yield STEP_PATH, "geometry.stp", STEP_SHA256
    for asset in catalog(BENCHMARK)["assets"]:
        yield asset["path"], "benchmark/references/" + asset["path"], asset["sha256"]


def prepare(source, output):
    """Reuse only the reviewed CAD and benchmark bytes, never an earlier mesh."""
    source, output = Path(source).absolute(), Path(output).absolute()
    if output.resolve().is_relative_to(source.resolve()):
        raise ValueError("Keep the recovery workspace outside the source capture.")
    verify(source, KIND)
    for name, path, expected in _assets():
        if digest(local(source, path)) != expected:
            raise ValueError("Benchmark source pin differs for " + name)
    root = fresh(local(output.parent, output.name))
    definition = fresh(root / "definition")
    for name, path, _ in _assets():
        dest = local(definition / "sources", name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local(source, path), dest)
    for name, plan in plans(baseline()).items():
        write_json(definition / (name + ".json"), plan.model_dump(mode="json"))
    seal(definition, DEFINITION)
    return review(root)


def definition(root):
    folder = local(root, "definition")
    receipt = verify(folder, DEFINITION)
    expected = plans(baseline())
    inventory = set()
    for name, _, pin in _assets():
        path = "sources/" + name
        inventory.add(path)
        if receipt["artifacts"].get(path) != pin:
            raise ValueError("Offline M6 source changed: " + name)
    for name, plan in expected.items():
        filename = name + ".json"
        inventory.add(filename)
        if WingPlan.model_validate(read_json(folder / filename)) != plan:
            raise ValueError("Recovery plan changed: " + name)
    if set(receipt["artifacts"]) != inventory:
        raise ValueError("Unexpected recovery inputs.")
    return expected


_FACE_CHECKS = {
    "non-orthogonality >": "non_orthogonality",
    "faces with face pyramid volume <": "pyramid_volume",
    "faces with face-decomposition tet quality <": "face_tet_quality",
    "faces with concavity >": "concavity",
    "faces with skewness >": "skewness",
    "faces with interpolation weights (0..1) <": "interpolation_weight",
    "faces with volume ratio of neighbour cells <": "volume_ratio",
    "faces with face twist <": "twist",
    "faces on cells with determinant <": "determinant",
}


def _layer_check(lines, extrusion, faces):
    """Accept one complete post-extrusion block. Earlier motion checks can repeat."""
    if not lines or lines[0] != "Checking faces in error :" or len(lines) != len(_FACE_CHECKS) + 2:
        return None
    detected = re.fullmatch(r"Detected (\d+) illegal faces(?: \(.*\))?", lines[-1])
    removed = re.search(r"Removed extrusion at (\d+) faces\.$", extrusion)
    if not detected or not removed or int(removed[1]) > faces:
        return None
    counts = {}
    for line in lines[1:-1]:
        label, _, number = line.rpartition(":")
        name = next((k for prefix, k in _FACE_CHECKS.items() if label.startswith(prefix)), None)
        if name is None or name in counts or not re.fullmatch(r"\s*\d+", number):
            return None
        counts[name] = int(number)
    if sum(counts.values()) != int(detected[1]):
        return None
    largest = max(counts.values())
    return dict(illegal_faces=int(detected[1]), removed_extrusions=int(removed[1]),
                counts=counts, largest_checks=[k for k, v in counts.items() if v == largest and v])


def layer_history(path):
    """Separate transient additions from the final retained cell count."""
    rows = []
    block = None
    duplicate = False
    if path.is_file():
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if match := re.match(r"^Layer addition iteration (\d+)\s*$", line):
                    rows.append({"iteration": int(match[1])})
                    block = None
                elif rows and line.strip() == "Checking mesh with layer ...":
                    if block is None:
                        block = []
                    else:
                        block.append("duplicate layer check")
                elif rows and (match := re.match(r"^Extruding (\d+) out of (\d+) faces\b", line)):
                    duplicate |= "extruded" in rows[-1]
                    rows[-1].update(extruded=int(match[1]), faces=int(match[2]))
                    rows[-1]["layer_check"] = _layer_check(block, line.strip(), int(match[2]))
                    block = None
                elif rows and (match := re.match(r"^Added (\d+) out of (\d+) cells\b", line)):
                    duplicate |= "added" in rows[-1]
                    rows[-1].update(added=int(match[1]), requested=int(match[2]))
                elif block is not None and len(block) < len(_FACE_CHECKS) + 3 and line.strip():
                    block.append(" ".join(line.split()))
    if not rows or duplicate or any(r["iteration"] != i or "added" not in r or "extruded" not in r
                       or r["extruded"] > r["faces"]
                       or not 0 <= r["added"] <= r["requested"] for i, r in enumerate(rows)):
        return {"status": "unavailable", "passes": rows, "largest_drop": None}
    drops = [dict(start=a["iteration"], end=b["iteration"], cells=a["added"] - b["added"])
             for a, b in zip(rows, rows[1:]) if a["added"] > b["added"]]
    return dict(status="diagnostic", passes=rows,
                largest_drop=max(drops, key=lambda d: d["cells"], default=None))


def inspect_mesh_capture(path, expected):
    """Verify stage logs and wall evidence before using any cached decision."""
    pin = digest(local(path, "receipt.json"))
    native = inspect_wing(path)
    if WingPlan.model_validate(read_json(path / "plan.json")) != expected:
        raise ValueError("Mesh capture belongs to a different requested plan.")
    identities = read_json(path / "runtime.json")["identities"]
    if (not isinstance(identities, dict) or not identities or
            any(not key or not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v)
                for key, v in identities.items())):
        raise ValueError("Incomplete runtime identities.")
    stl = local(path, "case/constant/triSurface/wing.stl")
    controls = dict(runtime=identities, surface_sha256=digest(stl) if stl.is_file() else None)
    screen = mesh_summary(native)
    checks = dict(screen["gates"], no_mesh_overrides=not mesh_overrides(path / "case"),
                  mesh_identity=(path / "mesh-identity.json").is_file(),
                  complete=native["execution"] == "completed" and stl.is_file())
    result = dict(receipt_sha256=pin, status="eligible" if all(checks.values()) else "blocked",
                  checks=checks, unsupported_faces=screen["unsupported_wall_faces"],
                  regions=screen["regions"], errors=screen["evidence_errors"],
                  layer_history=layer_history(path / "case/log.snappyHexMesh"))
    verify(path, KIND)
    if digest(path / "receipt.json") != pin:
        raise ValueError("Mesh changed during screening.")
    return controls, result


def match_controls(previous, current):
    if previous is not None and previous["runtime"] != current["runtime"]:
        raise ValueError("Runtime changed between native trials.")
    if previous is not None and previous["surface_sha256"] and current["surface_sha256"]:
        if previous["surface_sha256"] != current["surface_sha256"]:
            raise ValueError("Triangulation changed between native trials.")
    return previous if previous and previous["surface_sha256"] else current


def review(root):
    rows, controls = {}, None
    for name, plan in definition(root).items():
        path = local(root, "meshes/" + name)
        if not path.exists():
            rows[name] = dict(status="pending")
            continue
        if not (path / "receipt.json").is_file():
            raise ValueError("Unsealed attempt retained. Use a new workspace after inspection: " + str(path))
        current, row = inspect_mesh_capture(path, plan)
        controls = match_controls(controls, current)
        rows[name] = row
    pending = [name for name, r in rows.items() if r["status"] == "pending"]
    eligible = [name for name, r in rows.items() if r["status"] == "eligible"]
    status = "pending" if pending else "screened" if eligible else "blocked"
    return dict(status=status, meshes=rows, controls=controls, pending=pending,
                selectable=[] if pending else eligible, numerical_qualification="blocked")


def native_only(root):
    if not sys.platform.startswith("linux") or os.name != "posix":
        raise ValueError("Run native acquisition in Linux or Ubuntu/WSL with OpenCFD 2606.")
    if any(c.isspace() for c in str(Path(root).absolute())):
        raise ValueError("Choose a native campaign path without whitespace.")


def advance(root, *, limit=1, cancel=None, progress=None):
    if type(limit) is not int or not 1 <= limit <= 4:
        raise ValueError("Choose one to four recovery trials.")
    native_only(root)
    expected = definition(root)
    with _campaign_lock(root, cancel=cancel, timeout_seconds=0):
        report = review(root)
        for name in report["pending"][:limit]:
            check_cancel(cancel)
            path = local(root, "meshes/" + name)
            acquire_wing(path, expected[name], sources=local(root, "definition/sources"),
                         cancel=cancel, progress=progress)
            # A sealed negative result is useful. Never rerun it implicitly.
            controls, _ = inspect_mesh_capture(path, expected[name])
            report["controls"] = match_controls(report["controls"], controls)
        return review(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    create = commands.add_parser("prepare")
    create.add_argument("source", type=Path)
    create.add_argument("workspace", type=Path)
    run = commands.add_parser("advance")
    run.add_argument("workspace", type=Path)
    run.add_argument("--limit", type=int, default=1)
    commands.add_parser("review").add_argument("workspace", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            report = prepare(args.source, args.workspace)
        elif args.action == "advance":
            report = advance(args.workspace, limit=args.limit,
                             progress=lambda msg: print(msg, file=sys.stderr, flush=True))
        else:
            report = review(args.workspace)
        print(json.dumps(report, indent=2, allow_nan=False))
        return 2 if report["status"] == "blocked" else 0
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
