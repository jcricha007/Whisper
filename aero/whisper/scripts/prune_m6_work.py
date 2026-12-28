"""Preview or remove redundant M6 mesh staging files after offline verification."""
import argparse
import csv
import json
from pathlib import Path
import re

from whisper.qualification.capture import digest, local, verify
from whisper.qualification.su2_m6 import MESH, VARIANTS, STUDY, EXTENDED, MATCHED, MASS, RECIPES

# Direct children only. Never walk arbitrary run, input or evidence directories.
STAGING = re.compile(
    r"(?:(?:phase|domain|qualification)-rebuild-|rebuilt-|verified-)[a-z0-9-]+"
    r"|(?:cad|phase)-[a-z0-9-]+-grid|series-(?:c|m|f|f2|f4|x|inboard|fixed|interior2?|tip(?:-core2?|-normal)?)-grid|series-x-rebuild"
    r"|clean-grid|generated(?:-fine)?|cad-layer|cad-core"
)
FILES = ("mesh.su2", "parent/mesh.su2", "core/mesh.su2", "parent/core/mesh.su2",
         "parent/parent/mesh.su2")


def guarded(root, name):
    path = local(root, name)
    for node in (path, *path.parents):
        if node.is_junction():
            raise ValueError(f"Junction in path {path}")
    return path


def inventory(root, captures, summaries):
    """Index only previously audited, still intact solver meshes."""
    audited = set()
    for table in summaries:
        with table.open(newline="", encoding="utf-8-sig") as f:
            audited.update((row["mesh_sha256"], row["receipt_sha256"]) for row in csv.DictReader(f))
    known = {pin for pin, _ in VARIANTS.values()}
    keep = {}
    for name in captures:
        if not re.fullmatch("[a-z0-9-]+", name):
            raise ValueError("Expected local capture names")
        capture = guarded(root, name)
        mesh = guarded(root, name+"/"+MESH)
        receipt = verify(capture)
        pin = receipt["artifacts"].get(MESH)
        sha = digest(capture/"receipt.json")
        if (receipt["kind"] not in (STUDY, EXTENDED, MATCHED, MASS, *RECIPES.values())
                or pin not in known or (pin, sha) not in audited or digest(mesh) != pin):
            raise ValueError(f"Expected an audited, pinned M6 capture for {name}")
        keep[pin] = (name, sha)
    return keep


def candidates(root, keep):
    for folder in sorted(root.iterdir()):
        if STAGING.fullmatch(folder.name):
            paths = [folder.name+"/"+item for item in FILES]
        elif re.fullmatch(r"[a-z0-9-]+-trial\.su2", folder.name):
            paths = [folder.name]
        else:
            continue
        for name in paths:
            path = guarded(root, name)
            if not path.is_file():
                continue
            if any((p/"receipt.json").exists() for p in path.parents if p.is_relative_to(root)):
                continue
            pin = digest(path)
            if pin in keep:
                capture, sha = keep[pin]
                yield dict(staging=name, bytes=path.stat().st_size, mesh_sha256=pin,
                           retained_capture=capture, receipt_sha256=sha)


def prune(root, captures, summaries, manifest=None):
    """Preview by default. Refuse overwrites and recheck each pair at deletion."""
    root = root.absolute()
    keep = inventory(root, captures, summaries)
    rows = list(candidates(root, keep))
    if manifest is not None:
        with manifest.open("x", encoding="utf-8") as log:
            for row in rows:
                name = row["retained_capture"]
                path = guarded(root, row["staging"])
                kept = guarded(root, name+"/"+MESH)
                if (digest(path) != row["mesh_sha256"] or digest(kept) != row["mesh_sha256"]
                        or digest(kept.parent/"receipt.json") != row["receipt_sha256"]
                        or any((p/"receipt.json").exists() for p in path.parents if p.is_relative_to(root))):
                    raise ValueError(f"Changed mesh or capture for {name}")
                path.unlink()
                print(json.dumps(row), file=log, flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("captures", nargs="+")
    parser.add_argument("--summary", type=Path, action="append", required=True)
    parser.add_argument("--apply", type=Path, metavar="NEW_MANIFEST_JSONL",
                        help="Delete verified duplicates and record each removal in a new file")
    args = parser.parse_args()
    result = prune(args.root, args.captures, args.summary, args.apply)
    for row in result:
        print(row["staging"], "->", row["retained_capture"])
    print("Removed" if args.apply else "Eligible", len(result), "files,", sum(r["bytes"] for r in result), "bytes")
