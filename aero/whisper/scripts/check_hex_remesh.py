"""Matched-budget 3D SU2 smoke check for a reviewed wall-spacing correction."""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from check_layer_sizing import FLOW, grid
from whisper.qualification.capture import digest, fresh
from whisper.qualification.m6_flux import STOCK
from whisper.qualification.m6_mixed import write_grid
from whisper.qualification.plate_grid import config_text
from whisper.workbench.cfd_layer_sizing import DEFAULT_PLAN, size_layers
from whisper.workbench.cfd_layer_remesh import remesh
from whisper.workbench.cfd_layer_review import review_su2_mesh
from whisper.workbench.cfd_results import read_result_table

STEPS = 1201
WALL = "viscous_solid"
SPAN = .04


def build(folder, plan):
    """Extrude the 137 × 97 plate into two hex slabs, with spanwise symmetry."""
    plan.export(folder/"layers.json")
    raw, metrics, _ = grid(folder/"layers.json")
    rows = iter(raw.decode().splitlines())
    if next(rows) != "NDIME= 2":
        raise ValueError("Expected 2D source grid")
    def count():
        return int(next(rows).split("=")[1])
    quads = np.array([next(rows).split()[1:] for _ in range(count())], dtype=int)
    points = np.array([next(rows).split() for _ in range(count())], dtype=float)
    n = len(points)
    blocks = [np.c_[points, np.full(n, z)] for z in (0., SPAN/2, SPAN)]
    cells = {12: np.vstack([np.c_[quads+i*n, quads+(i+1)*n] for i in range(2)])}
    markers = {}
    for _ in range(count()):
        name = next(rows).split("=")[1].strip()
        edges = np.array([next(rows).split()[1:] for _ in range(count())], dtype=int)
        markers[name] = {9: np.vstack([np.c_[edges+i*n, edges[:, ::-1]+(i+1)*n] for i in range(2)])}
    markers["ends"] = {9: np.vstack((quads[:, ::-1], quads+2*n))}
    if len(cells[12]) != metrics["cells"]*2:
        raise ValueError("Unexpected extrusion")
    write_grid(folder/"mesh.su2", np.vstack(blocks), cells, markers)


def config():
    return (config_text(STEPS, "pressure-outlet-first-order-sa")
            .replace("REF_AREA= 2.0", f"REF_AREA= {2*SPAN}")
            .replace("MARKER_SYM= ( symmetry )", "MARKER_SYM= ( symmetry, ends )")
            .replace("PARAVIEW_ASCII, SURFACE_PARAVIEW_ASCII", "SURFACE_PARAVIEW"))


def run(folder, solver):
    if digest(solver) != STOCK:
        raise ValueError("Expected reviewed SU2 8.5.0 executable")
    mesh = digest(folder/"mesh.su2")
    with (folder/"case.cfg").open("xb") as f:
        f.write(config().encode())
    with (folder/"run.log").open("xb") as stream:
        subprocess.run([str(solver), "-t", "1", "case.cfg"], cwd=folder, check=True,
                       stdout=stream, stderr=subprocess.STDOUT, timeout=5400)
    if digest(solver) != STOCK or digest(folder/"mesh.su2") != mesh:
        raise ValueError("Inputs changed during solve")


def review(folder, plan):
    log = (folder/"run.log").read_text(errors="replace")
    if ((folder/"case.cfg").read_bytes() != config().encode()
            or "Exit Success" not in log or "Release 8.5.0" not in log):
        raise ValueError("Need completed stock plate solve")
    with (folder/"history.csv").open() as stream:
        data = csv.reader(stream, skipinitialspace=True)
        headers = [s.strip() for s in next(data)]
        rows = [dict(zip(headers, map(float, r), strict=True)) for r in data]
    fields = ("rms[Rho]", "rms[RhoU]", "rms[RhoV]", "rms[RhoW]", "rms[RhoE]", "rms[nu]", "CD", "CL")
    nonfinite = {k: sum(not math.isfinite(r[k]) for r in rows) for k in headers
                 if any(not math.isfinite(r[k]) for r in rows)}
    if (len(rows) != STEPS or set(nonfinite)-{"Buffet"} or len(set(headers)) != len(headers)
            or any(row["Inner_Iter"] != i for i, row in enumerate(rows))):
        raise ValueError("Unexpected or nonfinite solver history")
    table = read_result_table(folder/"wall.vtu")
    report = review_su2_mesh(folder/"mesh.su2", walls=[WALL], plan=plan, table=table)
    wall = report["coverage"]["markers"][WALL]
    if (wall["hex_faces"] != 224 or wall["requested_area"] != 1 or
            report["coverage"].get("solved", {}).get("vertices") != 339):
        raise ValueError("Expected all three span planes on the connected wall")
    drag = [row["CD"] for row in rows[-100:]]
    return table, report, dict(sha256={name: digest(folder/name) for name in
                               ("mesh.su2", "case.cfg", "history.csv", "wall.vtu")},
                               cells=report["topology"]["cells"], wall=wall, iterations=len(rows),
                               last={k: rows[-1][k] for k in fields}, cd_tail_span=max(drag)-min(drag),
                               above=sum(y > 1 for y in table.numeric[table.y_plus]),
                               samples=len(table.rows), nonfinite=nonfinite)


def samples(table):
    coords = [table.numeric[table.column(k, "Coordinate"+k, "Coord"+k)] for k in "xyz"]
    return dict(zip(zip(*coords, strict=True), table.numeric[table.y_plus], strict=True))


def archive(root, plan, table, report, before):
    # Prove the solver inputs can be reconstructed from the plan and first solve.
    with TemporaryDirectory() as folder:
        build(Path(folder), plan)
        if digest(Path(folder)/"mesh.su2") != before["sha256"]["mesh.su2"]:
            raise ValueError("Original grid differs from plate recipe")
        result = remesh(report, plan, table, Path(folder)/"candidate.su2")
    updated, _, after = review(root/"corrected", plan)
    if result["source_sha256"] != after["sha256"]["mesh.su2"]:
        raise ValueError("Corrected grid differs from measured correction")
    a, b = samples(table), samples(updated)
    if a.keys() != b.keys() or len(a) != 339:
        raise ValueError("Wall coordinates changed")
    summary = dict(scope="3D hexahedral spacing smoke test only", stock=STOCK,
                   original=before, correction=result["correction"], corrected=after)
    body = (json.dumps(summary, indent=2, allow_nan=False)+"\n").encode()
    if (root/"summary.json").exists():
        if (root/"summary.json").read_bytes() != body:
            raise ValueError("Plate results changed")
        with (root/"wall.csv").open() as f:
            data = csv.DictReader(f)
            rows = [tuple(map(float, r.values())) for r in data]
        if rows != [(*k, a[k], b[k]) for k in sorted(a)]:
            raise ValueError("Plate samples changed")
    else:
        with (root/"wall.csv").open("x", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(("x", "y", "z", "original", "corrected"))
            writer.writerows((*k, a[k], b[k]) for k in sorted(a))
        with (root/"summary.json").open("xb") as f:
            f.write(body)
    print(json.dumps(after))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=("baseline", "correct", "review"))
    args = parser.parse_args()
    solver = args.solver.resolve(strict=True)
    if digest(solver) != STOCK:
        raise ValueError("Expected reviewed SU2 8.5.0 executable")
    plan = size_layers(FLOW, DEFAULT_PLAN)
    source = args.root/"original"
    child = args.root/"corrected"
    if args.action == "baseline":
        build(fresh(source), plan)
        run(source, solver)
    table, report, before = review(source, plan)
    print(json.dumps(before), flush=True)
    if args.action == "baseline":
        return
    if args.action == "correct":
        fresh(child)
        remesh(report, plan, table, child/"mesh.su2")
        run(child, solver)
    archive(args.root, plan, table, report, before)


if __name__ == "__main__":
    main()
