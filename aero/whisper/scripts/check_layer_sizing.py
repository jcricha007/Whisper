"""Exercise exported SU2 layer requests on two small flat plates. No qualification credit."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import shutil
from tempfile import TemporaryDirectory

from whisper.qualification.capture import digest, fresh
from whisper.qualification.m6_flux import STOCK
from whisper.qualification.plate_grid import config_text, mesh_and_metrics
from whisper.workbench.cfd_layer_sizing import DEFAULT_PLAN, compare_wall, corrective_plan, size_layers
from whisper.workbench.cfd_results import ResultTable, read_result_table

# A synthetic orthogonal grid, separate from the pinned TMR benchmark.
FLOW = dict(SOLVER="RANS", INIT_OPTION="REYNOLDS", REYNOLDS_NUMBER="5000000", REYNOLDS_LENGTH="1")


def grid(plan_path):
    rows = json.loads(plan_path.read_text(encoding="utf-8"))["layers"]
    y = [0., *(row["outer_distance_m"] for row in rows)]
    # Grow the core smoothly from the last requested thickness out to 1 m.
    n = 97 - len(y)
    last = y[-1] - y[-2]
    low, high = 1., 1.5
    if not (n > 0 and n*last < 1-y[-1] < sum(last*high**j for j in range(1, n+1))):
        raise ValueError("Cannot fit the external core")
    for _ in range(60):
        ratio = .5 * (low + high)
        if sum(last*ratio**j for j in range(1, n+1)) < 1-y[-1]:
            low = ratio
        else:
            high = ratio
    for j in range(1, n+1):
        y.append(y[-1] + last*ratio**j)
    y[-1] = 1.
    x = [-(i/24)**2 / 3 for i in range(24, 0, -1)] + [1-math.cos(i*math.pi/112) for i in range(113)]
    x[80] = 1.
    fields = [format((a, b)[k], ".17g") for k in (0, 1) for b in y for a in x]
    data = ("1\n137 97\n" + "\n".join(fields) + "\n").encode("ascii")
    return mesh_and_metrics(data, "fine")


def check(root, exe, target, iterations, *, plan=None):
    if digest(exe) != STOCK:
        raise ValueError("Use the reviewed Windows SU2 8.5.0 executable")
    folder = fresh(root / f"target-{target:g}")
    plan = plan or size_layers(FLOW, dict(DEFAULT_PLAN, target=str(target)))
    plan.export(folder/"layers.json")
    mesh, _, diagnostics = grid(folder/"layers.json")
    first = diagnostics["first_off_wall_node_m"]
    if not math.isclose(first, plan.first_mm / 1000, rel_tol=1e-12):
        raise ValueError("The generated mesh does not reproduce the requested spacing")
    with TemporaryDirectory(dir=folder) as tmp:
        work = Path(tmp)
        (work/"mesh.su2").write_bytes(mesh)
        (work/"case.cfg").write_bytes(config_text(iterations, "pressure-outlet-first-order-sa").encode())
        with (folder/"run.log").open("xb") as log:
            subprocess.run([str(exe), "-t", "1", "case.cfg"], cwd=work, check=True,
                           stdout=log, stderr=subprocess.STDOUT, timeout=3600)
        shutil.copyfile(work/"history.csv", folder/"history.csv")
        wall = read_result_table(work/"wall.vtk")
        compare_wall(wall, plan)
        samples = sorted(zip(wall.numeric["x"], wall.numeric[wall.y_plus], strict=True))
        if len(samples) != 113 or samples[56][0] != 1 or samples[0][0] != 0 or samples[-1][0] != 2:
            raise ValueError("Incomplete wall")
        with (folder/"wall.csv").open("x", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("x_m", "y_plus"))
            writer.writerows(samples)
        if digest(exe) != STOCK:
            raise ValueError("Solver changed during execution")


def review(folder, target, iterations, *, plan=None):
    if "Exit Success" not in (folder/"run.log").read_text(errors="replace"):
        raise ValueError("No successful solver exit")
    plan = plan or size_layers(FLOW, dict(DEFAULT_PLAN, target=str(target)))
    mesh, metrics, diagnostics = grid(folder/"layers.json")
    cfg = config_text(iterations, "pressure-outlet-first-order-sa").encode()
    first = diagnostics["first_off_wall_node_m"]
    layers = json.loads((folder/"layers.json").read_text(encoding="utf-8"))["layers"]
    if (len(layers) != plan.count or not math.isclose(first, plan.first_mm / 1000, rel_tol=1e-12)
            or any(not math.isclose(v["outer_distance_m"], sum(first*plan.growth**j for j in range(i+1)),
                                    rel_tol=1e-12) for i, v in enumerate(layers))):
        raise ValueError("Spacing differs from the plan")
    with (folder/"wall.csv").open() as stream:
        samples = [(float(r["x_m"]), float(r["y_plus"])) for r in csv.DictReader(stream)]
    if (len(samples) != 113 or samples[56][0] != 1 or samples[0][0] != 0 or samples[-1][0] != 2
            or not all(math.isfinite(x) and math.isfinite(v) and v >= 0 for x, v in samples)
            or any(a[0] >= b[0] for a, b in zip(samples, samples[1:]))):
        raise ValueError("Invalid wall samples")
    with (folder/"history.csv").open() as stream:
        reader = csv.reader(stream, skipinitialspace=True)
        names = [s.strip() for s in next(reader)]
        rows = [dict(zip(names, map(float, row), strict=True)) for row in reader]
    fields = ("rms[Rho]", "rms[RhoU]", "rms[RhoV]", "rms[RhoE]", "rms[nu]", "CD", "CL")
    if (len(rows) != iterations or any(row["Inner_Iter"] != i for i, row in enumerate(rows))
            or not all(math.isfinite(row[k]) for row in rows for k in fields)):
        raise ValueError("Incomplete iteration budget or invalid active history")
    other = {k: sum(not math.isfinite(row[k]) for row in rows) for k in names if k not in fields}
    if any(n for k, n in other.items() if k != "Buffet"):
        raise ValueError("Unexpected nonfinite history field")
    drag = [row["CD"] for row in rows[-100:]]
    return dict(target=target, measured_at_1m=samples[56][1], samples_above=sum(v > target for _, v in samples),
                max_yplus=max(v for _, v in samples), first_m=first, layers=plan.count,
                thickness_mm=plan.total_mm, cells=metrics["cells"], iterations=len(rows),
                cd_range_last_100=max(drag)-min(drag), last={k: rows[-1][k] for k in fields},
                nonfinite_other_fields={k: n for k, n in other.items() if n},
                mesh_sha256=hashlib.sha256(mesh).hexdigest(), config_sha256=hashlib.sha256(cfg).hexdigest(),
                artifacts={name: digest(folder/name) for name in ("layers.json", "history.csv", "wall.csv")})


def corrected_request(baseline):
    """Derive one revised grid from the recorded target-1 wall output."""
    record = json.loads((baseline/"summary.json").read_text(encoding="utf-8"))
    target, = [r for r in record["results"] if r["target"] == 1]
    wall = baseline/"target-1"/"wall.csv"
    if (record["solver_sha256"] != STOCK or digest(wall) != target["artifacts"]["wall.csv"]
            or target["iterations"] != 7500 or target["config_sha256"] != hashlib.sha256(
                config_text(7500, "pressure-outlet-first-order-sa").encode()).hexdigest()):
        raise ValueError("Need the retained stock plate wall and matching run configuration")
    with wall.open() as stream:
        rows = tuple(csv.DictReader(stream))
    fields = {"x": tuple(float(r["x_m"]) for r in rows), "y_plus": tuple(float(r["y_plus"]) for r in rows)}
    table = ResultTable(wall, tuple(fields), tuple(tuple(r.values()) for r in rows), fields)
    plan = size_layers(FLOW, DEFAULT_PLAN)
    if (len(rows) != 113 or max(fields["y_plus"]) != target["max_yplus"]
            or not math.isclose(target["first_m"]*1000, plan.first_mm, rel_tol=1e-12)):
        raise ValueError("Baseline spacing or wall data changed")
    return corrective_plan(table, plan, target["first_m"]*1000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--iterations", type=int, choices=(1500, 7500), default=7500)
    parser.add_argument("--correct-from", type=Path, help="Repeat the 7,500-step plate with solved y+ guidance")
    args = parser.parse_args()
    exe = args.solver.resolve()
    root = fresh(args.output)
    if args.correct_from:
        if args.iterations != 7500:
            parser.error("Use the original 7,500-step budget")
        plan = corrected_request(args.correct_from)
        check(root, exe, 1., args.iterations, plan=plan)
        result = review(root/"target-1", 1., args.iterations, plan=plan)
        summary = dict(scope="SU2 layer correction smoke test only", solver_sha256=STOCK,
                       baseline_sha256=digest(args.correct_from/"summary.json"),
                       correction=plan.correction, results=[result])
        with (root/"summary.json").open("x", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print(json.dumps(summary))
        return
    for target in (1., .5):
        check(root, exe, target, args.iterations)
    summarize(root, args.iterations)


def summarize(root, iterations):
    results = [review(root/f"target-{target:g}", target, iterations) for target in (1., .5)]
    summary = dict(scope="SU2 layer sizing smoke test only", solver_sha256=STOCK, results=results)
    with (root/"summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
