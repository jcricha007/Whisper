"""Fixed-budget, stock SU2 continuations of the three controlled volume meshes."""
import argparse
from dataclasses import asdict
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from whisper.execution import run_process
from whisper.models import ExecutionStatus
from whisper.service import write_json
from whisper.su2_results import parse_su2_history
from .capture import copy_file, digest, fresh, read_json, seal, verify
from .m6_family import COUNTS
from .m6_flux import STOCK, marker_history
from .m6_interior import CONTROL, FINER, VARIANT
from .su2_m6 import MASS, MESH, TAPS, VARIANTS, _surface, review


KIND = "su2-m6-volume-continuation-v1"
BASE = 1201
TARGET = 1800
EXTRA = TARGET - BASE
FIELDS = {"CD": "drags", "CMy": "pitching_moments", "CL": "lifts"}


def restart_config(raw):
    """Keep the matched recipe and its native stop check beyond the new budget."""
    for key, old, new in [(b"ITER", b"1800", str(EXTRA).encode()),
                          (b"RESTART_SOL", b"NO", b"YES"),
                          (b"CONV_STARTITER", b"1200", b"1200")]:
        if re.findall(rb"(?m)^"+key+rb"= ([^\r\n]+)", raw) != [old]:
            raise ValueError("Unexpected matched controls")
        raw = re.sub(rb"(?m)^"+key+rb"= "+old+rb"(?=\r?$)", key+b"= "+new, raw)
    return raw


def parent_inputs(parent):
    verify(parent, MASS)
    base = review(parent)
    if (base["variant"] not in (CONTROL, VARIANT, FINER) or base["recipe"] != "tunnel"
            or base["rows"] != BASE or base["threads"] is not None
            or base["execution"]["sha256"] != STOCK or not base["matched"]
            or not base["drag_converged"] or not base["preliminary_history_passed"]):
        raise ValueError("Expected a completed matched stock M6 volume study")
    inputs = {MESH: base["mesh_sha256"], "solution_flow.dat": digest(parent/"restart_flow.dat"),
              "parent_receipt": base["receipt_sha256"], TAPS: digest(parent/TAPS)}
    return base, inputs, restart_config((parent/"reporting.cfg").read_bytes())


def run(parent, output, solver):
    exe = solver.resolve(strict=True)
    if digest(exe) != STOCK:
        raise ValueError("Expected the matched Windows SU2 executable")
    _, inputs, config = parent_inputs(parent)
    root = fresh(output)
    command = [str(exe), "reporting.cfg"]
    with TemporaryDirectory(dir=root) as stage:
        work = Path(stage)
        copy_file(parent/MESH, work/MESH)
        copy_file(parent/"restart_flow.dat", work/"solution_flow.dat")
        copy_file(parent/TAPS, root/TAPS)
        (work/"reporting.cfg").write_bytes(config)

        def check():
            if (digest(exe) != STOCK or (work/"reporting.cfg").read_bytes() != config
                    or any(digest(work/k) != inputs[k] for k in (MESH, "solution_flow.dat"))
                    or digest(root/TAPS) != inputs[TAPS]):
                raise ValueError("Continuation inputs changed")
        check()
        result = run_process(command=command, working_directory=work, stdout_path=root/"solver.log",
                             stderr_path=root/"stderr.log", timeout_seconds=7200)
        write_json(root/"execution.json", dict(command=command, sha256=STOCK, inputs=inputs, **asdict(result)))
        check()
        for name in ("reporting.cfg", "history.csv", "restart_flow.dat", "surface_flow.vtu", "flow.vtu"):
            if (work/name).is_file():
                (work/name).rename(root/name)
        if result.status != ExecutionStatus.COMPLETED:
            raise ValueError("Continuation failed. Inspect the retained logs.")
    verify(parent, MASS)
    seal(root, KIND)
    verify(root, KIND)


def windows(first, second):
    if first.iterations != list(range(BASE)) or second.iterations != list(range(EXTRA)):
        raise ValueError("Expected contiguous native iteration counters for both segments")
    rows = []
    for key, field in FIELDS.items():
        a, b = getattr(first, field), getattr(second, field)
        if not a or not b or abs(b[0]-a[-1]) > 1e-5:
            raise ValueError("Discontinuous restart load: "+key)
        for label, values in (("original", a), ("continued", b)):
            for size in (20, 100):
                tail = values[-size:]
                rows.append(dict(quantity=key, segment=label, samples=size, final=tail[-1],
                                 span=max(tail)-min(tail), mean=sum(tail)/size,
                                 drift=tail[-1]-tail[0], mean_abs_step=sum(abs(y-x) for x,y in
                                 zip(tail, tail[1:]))/(size-1)))
    return rows


def assess(parent, root):
    verify(root, KIND)
    base, expected, config = parent_inputs(parent)
    record = read_json(root/"execution.json")
    log = (root/"solver.log").read_text(errors="replace")
    areas = re.findall(r"^Reference area = ([0-9.eE+-]+) m\^2\.", log, re.MULTILINE)
    if (record["inputs"] != expected or record["sha256"] != STOCK or record["status"] != "completed"
            or record["return_code"] != 0 or record["timed_out"] or record["command"][1:] != ["reporting.cfg"]
            or (root/"reporting.cfg").read_bytes() != config or digest(root/TAPS) != expected[TAPS]
            or not (root/"restart_flow.dat").stat().st_size or "Release 8.5.0 " not in log
            or "Read flow solution from: solution_flow." not in log or "Exit Success (SU2_CFD)" not in log
            or len(areas) != 1 or float(areas[0]) != base["surface_loads"]["reference_area_m2"]):
        raise ValueError("Invalid stock continuation evidence")
    first = parse_su2_history(parent/"history.csv", dimension=3)
    second = parse_su2_history(root/"history.csv", dimension=3)
    tails = windows(first, second)
    name = base["variant"]
    end = _surface(root, VARIANTS[name][1], float(areas[0]), second, shells=COUNTS[name], mesh=parent/MESH)
    end["marker_mass"] = marker_history(root/"history.csv", EXTRA)
    verify(root, KIND)
    verify(parent, MASS)
    return dict(variant=name, qualified=False, scope="Fixed additional iterations after native stop",
                parent_receipt_sha256=base["receipt_sha256"], receipt_sha256=digest(root/"receipt.json"),
                inputs=expected, solver_sha256=STOCK, config_sha256=digest(root/"reporting.cfg"),
                original_rows=BASE, added_rows=EXTRA, elapsed_seconds=record["elapsed_seconds"],
                restart_delta={k: getattr(second, f)[0]-getattr(first, f)[-1] for k,f in FIELDS.items()},
                density_drop=first.density_residuals[0]-second.density_residuals[-1],
                windows=tails, original_loads=base["surface_loads"], **end)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--solver", type=Path, help="Omit to audit an existing continuation offline")
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Use a fresh review path")
    if args.solver:
        run(args.parent, args.output, args.solver)
    write_json(args.report, assess(args.parent, args.output))
