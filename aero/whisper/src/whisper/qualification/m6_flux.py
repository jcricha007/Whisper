"""Mass accounting for a stationary, serial, single-grid SU2 M6 replay."""
import csv
import math
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from .capture import copy_file, digest, fresh, read_json, seal, verify
from .models import IterationPolicy
from .su2_m6 import MESH, ROOT_CHORD, review
from whisper.execution import run_process
from whisper.models import ExecutionStatus
from whisper.service import write_json

KIND = "su2-m6-numerical-flux-v1"
POLICY = IterationPolicy()
STEPS = POLICY.tail_samples
STOCK = "3cb60646b31c08e468441be9f3497601960d4bb31349e6329982bcdeed599248"


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        data = csv.reader(stream, skipinitialspace=True)
        header = [field.strip() for field in next(data)]
        if len(set(header)) != len(header):
            raise ValueError("Duplicate mass-audit history column")
        for i, row in enumerate(data):
            values = dict(zip(header, map(float, row), strict=True))
            if values["Inner_Iter"] != i or not all(map(math.isfinite, values.values())):
                raise ValueError("Invalid history row")
            yield values


def marker_history(path, count):
    """Surface analysis is the velocity-density integral, not the Riemann flux."""
    totals = []
    for row in records(path):
        parts = [row[f"Avg_Massflow({name})"] for name in ("FARFIELD", "WING", "SYMMETRY")]
        net = math.fsum(parts)
        if not math.isclose(net, row["Avg_Massflow"], rel_tol=2e-8, abs_tol=1e-10):
            raise ValueError("SU2 surface mass sum disagrees with markers")
        totals.append(dict(farfield=parts[0], wing=parts[1], symmetry=parts[2], net=net))
    if len(totals) != count or count < STEPS:
        raise ValueError("Incomplete mass history")
    return dict(units="kg/s", method="SU2 SURFACE_MASSFLOW", final=totals[-1],
                max_abs_tail_kg_s=max(abs(row["net"]) for row in totals[-STEPS:]))


def replay_config(config):
    """Continue from a sealed binary restart. The first assembly samples the saved state."""
    import re
    for key, value in [(b"RESTART_SOL", b"YES"), (b"ITER", str(STEPS).encode()),
                       (b"CONV_STARTITER", str(STEPS+1).encode())]:
        config, n = re.subn(rb"(?m)^" + key + rb"= [^\r\n]+", key+b"= "+value, config)
        if n != 1:
            raise ValueError("Unexpected replay controls")
    if b"RMS_RES, AERO_COEFF, SURFACE_MASSFLOW" not in config:
        if config.count(b"RMS_RES, AERO_COEFF") != 1:
            raise ValueError("Missing input history group")
        config = config.replace(b"RMS_RES, AERO_COEFF", b"RMS_RES, AERO_COEFF, SURFACE_MASSFLOW")
        config += b"\nMARKER_ANALYZE= ( FARFIELD, WING, SYMMETRY )\nMARKER_ANALYZE_AVERAGE= AREA\n"
    return config + b"\nOUTPUT_FILES= ( RESTART )\n"


def mass_scale(recipe):
    """Density times speed from the pinned Reynolds number and Sutherland law."""
    if recipe == "tmr":
        t, ref, s, re, chord = 300., 491.6/1.8, 198.6/1.8, 14.6e6, ROOT_CHORD
    elif recipe in ("negative", "tunnel"):
        t, ref, s, re, chord = 288.15, 273.15, 110.4, 11.72e6, .64607
    else:
        raise ValueError("Unknown M6 mass scale")
    return 1.716e-5*(t/ref)**1.5*(ref+s)/(t+s)*re/chord


def flux_rows(log, history, volume_nodes, farfield_nodes, recipe="tunnel"):
    boundaries, balances = [], []
    for line in log.splitlines():
        if line.startswith("M6_BOUNDARY,"):
            boundaries.append(list(map(float, line.split(",")[1:])))
        if line.startswith("M6_CONTINUITY,"):
            balances.append(list(map(float, line.split(",")[1:])))
    if len(boundaries) != STEPS or len(balances) != STEPS or len(history) != STEPS:
        raise ValueError("Incomplete numerical flux series")
    result = []
    for i, (bc, cont, h) in enumerate(zip(boundaries, balances, history, strict=True)):
        step, faces, incoming, outgoing, viscous, scale = bc
        iteration, points, signed, absolute, rms = cont
        if (not all(map(math.isfinite, bc+cont)) or step != i or iteration != i
                or points != volume_nodes or faces != farfield_nodes
                or min(incoming, outgoing, scale, rms) <= 0 or viscous != 0 or absolute < abs(signed)
                or abs(scale - mass_scale(recipe)) > .001):
            raise ValueError("Invalid flux inventory, scale or continuity norm")
        # Each interior edge is assembled with opposite signs. Only the farfield
        # contributes to the mass equation for the two stationary solid boundaries.
        closure = abs(outgoing-incoming-signed)/incoming
        if closure > 1e-11 or abs(math.log10(rms)-h["rms[Rho]"]) > 1e-6:
            raise ValueError("Flux does not recover the assembled continuity equation")
        result.append(dict(iteration=i, farfield_vertices=int(faces), volume_nodes=int(points),
                           incoming_kg_s=incoming*scale, outgoing_kg_s=outgoing*scale,
                           net_out_kg_s=(outgoing-incoming)*scale, assembled_net_kg_s=signed*scale,
                           imbalance=abs(outgoing-incoming)/incoming, absolute_residual_ratio=absolute/incoming,
                           closure=closure, log_density=math.log10(rms), cl=h["CL"], cd=h["CD"]))
    return result


def acquire(parent, output, observer, sha):
    observer = Path(observer).resolve(strict=True)
    if observer.name.lower() != "su2_cfd.exe" or digest(observer) != sha or sha == STOCK:
        raise ValueError("Expected the separately pinned observer")
    report = review(parent)
    if (report["threads"] not in (None, 1) or report["execution"]["sha256"] != STOCK
            or report["jst_fourth"] != .02
            or not report["drag_converged"] or not report["preliminary_history_passed"]):
        raise ValueError("Expected a converged default or serial SU2 8.5.0 parent")
    root = fresh(output)
    config = replay_config((parent/"reporting.cfg").read_bytes())
    (root/"flux.cfg").write_bytes(config)
    command = [str(observer), "flux.cfg"]
    # Only retain data unique to this diagnostic. The sealed parent is required
    # for offline review, so recording hashes suffices for the two large inputs.
    inputs = {MESH: report["mesh_sha256"], "solution_flow.dat": digest(parent/"restart_flow.dat")}
    with TemporaryDirectory(dir=root) as scratch:
        work = Path(scratch)
        copy_file(parent/MESH, work/MESH)
        copy_file(parent/"restart_flow.dat", work/"solution_flow.dat")
        copy_file(root/"flux.cfg", work/"flux.cfg")
        timeout = 7200 if report["variant"] == "cad-series-x" else 3600
        result = run_process(command=command, working_directory=work, stdout_path=root/"solver.log",
                             stderr_path=root/"stderr.log", timeout_seconds=timeout)
        if any(digest(work/name) != expected for name, expected in inputs.items()):
            raise ValueError("Changed replay inputs")
        if (work/"history.csv").exists():
            copy_file(work/"history.csv", root/"history.csv")
    write_json(root/"execution.json", dict(command=command, sha256=sha,
               parent_receipt=report["receipt_sha256"], inputs=inputs, **asdict(result)))
    if result.status != ExecutionStatus.COMPLETED or digest(observer) != sha:
        raise ValueError("Failed diagnostic replay or changed observer")
    verify(parent)
    seal(root, KIND)


def audit(parent, root, sha):
    report = review(parent)
    verify(root, KIND)
    record = read_json(root/"execution.json")
    log = (root/"solver.log").read_text(errors="replace")
    if (record["sha256"] != sha or sha == STOCK or record["parent_receipt"] != report["receipt_sha256"]
            or report["threads"] not in (None, 1) or report["execution"]["sha256"] != STOCK
            or report["jst_fourth"] != .02
            or not report["drag_converged"] or not report["preliminary_history_passed"]
            or record["command"][1:] != ["flux.cfg"] or record["status"] != "completed"
            or record["return_code"] != 0 or record["timed_out"]
            or "Release 8.5.0 " not in log or "Exit Success (SU2_CFD)" not in log
            or "Read flow solution from: solution_flow." not in log
            or record["inputs"] != {MESH: report["mesh_sha256"],
                                    "solution_flow.dat": digest(parent/"restart_flow.dat")}
            or (root/"flux.cfg").read_bytes() != replay_config((parent/"reporting.cfg").read_bytes())):
        raise ValueError("Numerical flux evidence does not match its parent")
    balance = report["boundary_balance"]
    hist = list(records(root/"history.csv"))
    rows = flux_rows(log, hist, balance["volume_nodes"], balance["farfield_nodes"], report["recipe"])
    markers = marker_history(root/"history.csv", STEPS)
    maximum = max(row["imbalance"] for row in rows)
    lift_change = max(abs(row["cl"] - report["cl"]) for row in rows)
    drag_change = max(abs(row["cd"] - report["cd"]) for row in rows)
    stable = all(change <= POLICY.maximum_relative_qoi_range * abs(report[key])
                 for change, key in [(lift_change, "cl"), (drag_change, "cd")])
    verify(root, KIND)
    summary = dict(variant=report["variant"], recipe=report["recipe"], parent_receipt=report["receipt_sha256"],
                   replay_receipt=digest(root/"receipt.json"), observer_sha256=sha, samples=STEPS,
                   first_imbalance=rows[0]["imbalance"], max_imbalance=maximum,
                   max_closure=max(row["closure"] for row in rows),
                   max_absolute_residual_ratio=max(row["absolute_residual_ratio"] for row in rows),
                   max_cl_change=lift_change, max_cd_change=drag_change, stable=stable,
                   marker_max_abs_net_kg_s=markers["max_abs_tail_kg_s"],
                   mass_limit=POLICY.maximum_mass_imbalance_fraction,
                   mass_passed=stable and maximum <= POLICY.maximum_mass_imbalance_fraction)
    return summary, rows
