"""Join a displayed history to a single, replayed SU2 execution receipt."""
from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path

from ..validation import sha256_file
from .cfd_live_progress import capsule_outcome
from .cfd_results import read_result_table
from .results_readiness import iteration_column, review_table


def _canonical(root, record):
    from ..evidence import verify_execution

    if (record.get("schema_version") != "1.2" or record.get("backend") != "su2"
            or record.get("working_directory") != "native_case"
            or record.get("stdout_path") != "stdout.log"):
        raise ValueError("Expected a version 1.2 native SU2 execution.")
    replay = verify_execution(root)
    if not replay["passed"]:
        raise ValueError("Run does not replay. " + "; ".join(replay["errors"][:3]))
    files = {entry["path"]: entry["sha256"] for entry in record["output_artifacts"]}
    config = files["inputs/" + record["config_path"]]
    return files, dict(kind="execution", run_id=record["run_id"], execution=record["status"],
                       case_sha256=record["case_sha256"], mesh_sha256=record["geometry_sha256"],
                       config_sha256=config)


def _capsule(root, record, digest):
    from ..legacy_capsule import inspect_capsule

    replay = inspect_capsule(root, expected_receipt_sha256=digest)
    if replay["integrity"] != "passed" or replay["evidence_scope"] != "bounded_snapshot":
        raise ValueError("Attempt lacks a verified terminal snapshot.")
    source = replay["provenance"]
    return record["evidence_sha256"], dict(
        kind="saved_configuration", execution=replay["execution"],
        original_config_sha256=source["original_config_sha256"],
        mesh_sha256=source["mesh_sha256"], config_sha256=source["config_sha256"])


def _add_mesh(report, attempt, folder):
    from ..mesh_capsule import inspect_mesh

    record = inspect_mesh(Path(folder))
    metadata = record.get("mesh_metadata") or {}
    if not record.get("eligible_for_run") or metadata.get("mesh_sha256") != attempt["mesh_sha256"]:
        raise ValueError("Selected mesh evidence is ineligible or belongs to a different solver mesh.")
    report["mesh_evidence"] = dict(
        receipt_sha256=record["receipt_sha256"], source_sha256=record["provenance"]["source_sha256"],
        minimum_signed_quality=metadata["minimum_signed_quality"], cell_types=metadata["cell_types"],
        boundary_layers=metadata["boundary_layers"], warnings=metadata["warnings"])
    row = next(r for r in report["checks"] if r["key"] == "mesh_quality")
    row.update(status="partial", detail="Matching Gmsh receipt. Minimum signed quality "
               + str(metadata["minimum_signed_quality"]) + ". Review cell and layer warnings.")


def _history_checks(report, table, attempt):
    from ..adapters.su2 import read_su2_config
    from ..models import ConvergenceCriteria
    from ..su2_results import lift_drag_gates, parse_su2_history, spatial_history_gates

    path = table.path.with_name("case.cfg")
    if not path.is_file():
        raise ValueError("Working configuration is missing.")
    if sha256_file(path) != attempt["config_sha256"]:
        raise ValueError("Configuration changed while reviewing the history.")
    cfg = read_su2_config(path)
    restart = cfg.get("RESTART_SOL", "NO") == "YES"
    counter = iteration_column(table)
    values = table.numeric.get(counter, ())
    continuous = (bool(values) and all(math.isfinite(v) for v in values)
                  and all(y > x for x, y in zip(values, values[1:]))
                  and not any(w.startswith("Skipped ") for w in table.warnings))
    attempt.update(restart_requested=restart, continuous_iteration_history=continuous)
    if restart:
        report["warnings"].append("Restart requested. Only this history is assessed. Parent run identity is unverified.")
    if table.transient:
        return
    if cfg.get("TIME_DOMAIN") == "YES":
        for row in report["checks"]:
            if row["key"] in ("residuals", "forces"):
                row.update(status="not assessed", detail="A physical-time case requires a transient review.")
        report["metrics"] = {}
        report["next_action"] = "Review inner convergence and compare physical time steps."
        return
    if not continuous:
        for row in report["checks"]:
            if row["key"] in ("residuals", "forces"):
                row.update(status="blocked", detail="Restart, repeated or incomplete rows. Review a single continuous segment.")
        report["metrics"] = {}
        report["next_action"] = "Reload one complete continuous history before comparing trends."
        return
    with table.path.with_name("mesh.su2").open(encoding="utf-8-sig") as mesh:
        dimension = next((line.partition("=")[2].split("%")[0].strip() for line in mesh
                          if line.partition("=")[0].strip() == "NDIME"), None)
    if dimension == "3":
        criteria = ConvergenceCriteria()
        checks = {row["key"]: row for row in report["checks"]}
        if cfg.get("SOLVER") not in {"EULER", "RANS"}:
            for key in ("residuals", "forces"):
                checks[key].update(status="not assessed",
                                   detail="Native 3D checks cover steady compressible Euler and RANS.")
            report["next_action"] = "Review this solver with criteria for its active equations."
            return
        try:
            history = parse_su2_history(table.path, dimension=3)
            gates = spatial_history_gates(cfg, table.path, history, criteria)
            gates.extend(lift_drag_gates(history, criteria))
        except (ValueError, KeyError) as exc:
            report["warnings"].append("Native 3D history could not be assessed. " + str(exc))
            for key in ("residuals", "forces"):
                checks[key].update(status="blocked", detail=report["warnings"][-1])
            report["next_action"] = "Check the complete native 3D history and required columns."
            return
        report["native_3d_checks"] = [g.model_dump(mode="json") for g in gates]
        loads = checks["forces"]
        failures = [g for g in gates if not g.passed and g.name.endswith("_tail_stability")]
        if failures:
            labels = [g.name.removesuffix("_tail_stability").replace("_", " ")
                      + (" missing or invalid" if g.measured is None else f" range {g.measured:.4g}")
                      for g in failures]
            missing = any(g.measured is None for g in failures)
            if missing:
                loads.update(status="blocked", action="Check the history for all six finite force and moment coefficients.")
            elif loads["status"] == "criterion met":
                loads["status"] = "needs review"
            loads["detail"] = f"Native 3D checks over the last {min(len(history.iterations), criteria.tail_window)} rows failed. " + ", ".join(labels) + ". " + loads["detail"]
        elif len(history.iterations) < criteria.tail_window and loads["status"] == "criterion met":
            loads.update(status="insufficient", detail=f"Native 3D loads need {criteria.tail_window} rows.")
        failed = [g.name for g in gates if not g.passed and g.name.startswith("rms_")]
        if failed:
            row = checks["residuals"]
            row.update(status="blocked", detail="Native active equation checks failed or missing. " + ", ".join(failed))
        report["next_action"] = next(row["action"] for row in report["checks"] if row["status"] != "criterion met")


def _surface_samples(report, root, files):
    name = "native_case/surface_flow.csv"
    if name not in files:
        return
    path = root / name
    if path.stat().st_size > 32 * 1024 * 1024:
        report["warnings"].append("Surface table exceeds the 32 MiB automatic sample review limit.")
        return
    if sha256_file(path) != files[name]:
        raise ValueError("Surface evidence changed.")
    try:
        surface = read_result_table(path)
    except ValueError as exc:
        report["warnings"].append("Surface samples unavailable. " + str(exc))
        return
    if sha256_file(path) != files[name]:
        raise ValueError("Surface evidence changed during review.")
    if not surface.y_plus:
        return
    samples = surface.numeric[surface.y_plus]
    if (not samples or not all(math.isfinite(v) and v >= 0 for v in samples)
            or any(w.startswith("Skipped ") for w in surface.warnings)):
        report["warnings"].append("Incomplete or invalid wall samples. No y+ range reported.")
        return
    report["wall_samples"] = dict(sha256=files[name], count=len(samples),
                                  minimum=min(samples), maximum=max(samples))
    row = next(r for r in report["checks"] if r["key"] == "wall_resolution")
    row.update(status="partial", detail=f"{len(samples)} y+ samples, {min(samples):g} to {max(samples):g}. "
               "Surface point samples do not establish wall area coverage.")


def _link_pressure(report, folder):
    """Replay the bundle independently, then require identity with this attempt."""
    from ..pressure_balance import pressure_balance

    attempt = report["attempt"]
    if (attempt["kind"] != "execution" or attempt["execution"] != "completed"
            or not attempt.get("continuous_iteration_history") or attempt["restart_requested"]):
        raise ValueError("Pressure comparison requires a completed, continuous native run without a restart.")
    balance = pressure_balance(folder, origin_m=[0, 0, 0], from_history=True)
    evidence = balance["history_evidence"]
    if (balance["source_run_id"] != attempt["run_id"]
            or evidence["execution_sha256"] != attempt["receipt_sha256"]
            or any(evidence[key] != attempt[key] for key in ("history_sha256", "config_sha256", "mesh_sha256"))):
        raise ValueError("The pressure bundle belongs to a different solver attempt.")
    difference = balance["solver_comparison"]
    force = max(map(abs, difference["force_difference_n"]))
    moment = max(map(abs, difference["moment_difference_nm"]))
    report["pressure_balance"] = balance
    report["checks"].append(dict(
        key="pressure_transfer", status="partial",
        detail=(f"{balance['marker']} at frame origin. Max component difference from SU2 "
                f"{force:.4g} N and {moment:.4g} N m."),
        action="Compare face and vertex integration in the export. Confirm the target mapping in ANVIL. "
               "This comparison covers pressure only."))


def review_attempt(table, criteria=None, *, mesh_evidence=None, boundary_mass=False, pressure_bundle=None):
    """Replay one retained attempt. Refuse arbitrary sidecars and changed selections."""
    if table is None or table.path.parts[-2:] != ("native_case", "history.csv"):
        raise ValueError("Select native_case/history.csv from one retained SU2 run.")
    root = table.path.parent.parent
    receipts = [root / name for name in ("execution.json", "receipt.json") if (root / name).is_file()]
    if len(receipts) != 1 or receipts[0].is_symlink():
        raise ValueError("Expected exactly one retained execution or capsule receipt.")
    receipt = receipts[0]
    if not table.attempt_sha256 or receipt.stat().st_size > 2 * 1024 * 1024:
        raise ValueError("Reload the history after a unique, bounded execution receipt is available.")
    raw = receipt.read_bytes()
    pin = sha256(raw).hexdigest()
    if table.attempt_sha256 != pin:
        raise ValueError("Selected attempt changed. Reload the history first.")
    record = json.loads(raw)
    if receipt.name == "execution.json":
        files, attempt = _canonical(root, record)
    else:
        files, attempt = _capsule(root, record, pin)
    history = "native_case/history.csv"
    for filename, key in (("case.cfg", "config_sha256"), ("mesh.su2", "mesh_sha256")):
        if (files.get("native_case/" + filename) != attempt[key]
                or files.get("inputs/" + filename) != attempt[key]):
            raise ValueError("Working configuration or mesh differs from the captured input.")
    if not files.get(history) or not files.get("stdout.log"):
        raise ValueError("Missing recorded history or solver output.")
    for name in (history, "stdout.log"):
        if sha256_file(root / name) != files[name]:
            raise ValueError("Run changed during review.")
    current = read_result_table(table.path)
    if (current.headers, current.rows) != (table.headers, table.rows):
        raise ValueError("Selected history snapshot changed. Reload the table first.")
    report = review_table(current, criteria)
    _history_checks(report, current, attempt)
    _surface_samples(report, root, files)
    if boundary_mass:
        from .boundary_mass import attach_flux
        attach_flux(report, root, files, attempt)
    if mesh_evidence is not None:
        _add_mesh(report, attempt, mesh_evidence)
    attempt.update(receipt_sha256=pin, history_sha256=files[history], stdout_sha256=files["stdout.log"],
                   stop_reason=capsule_outcome(root, attempt["execution"]))
    report["attempt"] = attempt
    if pressure_bundle is not None:
        _link_pressure(report, pressure_bundle)
    if (receipt.read_bytes() != raw or sha256_file(table.path) != files[history]
            or sha256_file(table.path.with_name("case.cfg")) != attempt["config_sha256"]
            or sha256_file(table.path.with_name("mesh.su2")) != attempt["mesh_sha256"]
            or sha256_file(root / "stdout.log") != files["stdout.log"]):
        raise ValueError("Attempt changed during review.")
    if "boundary_mass_estimate" in report and sha256_file(root / "native_case/flow.vtu") != files["native_case/flow.vtu"]:
        raise ValueError("Volume changed during review.")
    return report


def review_execution(directory, *, mesh_evidence=None, boundary_mass=False, pressure_bundle=None):
    """Also handle terminal executions interrupted before writing the first row."""
    root = Path(directory)
    receipt = root / "execution.json"
    if receipt.is_symlink() or receipt.stat().st_size > 2 * 1024 * 1024 or (root / "receipt.json").exists():
        raise ValueError("Choose one bounded native execution.")
    raw = receipt.read_bytes()
    pin = sha256(raw).hexdigest()
    record = json.loads(raw)
    if record.get("status") == "completed":
        table = read_result_table(root / "native_case/history.csv")
        if table.attempt_sha256 != pin:
            raise ValueError("Selected attempt changed.")
        return review_attempt(table, mesh_evidence=mesh_evidence, boundary_mass=boundary_mass,
                              pressure_bundle=pressure_bundle)
    if pressure_bundle is not None:
        raise ValueError("An interrupted run cannot supply a pressure comparison.")
    files, attempt = _canonical(root, record)
    report = review_table(None)
    if mesh_evidence is not None:
        _add_mesh(report, attempt, mesh_evidence)
    if receipt.read_bytes() != raw:
        raise ValueError("Selected attempt changed.")
    attempt.update(receipt_sha256=pin, history_sha256=files.get("native_case/history.csv"),
                   stdout_sha256=files.get("stdout.log"),
                   stop_reason=capsule_outcome(root, attempt["execution"]))
    report["attempt"] = attempt
    report["warnings"].append("Interrupted execution. No trends credited from partial output.")
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("execution", type=Path)
    parser.add_argument("--mesh-evidence", type=Path)
    parser.add_argument("--pressure-bundle", type=Path, help="Replay a pressure bundle from this steady Euler run.")
    parser.add_argument("--boundary-mass", action="store_true", help="Estimate boundary mass flow from point momentum.")
    args = parser.parse_args()
    try:
        print(json.dumps(review_execution(args.execution, mesh_evidence=args.mesh_evidence,
                                          boundary_mass=args.boundary_mass, pressure_bundle=args.pressure_bundle),
                         indent=2, allow_nan=False))
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
