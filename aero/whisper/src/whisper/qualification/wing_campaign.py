"""Read-only cross-budget diagnostics from a sealed saved-mesh flow study."""
from pathlib import Path

from .capture import digest, local, read_json, verify
from .openfoam_walls import _residual_rows
from .wing_flow_study import SNAPSHOT, inspect_wing_flow_study


def _wall_summary(wall):
    if not wall:
        return None
    result = {k: wall[k] for k in ("coverage_complete", "measured_wall_faces", "native_wall_faces",
                                    "regions", "passed")}
    for name in ("first_cell_height_m", "y_plus"):
        values = [row.get(name) for row in wall["rows"]]
        # Ranges describe measured faces only. Never substitute zero for an absent field.
        result[name] = (dict(minimum=min(values), maximum=max(values), measured=len(values))
                        if values and None not in values else None)
    return result


def _history_summary(capture, history):
    if not history:
        return None
    log = local(capture, "run/case/log.rhoSimpleFoam")
    rows = _residual_rows(log.read_text(errors="replace"))
    if [row["iteration"] for row in rows] != list(range(1, history["iterations"] + 1)):
        raise ValueError("Residual history does not match the captured budget.")
    tail = rows[-history["tail_samples"]:]
    maxima = {}
    for row in tail:
        for name, value in row["equations"].items():
            maxima[name] = max(maxima.get(name, value), value)
    if max(maxima.values()) != history["maximum_tail_residual"]:
        raise ValueError("Replayed equation residuals differ from the recorded history.")
    return {**{k: v for k, v in history.items() if k != "rows"}, "tail_maxima_by_equation": maxima}


def _case(root, row, source_hash):
    result = dict(iterations=row["iterations"], status=row["status"], execution=row["execution"],
                  error=row["error"], evidence=None)
    if row["capture"] is None:
        return result
    capture = local(root, row["capture"])
    pin = digest(capture / "receipt.json")
    # The study inspector already reproduced this report and its parent source.
    report = read_json(capture / "report.json")
    if (pin != row["history"][-1]["receipt_sha256"] or report["source_receipt_sha256"] != source_hash
            or report["iterations_requested"] != row["iterations"]):
        raise ValueError("Campaign capture identity changed.")
    native = report["native"]
    cp = native["cp"]
    sections = None if not cp else [
        {k: v for k, v in section.items() if k not in ("native", "reference")}
        for section in cp["sections"]]
    result["evidence"] = dict(
        receipt_sha256=pin, mode=report["mode"], mesh_screening=row["flow"]["mesh_screening"],
        gates=native["gates"], errors=native.get("evidence_errors", {}),
        history=_history_summary(capture, native["history"]), wall=_wall_summary(native["wall"]),
        boundary_flux=native["boundary_flux"], cp_sections=sections,
    )
    return result


def review_campaign(root):
    """Only a verified export can join the planned budgets and their latest captures."""
    root = Path(root).absolute()
    if not local(root, "receipt.json").is_file():
        raise ValueError("Choose the sealed export from export-wing-flow-study, not the working folder.")
    receipt = verify(root, SNAPSHOT)
    study = inspect_wing_flow_study(root)
    source = study["source_receipt_sha256"]
    cases = [_case(root, row, source) for row in study["cases"]]
    pairs = {(p["baseline_iterations"], p["longer_iterations"]): p for p in study["comparisons"]}
    comparisons = []
    for a, b in zip(cases, cases[1:]):
        budgets = (a["iterations"], b["iterations"])
        pair = pairs.get(budgets)
        if pair and pair["source_receipt_sha256"] != source:
            raise ValueError("Mismatched comparison mesh.")
        comparisons.append(dict(
            budgets=list(budgets), status=pair["iteration_sensitivity"] if pair else "not_assessed",
            gates=pair["gates"] if pair else None, coefficients=pair["coefficients"] if pair else None))
    pin = digest(root / "receipt.json")
    if verify(root, SNAPSHOT) != receipt:
        raise ValueError("Campaign changed during review.")
    return dict(kind="m6-budget-review-v1", snapshot_sha256=pin, source_receipt_sha256=source,
                status=study["status"], cases=cases, comparisons=comparisons,
                iteration_sensitivity=study["iteration_sensitivity"],
                grid_sensitivity="not_assessed", domain_sensitivity="not_assessed",
                numerical_qualification="blocked", physical_validation="not_assessed",
                reference_limit="Sharp trailing-edge geometry versus blunt experimental reference.",
                scope="Independent time-zero budgets on one mesh. Wall ranges cover measured faces only.")
