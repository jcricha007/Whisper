"""Replayable M6 blocker review; recommendations never change scientific gates."""
import csv
import io
from pathlib import Path

from whisper.service import write_json
from .capture import check_cancel, digest, fresh, local, read_json, seal, verify
from .native_wing import KIND as NATIVE_KIND, inspect_wing
from .wing_flow import KIND as FLOW_KIND, _copy_capture, _outside, inspect_wing_flow
from .wing_mesh_study import mesh_summary

KIND = "native-wing-readiness-review-v1"
GUIDANCE = (
    ("mesh_execution", "Complete native meshing", "Inspect the first incomplete native stage and its retained log; retry explicitly into a new capture."),
    ("mesh_quality", "Repair basic mesh quality", "Inspect checkMesh cell volumes, non-orthogonality and skewness before any flow run."),
    ("extended_mesh_quality", "Repair extended mesh quality", "Inspect log.checkMesh.full and its failed geometry/topology checks; keep those failures visible."),
    ("complete_wall_census", "Recover complete wall evidence", "Inspect unsupported wall faces and evidence errors. Missing faces cannot count as covered."),
    ("layers_in_every_span_bin", "Repair spanwise layer coverage", "Inspect each deficient span bin, including the physical tip. Use a controlled mesh study; do not infer GCI from local surface levels."),
    ("flow_execution", "Acquire complete flow evidence", "Run a fresh saved-mesh solve after mesh screening. Diagnostic runs remain explicitly unqualified."),
    ("full_wall", "Review wall resolution", "Inspect native y+ and layer coverage for the declared wall treatment across the entire wall."),
    ("final_boundary_mass_balance", "Review mass balance", "Inspect the final boundary flux evidence and retained extraction errors."),
    ("flow_convergence", "Review iteration convergence", "Inspect residual/coefficient histories and acquire a matched longer-budget run on the same saved mesh."),
    ("reference_cp", "Review reference pressure", "Inspect all reference station planes and upper/lower Cp traces; retain geometry and reference differences."),
)


def review_wing_readiness(source):
    """Recompute source evidence, distinguishing unmeasured flow from failed flow."""
    source = Path(source).absolute()
    receipt = verify(source)
    if receipt["kind"] == NATIVE_KIND:
        native = inspect_wing(source)
        mode = read_json(source / "plan.json")["mode"]
        diagnostic = False
    elif receipt["kind"] == FLOW_KIND:
        flow = inspect_wing_flow(source)
        native = flow["native"]
        mode = "solve"
        diagnostic = flow["mode"] == "diagnostic"
    else:
        raise ValueError("Choose a native M6 capture or saved-mesh flow capture.")
    screen = mesh_summary(native)
    succeeded = {s["name"] for s in native["stages"]
                 if s["status"] == "completed" and s["return_code"] == 0}
    solved = "rhoSimpleFoam" in succeeded
    gates = {**screen["gates"], **native["gates"], "flow_execution": solved}
    checks = []
    for index, (gate, title, action) in enumerate(GUIDANCE):
        flow_gate = index >= 5
        status = ("not_assessed" if flow_gate and mode == "mesh" else
                  "passed" if gates.get(gate, False) else "blocked")
        checks.append({"gate": gate, "status": status, "title": title, "action": action})
    # These stages are not earned by source screening or a diagnostic solve.
    checks.extend({"gate": gate, "status": "not_assessed", "title": title, "action": action}
                  for gate, title, action in (
                      ("grid_sensitivity", "Establish a controlled grid family", "First resolve mesh and flow blockers; arbitrary local refinements do not establish grid convergence."),
                      ("domain_sensitivity", "Establish domain independence", "Acquire a controlled domain comparison with geometry, flow state and numerical settings held fixed."),
                      ("physical_validation", "Review physical validation", "Review reference agreement and uncertainty only after numerical qualification.")))
    regions = []
    for region in screen["regions"]:
        area = region["area_m2"]
        fraction = region["layer_area_fraction"]
        regions.append({**region,
                        "status": "passed" if area > 0 and fraction >= .99 else "blocked",
                        "required_area_fraction": .99,
                        "area_fraction_shortfall": max(0.0, .99 - fraction),
                        "area_shortfall_m2": max(0.0, area * (.99 - fraction))})
    next_check = next(check for check in checks if check["status"] != "passed")
    if verify(source) != receipt:
        raise ValueError("Wing evidence changed during readiness review.")
    return {"kind": KIND, "source_kind": receipt["kind"],
            "source_receipt_sha256": digest(source / "receipt.json"),
            "execution": native["execution"], "diagnostic": diagnostic,
            "mesh_screening": screen["mesh_screening"], "checks": checks,
            "next_action": next_check, "span_regions": regions,
            "evidence_errors": native.get("evidence_errors", {}),
            "source_native_gates": native["gates"],
            "numerical_qualification": "blocked", "physical_validation": "not_assessed",
            "scope": "Read-only evidence triage, not solver admission or qualification. Span regions may overlap; do not sum their areas. No native process is started."}


def _csv(report):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=("gate", "status", "title", "action"), lineterminator="\n")
    writer.writeheader()
    writer.writerows(report["checks"])
    return stream.getvalue().encode("utf-8")


def export_wing_readiness(source, output, *, cancel=None):
    source, output = Path(source).absolute(), Path(output).absolute()
    _outside(output, [source])
    review_wing_readiness(source)  # Reject corrupt or unsupported evidence before output.
    check_cancel(cancel)
    root = fresh(local(output.parent, output.name))
    _copy_capture(source, root / "source", cancel)
    check_cancel(cancel)
    report = review_wing_readiness(root / "source")
    write_json(root / "report.json", report)
    (root / "checks.csv").write_bytes(_csv(report))
    seal(root, KIND)
    return report


def inspect_wing_readiness(root):
    root = Path(root).absolute()
    verify(root, KIND)
    report = review_wing_readiness(root / "source")
    if report != read_json(root / "report.json") or (root / "checks.csv").read_bytes() != _csv(report):
        raise ValueError("Wing readiness report or CSV does not reproduce from evidence.")
    return report
