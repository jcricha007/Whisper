"""A bounded flat-plate verification decision from two independently acquired studies."""

from pathlib import Path

from whisper.service import write_json

from .capture import check_cancel, fresh, local, read_json, seal, verify
from .native_plate import PlatePlan, acquire_plate, inspect_plate
from .plate_audit import _iteration_check, analyze_plate

KIND = "native-flatplate-qualification-v1"
BUDGETS = (16000, 20000)
# Fixed before the qualification campaign. Never use a shorter history window
# as a substitute for the independent larger-budget solve.
MAXIMUM_ITERATION_CD_CHANGE = 0.005


def assess_plate(root):
    root = Path(root)
    suites = [inspect_plate(root / name) for name in ("baseline", "longer")]
    plans = [
        PlatePlan.model_validate(read_json(root / name / "plan.json"))
        for name in ("baseline", "longer")
    ]
    for plan, budget in zip(plans, BUDGETS):
        if (plan.mode, plan.family, plan.recipe, plan.iterations) != (
            "study",
            "wall-focused",
            "pressure-outlet-first-order-sa",
            budget,
        ):
            raise ValueError(
                "Qualification requires the frozen pressure-outlet / first-order SA studies at 16000 and 20000 iterations."
            )
    gates = {"completed_campaigns": all(s["execution"] == "completed" for s in suites)}
    audits = comparison = None
    if gates["completed_campaigns"]:
        audits = [analyze_plate(root / name) for name in ("baseline", "longer")]
        comparison = _iteration_check(root / "baseline", root / "longer", *audits)
        gates.update(
            all_run_checks=all(
                c["exported_evidence_checks"] == "passed"
                for s in suites
                for c in s["cases"]
            ),
            all_reference_checks=all(
                s["references"][c]["status"] == "passed"
                for s in suites
                for c in plans[0].cases
            ),
            both_three_grid_checks=all(
                s["grid_study"]["exported_study_checks"] == "passed" for s in suites
            ),
            both_domain_checks=all(
                s["domain_check"]["status"] == "passed" for s in suites
            ),
            full_wall_drag_accounting=all(
                c["drag"]["reconciliation"]["status"] == "passed"
                for a in audits
                for c in a["cases"]
            ),
            independent_iteration_sensitivity=all(
                c["additional_iterations_completed"]
                and c["relative_tail_cd_change"] is not None
                and c["relative_tail_cd_change"] <= MAXIMUM_ITERATION_CD_CHANGE
                for c in comparison["cases"]
            ),
        )
    return {
        "kind": KIND,
        "numerical_verification": "passed_within_envelope"
        if all(gates.values())
        else "blocked",
        "gates": gates,
        "iteration_comparison": comparison,
        "maximum_relative_iteration_cd_change": MAXIMUM_ITERATION_CD_CHANGE,
        "studies": suites,
        "physical_validation": "not_assessed",
        "envelope": "SU2 8.5.0 SA, Mach 0.2, Re/m=5e6, 300 K, adiabatic 0–2 m plate, pinned nested wall-focused grids, pressure outlet and first-order SA advection. Numerical code-reference verification only; no 3D or aircraft transfer.",
    }


def qualify_plate(
    output, executable, *, sources=None, threads=1, cancel=None, progress=None
):
    target = Path(output).absolute()
    if sources and target.resolve().is_relative_to(Path(sources).resolve()):
        raise ValueError("Choose a qualification folder outside the source mirror.")
    if not Path(executable).is_file():
        raise ValueError("Choose an installed SU2_CFD executable.")
    PlatePlan(threads=threads)
    check_cancel(cancel)
    root = fresh(local(target.parent, target.name))
    for name, budget in zip(("baseline", "longer"), BUDGETS):
        check_cancel(cancel)
        if progress:
            progress(name)
        acquire_plate(
            root / name,
            executable,
            PlatePlan(
                mode="study",
                family="wall-focused",
                recipe="pressure-outlet-first-order-sa",
                iterations=budget,
                timeout_seconds=2400,
                threads=threads,
            ),
            sources=sources,
            cancel=cancel,
            progress=progress,
        )
    result = assess_plate(root)
    write_json(root / "report.json", result)
    seal(root, KIND)
    return result


def inspect_plate_qualification(root):
    root = Path(root)
    verify(root, KIND)
    result = assess_plate(root)
    if result != read_json(root / "report.json"):
        raise ValueError(
            "Plate qualification decision does not reproduce from the native studies."
        )
    return result
