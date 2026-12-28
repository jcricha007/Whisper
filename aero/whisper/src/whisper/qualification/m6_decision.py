"""Windows SU2 8.5.0, ONERA M6 Test 2308. Never grants structural release."""
import math
from pathlib import Path
import re

from whisper.service import write_json
from . import m6_flux, pygcs
from .capture import digest, fresh, seal, verify
from .m6_mixed import REFINED_GRID
from .m6_surface import SPAN_LIMITS
from .models import WallPolicy, IterationPolicy, StudyRequest
from .su2_m6 import VARIANTS, review

POLICY = "whisper-su2-m6-2308-v1"
OBSERVER = "dbc9aa836fa86727d37b48bce6ac8f3f22b6ac270a47b8d97075e2bb5f1ebe63"
WALL = WallPolicy(required_patches=["WING"])
ITERATION = IterationPolicy()
GRID = StudyRequest(benchmark_capture="benchmark", coarse="coarse", medium="medium", fine="fine")
# Project acceptance choices for this case. They are not tunnel accuracy claims.
MAX_LOAD_ERROR = 1.e-5
MAX_RELATIVE_DOMAIN_CHANGE = .005
MAX_CP_CHANGE = .02
MAX_RMSE = .15
MAX_PEAK = .30
EQUATIONS = {"rms_density", "rms_energy", "rms_nu_tilde", "rms_momentum-x",
             "rms_momentum-y", "rms_momentum-z"}
DOMAINS = {REFINED_GRID: ("cad-far2", "cad-far4"),
           VARIANTS["cad-series-f"][0]: ("cad-series-f2", "cad-series-f4")}
GATES = ("identity", "mesh", "wall", "history", "loads", "mass", "pressure", "grid", "domain")


def _gate(ok, **facts):
    return dict(status="passed" if ok else "failed", **facts)


def _missing(reason):
    return dict(status="missing", reason=reason)


def _local(report):
    name = report["variant"]
    topology = VARIANTS.get(name)
    wall = report["wall"]
    stacks = wall.get("prism_stacks", [])
    bins = wall["intervals"]
    labels = list(SPAN_LIMITS)
    identity = (name.startswith("cad-") and name != "cad-closure" and topology is not None
                and report["mesh_sha256"] == topology[0] and report["recipe"] == "tunnel"
                and report["execution"]["sha256"] == m6_flux.STOCK and report["matched"]
                and report["threads"] in (None, 1) and report["jst_fourth"] == .02)
    # A continuous stack for every triangle is stronger than an aggregate layer count.
    full = (topology is not None and [r["eta_start"] for r in stacks] == labels
            and sum(r["faces"] for r in stacks) == topology[1][1]
            and all(r["faces"] > 0 and r["area_m2"] > 0 and r["first_min_m"] > 0
                    and r["layers"] >= WALL.minimum_layers for r in stacks))
    warnings = [w for w in report["warnings"] if "distort" in w.lower() or "negative volume" in w.lower()]
    covered = ([r["eta_start"] for r in bins] == labels and sum(r["nodes"] for r in bins) == wall["nodes"]
               and all(r["area_m2"] > 0 and WALL.minimum_area_fraction <= r["fraction_le_one"] <= 1
                       for r in bins))
    spatial = report["spatial"]
    failed = list(report["history_failures"])
    if not EQUATIONS.issubset({s["name"] for s in spatial if s["passed"]}):
        failed.append("active_equations")
    history = (report["drag_converged"] and report["preliminary_history_passed"] and not failed
               and report["density_drop"] >= ITERATION.minimum_residual_decades)
    load_delta = report["surface_loads"]["max_absolute_difference"]
    sections = report["sections"]
    expected = {(eta, side) for eta in labels[1:] for side in ("upper", "lower")}
    actual = {(s["eta"], s["side"]) for s in sections}
    misses = [dict(eta=s["eta"], side=s["side"], peak=s["peak"], rmse=s["rmse"],
                   worst_x=max(s["taps"], key=lambda t: abs(t[1]-t[2]))[0] if s["taps"] else None)
              for s in sections if not (s["passed"] and len(s["taps"]) == s["samples"] == s["reference_count"]
              and s["coverage"] == 1 and s["rmse"] <= MAX_RMSE and s["peak"] <= MAX_PEAK)]
    count = sum(s["samples"] for s in sections)
    return dict(
        identity=_gate(identity, variant=name, recipe=report["recipe"], solver=report["execution"]["sha256"],
                       matched=report["matched"], threads=report["threads"]),
        mesh=_gate(full and not warnings, distortion_warnings=warnings, accounted_faces=sum(
            s["faces"] for s in stacks), minimum_layers=min((s["layers"] for s in stacks), default=None)),
        wall=_gate(covered, worst_bin=min((b["fraction_le_one"] for b in bins), default=None),
                   maximum_y_plus=wall["maximum"]),
        history=_gate(history, rows=report["rows"], native_drag_stop=report["drag_converged"],
                      density_drop=report["density_drop"], failures=failed),
        loads=_gate(0 <= load_delta <= MAX_LOAD_ERROR, maximum_difference=load_delta),
        pressure=_gate(len(sections) == report["passed_sections"] == 14
                       and actual == expected and count == 272 and not misses,
                       branch_samples=count, passed=report["passed_sections"], misses=misses))


def _identity(report):
    return {key: report[key] for key in ("variant", "mesh_sha256", "configuration_sha256",
                                         "receipt_sha256", "recipe", "rows")}


def _values(r):
    return dict(CL=r["cl"], CD=r["cd"], CMy=r["cmy"], pressure_CD=r["surface_loads"]["pressure"]["CD"])


def _compatible(cases):
    first = cases[0]
    return (len({r["mesh_sha256"] for r in cases}) == 3
            and all(r["configuration_sha256"] == first["configuration_sha256"]
                    and r["threads"] == first["threads"] and r["rows"] == first["rows"]
                    and all(g["status"] == "passed" for k, g in _local(r).items() if k != "pressure")
                    for r in cases))


def _tap_delta(a, b):
    change = []
    for left, right in zip(a["sections"], b["sections"], strict=True):
        if (left["eta"], left["side"]) != (right["eta"], right["side"]):
            raise ValueError("Different pressure branches")
        for (x, cp, v), (y, ref, u) in zip(left["taps"], right["taps"], strict=True):
            if (x, cp) != (y, ref):
                raise ValueError("Different pressure support")
            change.append(abs(u-v))
    if len(change) != 272 or not all(map(math.isfinite, change)):
        raise ValueError("Incomplete pressure comparison")
    return max(change)


def _domain(cases):
    base, double, quad = cases
    ids = [_identity(r) for r in cases]
    if (DOMAINS.get(base["mesh_sha256"]) != (double["variant"], quad["variant"])
            or not _compatible(cases)):
        return _gate(False, reason="Expected pinned 2x and 4x shells on this exact interior", runs=ids)
    changes = []
    for other in (double, quad):
        relative = {}
        for key, value in _values(base).items():
            if abs(value) <= 1.e-12:
                return _gate(False, reason="Undefined relative change for "+key, runs=ids)
            relative[key] = abs(_values(other)[key]/value - 1)
        changes.append(dict(relative=relative, peak_cp_change=_tap_delta(base, other)))
    return _gate(all(all(v <= MAX_RELATIVE_DOMAIN_CHANGE for v in c["relative"].values())
                     and c["peak_cp_change"] <= MAX_CP_CHANGE for c in changes),
                 runs=ids, changes=changes)


def _grid(cases, volume, output):
    ids = [_identity(r) for r in cases]
    names = [r["variant"] for r in cases]
    if (any(name.startswith("cad-series-") for name in names)
            and names not in (["cad-series-c", "cad-series-m", "cad-series-f"],
                              ["cad-series-m", "cad-series-f", "cad-series-x"])):
        return _gate(False, reason="Require three consecutive systematic STEP grids in order", runs=ids)
    geometry = [r["boundary_balance"] for r in cases]
    cells = [b["volume_cells"] for b in geometry]
    ratios = [(b/a)**(1/3) for a, b in zip(cells, cells[1:])]
    if (not _compatible(cases) or min(ratios) < GRID.minimum_refinement_ratio
            or not all(all(math.isclose(a, b, abs_tol=1e-7, rel_tol=0) for a, b in zip(
                g["bounds_m"], geometry[0]["bounds_m"], strict=True)) for g in geometry)):
        return _gate(False, reason="Incompatible captures, extent or refinement ratios", runs=ids, ratios=ratios)
    # Local changes and added farfield shells do not make a systematic family.
    for a, b in zip(cases, cases[1:]):
        if (a["boundary_balance"]["farfield_nodes"] >= b["boundary_balance"]["farfield_nodes"]
                or not all(left["faces"] < right["faces"] and left["layers"] < right["layers"]
                           and left["first_mean_m"] > right["first_mean_m"]
                           for left, right in zip(a["wall"]["prism_stacks"],
                                                  b["wall"]["prism_stacks"], strict=True))):
            return _gate(False, reason="Require surface, wall-normal and farfield refinement", runs=ids)
    cp = _tap_delta(cases[1], cases[2])
    checks = {}
    for key in _values(cases[0]):
        q = [_values(r)[key] for r in cases]
        delta = [q[1]-q[0], q[2]-q[1]]
        if (not all(map(math.isfinite, q)) or min(map(abs, q+delta)) <= 1.e-12
                or delta[0]*delta[1] <= 0):
            checks[key] = _gate(False, reason="Nonmonotone or degenerate grid sequence", values=q)
            continue
        inputs = dict(dimension=3, simulation_order=2, volume=volume,
                      cells=cells[::-1], solution=q[::-1])
        directory = fresh(output/"pygcs"/key)
        pygcs.execute(inputs, directory)
        result = pygcs.inspect_result(directory, inputs, maximum_order=GRID.maximum_observed_order)
        if not result["accepted"]:
            checks[key] = _gate(False, values=q,
                                reason=result.get("reason", "Order equation or worker diagnostics failed"),
                                order_equation_defect=result.get("order_equation_defect"),
                                worker_emitted_diagnostics=result.get("worker_emitted_diagnostics"))
            continue
        values = result["native"]["values"]
        fine, asym = values["gci"][0], values["asymptotic_gci"]
        checks[key] = _gate(fine <= GRID.maximum_fine_gci_fraction
                            and abs(asym-1) <= GRID.maximum_asymptotic_deviation,
                            fine_gci=fine, asymptotic=asym, order=values["apparent_order"], values=q)
    return _gate(cp <= MAX_CP_CHANGE and all(c["status"] == "passed" for c in checks.values()),
                 runs=ids, ratios=ratios, peak_cp_change=cp, checks=checks)


def _decision(gates):
    if set(gates) != set(GATES):
        raise ValueError("Incomplete M6 gate inventory")
    blocked = [k for k in GATES if gates[k]["status"] != "passed"]
    return dict(policy=POLICY, gates=gates, blockers=blocked, qualified=not blocked,
                decision="qualified" if not blocked else "hold",
                scope="SU2 M6 sharp STEP half-wing Test 2308 only",
                physical_validation="not_assessed", anvil_eligible=False)


def qualify(capture, output, *, flux=None, grid=None, domain=None):
    """Recompute from sealed inputs only. Missing optional evidence cannot pass."""
    root = Path(capture).absolute()
    paths = [root, *map(Path, grid or ()), *map(Path, domain or ())]
    if flux is not None:
        paths.append(Path(flux))
    if any(Path(output).resolve().is_relative_to(p.resolve()) for p in paths):
        raise ValueError("Keep the decision outside input evidence")
    pins = {p: digest(p/"receipt.json") for p in paths}
    candidate = review(root)
    gates = _local(candidate)
    gates["mass"] = _missing("Supply the sealed serial observer continuation for this exact run")
    if flux is not None:
        mass, _ = m6_flux.audit(root, Path(flux), OBSERVER)
        gates["mass"] = _gate(mass["mass_passed"], **mass)
    gates["domain"] = _missing("Need separate 2x and 4x captures of this interior")
    if domain is not None:
        gates["domain"] = _domain([candidate, *(review(p) for p in domain)])
    gates["grid"] = _missing("Need matched coarse and medium runs on a systematic family")
    directory = fresh(output)
    if grid is not None:
        volumes = re.findall(r"^Volume of the computational grid: ([0-9.eE+-]+)\.$",
                             (root/"solver.log").read_text(errors="replace"), re.MULTILINE)
        if len(volumes) != 1 or not 0 < float(volumes[0]) < math.inf:
            raise ValueError("Missing or invalid native grid volume")
        gates["grid"] = _grid([*(review(p) for p in grid), candidate], float(volumes[0]), directory)
    for path, pin in pins.items():
        verify(path)
        if digest(path/"receipt.json") != pin:
            raise ValueError("Changed M6 campaign receipt")
    limits = dict(history=candidate["criteria"], minimum_layers=WALL.minimum_layers,
                  minimum_bin_fraction_y_plus_le_one=WALL.minimum_area_fraction,
                  maximum_load_error=MAX_LOAD_ERROR, maximum_cp_rmse=MAX_RMSE,
                  maximum_cp_peak=MAX_PEAK, maximum_cp_change=MAX_CP_CHANGE,
                  maximum_domain_change=MAX_RELATIVE_DOMAIN_CHANGE,
                  maximum_mass_imbalance=ITERATION.maximum_mass_imbalance_fraction,
                  maximum_replay_drift=ITERATION.maximum_relative_qoi_range,
                  minimum_grid_ratio=GRID.minimum_refinement_ratio,
                  maximum_order=GRID.maximum_observed_order,
                  maximum_fine_gci=GRID.maximum_fine_gci_fraction,
                  maximum_asymptotic_deviation=GRID.maximum_asymptotic_deviation)
    report = dict(_decision(gates), candidate=_identity(candidate), quantities=_values(candidate),
                  limits=limits)
    write_json(directory/"decision.json", report)
    seal(directory, POLICY)
    verify(directory, POLICY)
    return report
