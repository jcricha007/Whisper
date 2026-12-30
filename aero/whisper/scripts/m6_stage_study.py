"""Diagnostic M6 controls run by the pinned Windows/WSL launcher. Never dispatch flow."""
from array import array
from collections import Counter
from hashlib import sha256
from itertools import product
import json
import math
import re
import shutil

from whisper.execution import run_process
from whisper.execution_campaign import _campaign_lock
from whisper.qualification import m6_recovery_run as recovery
from whisper.qualification.capture import digest, fresh, local, read_json, seal, verify
from whisper.qualification.mesh_stream import MeshSources, mesh_list
from whisper.qualification.openfoam_walls import Tokens, _geometry, _list, _mesh_metrics
from whisper.qualification.wing_case import case_files
from whisper.qualification.wing_fields import _wall_evidence, mesh_data, mesh_overrides, native_bytes
from whisper.service import write_json
from whisper.slipstream.runtime import probe

KIND = "whisper-m6-stage-control-v1"
# The OpenFOAM setup script can interpret existing file arguments as
# additional shell input. Do not expose the tool or its arguments to it.
FOAM_EXEC = (
    'readonly -a _whisper_argv=("$@"); set --; '
    'source "${_whisper_argv[0]}/etc/bashrc" >/dev/null || exit 71; '
    'exec -- "${_whisper_argv[@]:1}"'
)
DICT = "system/snappyHexMeshDict"
GRID = "system/blockMeshDict"
STL = "constant/triSurface/wing.stl"
# snap, addLayers, nSmoothPatch. The fifth treatment is the original sealed baseline.
CONTROLS = {
    "castellated": (False, False, 5),
    "snapped": (True, False, 5),
    "smooth10_snapped": (True, False, 10),
    "smooth10_layered": (True, True, 10),
}
# These cases have their own budget and directory. Keep the first study replayable.
TRANSITIONS = {
    "graded_snapped": (True, False, 5),
    "graded_layered": (True, True, 5),
    "graded_abrupt": (True, True, 5),
    "adaptive_abrupt": (True, True, 5),
}
# Section length, cell count, last/first width. Each outer section meets
# the 0.025 core spacing. Preserve the original box and symmetry plane.
GRADING = (
    ((4.9, 16, 0.022410902907113586), (1.65, 66, 1), (5.45, 16, 51.04659446778888)),
    ((1.65, 66, 1), (3.35, 15, 29.58107565000024)),
    ((4.9, 16, 0.022410902907113586), (0.2, 8, 1), (4.9, 16, 44.62113838718135)),
)
# Preserve the old block and the entire near-wing region. Cap the wide
# sections, then reduce widths at non-coupled faces in the outer box.
_RAMP = (2.1, 12, 1.28**11)
_END = (1.7, 5, 1.28**-4)
_LEFT = ((1.7, 5, 1.28**4), (1.1, 2, 1), (2.1, 12, 1.28**-11))
BOUNDED = (
    (*_LEFT, (1.65, 66, 1), _RAMP, (1.65, 3, 1), _END),
    ((1.65, 66, 1), _RAMP, (1.25, 4, 1.28**-3)),
    (*_LEFT, (0.2, 8, 1), _RAMP, (1.1, 2, 1), _END),
)
BACKGROUNDS = ("original_box", "bounded_box", "bounded_snapped")
COMMANDS = {
    "blockMesh": ["blockMesh"],
    "surfaceFeatureExtract": ["surfaceFeatureExtract"],
    "snappyHexMesh": ["snappyHexMesh", "-overwrite"],
    "checkMesh": ["checkMesh"],
    "checkMesh.full": ["checkMesh", "-allGeometry", "-allTopology"],
}


def _replace(text, original, replacement):
    if text.count(original) != 1:
        raise ValueError("Unexpected baseline control: " + original)
    return text.replace(original, replacement)


def _graded_block(grading=GRADING):
    counts = " ".join(str(sum(n for _, n, _ in axis)) for axis in grading)
    sections = ["(" + " ".join(f"({width} {n} {ratio})" for width, n, ratio in axis) + ")"
                for axis in grading]
    return f"({counts}) simpleGrading (" + " ".join(sections) + ")"


def _axis_widths(sections):
    widths = []
    for length, count, ratio in sections:
        if not (math.isfinite(length) and math.isfinite(ratio) and length > 0 and ratio > 0
                and type(count) is int and 2 <= count <= 1000):
            raise ValueError("Invalid grading section.")
        weights = [ratio ** (i / (count - 1)) for i in range(count)]
        scale = length / math.fsum(weights)
        widths.extend(scale * w for w in weights)
    return widths


def _box_determinant(widths, counts):
    """Axis-aligned hex only. The normalized face-area tensor is diagonal.

    See OpenCFD primitiveMeshTools::cellDeterminant. Only internal faces
    contribute for this single block with symmetry and farfield patches.
    """
    volume = math.prod(widths)
    areas = [volume / w for w in widths]
    mean = sum(n * a for n, a in zip(counts, areas)) / sum(counts)
    return math.prod(n * (a / mean)**2 for n, a in zip(counts, areas)) / 8


def box_estimate(grading):
    """Predict only the untouched rectangular block. Never authorize a mesh."""
    axes = [_axis_widths(axis) for axis in grading]
    if len(axes) != 3 or any(not math.isclose(math.fsum(axis), length)
                             for axis, length in zip(axes, (12, 5, 10))):
        raise ValueError("Expected the original M6 box.")
    # Count repeated widths once while retaining the first/last cell on
    # each axis, which each have one fewer internal face than the interior.
    groups = [Counter((width, 1 if i in (0, len(axis)-1) else 2)
                      for i, width in enumerate(axis)) for axis in axes]
    failures = [0, 0, 0, 0]
    minimum = math.inf
    for triplet in product(*(g.items() for g in groups)):
        keys, repeats = zip(*triplet)
        widths, counts = zip(*keys)
        value = _box_determinant(widths, counts)
        if not math.isfinite(value) or value < 0:
            raise ValueError("Invalid determinant estimate.")
        minimum = min(minimum, value)
        if value < 0.001:
            failures[counts.count(1)] += math.prod(repeats)
    dims = list(map(len, axes))
    return dict(dimensions=dims, cells=math.prod(dims), minimum=minimum,
                below_threshold=sum(failures), threshold=0.001,
                failures_by_boundary_face_count=failures,
                max_width=max(map(max, axes)), min_width=min(map(min, axes)))


def inputs(name):
    if name in BACKGROUNDS:
        files = inputs("graded_snapped")
        if name != "original_box":
            grid = files[GRID].decode("ascii")
            files[GRID] = _replace(grid, _graded_block(), _graded_block(BOUNDED)).encode("ascii")
        return files
    plan = recovery.baseline()
    files = case_files(plan.iterations, plan.surface_level, plan.wall_treatment,
                       plan.layer_shrinker, plan.mesh_profile, plan.layer_profile)
    snap, layers, smooth = (CONTROLS | TRANSITIONS)[name]
    for key, before, after in (("snap", "true", str(snap).lower()),
                               ("addLayers", "true", str(layers).lower()),
                               ("nSmoothPatch", "5", str(smooth))):
        files[DICT] = _replace(files[DICT], f"{key} {before};", f"{key} {after};")
    if name.startswith("graded_"):
        files[GRID] = _replace(files[GRID], "(24 10 20) simpleGrading (1 1 1)", _graded_block())
        files[DICT] = _replace(files[DICT], 'file "wing.eMesh"; level 6;', 'file "wing.eMesh"; level 0;')
        files[DICT] = _replace(files[DICT], "wing {level (5 6);", "wing {level (0 0);")
    if name.endswith("_abrupt"):
        files[DICT] = _replace(files[DICT], "nBufferCellsNoExtrude 0;", "nBufferCellsNoExtrude -1;")
    return {k: v.encode("ascii") for k, v in files.items()}


def _cell_set(case, name, cells, expected):
    raw = native_bytes(case, "constant/polyMesh/sets/" + name)
    labels = _list(Tokens(raw).header(name, ["cellSet"]), Tokens.integer)
    result = set(labels)
    if len(labels) != expected or len(result) != expected or any(i >= cells for i in result):
        raise ValueError("Cell set differs from native count or label range: " + name)
    return result


def _partition(labels, added, transitions):
    # A cell can touch a level transition AND belong to addedCells.
    return dict(total=len(labels), added_only=len((labels & added) - transitions),
                transition_only=len((labels & transitions) - added),
                both=len(labels & added & transitions), neither=len(labels - added - transitions))


def _levels(tokens, cells):
    # A single refinement level can be written as a compact N{value} list.
    if tokens.integer() != cells:
        raise ValueError("Missing refinement levels.")
    if tokens.peek() == "{":
        tokens.expect("{")
        levels = array("I", [tokens.integer()]) * cells
        tokens.expect("}")
    else:
        tokens.expect("(")
        levels = array("I", (tokens.integer() for _ in range(cells)))
        tokens.expect(")")
    tokens.done()
    return levels


def _defects(case, mesh, messages, layered, history):
    _, _, owners, cells, _ = mesh
    with MeshSources(case) as sources:
        levels = _levels(sources.tokens("cellLevel", "labelList"), cells)
        neighbours = mesh_list(sources.tokens("neighbour", "labelList"), "labels")
        sources.verify()
    transitions = set()
    for owner, neighbour in zip(owners, neighbours):
        if levels[owner] != levels[neighbour]:
            transitions.update((owner, neighbour))
    added = set()
    if layered:
        if history["status"] != "diagnostic":
            raise ValueError("Missing layer addition history.")
        added = _cell_set(case, "addedCells", cells, history["passes"][-1]["added"])
    counts = {}
    for key, prefix in (("concaveCells", "***Concave cells"), ("cellDeterminant", "***Cells with small determinant")):
        rows = [s for s in messages if s.startswith(prefix)]
        if not rows:
            continue
        match = re.search(r"number of cells:\s*(\d+)\s*$", rows[0])
        if len(rows) != 1 or not match:
            raise ValueError("Ambiguous extended mesh check: " + key)
        labels = _cell_set(case, key, cells, int(match[1]))
        counts[key] = _partition(labels, added, transitions)
    return dict(cells=cells, added=len(added), adjacent_to_level_change=len(transitions), failures=counts)


def diagnose(case, layered):
    full = local(case, "log.checkMesh.full").read_text(errors="replace")
    messages = [line.strip() for line in full.splitlines() if line.strip().startswith("***")]
    overrides = mesh_overrides(case)
    result = dict(status="diagnostic", extended_check_messages=messages,
                  extended_metrics=_mesh_metrics(full), overrides=overrides)
    history = recovery.layer_history(local(case, "log.snappyHexMesh")) if layered else None
    result["layer_history"] = history
    if overrides:
        return dict(result, status="blocked_by_mesh_override")
    try:
        mesh = mesh_data(case)
        points, faces, _, _, patches = mesh
        _, start, count = patches["wing"]
        issues = Counter()
        for i in range(start, start + count):
            try:
                _geometry([points[j] for j in faces[i]])
            except ValueError as exc:
                issues[str(exc).split(" (")[0]] += 1
        result.update(wing_faces=count, unsupported_faces=sum(issues.values()), reasons=dict(issues))
        if layered:
            wall = _wall_evidence(case, mesh)
            result["measured_layers"] = dict(Counter(str(r["layer_count"]) for r in wall["rows"]))
            result["regions"] = [{"span": r["span_bounds"], "fraction": r["layer_area_fraction"]}
                                 for r in wall["regions"]]
        result["cell_sets"] = _defects(case, mesh, messages, layered, history)
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        result.update(status="incomplete_diagnostics", error=str(exc))
    return result


def _commands(name):
    if name in ("original_box", "bounded_box"):
        return {k: COMMANDS[k] for k in ("blockMesh", "checkMesh", "checkMesh.full")}
    return COMMANDS


def _box_review(case, name):
    estimate = box_estimate(GRADING if name == "original_box" else BOUNDED)
    log = local(case, "log.checkMesh.full").read_text(errors="replace")
    metrics = _mesh_metrics(log)
    messages = [line.strip() for line in log.splitlines() if line.strip().startswith("***")]
    minima = re.findall(r"Cell determinant \(wellposedness\)\s*:\s*minimum:\s*([\deE.+-]+)", log)
    minimum = float(minima[0]) if len(minima) == 1 else None
    if minimum is not None and not math.isfinite(minimum):
        raise ValueError("Invalid native minimum determinant.")
    counts = re.findall(r"Cells with small determinant \(< 0\.001\) found, number of cells:\s*(\d+)", log)
    failures = None
    if len(counts) == 1 and not metrics["mesh_ok"]:
        failures = int(counts[0])
        _cell_set(case, "cellDeterminant", estimate["cells"], failures)
    elif not counts and metrics["complete"] and not messages and minimum is not None and minimum >= 0.001:
        failures = 0
    matches = (metrics["cells"] == estimate["cells"] and failures == estimate["below_threshold"]
               and minimum is not None and math.isclose(minimum, estimate["minimum"], rel_tol=1e-5))
    return dict(status="diagnostic" if matches else "check_prediction", prediction=estimate,
                native_minimum=minimum, native_below_threshold=failures,
                extended_check_messages=messages, extended_metrics=metrics, overrides=mesh_overrides(case))


def _acquire(path, name, surface, expected):
    plan = recovery.baseline()
    if probe(plan.runtime)["identities"] != expected["runtime"]:
        raise ValueError("OpenCFD runtime differs from the screened baseline.")
    case = fresh(path) / "case"
    for member, data in inputs(name).items():
        dest = local(case, member)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    stl = local(case, STL)
    stl.parent.mkdir(parents=True)
    shutil.copyfile(surface, stl)
    if digest(stl) != expected["surface_sha256"]:
        raise ValueError("Surface changed while staging.")
    steps = []
    for stage, args in _commands(name).items():
        print(name, stage, flush=True)
        outcome = run_process(
            command=["bash", "--noprofile", "--norc", "-c", FOAM_EXEC,
                     "whisper-m6-stage", plan.runtime.root, *args],
            working_directory=case, stdout_path=case / ("log." + stage),
            stderr_path=case / ("stderr." + stage), timeout_seconds=plan.stage_timeout_seconds)
        steps.append(dict(name=stage, args=args, status=outcome.status.value, code=outcome.return_code))
        if outcome.status.value != "completed" or outcome.return_code != 0:
            break
    if probe(plan.runtime)["identities"] != expected["runtime"]:
        raise ValueError("OpenCFD runtime changed during acquisition.")
    write_json(path / "control.json", dict(expected, steps=steps))
    seal(path, KIND)


def _review(path, name, expected):
    receipt = verify(path, KIND)
    pin = digest(path / "receipt.json")
    control = read_json(path / "control.json")
    steps = control.pop("steps")
    case = local(path, "case")
    if control != expected or digest(local(case, STL)) != expected["surface_sha256"]:
        raise ValueError("Stage study source changed.")
    for member, data in inputs(name).items():
        if local(case, member).read_bytes() != data:
            raise ValueError("Stage study recipe changed: " + member)
    commands = _commands(name)
    if not steps or len(steps) > len(commands):
        raise ValueError("Invalid stage history.")
    result = None
    for step, (stage, args) in zip(steps, commands.items()):
        if step["name"] != stage or step["args"] != args or result is not None:
            raise ValueError("Stage command or sequence changed.")
        if step["status"] != "completed" or step["code"] != 0:
            result = dict(status="failed", stopped_at=stage, outcome=step)
            continue
        text = local(case, "log." + stage).read_text(errors="replace")
        if "OPENFOAM=2612" not in text or "www.openfoam.com" not in text or not re.search(r"^End\s*$", text, re.M):
            raise ValueError("Missing terminal OpenCFD evidence: " + stage)
    if result is None:
        if len(steps) != len(commands):
            raise ValueError("Incomplete native stage history.")
        if name in ("original_box", "bounded_box"):
            result = _box_review(case, name)
        else:
            result = diagnose(case, False if name == "bounded_snapped" else (CONTROLS | TRANSITIONS)[name][1])
    if verify(path, KIND) != receipt or digest(path / "receipt.json") != pin:
        raise ValueError("Stage capture changed while reading.")
    return dict(result, receipt_sha256=pin, recipe_sha256=digest(case / DICT),
                background_sha256=digest(case / GRID))


def run(work, report, limit, *, transitions=False, background=False):
    """Compare fresh stage controls to the original mesh. Never modify the matrix."""
    controls = TRANSITIONS if transitions else CONTROLS
    directory = "transition-study" if transitions else "stage-study"
    if background:
        if transitions:
            raise ValueError("Choose one mesh study.")
        controls, directory = BACKGROUNDS, "background-study"
    if type(limit) is not int or not 0 <= limit <= len(controls):
        raise ValueError(f"Choose zero to {len(controls)} stage controls.")
    if report["status"] != "blocked" or report["pending"] or report["selected"] or report["study"]:
        raise ValueError("Stage study requires a completed blocked recovery matrix.")
    if limit:
        recovery.native_only(work)
    baseline = local(work, "meshes/baseline")
    pin = report["trials"]["baseline"]["receipt_sha256"]
    with _campaign_lock(work, timeout_seconds=0):
        original = verify(baseline, recovery.KIND)
        if digest(baseline / "receipt.json") != pin:
            raise ValueError("Baseline changed after screening.")
        surface = local(baseline, "case/" + STL)
        expected = dict(baseline_sha256=pin, surface_sha256=digest(surface),
                        runtime=read_json(baseline / "runtime.json")["identities"])
        cases = {}
        for name in controls:
            path = local(work, directory + "/" + name)
            if name == "bounded_snapped":
                box = cases["bounded_box"]
                if (box["status"] != "diagnostic" or not box["extended_metrics"]["complete"]
                        or box["native_below_threshold"] != 0 or box["overrides"]):
                    cases[name] = dict(status="waiting_for_clean_box")
                    continue
            if not path.exists():
                if not limit:
                    cases[name] = dict(status="pending")
                    continue
                _acquire(path, name, surface, dict(expected, name=name))
                limit -= 1
            print("Reviewing stage control:", name, flush=True)
            cases[name] = _review(path, name, dict(expected, name=name))
        if not background:
            print("Reviewing retained baseline", flush=True)
            cases["baseline"] = dict(diagnose(baseline / "case", True), receipt_sha256=pin,
                                     recipe_sha256=digest(baseline / "case" / DICT),
                                     background_sha256=digest(baseline / "case" / GRID))
        if verify(baseline, recovery.KIND) != original or digest(baseline / "receipt.json") != pin:
            raise ValueError("Baseline changed during stage comparison.")
    return dict(scope="Mesh diagnostics only. No admission or flow credit.", cases=cases, baseline_sha256=pin,
                surface_sha256=expected["surface_sha256"], runtime_sha256=sha256(
                    json.dumps(expected["runtime"], sort_keys=True).encode()).hexdigest())
