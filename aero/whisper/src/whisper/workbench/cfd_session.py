"""Portable CFD sessions: editable settings plus geometry and selected meshes."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import zipfile

from .cfd_study_setup import VARIABLE_GROUPS
from .cfd_run_stop import STOP_DEFAULTS
from .cfd_run3d import DEFAULT_VALUES as RUN3D_DEFAULTS
from .cfd_parameter_study import STUDY_DEFAULTS
from .cfd_mesh3d import (Mesh3dSettings, LEGACY_SIZE_FIELDS, LEGACY_LAYER_FIELDS,
                         settings_values_in_mm)
from .cfd_mesh_sizing3d import FEATURE_DEFAULTS


FORMAT = "whisper-cfd-session"
EXTENSION = ".whisper-cfd"
MAX_SETTINGS_BYTES = 4 * 1024 * 1024
INPUTS = {
    "airfoil": ("mesh", "airfoil_file"),
    "mesh2d": ("run", "run_mesh_path"),
    "geometry3d": ("mesh3d", "source"),
    "mesh3d": ("run3d", "mesh"),
}
MESH3D_DEFAULTS = {**{k: v if isinstance(v, bool) else str(v) for k, v in asdict(Mesh3dSettings()).items() if k != "optimize"},
                   "source": "", "output": "", "optimize": True, "open_run": True}
PRE_FEATURE_MESH3D_DEFAULTS = {k: v for k, v in MESH3D_DEFAULTS.items() if k not in FEATURE_DEFAULTS}
LEGACY_MESH3D_DEFAULTS = {k: v for k, v in MESH3D_DEFAULTS.items()
                         if k not in {*LEGACY_SIZE_FIELDS.values(), *LEGACY_LAYER_FIELDS.values(), *FEATURE_DEFAULTS}}
LEGACY_MESH3D_DEFAULTS.update(body_size_fraction="0.03", farfield_size_fraction="0.6",
    refinement_distance_lengths="1.0", first_layer_height_m="1e-05", layer_total_thickness_m="0.00025958682112")
# Pending sizes are deliberately not presented as millimetres. All original
# strings survive save/reopen until the user supplies and confirms a scale.
LEGACY_REFERENCE_FIELD = "legacy_reference_length_m"
PENDING_MESH3D_DEFAULTS = {**MESH3D_DEFAULTS,
    **{key: "" for key in (*LEGACY_SIZE_FIELDS, *LEGACY_LAYER_FIELDS)},
    LEGACY_REFERENCE_FIELD: ""}


PRE_STUDY_RUN3D_SETTINGS = {**RUN3D_DEFAULTS, **{"stop_" + k: v for k, v in STOP_DEFAULTS.items()},
                  "mesh": "", "output": "", "walls": "", "farfield": "", "symmetry": "",
                  "wall_mode": "adiabatic", "wall_temperature": "288.15",
                  "output_fields": True, "output_surface": True, "output_restart": True}
RUN3D_SETTINGS = {**PRE_STUDY_RUN3D_SETTINGS, **{'study_' + k: v for k, v in STUDY_DEFAULTS.items()}}


def capture_session(host):
    """Capture strings verbatim, including draft and inactive form fields."""
    state = {group: {key: getattr(host, key).get() for key in keys}
             for group, keys in VARIABLE_GROUPS.items()}
    state.update(mesh_values={k: v.get() for k, v in host.values.items()},
                 run_values={k: v.get() for k, v in host.run_values.items()},
                 run_stopping={k: v.get() for k, v in host.run_stop_values.items()},
                 config_text=host.run_config_text, form_baseline=dict(host.run_form_baseline),
                 dimension=host.dimension.get(),
                 mesh3d={k: v.get() for k, v in getattr(host, "_mesh3d_variables", {}).items()},
                 run3d={k: v.get() for k, v in getattr(host, "_run3d_variables", {}).items()},
                 run3d_case=str(getattr(host, "_run3d_config_path", None) or ""),
                 studies={name: getattr(host, name)._setup_payload(include_workspace=False)
                          for name in ("study_frame", "mesh_study_frame")},
                 active_tab=host.notebook.tab(host.notebook.select(), "text"))
    frame = host.view_table_frame
    state["plot"] = dict(path=str(frame.table.path) if frame.table else "", axis=frame.axis.get(),
        preset=frame.preset.get(), columns=frame.selected_columns(), window=frame.window.get(),
        chord_origin=frame.chord_origin.get(), chord_length=frame.chord_length.get(),
        endpoints=frame.endpoints.get(), tab=frame.tabs.tab(frame.tabs.select(), "text"))
    payload = {"format": FORMAT, "version": 1, "state": state, "assets": {}}
    if getattr(host, "_layer_sizing", None):
        payload["layer_sizing"] = dict(host._layer_sizing)
    pin = getattr(frame.table, "attempt_sha256", None)
    if pin:
        payload["loaded_attempt_sha256"] = pin
    return payload


def _same_shape(value, template, label):
    if type(value) is not type(template):
        raise ValueError(f"Session contains invalid {label}.")
    if isinstance(template, dict):
        if value.keys() != template.keys():
            raise ValueError(f"Session contains incomplete or unsupported {label}.")
        for key in template:
            _same_shape(value[key], template[key], f"{label}/{key}")
    elif isinstance(template, list):
        if len(value) != len(template):
            raise ValueError(f"Session contains invalid {label}.")
        for item, expected in zip(value, template):
            _same_shape(item, expected, label)


def validate_session(host, payload):
    if not isinstance(payload, dict) or payload.get("format") != FORMAT or type(payload.get("version")) is not int or payload["version"] != 1:
        raise ValueError("Choose a supported Oxcart CFD session file. An SU2 CFG contains Run settings only.")
    state = payload.get("state")
    if "layer_sizing" in payload:
        from .cfd_layer_sizing import DEFAULT_PLAN, METHODS, RUN, MANUAL
        plan = payload["layer_sizing"]
        _same_shape(plan, DEFAULT_PLAN, "layer sizing")
        if plan["source"] not in (RUN, MANUAL) or plan["method"] not in METHODS:
            raise ValueError("Unsupported layer sizing method.")
    template = capture_session(host)["state"]
    expected_plot = template.pop("plot")
    for key in ("mesh3d", "run3d", "form_baseline"):
        template.pop(key)
    if not isinstance(state, dict) or state.keys() != (template.keys() | {"mesh3d", "run3d", "form_baseline", "plot"}):
        raise ValueError("Session contains incomplete workspace settings.")
    _same_shape({k: state[k] for k in template}, template, "settings")
    for key, defaults in (("mesh3d", MESH3D_DEFAULTS), ("run3d", RUN3D_SETTINGS)):
        if state[key] != {}:
            if key == 'run3d' and isinstance(state[key], dict) and state[key].keys() == PRE_STUDY_RUN3D_SETTINGS.keys():
                defaults = PRE_STUDY_RUN3D_SETTINGS
            if key == "mesh3d" and isinstance(state[key], dict) and state[key].keys() == LEGACY_MESH3D_DEFAULTS.keys():
                defaults = LEGACY_MESH3D_DEFAULTS
            elif key == "mesh3d" and isinstance(state[key], dict) and state[key].keys() == PENDING_MESH3D_DEFAULTS.keys():
                defaults = PENDING_MESH3D_DEFAULTS
            elif key == "mesh3d" and isinstance(state[key], dict) and state[key].keys() == PRE_FEATURE_MESH3D_DEFAULTS.keys():
                defaults = PRE_FEATURE_MESH3D_DEFAULTS
            _same_shape(state[key], defaults, key)
    baseline = state["form_baseline"]
    if not isinstance(baseline, dict) or any(k not in host.run_values or not isinstance(v, str) for k, v in baseline.items()):
        raise ValueError("Session contains an invalid Run form baseline.")
    if state["dimension"] not in {"2D", "3D"}:
        raise ValueError("Session has an unsupported analysis dimension.")
    if state["dimension"] == "3D" and (not state["mesh3d"] or not state["run3d"]):
        raise ValueError("Session contains incomplete 3D settings.")
    plot = state["plot"]
    if not isinstance(plot, dict) or plot.keys() != expected_plot.keys() or not isinstance(plot["columns"], list) or any(not isinstance(v, str) for v in plot["columns"]):
        raise ValueError("Session contains invalid plot settings.")
    _same_shape({k: v for k, v in plot.items() if k != "columns"},
                {k: v for k, v in expected_plot.items() if k != "columns"}, "plot")
    assets = payload.get("assets")
    if not isinstance(assets, dict) or assets.keys() - INPUTS.keys():
        raise ValueError("Session contains unsupported input assets.")
    for role, record in assets.items():
        if not isinstance(record, dict) or record.keys() != {"member", "sha256", "filename"}:
            raise ValueError("Session contains invalid asset metadata.")
        if record["member"] != f"inputs/{role}" or not isinstance(record["sha256"], str) or not re.fullmatch(r"[a-f0-9]{64}", record["sha256"]):
            raise ValueError("Session contains invalid asset metadata.")
        name = record["filename"]
        if not isinstance(name, str) or not re.fullmatch(r"[\w.-]+", name) or name in {".", ".."}:
            raise ValueError("Session contains an unsafe input filename.")
    if "linked_files" in payload:
        links = payload["linked_files"]
        if (not isinstance(links, dict) or links.keys() != _links(state).keys()
                or any(v is not None and (not isinstance(v, str) or not re.fullmatch("[a-f0-9]{64}", v))
                       for v in links.values())):
            raise ValueError("Invalid session file identities.")
    if "linked_run" in payload:
        run = payload["linked_run"]
        if (not isinstance(run, dict) or not run or "linked_files" not in payload
                or run.keys() != _run_files(state).keys()
                or any(v is not None and (not isinstance(v, str) or not re.fullmatch("[a-f0-9]{64}", v))
                       for v in run.values())):
            raise ValueError("Invalid session run identities.")
    return deepcopy(payload)


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _links(state):
    # Only follow existing form fields. Metadata cannot introduce another path.
    return {"2D configuration": state["run"]["run_config_path"],
            "3D configuration": state["run3d_case"], "result": state["plot"]["path"]}


def _identity(value):
    if value:
        try:
            path = Path(value).expanduser()
            if path.is_file():
                return _digest(path)
        except (ValueError, OSError):
            pass
    return None


def _run_files(state):
    """Derive a bounded set of companion names from the selected result only."""
    path = Path(state["plot"]["path"])
    if not path.is_absolute() or path.parent.name != "native_case":
        return {}
    native = path.parent
    return {"execution": native.parent / "execution.json", "receipt": native.parent / "receipt.json",
            "solver configuration": native / "case.cfg", "solver mesh": native / "mesh.su2"}


def _run_pins(state, *, metadata_only=False):
    pins = {}
    for role, path in _run_files(state).items():
        if path.is_symlink():
            raise ValueError("Linked solver inputs and receipts must be regular files.")
        try:
            info = path.stat()
        except FileNotFoundError:
            pins[role] = None
            continue
        if not path.is_file():
            raise ValueError("A linked solver file is not a regular file.")
        if metadata_only:
            pins[role] = (info.st_size, info.st_mtime_ns, info.st_ino)
            continue
        pins[role] = _digest(path)
        after = path.stat()
        if (info.st_size, info.st_mtime_ns, info.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
            raise ValueError("Solver files changed while recording the run.")
    return pins


def _verify_linked_outputs(state, pins, result_digest):
    """Reconcile a native history and its displayed companions against the same receipt."""
    history = Path(state["plot"]["path"])
    if history.parts[-2:] != ("native_case", "history.csv"):
        return
    records = [key for key in ("execution", "receipt") if pins.get(key)]
    if not records:
        return  # Standalone table without an attempt.
    if len(records) != 1:
        raise ValueError("Ambiguous solver attempt. Reload a unique history.")
    role = records[0]
    receipt = _run_files(state)[role]
    with receipt.open("rb") as stream:
        raw = stream.read(2 * 1024 * 1024 + 1)
    if len(raw) > 2 * 1024 * 1024 or hashlib.sha256(raw).hexdigest() != pins[role]:
        raise ValueError("Unstable or oversized solver receipt.")
    record = json.loads(raw)
    if not isinstance(record, dict):
        raise ValueError("Invalid solver receipt.")
    if role == "execution" and record.get("schema_version") == "1.2" and record.get("backend") == "su2":
        files = {}
        items = record.get("output_artifacts")
        if not isinstance(items, list):
            raise ValueError("Invalid execution inventory.")
        for item in items:
            name = item.get("path") if isinstance(item, dict) else None
            if not isinstance(name, str) or name in files:
                raise ValueError("Ambiguous execution inventory.")
            files[name] = item.get("sha256")
    elif role == "receipt" and record.get("kind") == "whisper-legacy-capsule-receipt":
        files = record.get("evidence_sha256")
        if files is None:
            return  # Metadata-only legacy receipts have no artifact inventory.
    else:
        return  # Preserve earlier sessions with no recognized inventory.
    if not isinstance(files, dict):
        raise ValueError("Invalid solver inventory.")
    for name, digest in (("history.csv", result_digest), ("case.cfg", pins["solver configuration"]),
                         ("mesh.su2", pins["solver mesh"])):
        if not digest or files.get("native_case/" + name) != digest:
            raise ValueError(f"Solver evidence changed for {name}. Reload the selected result.")
    # Never resolve paths from an execution inventory. Only check known display files.
    for name in ("flow.vtu", "surface_flow.csv", "surface_flow.vtk"):
        path = history.with_name(name)
        key = "native_case/" + name
        if key not in files and not path.exists() and not path.is_symlink():
            continue
        if path.is_symlink() or not path.is_file() or _digest(path) != files.get(key):
            raise ValueError(f"Solver evidence changed for {name}. Reload the selected result.")


def _check_links(payload):
    payload.pop("restore_notice", None)
    if "linked_files" not in payload:  # Earlier v1 sessions have no file identities.
        return
    state = payload["state"]
    stale = []
    if "linked_run" in payload:
        try:
            current_run = _run_pins(state)
            if current_run == payload["linked_run"]:
                _verify_linked_outputs(state, current_run, payload["linked_files"]["result"])
        except (OSError, ValueError, RecursionError):
            stale.append("solver evidence")
        else:
            stale.extend(key for key, value in payload["linked_run"].items() if current_run.get(key) != value)
    for role, value in _links(state).items():
        if not value:
            continue
        saved = payload["linked_files"][role]
        current = _identity(value)
        # Preserve a draft output path that has never existed.
        if role == "2D configuration" and saved is None and current is None:
            continue
        if current is None or current != saved:
            stale.append(role)
    if stale:
        if "2D configuration" in stale:
            state["run"]["run_config_path"] = ""
        if "3D configuration" in stale or "solver configuration" in stale:
            state["run3d_case"] = ""
        state["plot"]["path"] = ""
        state["view"]["view_case_directory"] = ""
        payload["restore_notice"] = ("Missing or changed " + ", ".join(stale)
                                     + ". Review the case and reselect results.")


def write_session(path, payload):
    """Stream large inputs off the UI thread and replace the save atomically."""
    payload = deepcopy(payload)
    payload["assets"] = {}
    path = Path(path)
    protected = [payload["state"][group].get(key, "") for group, key in INPUTS.values()]
    protected += [payload["state"]["run"]["run_config_path"], payload["state"]["run3d_case"], payload["state"]["plot"]["path"]]
    protected.extend(_run_files(payload["state"]).values())
    if any(value and Path(value).expanduser().resolve() == path.resolve() for value in protected):
        raise ValueError("Save the session separately from geometry, mesh, CFG and result files.")
    missing = []
    before_run = _run_pins(payload["state"], metadata_only=True)
    loaded_pin = payload.pop("loaded_attempt_sha256", None)
    payload.pop("linked_run", None)
    handle, temporary = tempfile.mkstemp(prefix=".whisper-session-", dir=path.parent)
    os.close(handle)
    temporary = Path(temporary)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for role, (group, key) in INPUTS.items():
                selected = payload["state"][group].get(key, "")
                if not selected.strip():
                    continue
                source = Path(selected).expanduser()
                if not source.is_file():
                    missing.append(selected)
                    continue
                before = source.stat()
                member = f"inputs/{role}"
                digest = hashlib.sha256()
                with source.open("rb") as stream, archive.open(member, "w", force_zip64=True) as output:
                    while chunk := stream.read(1024 * 1024):
                        digest.update(chunk)
                        output.write(chunk)
                after = source.stat()
                if (before.st_mtime_ns, before.st_size) != (after.st_mtime_ns, after.st_size):
                    raise ValueError(f"{source.name} changed while saving. Wait for writing to finish and save again.")
                filename = re.sub(r"[^\w.-]", "_", source.name)
                payload["assets"][role] = dict(member=member, sha256=digest.hexdigest(), filename=filename)
            payload["linked_files"] = {role: _identity(value)
                                       for role, value in _links(payload["state"]).items()}
            if before_run:
                pins = _run_pins(payload["state"])
                if _run_pins(payload["state"], metadata_only=True) != before_run:
                    raise ValueError("Solver files changed while saving. Reload the selected result.")
                if loaded_pin and [pins[k] for k in ("execution", "receipt") if pins[k]] != [loaded_pin]:
                    raise ValueError("Selected solver attempt changed. Reload the history before saving.")
                _verify_linked_outputs(payload["state"], pins, payload["linked_files"]["result"])
                payload["linked_run"] = pins
            settings = json.dumps(payload, indent=2).encode("utf-8")
            if len(settings) > MAX_SETTINGS_BYTES:
                raise ValueError("Session settings are too large to save.")
            archive.writestr("session.json", settings)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return missing


def read_session(path):
    with zipfile.ZipFile(path) as archive:
        record = archive.getinfo("session.json")
        if record.file_size > MAX_SETTINGS_BYTES:
            raise ValueError("Session settings are too large to load.")
        return json.loads(archive.read(record).decode("utf-8-sig"))


def migrate_mesh3d_form(values):
    """Restore editable legacy sizes without measuring geometry or launching Gmsh."""
    if not values:
        return values
    values = dict(values)
    if LEGACY_REFERENCE_FIELD in values:
        _same_shape(values, PENDING_MESH3D_DEFAULTS, "pending legacy mesh sizing")
        return values
    if any(key in values for key in LEGACY_SIZE_FIELDS):
        _same_shape(values, LEGACY_MESH3D_DEFAULTS, "legacy mesh sizing")
        pending = {**MESH3D_DEFAULTS, **values, LEGACY_REFERENCE_FIELD: ""}
        # An unknown relative length is not the new default length in mm.
        # Layer drafts also remain in their original units until explicit conversion.
        for target in (*LEGACY_SIZE_FIELDS.values(), *LEGACY_LAYER_FIELDS.values()):
            pending[target] = ""
        return pending
    missing_minimum = "minimum_size_mm" not in values
    for key, value in FEATURE_DEFAULTS.items():
        values.setdefault(key, value if isinstance(value, bool) else str(value))
    if missing_minimum:
        try:
            body = float(values["body_size_mm"])
            if math.isfinite(body) and body > 0:
                values["minimum_size_mm"] = str(min(body, FEATURE_DEFAULTS["minimum_size_mm"]))
        except (TypeError, ValueError):
            pass  # Preserve unfinished form text.
    return values


def resolve_legacy_mesh3d_form(values):
    """Explicit user-entered scale conversion; pure, atomic and non-executing."""
    _same_shape(values, PENDING_MESH3D_DEFAULTS, "pending legacy mesh sizing")
    values = dict(values)
    fields = (LEGACY_REFERENCE_FIELD, *LEGACY_SIZE_FIELDS, *LEGACY_LAYER_FIELDS)
    numbers = {}
    for key in fields:
        try:
            number = float(values[key])
        except (TypeError, ValueError):
            raise ValueError(f"Complete {key} with a finite positive number; original text is preserved.") from None
        if not math.isfinite(number) or number <= 0:
            raise ValueError(f"Use a finite positive {key}; original text is preserved.")
        numbers[key] = number
    for key in (*LEGACY_SIZE_FIELDS.values(), *LEGACY_LAYER_FIELDS.values()):
        if values[key] != "":
            raise ValueError(f"Ambiguous pending sizing: {key} is already populated; original text is preserved.")
        values.pop(key)
    length = numbers[LEGACY_REFERENCE_FIELD]
    values.pop(LEGACY_REFERENCE_FIELD)
    converted = settings_values_in_mm(values, length)
    for key in (*LEGACY_SIZE_FIELDS.values(), *LEGACY_LAYER_FIELDS.values()):
        if not math.isfinite(converted[key]) or converted[key] <= 0:
            raise ValueError("Converted mesh spacing is outside finite positive bounds; original text is preserved.")
        converted[key] = str(converted[key])
    if converted["minimum_size_mm"] == str(FEATURE_DEFAULTS["minimum_size_mm"]):
        converted["minimum_size_mm"] = str(min(float(converted["body_size_mm"]), FEATURE_DEFAULTS["minimum_size_mm"]))
    return converted


def prepare_inputs(path, payload):
    """Verify all inputs before restoring UI; never overwrite edited originals."""
    path = Path(path)
    payload = deepcopy(payload)
    assets = path.with_name(path.stem + "_assets")
    missing = []
    with zipfile.ZipFile(path) as archive:
        for role, record in payload["assets"].items():
            group, key = INPUTS[role]
            original = Path(payload["state"][group][key]).expanduser()
            try:
                matches = original.is_file() and _digest(original) == record["sha256"]
            except OSError:
                matches = False
            if matches:
                with archive.open(record["member"]) as source:
                    if hashlib.file_digest(source, "sha256").hexdigest() != record["sha256"]:
                        raise ValueError(f"Session's {role} input failed its integrity check.")
                continue
            directory = assets / record["sha256"][:16]
            directory.mkdir(parents=True, exist_ok=True)
            handle, temporary = tempfile.mkstemp(prefix=".restore-", dir=directory)
            os.close(handle)
            temporary = Path(temporary)
            try:
                with archive.open(record["member"]) as source, temporary.open("wb") as destination:
                    shutil.copyfileobj(source, destination, length=1024 * 1024)
                if _digest(temporary) != record["sha256"]:
                    raise ValueError(f"Session's {role} input failed its integrity check.")
                target = directory / record["filename"]
                index = 1
                while target.exists() and (not target.is_file() or _digest(target) != record["sha256"]):
                    index += 1
                    target = directory / f"{Path(record['filename']).stem}_restored{index}{Path(record['filename']).suffix}"
                if not target.exists():
                    os.replace(temporary, target)
                payload["state"][group][key] = str(target.resolve())
            finally:
                temporary.unlink(missing_ok=True)
    for role, (group, key) in INPUTS.items():
        selected = payload["state"][group].get(key, "")
        if selected and not Path(selected).expanduser().is_file():
            missing.append(selected)
    payload["state"]["mesh3d"] = migrate_mesh3d_form(payload["state"]["mesh3d"])
    _check_links(payload)
    return payload, missing


def _restore_study(frame, payload):
    frame.monitor_moment.set(payload["monitor_moment"])
    if not frame.mesh_only:
        frame.data.delete("1.0", "end")
        frame.data.insert("1.0", payload["csv"])
    for key in ("notes", "output", "accuracy_mode"):
        getattr(frame, key).set(payload[key])
    for key in ("settings", "decimal_places", "significant_figures"):
        for name, value in payload[key].items():
            getattr(frame, key)[name].set(value)
    for name, value in payload["tolerances"].items():
        frame.tolerances[tuple(name.split("/"))].set(value)
    frame._significant_floors = dict(payload["significant_floors"])
    for key, values in payload["parameters"].items():
        for variable, value in zip(frame.parameters[key], values):
            variable.set(value)


def restore_session(host, payload):
    import tkinter as tk
    state = payload["state"]
    host._layer_sizing = dict(payload.get("layer_sizing", {}))
    for group, keys in VARIABLE_GROUPS.items():
        for key in keys:
            getattr(host, key).set(state[group][key])
    for group, variables in (("mesh_values", host.values), ("run_values", host.run_values), ("run_stopping", host.run_stop_values)):
        for key, value in state[group].items():
            variables[key].set(value)
    host.run_config_text = state["config_text"]
    host.run_form_baseline = dict(state["form_baseline"])
    for group in ("mesh3d", "run3d"):
        setattr(host, f"_{group}_variables", {key: (tk.BooleanVar if type(value) is bool else tk.StringVar)(master=host.container, value=value)
                                             for key, value in state[group].items()})
    from .workspace_paths import restore_case_paths
    restore_case_paths(host, state["run3d"])
    host._mesh3d_last_result = None
    host._mesh2d_last_path = None
    for store in getattr(host, "_mesh_drafts", {}).values():
        store.close()
    saved_case = state["run3d_case"]
    host._run3d_config_path = Path(saved_case) if saved_case and Path(saved_case).is_file() else None
    host._restoring_studies = True
    try:
        for name, controls in state["studies"].items():
            _restore_study(getattr(host, name), controls)
    finally:
        host._restoring_studies = False
    for frame, other in ((host.study_frame, host.mesh_study_frame), (host.mesh_study_frame, host.study_frame)):
        if not frame.output.get():
            frame.output.set(other.output.get())
    host.dimension.set(state["dimension"])
    notice = payload.get("restore_notice")
    host._skip_session_scan = bool(notice)
    try:
        host._refresh_tabs()
    finally:
        host._skip_session_scan = False
    if notice:
        host.results_workspace.notice.set(notice)
        host.status.set(notice)
    elif state["plot"]["path"]:
        host._restore_session_plot(state["plot"])
    # The home viewport is not rebuilt with the mesh form. Refresh it from the
    # restored input while preserving the saved active page below.
    home = getattr(host, 'home_frame', None)
    if home is not None:
        home.show_step(state['mesh3d'].get('source', ''))
    for tab in host.notebook.tabs():
        if host.notebook.tab(tab, "text") == state["active_tab"]:
            host.notebook.select(tab)
            break
