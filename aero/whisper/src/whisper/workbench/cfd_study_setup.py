"""Complete, portable snapshots of the 2D workspace used by CFD studies."""
from __future__ import annotations

from copy import deepcopy
import csv
from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path

from .cfd_mesh import MeshSettings, parse_airfoil_text
from .cfd_run import parse_config
from .cfd_study import QUANTITIES, StudyOptions


MESH_VARIABLES = (
    "airfoil_file", "output_dir", "chord_m", "show_gmsh", "farfield_shape",
    "extend_size_from_boundary", "size_from_points", "boundary_layer_enabled",
    "boundary_layer_extent_mode", "boundary_layer_quads",
)
RUN_VARIABLES = (
    "run_config_path", "run_mesh_path", "run_su2_executable", "run_execution_mode",
    "run_mpi_executable", "run_processes", "run_openmp_enabled", "run_threads",
    "run_copy_mesh", "run_airfoil_marker", "run_farfield_marker",
    "run_wall_thermal_type", "run_wall_temperature",
)
VIEW_VARIABLES = ("view_case_directory", "view_paraview_executable", "view_filter")
VARIABLE_GROUPS = {"mesh": MESH_VARIABLES, "run": RUN_VARIABLES, "view": VIEW_VARIABLES}


def capture_workspace(host) -> dict:
    workspace = {group: {"variables": {key: getattr(host, key).get() for key in keys}}
                 for group, keys in VARIABLE_GROUPS.items()}
    workspace["dimension"] = "2D"
    workspace["mesh"]["values"] = {key: var.get() for key, var in host.values.items()}
    source = Path(host.airfoil_file.get()).expanduser()
    if not host.airfoil_file.get().strip() or not source.is_file():
        raise ValueError("Choose an existing airfoil coordinate file in Mesh before saving a complete study setup.")
    text = source.read_text(encoding="utf-8-sig")
    parse_airfoil_text(text, chord_m=float(host.chord_m.get()))
    workspace["mesh"]["airfoil_text"] = text
    workspace["run"].update(values={key: var.get() for key, var in host.run_values.items()},
                             config_text=host.run_config_text,
                             form_baseline=dict(host.run_form_baseline))
    workspace["run"]["stopping"] = {key: var.get() for key, var in host.run_stop_values.items()}
    return workspace


def prepare_workspace(host, workspace: dict, setup_path: Path) -> dict:
    """Validate before changing UI state; recover embedded coordinates when needed."""
    if not isinstance(workspace, dict) or workspace.get("dimension") != "2D":
        raise ValueError("Study setup must contain a 2D workspace.")
    workspace = deepcopy(workspace)
    for group, keys in VARIABLE_GROUPS.items():
        section = workspace[group]
        variables = section["variables"]
        if not isinstance(variables, dict) or set(variables) != set(keys):
            raise ValueError(f"Study setup has incomplete {group} settings.")
        for key in keys:
            value = variables[key]
            expected = type(getattr(host, key).get())
            if type(value) is not expected:
                raise ValueError(f"Study setup has an invalid value for {key}.")
    for group, current in (("mesh", host.values), ("run", host.run_values)):
        values = workspace[group]["values"]
        if group == "run" and isinstance(values, dict):
            # Complete setups saved before model controls were added remain loadable.
            # Only newly introduced fields may be absent; existing required fields
            # still have to be present to avoid silently accepting partial saves.
            from .cfd_models import MODEL_DEFAULTS
            from .cfd_numerics import NEW_NUMERICS_DEFAULTS, TURB_NUMERICS_DEFAULTS
            from .cfd_time import TIME_DEFAULTS
            text = workspace[group].get("config_text")
            recorded = parse_config(text) if isinstance(text, str) else {}
            new_time_keys = TIME_DEFAULTS.keys() - {"TIME_DOMAIN", "TIME_MARCHING", "TIME_STEP", "MAX_TIME", "TIME_ITER"}
            for key in {*MODEL_DEFAULTS, *new_time_keys, *NEW_NUMERICS_DEFAULTS, *TURB_NUMERICS_DEFAULTS}:
                # Old SST cases without an explicit intensity used SU2's 5%
                # default. Keep their physical state rather than substituting
                # the new external-aerodynamics form suggestion (0.15%).
                default = "0.05" if key == "FREESTREAM_TURBULENCEINTENSITY" else host.run_default_values[key]
                values.setdefault(key, recorded.get(key, default))
        if not isinstance(values, dict) or set(values) != set(current) or any(
                not isinstance(value, str) for value in values.values()):
            raise ValueError(f"Study setup has incomplete {group} inputs.")
    run = workspace["run"]
    if not isinstance(run["config_text"], str) or not isinstance(run["form_baseline"], dict) or any(
            not isinstance(key, str) or not isinstance(value, str) for key, value in run["form_baseline"].items()):
        raise ValueError("Study setup has an invalid solver configuration.")
    from .cfd_run_stop import STOP_DEFAULTS, stopping_from_config, RunStopOptions
    stopping = run.setdefault("stopping", stopping_from_config(run["config_text"]))
    if not isinstance(stopping, dict) or set(stopping) != STOP_DEFAULTS.keys() or any(
            not isinstance(value, str) for value in stopping.values()):
        raise ValueError("Study setup has incomplete run stopping settings.")
    effective_stopping = dict(stopping)
    if run["values"].get("TIME_DOMAIN") == "YES":
        effective_stopping["mode"] = "SU2 criteria"
    RunStopOptions.from_values(effective_stopping, run["values"])
    mesh = workspace["mesh"]
    text = mesh["airfoil_text"]
    if text is None:
        source = Path(mesh["variables"]["airfoil_file"]).expanduser()
        if not source.is_file():
            raise ValueError("This setup has no embedded airfoil and its original coordinate file is missing.")
        text = source.read_text(encoding="utf-8-sig")
        mesh["airfoil_text"] = text
    if text is not None:
        if not isinstance(text, str):
            raise ValueError("Study setup has invalid embedded airfoil coordinates.")
        parse_airfoil_text(text, chord_m=float(mesh["variables"]["chord_m"]))
        source = Path(mesh["variables"]["airfoil_file"]).expanduser()
        try:
            matches = source.is_file() and source.read_text(encoding="utf-8-sig") == text
        except (OSError, UnicodeError):
            matches = False
        if not matches:
            # Fixed, content-derived names keep imported paths inside the setup's
            # assets folder and do not overwrite an edited original airfoil.
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
            assets = setup_path.with_name(setup_path.stem + "_assets")
            assets.mkdir(parents=True, exist_ok=True)
            source = assets / f"airfoil_{digest}.dat"
            if not source.is_file() or source.read_text(encoding="utf-8") != text:
                source.write_text(text, encoding="utf-8")
            mesh["variables"]["airfoil_file"] = str(source.resolve())
    return workspace


def recover_legacy_setup(host, payload: dict, path: Path, defaults: dict) -> dict:
    """Complete an old controls-only setup from an unambiguous nearby run.

    Old saves contain no geometry or operating point. Never substitute the
    current session's Mesh/Run values or guess between different prior runs.
    """
    roots = {path.parent}
    if payload.get("output"):
        output = Path(payload["output"]).expanduser()
        roots.add(output if output.is_absolute() else path.parent / output)
    candidates = set()
    for root in roots:
        if not root.is_dir():
            continue
        candidates.add(root / "study.json")
        for prefix in ("mesh_study_*", "study_*"):
            candidates.update(root.glob(prefix + "/study.json"))
    matches = []
    for record in sorted(candidates):
        if not record.is_file() or not all((record.parent / name).is_file() for name in ("airfoil.dat", "base.cfg")):
            continue
        try:
            study = json.loads(record.read_text(encoding="utf-8-sig"))
            if study.get("mode", "full_pipeline") != payload.get("mode", "full_pipeline"):
                continue
            options = study["options"]
            if any(key in options and str(value).lower() != str(options[key]).lower()
                   and not _same_numeric_setting(value, options[key])
                   for key, value in payload["settings"].items()):
                continue
            recovered = recover_study_setup(host, study, record, defaults)
            # Equivalent runs can supply the same missing workspace. Different
            # airfoils, configurations or execution inputs remain ambiguous.
            signature = json.dumps({"mesh": study["mesh_settings"],
                "airfoil": recovered["workspace"]["mesh"]["airfoil_text"],
                "config": recovered["workspace"]["run"]["config_text"],
                "execution": {key: study.get(key) for key in
                    ("executable", "execution_mode", "mpi", "processes", "threads")}}, sort_keys=True)
            matches.append((record, recovered, signature))
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            continue
    if not matches or len({signature for _, _, signature in matches}) != 1:
        reason = "No matching prior study was found." if not matches else "Several different prior studies match."
        raise ValueError("This older setup saved only optimization controls, without the airfoil, Mesh or Run inputs. "
                         + reason + " Load study.json or report.json from the original run, then save a complete setup.")
    _, recovered, _ = matches[0]
    workspace = recovered["workspace"]
    output = payload.get("output") or recovered["output"]
    recovered.update(payload)
    recovered.update(schema_version=2, workspace=workspace, output=output)
    return recovered


def _same_numeric_setting(first, second) -> bool:
    try:
        return float(first) == float(second)
    except (ValueError, TypeError):
        return False


def restore_workspace(host, workspace: dict) -> None:
    host.dimension.set("2D")
    run = workspace["run"]
    host.run_config_text = run["config_text"]
    config_path = run["variables"]["run_config_path"]
    host._populate_run_form(parse_config(host.run_config_text), Path(config_path) if config_path else None)
    for group, keys in VARIABLE_GROUPS.items():
        for key in keys:
            getattr(host, key).set(workspace[group]["variables"][key])
    for key, value in workspace["mesh"]["values"].items():
        host.values[key].set(value)
    for key, value in run["values"].items():
        host.run_values[key].set(value)
    from .cfd_run_stop import stopping_from_config
    for key, value in run.get("stopping", stopping_from_config(run["config_text"])).items():
        host.run_stop_values[key].set(value)
    host.run_form_baseline = dict(run["form_baseline"])
    host._refresh_tabs()


def recover_study_setup(host, study: dict, path: Path, defaults: dict) -> dict:
    """Recover recorded inputs from older studies without a complete UI snapshot."""
    text = (path.parent / "base.cfg").read_text(encoding="utf-8-sig")
    config = parse_config(text)
    coordinates = parse_airfoil_text((path.parent / "airfoil.dat").read_text(encoding="utf-8-sig")).points_m
    chord = max(x for x, _ in coordinates) - min(x for x, _ in coordinates)
    airfoil_text = "Recovered study airfoil\n" + "".join(f"{x/chord:.16g} {y/chord:.16g}\n" for x, y in coordinates)
    mesh_settings = {**asdict(MeshSettings()), **study["mesh_settings"]}
    mesh_variables = {key: mesh_settings[key] for key in MESH_VARIABLES if key in mesh_settings}
    mesh_variables.update(airfoil_file=study.get("metadata", {}).get("source_airfoil", ""),
                          output_dir=str(path.parent / "meshes"), chord_m=str(chord), show_gmsh=False)
    def marker(key, fallback):
        return host._first_marker(config.get(key, "")) or fallback
    isothermal = bool(host._first_marker(config.get("MARKER_ISOTHERMAL", "")))
    wall_temperature = config["MARKER_ISOTHERMAL"].strip("() ").split(",")[1].strip() if isothermal else "300.0"
    run_variables = dict(run_config_path=study.get("metadata", {}).get("source_config", ""),
        run_mesh_path=str(path.parent / "meshes" / "level_00.su2"),
        run_su2_executable=study["executable"], run_execution_mode=study.get("execution_mode", "serial"),
        run_mpi_executable=study.get("mpi", ""), run_processes=str(study.get("processes", 2)),
        run_openmp_enabled=study.get("threads", 1) > 1, run_threads=str(study.get("threads", 1)),
        run_copy_mesh=True, run_airfoil_marker=mesh_settings["airfoil_marker"],
        run_farfield_marker=marker("MARKER_FAR", mesh_settings["farfield_marker"]),
        run_wall_thermal_type="isothermal" if isothermal else "adiabatic", run_wall_temperature=wall_temperature)
    values = {key: config.get(key, value) for key, value in host.run_default_values.items()}
    if "FREESTREAM_TURBULENCEINTENSITY" not in config:
        values["FREESTREAM_TURBULENCEINTENSITY"] = "0.05"
    if config.get("SOLVER") == "INC_RANS":
        from .cfd_models import velocity_state
        speed, alpha = velocity_state(config)
        values.update(INC_SPEED=f"{speed:.16g}", AOA=f"{alpha:.16g}")
    payload = deepcopy(defaults)
    payload.update(schema_version=2, mode=study.get("mode", "full_pipeline"), output=str(path.parent.parent),
                   notes=study.get("metadata", {}).get("experimental_notes", ""))
    payload["workspace"] = dict(dimension="2D",
        mesh=dict(variables=mesh_variables, values={key: str(mesh_settings[key]) for key in host.values},
                  airfoil_text=airfoil_text),
        run=dict(variables=run_variables, values=values, config_text=text, form_baseline=dict(values)),
        view=dict(variables=dict(view_case_directory=str(path.parent),
                                view_paraview_executable=host.view_paraview_executable.get(),
                                view_filter="All supported results")))
    options = study["options"]
    for key in payload["settings"]:
        value = options.get(key, getattr(StudyOptions(), key))
        payload["settings"][key] = value if isinstance(value, bool) else str(value)
    for key in payload["tolerances"]:
        group, quantity, part = key.split("/")
        recorded = options[group][quantity]
        value = recorded[part]
        if part == "absolute" and "figures" in recorded:
            # Retain a valid near-zero fallback for the inactive tolerance table.
            value = min(value, recorded["cap"]) if recorded.get("cap") is not None else value
            value *= recorded.get("scale", 1.0)
        payload["tolerances"][key] = str(value)
    decimal = options.get("decimal_places", {})
    payload.pop("accuracy_mode", None)
    payload["precision_modes"] = {q: "Decimal places" if q in decimal else "Tolerance values" for q in QUANTITIES}
    payload["decimal_places"].update({q: str(places) for q, places in decimal.items()})
    significant = options.get("significant_figures", {})
    if significant:
        payload["accuracy_mode"] = "Significant figures"
        payload["significant_figures"].update({q: str(figures) for q, figures in significant.items()})
        payload["significant_floors"].update({q: str(value) for q, value in options["significant_floors"].items()})
    payload["monitor_moment"] = any("cm" in point.get("quantities", []) for point in study["observations"])
    for row in payload["parameters"].values():
        row[0] = False
    for parameter in study["parameters"]:
        payload["parameters"][parameter["key"]] = [True, str(parameter["initial"]), str(parameter["lower"]),
                                                    str(parameter["upper"]), parameter["logarithmic"]]
    if payload["mode"] != "mesh_only":
        output = io.StringIO(newline="")
        fields = ["name", "alpha_deg", "mach", "re", "split", *QUANTITIES, *(q + "_tol" for q in QUANTITIES)]
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for point in study["observations"]:
            writer.writerow(dict(name=point["name"], alpha_deg=point["alpha"], mach=point["mach"],
                re=point["reynolds"], split=point["split"], **point["values"],
                **{q + "_tol": value for q, value in point.get("uncertainty", {}).items()}))
        payload["csv"] = output.getvalue()
    return payload
