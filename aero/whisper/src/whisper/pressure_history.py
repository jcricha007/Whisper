"""Independent force and moment data for canonical single-wall SU2 runs."""
import csv
import io
import json
import math

from .adapters.su2 import read_su2_config
from .captured_project_setup import _read
from .pressure_exchange import digest, native_pressure_scale


def _reference_force(cfg, raw_force, reference, packet):
    """Convert SU2's pressure-normalized force only with an independent dynamic-pressure check."""
    mode = cfg.get("REF_DIMENSIONALIZATION")
    if mode == "DIMENSIONAL":
        if packet is not None and any(k in packet for k in ("native_dimensionalization", "native_pressure_scale_pa")):
            raise ValueError("Dimensional history conflicts with the packet pressure scale.")
        return raw_force
    if mode != "FREESTREAM_PRESS_EQ_ONE" or not packet or packet.get("native_dimensionalization") != mode:
        raise ValueError("Unsupported or unbound force reference.")
    scale = native_pressure_scale(cfg, reference)
    if packet.get("native_pressure_scale_pa") != scale:
        raise ValueError("History and packet pressure scales differ.")
    gamma, mach, area = (float(cfg.get(k, "nan")) for k in ("GAMMA_VALUE", "MACH_NUMBER", "REF_AREA"))
    if not (math.isfinite(gamma) and gamma > 1 and math.isfinite(mach) and mach > 0
            and math.isfinite(area) and area > 0):
        raise ValueError("Invalid gas, Mach number or reference area.")
    # For p_inf = 1 the stationary ideal-gas reference q_inf * A has no Pa factor yet.
    expected = .5 * gamma * mach * mach * area
    if not math.isclose(raw_force, expected, rel_tol=1e-8) or not math.isfinite(raw_force * scale):
        raise ValueError("RefForce differs from the normalized freestream reference.")
    return raw_force * scale


def _totals(cfg, raw, marker, reference, *, packet=None):
    required = {"SOLVER": "EULER", "SYSTEM_MEASUREMENTS": "SI",
                "TIME_DOMAIN": "NO",
                "RESTART_SOL": "NO", "CONV_FILENAME": "history", "HISTORY_WRT_FREQ_INNER": "1"}
    if (any(cfg.get(k) != v for k, v in required.items())
            or any(cfg.get(key, "NO") != "NO" for key in ("AXISYMMETRIC", "ROTATING_FRAME"))
            or cfg.get("GRID_MOVEMENT", "NONE") != "NONE"):
        raise ValueError("Expected stationary SI Euler with continuous steady output.")
    for key in ("MARKER_MONITORING", "MARKER_EULER"):
        if cfg[key].strip().removeprefix("(").removesuffix(")").strip() != marker:
            raise ValueError("Exactly one monitored Euler wall matching the packet is required.")
    length = float(cfg["REF_LENGTH"])
    if (not math.isfinite(length) or length <= 0 or float(cfg["FREESTREAM_PRESSURE"]) != reference):
        raise ValueError("Use a positive reference length and the same freestream reference pressure.")
    origin = [float(cfg["REF_ORIGIN_MOMENT_" + axis]) for axis in "XYZ"]
    # SU2 pads both sides of its quoted, comma-free column names.
    names, _, body = raw.decode("utf-8-sig").partition("\n")
    names = ",".join(part.strip() for part in names.split(","))
    reader = csv.reader(io.StringIO(names + "\n" + body), skipinitialspace=True, strict=True)
    header = [name.strip() for name in next(reader, [])]
    columns = ["Inner_Iter", "Outer_Iter", "Time_Iter", "RefForce", "CFx", "CFy", "CFz", "CMx", "CMy", "CMz"]
    if any(header.count(key) != 1 for key in columns):
        raise ValueError("Missing or duplicate SU2 history columns.")
    indices = [header.index(key) for key in columns]
    last = None
    for index, row in enumerate(reader):
        if len(row) != len(header):
            raise ValueError("Incomplete SU2 history.")
        data = [float(row[i]) for i in indices]
        if (not all(math.isfinite(v) for v in data) or data[:3] != [index, 0, 0]
                or data[3] <= 0 or (last and data[3] != last[3])):
            raise ValueError("Expected a continuous steady history and constant positive RefForce.")
        last = data
    if last is None:
        raise ValueError("Empty SU2 history.")
    ref = _reference_force(cfg, last[3], reference, packet)
    return dict(solver_pressure_force_n=[ref * c for c in last[4:7]],
                solver_pressure_moment_nm=[ref * length * c for c in last[7:]],
                solver_origin_m=origin), dict(inner_iteration=int(last[0]), reference_force_n=ref,
                                              reference_length_m=length, native_ref_force=last[3],
                                              dimensionalization=cfg["REF_DIMENSIONALIZATION"])


def solver_totals(directory, packet):
    source = directory / "source"
    run = _read(source / "execution.json", 2 * 1024**2)
    if digest(run) != packet.get("source_execution_sha256"):
        raise ValueError("Expected the original pinned canonical execution.")
    artifacts = {entry["path"]: entry["sha256"] for entry in json.loads(run)["output_artifacts"]}
    config = source / "inputs/case.cfg"
    cfg = read_su2_config(config)
    history = _read(source / "native_case/history.csv", 8 * 1024**2)
    if (digest(history) != artifacts["native_case/history.csv"]
            or digest(_read(config, 2 * 1024**2)) != artifacts["inputs/case.cfg"]):
        raise ValueError("Solver totals changed during replay.")
    try:
        totals, evidence = _totals(cfg, history, packet["marker"], packet["reference_pressure_pa"],
                                   packet=packet)
    except csv.Error as exc:
        raise ValueError("Malformed SU2 history.") from exc
    evidence.update(history_sha256=digest(history), config_sha256=artifacts["inputs/case.cfg"],
                    execution_sha256=digest(run), mesh_sha256=artifacts["inputs/mesh.su2"])
    return totals, evidence
