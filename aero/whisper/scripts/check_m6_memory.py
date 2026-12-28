"""Screen the M6 sector estimate against host and guest memory. Never launch a solver."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import subprocess
import sys

GIB = 2**30
DATA = Path(__file__).resolve().parent.parent / "validation/m6_recovery"


def guest(proc=Path("/proc"), cgroups=Path("/sys/fs/cgroup")):
    text = (proc / "meminfo").read_text()
    sizes = {}
    for key, label in (("MemTotal", "total"), ("MemAvailable", "available")):
        value, = re.findall(r"^" + key + r":\s*(\d+)\s+kB$", text, flags=re.M)
        sizes[label] = int(value) * 1024
    group, = [s[3:] for s in (proc / "self/cgroup").read_text().splitlines() if s.startswith("0::")]
    if not group.startswith("/") or ".." in Path(group).parts:
        raise ValueError("Unsupported cgroup path.")
    here = cgroups.joinpath(*Path(group).parts[1:])
    limits = []
    while True:
        path = here / "memory.max"
        if path.is_file():
            value = path.read_text().strip()
            if value != "max":
                limit, used = int(value), int((here / "memory.current").read_text())
                if min(limit, used) < 0:
                    raise ValueError("Invalid cgroup usage.")
                limits.append(max(0, limit - used))
        elif here != cgroups or not (here / "cgroup.controllers").is_file():
            raise ValueError("Cannot verify cgroup memory limits.")
        if here == cgroups:
            break
        here = here.parent
    sizes["cgroup_available"] = min(limits, default=None)
    return sizes


def windows():
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (key, ctypes.c_ulonglong) for key in
            ("total", "available", "page", "free_page", "virtual", "free_virtual", "extended")]

    snapshot = Status()
    snapshot.length = ctypes.sizeof(snapshot)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(snapshot)):
        raise ctypes.WinError()
    return dict(total=snapshot.total, available=snapshot.available)


def live_guest(distribution):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", distribution):
        raise ValueError("Invalid WSL distribution.")
    prefix = ["wsl.exe", "--distribution", distribution, "--exec"]

    def call(*args):
        result = subprocess.run([*prefix, *args], capture_output=True, timeout=30)
        if result.returncode:
            # The standalone checkout script runs without the Windows package.
            raw = result.stdout + result.stderr
            detail = raw.decode("utf-16-le" if b"\0" in raw else "utf8", "replace")
            if "Wsl/E_ACCESSDENIED" in detail:
                raise ValueError(f"Windows denied this session access to {distribution} "
                                 "(Wsl/E_ACCESSDENIED). Check access in regular PowerShell. "
                                 "Changing WSL memory cannot grant access.")
            raise ValueError(f"WSL failed during {args[0]}. {detail.strip()[:360]}")
        return result.stdout.decode("utf8").strip()

    path = call("wslpath", "-a", "-u", str(Path(__file__).resolve()))
    if not path.startswith("/") or len(path.splitlines()) != 1 or "\0" in path:
        raise ValueError("Expected a single absolute WSL path.")
    data = json.loads(call("python3", "-I", path, "--guest"))
    if not isinstance(data, dict):
        raise ValueError("Invalid guest snapshot.")
    return data


PROFILE_SHA256 = "e8179b2db4ac41a43c6528cf85d25bd268f1f2c9755c898818295b92220fc1b5"
MODELS = {
    "wall_resolved": ("wall-sectors.json", "c3be60908bb1e22a9c4fcd50a58dd3f0719a3fa299c9b88112bb04e4d9ca9931"),
    "wall_function": ("wall-function-sectors.json", "246ad3354c76a118ca7ce0aac72c3ddbb4ce7f66304d85eee63e1b2ffe959641"),
}


def profile(path, *, pin=None):
    """Check the returned summary. Its Linux receipt requires a separate native replay."""
    if path.is_symlink() or path.stat().st_size > 65536:
        raise ValueError("Invalid box summary.")
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if pin is not None and digest != pin:
        raise ValueError("The recorded box summary changed.")
    report = json.loads(raw)
    pins = json.loads((DATA / "level5-stages.json").read_bytes())
    profiler = Path(__file__).with_name("profile_m6_memory.py")
    if (any(report[k] != pins[k] for k in ("runtime_sha256", "source_sha256"))
            or report["profiler_sha256"] != sha256(profiler.read_bytes()).hexdigest()
            or report["wing_flow_started"] is not False
            or not re.fullmatch("[a-f0-9]{64}", report["receipt_sha256"])):
        raise ValueError("Unexpected memory study identity.")
    rows = report["samples"]
    if [r["cells"] for r in rows] != [38400, 129600, 307200]:
        raise ValueError("Incomplete box study.")
    for row in rows:
        check = row["checks"]
        if (row["iterations"] != 3 or row["equations"] != sorted(("Ux", "Uy", "Uz", "h", "p", "k", "omega"))
                or check["cells"] != row["cells"] or check["complete"] is not True
                or check["mesh_ok"] is not True or not 0 <= check["maximum_nonorthogonality_deg"] < 65
                or not math.isclose(check["measure_m3"], 600, rel_tol=1e-6)
                or not math.isclose(check["minimum_cell_measure_m3"], 600 / row["cells"], rel_tol=1e-6)
                or set(row["mesh"]) != {"boundary", "points", "faces", "owner", "neighbour"}
                or not all(re.fullmatch("[a-f0-9]{64}", h)
                           for h in (*row["mesh"].values(), row["solver_log_sha256"]))
                or any(type(row[k]) is not int or row[k] <= 0
                       for k in ("solver_peak_kib", "build_peak_kib", "check_peak_kib"))):
            raise ValueError("Incomplete mesh or solver record.")
    measured = [(b["solver_peak_kib"] - a["solver_peak_kib"]) * 1024 / (b["cells"] - a["cells"])
                for a, b in zip(rows, rows[1:])]
    if min(measured) <= 0 or measured != report["incremental_bytes_per_cell"]:
        raise ValueError("No positive, reproducible solver growth trend.")
    per_cell = math.ceil(max(measured))
    fixed = max(0, *(1024 * row[k] - per_cell * row["cells"] for row in rows
                     for k in ("solver_peak_kib", "build_peak_kib", "check_peak_kib")))
    return dict(report_sha256=digest, incremental_bytes_per_cell=measured,
                bytes_per_cell=per_cell, fixed_bytes=fixed, largest_box_cells=rows[-1]["cells"])


def with_leading_edge(model):
    """Replace the band's footprint once. The exterior still uses the joined-case proxy."""
    raw = (DATA / "leading-edge.json").read_bytes()
    if sha256(raw).hexdigest() != "f8c8aee49a9e002d495c9bc7dcf4d1d43e30aa653d35a26808aa152e3d40000c":
        raise ValueError("Leading-edge evidence changed.")
    report = json.loads(raw)
    if (model["wall_treatment"] != "wall_function" or report["wall_treatment"] != model["wall_treatment"]
            or model["step_sha256"] != report["step_sha256"]):
        raise ValueError("Incompatible band and sector model.")
    band = report["cases"]["leading_edge"]
    src = model["memory"]
    remainder = src["measured_area"] - band["wall_area_m2"]
    if not 0 < remainder < src["measured_area"]:
        raise ValueError("Band lies outside the projected area budget.")
    count = math.ceil(remainder / src["smallest_sector_m2"])
    total = src["equivalent_sectors"]
    cap, = {row["outer_faces"] for row in model["cases"].values()}
    per_cap, rem = divmod(src["exterior_cells"], cap * total)
    stack, extra_stack = divmod(src["cells_stack_with_cap"], total)
    ten, extra_ten = divmod(src["cells_first_ten"], total)
    if rem or extra_stack or extra_ten:
        raise ValueError("Inconsistent sector or exterior estimate.")
    budget = dict(src, equivalent_sectors=count, cells_first_ten=count * ten + 10 * band["ten_row_columns"],
                  cells_stack_with_cap=count * stack + band["hexes"],
                  exterior_cells=(count * cap + band["outer_faces"]) * per_cap)
    budget["cells_total"] = budget["cells_stack_with_cap"] + budget["exterior_cells"]
    return dict(model, memory=budget)


# Pin the generated exports independently of the earlier sector estimates.
SKINS = {
    "main_skin": "63e3fa735b45ec94c944463baa1f0e55dc300289014b6b7e8a3a5489a0ada668",
    "both_wings": "96451401e76221b2034262c19b9de1d040fb081bc772263ad5ca133c97e28e26",
}


def with_skin(model, skin):
    """Use the measured stack, reserving sector-equivalent cells for uncovered area."""
    raw = (DATA / (skin.replace("_", "-") + ".json")).read_bytes()
    if sha256(raw).hexdigest() != SKINS[skin]:
        raise ValueError("Skin evidence changed.")
    report = json.loads(raw)
    paired = skin == "both_wings"
    if (report["mirrored"] is not paired or model["wall_treatment"] != "wall_function"
            or report["wall_treatment"] != model["wall_treatment"]
            or report["step_sha256"] != model["step_sha256"] or report["full_wing_admitted"] is not False):
        raise ValueError("Incompatible skin and sector models.")
    actual = report["cases"][skin]
    base = model["memory"]
    area = base["measured_area"] * (2 if paired else 1)
    remaining = area - actual["wall_area_m2"]
    if not 0 < remaining < area:
        raise ValueError("Invalid remaining area.")
    count = math.ceil(remaining / base["smallest_sector_m2"])
    stack, cap = next(iter(model["cases"].values())), actual["outer_faces"]
    per_cap, remainder = divmod(base["exterior_cells"], base["equivalent_sectors"] * stack["outer_faces"])
    if remainder or stack["hexes"]*base["equivalent_sectors"] != base["cells_stack_with_cap"]:
        raise ValueError("Inconsistent reference sector cost.")
    reserve = count * stack["hexes"]
    exterior = (cap + count * stack["outer_faces"]) * per_cap
    budget = dict(base, measured_area=area, equivalent_sectors=count,
                  cells_first_ten=(actual["ten_row_columns"] + count*stack["ten_row_columns"])*10,
                  cells_stack_with_cap=actual["hexes"] + reserve, exterior_cells=exterior,
                  cells_total=actual["hexes"] + reserve + exterior)
    parts = dict(layout=skin, built_cells=actual["hexes"], remaining_area_m2=remaining,
                 remaining_sector_equivalents=count, estimated_closure_cells=reserve,
                 estimated_exterior_cells=exterior, exterior_cells_per_cap=per_cap)
    return dict(model, memory=budget, skin_estimate=parts)


def screen(model, host, linux, *, additional=None):
    for row in (host, linux):
        if (any(type(row[key]) is not int for key in ("total", "available"))
                or not 0 <= row["available"] <= row["total"] or row["total"] == 0):
            raise ValueError("Invalid memory snapshot.")
    budget = model["memory"]
    cells = budget["cells_total"]
    arrays = budget["budget_bytes_per_cell"]
    first_ten = budget["cells_first_ten"]
    stack = budget["cells_stack_with_cap"]
    exterior = budget["exterior_cells"]
    if (any(type(n) is not int or n <= 0 for n in (cells, arrays, first_ten, stack, exterior))
            or cells != stack + exterior or first_ten > stack
            or budget["host_reserve_gib"] != 8):
        raise ValueError("Inconsistent sector budget.")
    limits = {"windows_free_less_reserve": max(0, min(64 * GIB, host["available"]) - 8 * GIB),
              "linux_available": linux["available"]}
    cap = linux["cgroup_available"]
    if cap is not None:
        if type(cap) is not int or cap < 0:
            raise ValueError("Invalid cgroup allowance.")
        limits["cgroup_available"] = cap
    profiles = [profile(DATA / "box-memory-native.json", pin=PROFILE_SHA256)]
    if additional is not None:
        profiles.append(profile(additional))
    # Additional measurements may tighten the estimate but never replace the pinned floor.
    per_cell = max(arrays, *(p["bytes_per_cell"] for p in profiles))
    fixed = max(p["fixed_bytes"] for p in profiles)
    available = min(limits.values())
    required = cells * per_cell + fixed
    cell_budget = max(0, available - fixed) // per_cell
    host_bytes = limits["windows_free_less_reserve"]
    return dict(scope="Serial box extrapolation. No swap, mesh admission or flow authorization.",
                box_profiles=profiles, limiting_factor=min(limits, key=limits.get), limiting_bytes=available,
                model_bytes_per_cell=per_cell, fixed_bytes=fixed, host_after_reserve_gib=host_bytes / GIB,
                host_alone_blocks=required > host_bytes,
                guest_total_too_small=required > linux["total"],
                guest_available_too_small=required > linux["available"],
                cgroup_blocks=None if cap is None else required > cap,
                guest_required_gib=required / GIB, guest_available_gib=linux["available"] / GIB,
                guest_only_max_cells=max(0, linux["available"] - fixed) // per_cell,
                available_cell_budget=cell_budget, required_cells=cells,
                max_bytes_per_cell=max(0, available - fixed) // cells,
                stress_25pct_more_cells_gib=(math.ceil(cells * 1.25) * per_cell + fixed) / GIB,
                scale_vs_largest_box=cells / profiles[0]["largest_box_cells"],
                first_ten_cells=first_ten, first_ten_gib=(first_ten * per_cell + fixed) / GIB,
                first_ten_over_budget_cells=max(0, first_ten - cell_budget),
                remaining_after_first_ten_cells=max(0, cell_budget - first_ten),
                shortfall_gib=max(0, required - available) / GIB,
                fits_snapshot=available >= required, flow_authorized=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--box-report", type=Path, help="Apply the separate three-box sensitivity estimate")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--wall-function", action="store_true", help="Screen the separate modeled-wall layout")
    group.add_argument("--leading-edge", action="store_true", help="Replace the modeled nose with the fitted band")
    group.add_argument("--main-skin", dest="skin", action="store_const", const="main_skin")
    group.add_argument("--both-wings", dest="skin", action="store_const", const="both_wings")
    parser.add_argument("--guest", action="store_true", help="Read only the Linux snapshot")
    parser.add_argument("--recorded", action="store_true", help="Replay the two retained snapshots offline")
    parser.add_argument("--distribution", default="Ubuntu-24.04")
    args = parser.parse_args(argv)
    if args.guest:
        if args.recorded or args.box_report or args.wall_function or args.leading_edge or args.skin:
            parser.error("The guest snapshot cannot use a replay or box report.")
        if sys.platform != "linux":
            parser.error("Use --guest inside Linux.")
        print(json.dumps(guest()))
        return 0
    treatment = "wall_function" if args.wall_function or args.leading_edge or args.skin else "wall_resolved"
    filename, pin = MODELS[treatment]
    raw = (DATA / filename).read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError("The selected sector evidence changed.")
    model = json.loads(raw)
    if args.leading_edge:
        model = with_leading_edge(model)
    if args.skin:
        model = with_skin(model, args.skin)
    if args.recorded:
        data = json.loads((DATA / "box-memory-host.json").read_bytes())
        host, linux = data["windows"], data["ubuntu"]
    elif sys.platform == "win32":
        linux = live_guest(args.distribution)
        host = windows()
    else:
        parser.error("Run from Windows with WSL, or pass --recorded for offline replay.")
    result = screen(model, host, linux, additional=args.box_report)
    report = dict(windows=host, ubuntu=linux, wall_treatment=treatment, leading_edge_band=args.leading_edge,
                  snapshot="recorded" if args.recorded else "live", screen=result)
    if args.skin:
        report["skin_estimate"] = model["skin_estimate"]
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if result["fits_snapshot"] else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyError, ValueError, TypeError, OverflowError, OSError, subprocess.SubprocessError) as exc:
        print(f"Capacity unknown. No mesh or solver started. {exc}", file=sys.stderr)
        sys.exit(2)
