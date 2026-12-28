"""Advisory planning for one SU2 process. Keep live memory out of saved cases."""
from __future__ import annotations

import ctypes
import sys

from .cfd_run import parse_config


# SU2 8.5.0, Windows, mixed prism/tetrahedron M6 meshes, JST.
# Cells, points, sampled peak working set and peak process commit in bytes.
# Tests reconcile these with validation/su2_m6/refinement/memory.csv so the
# installed workbench needs neither the qualification archive nor a solver.
M6_SAMPLES = (
    (2_552_724, 1_040_077, 7_919_005_696, 7_953_362_944),  # F, short pilot
    (7_102_527, 2_862_170, 21_376_184_320, 22_068_400_128),  # X, full solve
)
_PROFILE = {
    "SOLVER": "RANS", "KIND_TURB_MODEL": "SA",
    "TIME_DISCRE_FLOW": "EULER_IMPLICIT", "LINEAR_SOLVER": "FGMRES",
    "LINEAR_SOLVER_PREC": "ILU", "LINEAR_SOLVER_ITER": "10", "MGLEVEL": "0",
}


def memory_plan(mesh, config):
    """Scale the larger of the point and cell projections for each peak."""
    settings = parse_config(config)
    cells, nodes = mesh.get("cells"), mesh.get("nodes")
    if any(type(n) is not int or not 0 < n <= 2**63-1 for n in (cells, nodes)):
        return {"unavailable": "Mesh counts are unavailable."}
    if (any(settings.get(key) != value for key, value in _PROFILE.items())
            or settings.get("TIME_DOMAIN", "NO") != "NO"
            or settings.get("KIND_TRANS_MODEL", "NONE") != "NONE"):
        return {"unavailable": "The measured profile covers steady compressible SA RANS, "
                "implicit flow, FGMRES(10), ILU and no multigrid."}

    def project(index, counts):
        # Integer ceiling avoids rounding a required byte down.
        return max((sample[index] * count + sample[i] - 1) // sample[i]
                   for sample in M6_SAMPLES for i, count in enumerate(counts))

    def extrapolated(counts):
        return any(not M6_SAMPLES[0][i] <= count <= M6_SAMPLES[1][i] for i, count in enumerate(counts))

    # A uniform spacing change by 1/1.4 multiplies both counts by (7/5)^3
    # only if the element mix and the dimension of refinement stay fixed.
    current = cells, nodes
    finer = tuple((count * 343 + 124) // 125 for count in current)

    return {
        "basis": "SU2 8.5.0 Windows M6 F pilot and X solve",
        "working_set_bytes": project(2, current), "commit_bytes": project(3, current),
        "outside_sample_sizes": extrapolated(current),
        "different_flux": settings.get("CONV_NUM_METHOD_FLOW") != "JST",
        "uniform_refinement_example": {
            "spacing_divisor": 1.4, "cells": finer[0], "nodes": finer[1],
            "working_set_bytes": project(2, finer), "commit_bytes": project(3, finer),
            "outside_sample_sizes": extrapolated(finer),
        },
    }


class _MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
        (key, ctypes.c_uint64) for key in ("physical", "free_physical", "commit",
                                          "free_commit", "virtual", "free_virtual", "extended")]


def available_memory():
    """Current available physical bytes and process commit headroom on Windows."""
    if sys.platform == "win32":
        status = _MemoryStatus()
        status.length = ctypes.sizeof(status)
        try:
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return status.free_physical, status.free_commit
        except (AttributeError, OSError):
            pass
    return None


def memory_guidance(plan, *, show_refinement=True):
    """Render fresh headroom for the review window or existing launch prompt."""
    if "unavailable" in plan:
        return "No memory estimate. " + plan["unavailable"]
    ram, commit = plan["working_set_bytes"], plan["commit_bytes"]
    gib = 1024**3
    def size(value):
        return f"{value/gib:.2f} GiB" if value >= gib/100 else "under 0.01 GiB"

    lines = [f"Estimated SU2 peak for one process is {size(ram)} RAM and "
             f"{size(commit)} committed memory."]
    free = available_memory()
    if free is None:
        lines.append("Current memory availability is unknown.")
    else:
        lines.append(f"Available now is {free[0]/gib:.2f} GiB RAM and {free[1]/gib:.2f} GiB commit.")
        short = [name for name, need, have in zip(("RAM", "commit"), (ram, commit), free)
                 if need > have]
        if short:
            lines.append("Warning. Estimated " + " and ".join(short)
                         + " exceeds availability. Free memory or try a smaller mesh.")
    if plan["outside_sample_sizes"]:
        lines.append("Extrapolation outside the measured mesh sizes. Check a pilot first.")
    if plan["different_flux"]:
        lines.append("The measured runs used a different flow scheme (JST).")
    if show_refinement:
        finer = plan["uniform_refinement_example"]
        lines.append(f"Dividing spacing by 1.4 in all directions at the same cell mix would give "
                     f"about {finer['cells']:,} cells, {size(finer['working_set_bytes'])} RAM "
                     f"and {size(finer['commit_bytes'])} commit."
                     + (" This exceeds the sampled size range." if finer["outside_sample_sizes"]
                        and not plan["outside_sample_sizes"] else ""))
        if free and (finer["working_set_bytes"] > free[0] or finer["commit_bytes"] > free[1]):
            lines.append("This finer mesh would exceed current memory availability.")
    lines.append(plan["basis"] + ". Mesh mix, threads and outputs can change the peak. "
                 "Allow extra space for the workbench and other processes.")
    return "\n".join(lines)


def add_mesh_guidance(audit, config):
    """Save reproducible inputs and advice without querying the host."""
    mesh = audit["mesh"]
    audit["memory_plan"] = memory_plan(mesh, config)
    if parse_config(config).get("SOLVER") in {"RANS", "INC_RANS"}:
        types = mesh["cell_types"]
        if not types["prisms"] and not types["hexahedra"]:
            audit["warnings"].append("No prism or hexahedral cells found. Check wall spacing "
                                     "and layer coverage before running wall-resolved RANS.")


def review_text(audit, config):
    lines = list(audit["warnings"])
    if "memory_plan" in audit:
        lines.insert(0, memory_guidance(audit["memory_plan"]))
    return "\n".join(lines) + "\n\n" + config


def saved_memory_guidance(raw_config, mesh):
    """Use the pinned input bytes, even for older cases without a saved plan.

    Find the two short ASCII header lines without decoding a whole volume
    mesh or trusting a number edited into the accompanying JSON.
    """
    def header(key):
        start = 0
        while (pos := mesh.find(key, start)) >= 0:
            start = pos + len(key)
            line_start = mesh.rfind(b"\n", 0, pos) + 1
            if pos - line_start > 256 or mesh[line_start:pos].removeprefix(b"\xef\xbb\xbf").strip():
                continue
            value = mesh[start:start + 256].split(b"\n", 1)[0].split(b"%", 1)[0].strip()
            if value.startswith(b"="):
                fields = value[1:].split()
                if fields and fields[0].isdigit():
                    return int(fields[0])
        return None

    counts = {"cells": header(b"NELEM"), "nodes": header(b"NPOIN")}
    return memory_guidance(memory_plan(counts, raw_config.decode("utf-8-sig", errors="replace")),
                           show_refinement=False)
