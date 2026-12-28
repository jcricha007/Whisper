"""Systematic half-wing grids with common size fields and nested outer shells."""
from functools import partial

import numpy as np

from whisper.service import write_json
from .capture import digest
from .m6_mixed import edge_sizing, extrude_core, read_grid, shell_geometry, validate_grid, write_grid
from .m6_surface import prism_stacks

# Scale the whole field, including the graded transition outside each target.
ZONES = ("outer", "recovery", "trailing", "wake", "mid", "cap", "shock", "ports")
# Field scale, curvature points, layers, nominal first edge (microns), shells per doubling.
LEVELS = {
    "cad-series-c": (2.35, 11, 13, 1.10, 4),
    "cad-series-m": (1.58, 16, 17, .80, 6),
    "cad-series-f": (1.08, 23, 23, .60, 9),
    "cad-series-x": (.75, 33, 31, .425, 13),
}
EXTENSIONS = {"cad-series-f2": 2, "cad-series-f4": 3}
INBOARD = "cad-series-inboard"
CORES = {
    INBOARD: "ffd7f71f78834673d0d295ed34fc3a216697b80811a76241c7e6a223e3620078",
    "cad-series-x": "f55d59ee9231031e45bb54b70a9452ffc91cd326acb6bc830e1f79e610fcb459",
    "cad-series-c": "9b6c42d7c130ae461ba70b1f8272163d0d07016bd9b02e5ae8a4fc50ca626ca5",
    "cad-series-m": "7017f70f47188a8ffaa9ae7597367d3128321a2649035c47ffcf24915bd8859e",
    "cad-series-f": "e537af20fd8d54863aca2b603a479bef4f4ba48358e60f011c11e33e63a9cee3",
}
COUNTS = {name: row[-1] for name, row in LEVELS.items()}
COUNTS[INBOARD] = COUNTS["cad-series-f"]
COUNTS["cad-series-fixed"] = COUNTS["cad-series-f"]
COUNTS["cad-series-interior"] = COUNTS["cad-series-f"]
COUNTS["cad-series-interior2"] = COUNTS["cad-series-f"]
COUNTS["cad-series-tip"] = COUNTS["cad-series-f"]
COUNTS["cad-series-tip-core"] = COUNTS["cad-series-f"]
COUNTS["cad-series-tip-core2"] = COUNTS["cad-series-f"]
COUNTS["cad-series-tip-normal"] = COUNTS["cad-series-f"]
COUNTS.update({name: n*LEVELS["cad-series-f"][-1] for name, n in EXTENSIONS.items()})


def heights(count, first_um):
    """Solve for geometric growth at a fixed target thickness before local clipping."""
    first = first_um*1.e-6
    lo, hi = 1., 3.
    for _ in range(55):
        growth = (lo+hi)*.5
        h = np.cumsum(first * growth**np.arange(count))
        if h[-1] < .00284:
            lo = growth
        else:
            hi = growth
    if abs(h[-1]-.00284) > 1.e-12:
        raise ValueError("Unachievable layer height")
    return h


def generate_core(inputs, root, name):
    from whisper.workbench.cfd_mesh3d import Mesh3dSettings, _generate_step_mesh
    from .wing_case import STEP_SHA256
    source = inputs/"AileM6_with_sharp_TE.stp"
    if digest(source) != STEP_SHA256:
        raise ValueError("Unexpected M6 STEP geometry")
    scale, curvature, *_ = LEVELS["cad-series-f" if name == INBOARD else name]
    zones = (*ZONES, "inboard") if name == INBOARD else ZONES
    settings = Mesh3dSettings(wall_marker="WING", farfield_marker="FARFIELD", body_size_mm=20*scale,
        minimum_size_mm=1.1*scale, farfield_size_mm=600*scale, refinement_distance_mm=1200,
        curvature_points=curvature, distance_sampling=120, max_nodes=800000, max_cells=4000000)
    result = _generate_step_mesh(source, root, settings, job_id="m6-half", emit=print,
        read_config_files=False, half_wing=True,
        half_wing_sizing=partial(edge_sizing, zones=zones, scale=scale))
    if result["status"] != "completed" or result["gmsh_version"] != "4.15.2":
        raise ValueError("Expected a complete Gmsh 4.15.2 half-wing mesh")
    return root/"mesh.su2"


def assemble(core, root, name):
    level = "cad-series-f" if name in EXTENSIONS else name
    if digest(core) != CORES[level]:
        raise ValueError("Unexpected systematic mesh core")
    scale, curvature, count, first, shells = LEVELS["cad-series-f" if level == INBOARD else level]
    h = heights(count, first)
    x, cells, marks, info = extrude_core(core, h, .55, True)
    wing = marks["WING"][5]
    stacks = prism_stacks(x, wing, cells[13])
    depth = COUNTS[name]
    xyz, prisms, sides, far = shell_geometry(x, marks["FARFIELD"][5], depth, per_doubling=shells)
    cells[13] = np.vstack([cells[13], prisms])
    marks["SYMMETRY"][9] = np.vstack([marks["SYMMETRY"][9], sides])
    marks["FARFIELD"][5] = far
    info.update(validate_grid(xyz, cells, marks))
    if name == INBOARD:
        info.update(control="cad-series-f", added_zone="inboard")
    target = root/"mesh.su2"
    write_grid(target, xyz, cells, marks)
    info.update(variant=name, scale=scale, curvature=curvature, core_sha256=digest(core),
                wing_nodes=len(np.unique(wing)), farfield_nodes=len(np.unique(far)), stacks=stacks,
                growth=h[1]/h[0]-1, layers=count, shells=depth, sha256=digest(target),
                minimum_m=xyz.min(axis=0).tolist(), maximum_m=xyz.max(axis=0).tolist())
    write_json(root/"series.json", info)
    return target


def check_extensions(paths):
    """Check both shell extensions against actual interior arrays after SU2 export."""
    from .su2_m6 import VARIANTS
    names = ("cad-series-f", *EXTENSIONS)
    previous = None
    facts = []
    for name, path in zip(names, paths, strict=True):
        sha = digest(path)
        if sha != VARIANTS[name][0]:
            raise ValueError("Expected ordered, pinned series meshes")
        x, cells, marks = read_grid(path)
        far = marks["FARFIELD"][5]
        if previous is not None:
            old, blocks, faces = previous
            old_far = faces["FARFIELD"][5]
            shared = len(blocks[13])
            added = cells[13][shared:]
            center = [.5733, 0., 0.]
            if (not np.array_equal(x[:len(old)], old)
                    or not np.array_equal(cells[10], blocks[10])
                    or not np.array_equal(cells[13][:shared], blocks[13])
                    or not np.array_equal(marks["WING"][5], faces["WING"][5])
                    or not np.array_equal(marks["SYMMETRY"][5], faces["SYMMETRY"][5])
                    or not np.array_equal(marks["SYMMETRY"][9][:len(faces["SYMMETRY"][9])],
                                          faces["SYMMETRY"][9])
                    or len(added) != LEVELS["cad-series-f"][-1]*len(old_far)
                    or not np.array_equal(added[:len(old_far), :3], old_far)
                    or not np.array_equal(added[-len(far):, 3:], far)
                    or not np.allclose(x[far], center+2*(old[old_far]-center), rtol=0, atol=1e-12)):
                raise ValueError("Changed interior or inconsistent domain expansion")
            facts.append(dict(variant=name, mesh_sha256=sha, shared_nodes=len(old),
                              shared_cells=sum(map(len, blocks.values())), added_prisms=len(added),
                              common_wing_faces=len(marks["WING"][5]), extent_ratio=2))
        previous = x, cells, marks
    return facts


def tap_changes(reports):
    """Locate the controlling point on each branch, preserving all measured support."""
    from .m6_decision import MAX_CP_CHANGE, _tap_delta
    names = [r["variant"] for r in reports]
    if names == list(LEVELS):
        pairs = [(0, 1), (1, 2), (2, 3)]
    elif names == ["cad-series-c", "cad-series-m", "cad-series-f", *EXTENSIONS]:
        pairs = [(0, 1), (1, 2), (2, 3), (2, 4)]
    else:
        raise ValueError("Unexpected order of systematic cases")
    for a, b in pairs:
        left, right = reports[a], reports[b]
        _tap_delta(left, right)
        if len(left["sections"]) != 14:
            raise ValueError("Incomplete branch inventory")
        for s, t in zip(left["sections"], right["sections"], strict=True):
            p, q = np.asarray(s["taps"]), np.asarray(t["taps"])
            change = q[:, 2] - p[:, 2]
            index = np.argmax(abs(change))
            yield dict(reference=names[a], variant=names[b], eta=s["eta"], side=s["side"],
                       samples=len(change), rms_change=np.sqrt(np.mean(change**2)),
                       peak_abs_change=abs(change[index]), x_over_c=p[index, 0],
                       measured=p[index, 1], reference_cp=p[index, 2], candidate_cp=q[index, 2],
                       above_limit=int(np.sum(abs(change) > MAX_CP_CHANGE)))
