"""Pinned SU2 tutorial pilot. Never promote a pilot to physical qualification."""
from dataclasses import asdict
from pathlib import Path

from whisper.demo import WHISPER_HISTORY_OVERRIDE
from whisper.execution import run_process
from whisper.models import ExecutionStatus
from whisper.service import write_json
from .capture import digest, fresh, seal, verify
from .catalog import catalog

CFG = "turb_ONERAM6.cfg"
MESH = "mesh_ONERAM6_turb_hexa_43008.su2"
TAPS = "case_2308.dat"
KIND = "su2-m6-tutorial-v1"
STUDY = "su2-m6-mesh-study-v1"
EXTENDED = "su2-m6-extended-v1"
EXTENDED_START = 4500
EXTENDED_LIMIT = 6000
MATCHED = "su2-m6-matched-v1"
MASS = "su2-m6-mass-v1"
JST_HALF = "su2-m6-jst-half-fourth-v1"
RECIPES = {"negative": "su2-m6-sa-neg-v1", "tmr": "su2-m6-tmr-sa-neg-v1"}
ROOT_CHORD = .810491484086
MATCHED_START = 1200
MATCHED_LIMIT = 1800
# Reviewed mesh bytes, wing nodes, faces and face width (or triangle/quad counts). A changed mesh needs
# a new independent review before it can count as one of these comparisons.
VARIANTS = {
    "cad-series-c": ("e244bafeb39a3a9cca4a0416ffcad09f364387638dc4ad909d7a25d68eded600", (8832, 17604, 3)),
    "cad-series-m": ("64316b1085d64bb0efad15e1248244a4d5aa0b56aa39a2654fcad681082851e1", (18606, 37128, 3)),
    "cad-series-f": ("d763b6ec050bf2596895ff710cf5c713f509df1c4d6a8048a4ede8f0d67b9700", (38663, 77208, 3)),
    "cad-series-inboard": ("f29a79d3656a6cd8f81283f44bad8fce51281d7925fc63e30acea49bdd3e1a5e", (40930, 81742, 3)),
    "cad-series-fixed": ("8a9cf1df9826aa1731651bf96aaa8a7d1b622b873d044796ed54131e197b0541", (39860, 79602, 3)),
    "cad-series-interior": ("3cd9b5a1debc8b0414960c541e649896054e547215c7483a1040d2cb92e64450", (39860, 79602, 3)),
    "cad-series-interior2": ("c27eda95a2375d67767712b8852622068d9a5f25f78a4458d0b63e8157453db9", (39860, 79602, 3)),
    "cad-series-tip": ("49004e97f95c702e71e755f0d48ea97f3a16c3bf7ae39d9f91964e78ef186d76", (43434, 86750, 3)),
    "cad-series-tip-core": ("7be85125df440a0253887b91523df90954a5cdea978f11765d986d39f88f6e94", (43434, 86750, 3)),
    "cad-series-tip-core2": ("7cf3dec7e6f73caf00b3701839a2ea36278a1eb2eb94c4b6efbc13091ac83318", (43434, 86750, 3)),
    "cad-series-tip-normal": ("f3b9ffcc816e70237ad00b99273dab73504a959230ca4648b26e6b106057fb3b", (43434, 86750, 3)),
    "cad-series-x": ("104f08fc96e80e03a4e10bec8feef7b6a0ebcb655c4c4b86f250d8b97117a05c", (79102, 158040, 3)),
    "cad-series-f2": ("0aa3e00522ba6fbd0e4cd25884ae13877b053df9990a561dcc014d7e716a95d1", (38663, 77208, 3)),
    "cad-series-f4": ("d7528666b7bf5e469caedb2edfe56e470b8394c463a52727856b51837d510d07", (38663, 77208, 3)),
    "cad-nested": ("b2a1b0559259b47516006029155a2ec422c80c0c1202d4af914c4db6cdfd1b21", (31284, 62448, 3)),
    "cad-coupled": ("7bbd24d4160c832717bedf9676233cdd61edc0c8cfb300321c373899427d2d26", (31284, 62448, 3)),
    "cad-volume": ("76729274b48306ddd66801779c23e4e769b8b46b07e9d43cb179127f92904054", (31284, 62448, 3)),
    "cad-normal": ("c51510727119a42b4462ac0017063f58768c3a38921ed382af562d61b714b4d3", (31284, 62448, 3)),
    "cad-outer-cap-shock-ports-tight": ("8ed5557f9dff3640525f5b633bfe17f710d2059a4cb094e19ccf969560a7518b", (34500, 68880, 3)),
    "cad-closure": ("4d3d9a995084bd1fec5ad175123d4daa2f42251fd5a4693ea00ae01e8b82160e", (31336, 62546, 3)),
    "cad-outer-recovery-trailing-wake-mid": ("6f289022346657b6306ead3dfd8781dee23f2854c5161c4d9fb49a1260d92bb5", (36131, 72136, 3)),
    "cad-outer-cap-shock-ports": ("e3b0e40e6425dd70c43d24c03a21a100b6c9bc33017cc75cd9c0356725b7f273", (31284, 62448, 3)),
    "cad-outer-cap": ("d0c569c753527c259f2101d0bff674b020ba2fa899b189845111bd8f7e52d89f", (27633, 55146, 3)),
    "cad-outer-recovery-trailing-wake": ("c27898d550b439c4560ef75bf5785ba823dac7caca6e14e9fe7842c6c73e21e3", (31336, 62546, 3)),
    "cad-outer": ("ed06fcd69ebc19cdce2452a2993664c7b7c16a612bdeb89903d615aa21757450", (22785, 45450, 3)),
    "cad-trailing": ("fcc65459622b1690e9ca52507b0481f4cbc3ce7243cf507bc987e31abd36228d", (22559, 44992, 3)),
    "cad-aft": ("c0b66ee759488d25ff9efdb18edbc4007e0aba4fc70e1546833b03b8a126c65e", (25231, 50314, 3)),
    "cad-wake": ("72fee34e0a0abb0fd9f633ad45e6bf4cdf6dfaed6a67041f350b5e8c567bf848", (19780, 39440, 3)),
    "cad-edges": ("c63ee9022b40a00d9bf479e42fbb6bc64f7bba547e8c2b4e475c2d3f6a74af15", (19780, 39440, 3)),
    "cad-far2": ("ec55b872b8e1382327700fd13db019edd24b165edbb715c6c7c2ce099822eab5", (10671, 21246, 3)),
    "cad-far4": ("70323383b67e83e67789f2183e2bda857466fa79b067e8b7e76fd4c9c6f26b2f", (10671, 21246, 3)),
    "cad-fine": ("365a04d822afab61c60c32141bd098209f59f6073c12d84cf8865f37242c93c4", (17294, 34470, 3)),
    "cad-tip": ("ff4accf05c40a598a1ab6ab55c964819e5871abc257ffa181b2f36b110ebf99f", (12512, 24928, 3)),
    "cad-refined": ("c64cdf470eaba9b7235518ee69026f185bcf974c508ddd7adccae5fc11329886", (10671, 21246, 3)),
    "cad-core": ("e110af6e76503a23ff9c56880de150d14e0f0261b336b23dbc1d6ab7b169cb9d", (5956, 11833, 3)),
    "cad-deep": ("922500b63002cbb2e3e6089f36ce2552c24cfb78571860b0f816bf5e09f838eb", (5956, 11833, 3)),
    "clean": ("f7f4a8c6fbea474a443dbf176b50b5680d1e9b2cfd4ddc855097e98720faa2a0", (4500, 4400, (2, 4398))),
    "cad-layer": ("fe967953767e30308ec2d7361ab2f7c66b91d264e8b0eda408c0b202ae8468aa", (5956, 11833, 3)),
    "refined": ("9248c4345dfa54948d31093e1f96f178aff11851a8a669fcd0e59062659e3c4d", (3961, 3872, 4)),
    "nose": ("e028404b54b4a40bf56bac54032289c1fc6156766e4196dae29631dd6a14389f", (4501, 4400, 4)),
    "wall": ("2c644252e6b1e71157fb860fed4c47cc82aa10136144fa3c1800fb16e36ebd12", (4501, 4400, 4)),
    "wall-medium": ("f54cce344c1fde76f106c0f08dbc8e70eda8d111df24783cf3b2343d094a5838", (4501, 4400, 4)),
    "wall-wake": ("9708b5db82e2a1441d0ead92c9e04f54b743f8baa13dea08c72492cbf7d35016", (4501, 4400, 4)),
    "nose-wake": ("316f9f0f04b9e51097bb0b1a0f61d625629883c48253df998e0f07873907237f", (4501, 4400, 4)),
    "step": ("0d0b018aece1bd55afc3720e7e53d13e188d91943dc1d304c935e07cb878a748", (17087, 34050, 3)),
    "step-fine": ("d29a203d0487d59e5c01a4691b0f88efc56337fb21e2291df7b1c60a077b6077", (43986, 87770, 3)),
}
PINS = {
    CFG: "c7143ab3a1efc3eb12eb162052e337abda0764960e333bb13f5024828229010a",
    MESH: "08631f6bfd443fcbd3d9432f9dc3824c43cae3076bb477f6073c71e3e991bc1b",
    TAPS: catalog("tmr-onera-m6-2308")["assets"][0]["sha256"],
}


def check_inputs(root, *, mesh_hash=None):
    for name, expected in PINS.items():
        if name == MESH and mesh_hash is not None:
            expected = mesh_hash
        if digest(root / name) != expected:
            raise ValueError(f"Unexpected benchmark input: {name}")


def build(inputs, output, variant):
    """Rebuild a pinned refinement or mesh the independent TMR STEP solid."""
    if variant not in VARIANTS:
        raise ValueError("Unknown M6 mesh variant")
    check_inputs(inputs)
    root = fresh(output)
    target = root / "mesh.su2"
    if variant in ("cad-series-interior", "cad-series-interior2", "cad-series-tip-core", "cad-series-tip-core2"):
        from .m6_interior import CONTROL, VARIANT, FINER, TIP, TIP_CORE, TIP_FINER, interior_grid
        parents = {VARIANT: CONTROL, FINER: VARIANT, TIP_CORE: TIP, TIP_FINER: TIP_CORE}
        parent = build(inputs, root/"parent", parents[variant])
        write_json(root/"interior.json", interior_grid(parent, target, variant))
    elif variant == "cad-series-tip-normal":
        from .m6_tip_normal import TIP_CORE, normal_grid
        parent = build(inputs, root/"parent", TIP_CORE)
        write_json(root/"normal.json", normal_grid(parent, target))
    elif variant in ("cad-series-fixed", "cad-series-tip"):
        from .m6_fixed import CONTROL, TIP, fixed_grid
        parent = build(inputs, root/"parent", "cad-series-interior2" if variant == TIP else CONTROL)
        write_json(root/"fixed.json", fixed_grid(parent, target, tip=variant == TIP))
    elif variant.startswith("cad-series-"):
        from .m6_family import assemble, generate_core, EXTENSIONS
        level = "cad-series-f" if variant in EXTENSIONS else variant
        core = generate_core(inputs, root/"core", level)
        assemble(core, root, variant)
    elif variant == "clean":
        from .m6_mixed import repair_tip
        wall = build(inputs, root/"parent", "wall-wake")
        write_json(root / "repair.json", repair_tip(wall, target))
    elif variant in ("cad-normal", "cad-volume", "cad-coupled", "cad-nested"):
        from .m6_shock import CONTROL, shock_grid
        parent = build(inputs, root/"parent", CONTROL)
        write_json(root/"refinement.json", shock_grid(parent, target, variant))
    elif variant == "cad-closure":
        from .m6_mixed import closure_grid
        parent = build(inputs, root/"parent", "cad-outer-recovery-trailing-wake")
        write_json(root/"closure.json", closure_grid(parent, target))
    elif variant in ("cad-far2", "cad-far4"):
        from .m6_mixed import expand_farfield
        parent = build(inputs, root/"parent", "cad-refined")
        write_json(root / "shells.json", expand_farfield(parent, target, variant))
    elif variant.startswith(("cad-", "step")):
        from .wing_case import STEP_SHA256
        from functools import partial
        from .m6_mixed import PHASE_CORES, edge_sizing, layer_mesh, tip_sizing
        from whisper.workbench.cfd_mesh3d import Mesh3dSettings, _generate_step_mesh

        source = inputs / "AileM6_with_sharp_TE.stp"
        if digest(source) != STEP_SHA256:
            raise ValueError("Unexpected M6 STEP geometry")
        zone = variant.removeprefix("cad-")
        recipe = "cad-edges" if zone in PHASE_CORES else variant
        body, minimum, curvature, samples = {
            "step": (15, 1.5, 30, 100),
            "step-fine": (9, .9, 48, 160),
            "cad-refined": (20, 2, 24, 120),
            "cad-edges": (20, 2, 24, 120),
            "cad-fine": (16, 1.5, 32, 160),
            "cad-tip": (20, 2, 24, 120),
        }.get(recipe, (24, 3, 16, 80))
        if "shock" in zone.split("-"):
            minimum = .65 if "tight" in zone.split("-") else 1.1
        settings = Mesh3dSettings(wall_marker="WING", farfield_marker="FARFIELD", body_size_mm=body,
            minimum_size_mm=minimum, farfield_size_mm=600, refinement_distance_mm=1200,
            curvature_points=curvature, distance_sampling=samples, max_nodes=400000, max_cells=2000000)
        layered = recipe in ("cad-layer", "cad-deep", "cad-refined", "cad-tip", "cad-fine", "cad-edges")
        sizing = {"cad-tip": tip_sizing, "cad-edges": edge_sizing}.get(variant)
        if zone in PHASE_CORES:
            sizing = partial(edge_sizing, zones=zone.split("-"))
        folder = root/"core" if layered else root
        result = _generate_step_mesh(source, folder, settings, job_id="m6-half", emit=print,
                                     read_config_files=False, half_wing=True,
                                     half_wing_sizing=sizing)
        if result["status"] != "completed" or result["gmsh_version"] != "4.15.2":
            raise ValueError("Expected a complete Gmsh 4.15.2 half-wing mesh")
        if layered:
            write_json(root / "layers.json", layer_mesh(folder/"mesh.su2", target, deep=variant != "cad-layer"))
    else:
        from .m6_refine import refine
        base = variant.removesuffix("-wake")
        result = refine(inputs / MESH, target, nose=base != "refined",
                        wall=base if base.startswith("wall") else None, wake=base != variant)
        write_json(root / "refinement.json", result)
    if digest(target) != VARIANTS[variant][0]:
        raise ValueError("Regenerated mesh differs from the reviewed mesh. Retained for inspection.")
    return target


def reporting_config(original, extended, *, matched=False, mass=False, half_fourth=False,
                     recipe="tunnel"):
    """Keep the same drag criterion, delaying early termination for the long study."""
    if extended and matched:
        raise ValueError("Choose one convergence study")
    if recipe != "tunnel":
        if recipe not in RECIPES or not (matched and mass) or half_fourth:
            raise ValueError("SA-neg requires matched mass monitoring and baseline JST")
        # Standard negative SA in 8.5.0 requires the ft2 term. Use the same
        # native force references and normalize separately for TMR comparisons.
        edits = {b"KIND_TURB_MODEL= SA": b"KIND_TURB_MODEL= SA\nSA_OPTIONS= NEGATIVE, WITHFT2\nFREESTREAM_NU_FACTOR= 3.0"}
        if recipe == "tmr":
            edits.update({b"MACH_NUMBER= 0.8395": b"MACH_NUMBER= 0.84",
                          b"FREESTREAM_TEMPERATURE= 288.15": b"FREESTREAM_TEMPERATURE= 300.0",
                          b"REYNOLDS_NUMBER= 11.72E6": b"REYNOLDS_NUMBER= 14.6E6",
                          b"REYNOLDS_LENGTH= 0.64607": f"REYNOLDS_LENGTH= {ROOT_CHORD}".encode(),
                          b"MU_T_REF= 273.15": b"MU_T_REF= 273.1111111111111",
                          b"SUTHERLAND_CONSTANT= 110.4": b"SUTHERLAND_CONSTANT= 110.33333333333333"})
        for before, after in edits.items():
            if original.count(before) != 1:
                raise ValueError("Unexpected M6 recipe input")
            original = original.replace(before, after)
    if extended or matched:
        start, limit = (MATCHED_START, MATCHED_LIMIT) if matched else (EXTENDED_START, EXTENDED_LIMIT)
        for before, after in [(b"CONV_STARTITER= 10", f"CONV_STARTITER= {start}".encode()),
                              (b"ITER= 999999", f"ITER= {limit}".encode())]:
            if original.count(before) != 1:
                raise ValueError("Unexpected tutorial iteration controls")
            original = original.replace(before, after)
    if half_fourth:
        key = b"JST_SENSOR_COEFF= ( 0.5, 0.02 )"
        if not (mass and matched) or original.count(key) != 1:
            raise ValueError("Expected matched marker history and the pinned JST coefficients")
        original = original.replace(key, b"JST_SENSOR_COEFF= ( 0.5, 0.01 )")
    reporting = original + WHISPER_HISTORY_OVERRIDE
    if mass:
        if not matched or reporting.count(b"RMS_RES, AERO_COEFF") != 1:
            raise ValueError("Mass monitoring requires the matched history recipe")
        reporting = reporting.replace(b"RMS_RES, AERO_COEFF", b"RMS_RES, AERO_COEFF, SURFACE_MASSFLOW")
        reporting += (b"\nMARKER_ANALYZE= ( FARFIELD, WING, SYMMETRY )\n"
                      b"MARKER_ANALYZE_AVERAGE= AREA\n")
    return reporting


def run(inputs, output, executable, *, mesh=None, cancel=None, extended=False, matched=False, mass=False,
        threads=None, half_fourth=False, recipe="tunnel"):
    """Launch a pinned M6 study with optional delayed stopping."""
    if half_fourth and not mass:
        raise ValueError("JST sensitivity requires --matched --mass")
    if mass and not matched:
        raise ValueError("Mass monitoring requires --matched")
    if (extended or matched) and mesh is None:
        raise ValueError("Delayed stop requires a pinned comparison mesh")
    if extended and matched:
        raise ValueError("Choose one convergence study")
    if threads not in (None, 1, 6) or (not extended and threads == 6):
        raise ValueError("Expected default or serial execution or a six-thread extended run")
    inputs = Path(inputs)
    exe = Path(executable).resolve(strict=True)
    if exe.name.lower() not in ("su2_cfd.exe", "su2_cfd"):
        raise ValueError("Expected SU2_CFD")
    solver_hash = digest(exe)
    check_inputs(inputs)
    root = fresh(output)
    kind = MASS if mass else MATCHED if matched else EXTENDED if extended else STUDY if mesh else KIND
    if half_fourth:
        kind = JST_HALF
    if recipe != "tunnel":
        kind = RECIPES[recipe]
    for name in PINS:
        source = Path(mesh) if mesh and name == MESH else inputs / name
        (root / name).write_bytes(source.read_bytes())
    mesh_hash = digest(root / MESH)
    accepted = {pin for pin, _ in VARIANTS.values()} if mesh else {PINS[MESH]}
    if mesh_hash not in accepted:
        raise ValueError("Unreviewed comparison mesh")
    check_inputs(root, mesh_hash=mesh_hash)
    reporting = reporting_config((root / CFG).read_bytes(), extended, matched=matched, mass=mass,
                                 half_fourth=half_fourth, recipe=recipe)
    (root / "reporting.cfg").write_bytes(reporting)
    command = [str(exe), *(["-t", str(threads)] if threads else []), "reporting.cfg"]
    timeout = 10800 if mass else 5400 if matched else 3600 if extended else 1800 if mesh else 600
    if mass and mesh_hash == VARIANTS["cad-series-x"][0]:
        timeout = 28800
    result = run_process(command=command, working_directory=root,
                         stdout_path=root / "solver.log", stderr_path=root / "stderr.log",
                         timeout_seconds=timeout, cancel=cancel)
    write_json(root / "execution.json", dict(command=command, sha256=solver_hash,
                                             timeout_seconds=timeout, **asdict(result)))
    if result.status != ExecutionStatus.COMPLETED or digest(exe) != solver_hash:
        raise ValueError("Failed execution or solver identity changed. Inspect the retained capture.")
    check_inputs(root, mesh_hash=mesh_hash)
    if (root / "reporting.cfg").read_bytes() != reporting:
        raise ValueError("Reporting configuration changed during execution")
    seal(root, kind)
    verify(root, kind)
    return root


def _section(points, edges, cp, plane):
    """Intersect each original surface edge once, retaining point Cp."""
    import numpy as np

    left, right = edges.T
    crossing = (points[left, 1] < plane) != (points[right, 1] < plane)
    i, j = left[crossing], right[crossing]
    if len(i) < 6:
        raise ValueError("Incomplete M6 section")
    fraction = (plane - points[i, 1]) / (points[j, 1] - points[i, 1])
    x, _, z = (points[i] + fraction[:, None] * (points[j] - points[i])).T
    values = cp[i] + fraction * (cp[j] - cp[i])
    if np.ptp(x) <= 0 or not np.isfinite(values).all():
        raise ValueError("Invalid chord or Cp")
    normalized = (x - x.min()) / np.ptp(x)
    curves = {}
    for side, keep in [("upper", z >= 0), ("lower", z <= 0)]:
        curve = sorted(set(zip(normalized[keep].tolist(), values[keep].tolist())))
        if len(curve) < 3 or any(a[0] >= b[0] for a, b in zip(curve, curve[1:])):
            raise ValueError("Missing or ambiguous section samples")
        curves[side] = curve
    return curves


def _compare(curve, reference):
    from math import sqrt
    from .reference_compare import _interpolate

    lo, hi = curve[0][0], curve[-1][0]
    start, end = reference[0][0], reference[-1][0]
    coverage = max(0, min(hi, end) - max(lo, start)) / (end - start)
    taps = [(x, obs, _interpolate(curve, x)) for x, obs in reference if lo <= x <= hi]
    errors = [pred - obs for _, obs, pred in taps]
    peak = max(map(abs, errors), default=None)
    rms = sqrt(sum(e*e for e in errors) / len(errors)) if errors else None
    return dict(coverage=coverage, taps=taps, samples=len(taps), reference_count=len(reference),
                rmse=rms, peak=peak, curve=curve,
                passed=len(taps) >= 3 and coverage >= .9 and rms <= .15 and peak <= .30)


def _surface(root, topology, area, history, *, shells=0, mach=.8395, mesh=None):
    import numpy as np
    from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from .reference_compare import CP_STATIONS, ReferenceObservation, _reference_rows
    from .m6_surface import SEMISPAN, dual_normals, surface_loads, volume_balance, wall_coverage

    reader = vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(root / "surface_flow.vtu"))
    reader.Update()
    grid = reader.GetOutput()
    nodes, faces, width = topology
    if grid.GetNumberOfPoints() != nodes or grid.GetNumberOfCells() != faces:
        raise ValueError("Unexpected wing surface topology")
    points = vtk_to_numpy(grid.GetPoints().GetData()).astype(float)
    connectivity = vtk_to_numpy(grid.GetCells().GetConnectivityArray())
    offsets = vtk_to_numpy(grid.GetCells().GetOffsetsArray())
    kinds = np.fromiter((grid.GetCellType(i) for i in range(faces)), int)
    counts = width if isinstance(width, tuple) else (faces, 0) if width == 3 else (0, faces)
    ids = []
    for count, kind, size in zip(counts, (5,9), (3,4)):
        selected = np.flatnonzero(kinds == kind)
        if len(selected) != count or (np.diff(offsets)[selected] != size).any():
            raise ValueError("Unexpected wing surface topology")
        if count:
            ids.append(connectivity[offsets[selected, None] + np.arange(size)])
    if not np.isfinite(points).all() or connectivity.min() < 0 or connectivity.max() >= len(points):
        raise ValueError("Invalid wing surface")
    edges = np.vstack([np.stack((b, np.roll(b, 1, axis=1)), axis=-1).reshape(-1, 2) for b in ids])
    edges = np.unique(np.sort(edges, axis=1), axis=0)

    def scalar(name):
        array = grid.GetPointData().GetArray(name)
        if array is None or array.GetNumberOfComponents() != 1:
            raise ValueError("Missing point scalar " + name)
        values = vtk_to_numpy(array).astype(float)
        if len(values) != len(points) or not np.isfinite(values).all():
            raise ValueError("Invalid point scalar " + name)
        return values

    cp = scalar("Pressure_Coefficient")
    # FREESTREAM_VEL_EQ_ONE and standard air on this pinned configuration.
    delta = float(np.max(np.abs(cp - 2 * (scalar("Pressure") - 1 / (1.4 * mach**2)))))
    if delta > 1e-5:
        raise ValueError("Point Cp disagrees with nondimensional pressure")
    yplus = scalar("Y_Plus")
    cf = grid.GetPointData().GetArray("Skin_Friction_Coefficient")
    if cf is None or cf.GetNumberOfComponents() != 3:
        raise ValueError("Missing skin friction vector")
    normals = dual_normals(points, ids)
    friction = vtk_to_numpy(cf).astype(float)
    loads = surface_loads(points, normals, cp, friction, area, history)
    balance, stacks = volume_balance(mesh if mesh is not None else root / MESH, root / "flow.vtu", ids, points,
                                     {"Pressure_Coefficient": cp, "Skin_Friction_Coefficient": friction,
                                      "Y_Plus": yplus}, shells=shells)
    wall = wall_coverage(points, np.linalg.norm(normals, axis=1), yplus)
    reference = (root / TAPS).read_bytes()
    sections = []
    for station, number in CP_STATIONS.items():
        # TMR last section, not the end of the rounded tip.
        plane = float(station) * SEMISPAN
        curves = _section(points, edges, cp, plane)
        obs = ReferenceObservation(name="cp", quantity="cp", native_table="cp",
            reference_asset="Onerawingnumerics_val/" + TAPS, reference_zone=f"Section {number}",
            normalization_scale=1, maximum_normalized_rmse=.15, maximum_absolute_error=.30)
        for side, curve in curves.items():
            ref = _reference_rows(reference, obs, dict(coordinate_column=2, value_column=4,
                branch_column=3, surface_side=side, reference_coordinate="x_over_l"))
            sections.append(dict(eta=float(station), plane_m=plane, side=side, **_compare(curve, ref)))
    if stacks:
        wall["prism_stacks"] = stacks
    return dict(y_plus_range=[float(yplus.min()), float(yplus.max())], wall=wall, surface_loads=loads,
                boundary_balance=balance, max_cp_reconstruction_error=delta, sections=sections,
                passed_sections=sum(s["passed"] for s in sections))


def history_checkpoints(history):
    """Compare against the last iteration of the original 2,013-row run."""
    final = len(history.iterations) - 1
    samples = []
    for i in sorted({0, 500, 1000, 1500, 2012, 2500, 3000, 3500, 4000, 4500, final}):
        if i > final:
            continue
        samples.append(dict(iteration=i, cl=history.lifts[i], cd=history.drags[i],
                            cmy=history.pitching_moments[i] if history.pitching_moments else None,
                            log_density=history.density_residuals[i],
                            density_drop=history.density_residuals[0] - history.density_residuals[i]))
    return samples


def review(capture):
    """Read a sealed run and score numerical history separately from Cp."""
    import re
    from whisper.adapters.su2 import read_su2_config
    from whisper.models import ConvergenceCriteria
    from whisper.su2_results import parse_su2_history, spatial_history_gates
    from .capture import read_json

    root = Path(capture)
    kind = verify(root)["kind"]
    mesh_hash = digest(root / MESH)
    if kind == KIND:
        check_inputs(root)
        variant, topology = "tutorial", (1453, 1408, 4)
    elif kind in (STUDY, EXTENDED, MATCHED, MASS, JST_HALF, *RECIPES.values()):
        matched = [(name, shape) for name, (pin, shape) in VARIANTS.items() if pin == mesh_hash]
        if len(matched) != 1 or digest(root / TAPS) != PINS[TAPS]:
            raise ValueError("Unknown comparison mesh or reference")
        variant, topology = matched[0]
    else:
        raise ValueError("Unknown M6 pilot type")
    import hashlib
    reporting = (root / "reporting.cfg").read_bytes()
    recipe = next((name for name, tag in RECIPES.items() if tag == kind), "tunnel")
    marker_run = kind in (MASS, JST_HALF, *RECIPES.values())
    matched_run = kind == MATCHED or marker_run
    if kind == EXTENDED or matched_run:
        check_inputs(root, mesh_hash=mesh_hash)
        if reporting != reporting_config((root / CFG).read_bytes(), kind == EXTENDED,
                                         matched=matched_run, mass=marker_run, half_fourth=kind == JST_HALF,
                                         recipe=recipe):
            raise ValueError("Unexpected convergence study configuration")
    elif (not reporting.endswith(WHISPER_HISTORY_OVERRIDE)
            or hashlib.sha256(reporting.removesuffix(WHISPER_HISTORY_OVERRIDE)).hexdigest() != PINS[CFG]):
        raise ValueError("Unexpected reporting configuration")
    process = read_json(root / "execution.json")
    args = process["command"][1:]
    if args not in (["reporting.cfg"], ["-t", "1", "reporting.cfg"]) and not (
            kind == EXTENDED and args == ["-t", "6", "reporting.cfg"]):
        raise ValueError("Unexpected M6 execution arguments")
    log = (root / "solver.log").read_text(errors="replace")
    if (process["status"] != "completed" or process["return_code"] != 0 or process["timed_out"]
            or "Release 8.5.0 " not in log or "Exit Success (SU2_CFD)" not in log):
        raise ValueError("Expected completed SU2 8.5.0 pilot")
    if recipe != "tunnel":
        expected = ("Mach number: 0.84.", "Reynolds number: 1.46e+07. Reference length 0.810491.") if (
            recipe == "tmr") else ("Mach number: 0.8395.", "Reynolds number: 1.172e+07. Reference length 0.64607.")
        if any(s not in log for s in ("Turbulence model: Negative-Spalart-Allmaras", *expected)):
            raise ValueError("Missing native confirmation of the requested SA-neg recipe")
    cfg = read_su2_config(root / "reporting.cfg")
    path = root / "history.csv"
    h = parse_su2_history(path, dimension=3)
    if h.iterations != list(range(len(h.iterations))):
        raise ValueError("Incomplete iteration history")
    if kind == EXTENDED and not EXTENDED_START < len(h.iterations) <= EXTENDED_LIMIT:
        raise ValueError("Unexpected extended history length")
    if matched_run and not MATCHED_START < len(h.iterations) <= MATCHED_LIMIT:
        raise ValueError("Unexpected matched history length")
    c = ConvergenceCriteria()
    spatial = spatial_history_gates(cfg, path, h, c)
    drop = h.density_residuals[0] - h.density_residuals[-1]

    def span(values):
        tail = values[-c.tail_window:]
        return max(tail) - min(tail)

    drag = re.search(r"Cauchy\[CD\]\|\s*([0-9.eE+-]+)\|\s*< 1e-06\|\s*Yes", log)
    stopped = bool(drag and float(drag[1]) < 1e-6 and "All convergence criteria satisfied." in log)
    checks = dict(min_rows=len(h.iterations) >= c.min_rows,
                  density_drop=drop >= c.min_density_residual_drop,
                  lift_tail_stability=span(h.lifts) <= c.max_lift_tail_span,
                  drag_tail_stability=span(h.drags) <= c.max_drag_tail_span)
    failures = [key for key, passed in checks.items() if not passed]
    failures.extend(g.name for g in spatial if not g.passed)
    areas = re.findall(r"^Reference area = ([0-9.eE+-]+) m\^2\.", log, re.MULTILINE)
    if len(areas) != 1:
        raise ValueError("Expected one native M6 reference area")
    from .m6_mixed import SHELLS
    from .m6_family import COUNTS
    surface = _surface(root, topology, float(areas[0]), h, shells=COUNTS.get(variant, SHELLS.get(variant, 0)),
                       mach=.84 if recipe == "tmr" else .8395)
    if marker_run:
        from .m6_flux import marker_history
        surface["marker_mass"] = marker_history(path, len(h.iterations))
    verify(root, kind)
    return dict(scope="SU2 half-wing diagnostic", qualified=False, variant=variant, mesh_sha256=mesh_hash,
                configuration_sha256=hashlib.sha256(reporting).hexdigest(),
                extended=kind == EXTENDED, matched=matched_run, recipe=recipe,
                jst_fourth=0.01 if kind == JST_HALF else 0.02,
                threads=int(args[1]) if args[0] == "-t" else None,
                checkpoints=history_checkpoints(h),
                orientations=[line.strip() for line in log.splitlines() if "re-orientation" in line],
                receipt_sha256=digest(root / "receipt.json"), execution=process,
                warnings=[line.strip() for line in log.splitlines() if "warning" in line.lower()],
                rows=len(h.iterations), drag_converged=stopped, drag_cauchy=float(drag[1]) if drag else None,
                cl=h.lifts[-1], cd=h.drags[-1], cmy=h.pitching_moments[-1] if h.pitching_moments else None,
                cl_span=span(h.lifts), cd_span=span(h.drags), density_drop=drop,
                criteria=c.model_dump(), preliminary_history_passed=not failures, history_failures=failures,
                spatial=[g.model_dump(mode="json") for g in spatial], **surface)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    generate = sub.add_parser("build")
    generate.add_argument("inputs", type=Path)
    generate.add_argument("output", type=Path)
    generate.add_argument("variant", choices=VARIANTS)
    launch = sub.add_parser("run")
    launch.add_argument("inputs", type=Path)
    launch.add_argument("capture", type=Path)
    launch.add_argument("--executable", required=True, type=Path)
    launch.add_argument("--mesh", type=Path)
    budget = launch.add_mutually_exclusive_group()
    budget.add_argument("--extended", action="store_true", help="Delay the drag check to iteration 4500")
    budget.add_argument("--matched", action="store_true", help="Delay the drag check to iteration 1200")
    launch.add_argument("--mass", action="store_true", help="Add SU2 marker mass histories to a matched run")
    launch.add_argument("--recipe", choices=("tunnel", *RECIPES), default="tunnel")
    launch.add_argument("--half-fourth", action="store_true", help="Diagnostic JST fourth coefficient 0.01")
    launch.add_argument("--threads", type=int, choices=(1, 6), help="Omit for SU2 runtime default")
    score = sub.add_parser("review")
    score.add_argument("capture", type=Path)
    score.add_argument("output", type=Path)
    decision = sub.add_parser("qualify", help="Evaluate the Windows M6 campaign from sealed captures")
    decision.add_argument("capture", type=Path, help="Candidate fine-mesh capture")
    decision.add_argument("output", type=Path, help="Fresh decision directory")
    decision.add_argument("--flux", type=Path, help="Sealed serial mass replay for this candidate")
    decision.add_argument("--grid", type=Path, nargs=2, metavar=("COARSE", "MEDIUM"))
    decision.add_argument("--domain", type=Path, nargs=2, metavar=("DOUBLE", "QUADRUPLE"))
    args = parser.parse_args()
    if args.action == "qualify":
        from .m6_decision import qualify
        report = qualify(args.capture, args.output, flux=args.flux, grid=args.grid, domain=args.domain)
        print("M6", report["decision"], "·", ", ".join(
            key + "=" + row["status"] for key, row in report["gates"].items()))
        if not report["qualified"]:
            raise SystemExit(2)
    elif args.action == "build":
        print(build(args.inputs, args.output, args.variant))
    elif args.action == "run":
        print(run(args.inputs, args.capture, args.executable, mesh=args.mesh,
                  extended=args.extended, matched=args.matched, mass=args.mass, threads=args.threads,
                  half_fourth=args.half_fourth, recipe=args.recipe))
    else:
        result = review(args.capture)
        write_json(fresh(args.output) / "review.json", result)
        print(f"SU2 drag stop {result['drag_converged']}, history {result['preliminary_history_passed']}, "
              f"Cp {result['passed_sections']}/14, unqualified")
        if result["history_failures"]:
            print("Failed history checks", ", ".join(result["history_failures"]))
        print(f"Area with y+ <= 1 {result['wall']['fraction_le_one']:.2%}, "
              f"maximum load difference {result['surface_loads']['max_absolute_difference']:.3g}, "
              f"estimated mass imbalance {result['boundary_balance']['imbalance_fraction']:.5%}")


if __name__ == "__main__":
    main()
