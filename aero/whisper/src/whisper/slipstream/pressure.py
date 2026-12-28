"""Replay a sealed steady Slipstream modelSurface for one-way pressure loading."""
from hashlib import sha256
import json
from pathlib import PurePosixPath, PureWindowsPath

import numpy as np

from . import UPSTREAM_COMMIT, backend
from .evidence import review
from ..captured_project_setup import _no_link_path, _read
from ..models import ConvergenceCriteria

LIMIT = 512 * 1024**2
RECEIPT = "whisper-evidence.json"
FRAME = "anvil-frame.json"


def inventory(root):
    raw = _read(root / RECEIPT, 2*1024**2)
    record = json.loads(raw)
    names = record["files"]
    if (record.get("format") != "whisper-slipstream-evidence" or record.get("schema_version") != "1.0"
            or record.get("upstream_commit") != UPSTREAM_COMMIT or record.get("phase") != "done"
            or not isinstance(names, dict) or len(names) > 254 or "whisper-inputs/request.json" not in names):
        raise ValueError("Use a completed, pinned Slipstream run with a bounded inventory.")
    for name in names:
        key = PurePosixPath(name)
        allowed = (name.startswith(("case/", "whisper-inputs/", "whisper-stages/", "mesh_import/"))
                   or name in ("model.stl", "config.json")
                   or (name.startswith("viz_") and name.endswith(".json") and "/" not in name))
        if (not allowed or not name or key.as_posix() != name or key.is_absolute() or ".." in key.parts
                or "\\" in name or ":" in name or PureWindowsPath(name).is_reserved()
                or name in (RECEIPT, FRAME)):
            raise ValueError("Invalid Slipstream evidence path.")
    return set(names) | {RECEIPT, FRAME}


def capture(root, target, checkpoint):
    remaining = LIMIT
    for name in sorted(inventory(root)):
        checkpoint()
        src = root / name
        if name == FRAME and not src.is_file():
            raise ValueError("Declare the Slipstream-to-aircraft alignment in anvil-frame.json first.")
        _no_link_path(src)
        if not src.is_file():
            raise ValueError("Slipstream requires regular evidence files.")
        expected_size = src.stat().st_size
        remaining -= expected_size
        if remaining < 0:
            raise ValueError("Slipstream pressure source exceeds 512 MiB.")
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with src.open("rb") as source, dest.open("xb") as out:
            size = 0
            while chunk := source.read(1024**2):
                checkpoint()
                size += len(chunk)
                if size > expected_size:
                    raise ValueError("Slipstream source changed during capture.")
                out.write(chunk)
            if size != expected_size:
                raise ValueError("Slipstream source changed during capture.")


def oriented_surface(points, cells, pressure, transform, config):
    rotation = np.asarray(transform["rotation"], float)
    shift = np.asarray(transform["translation_m"], float)
    if (rotation.shape != (3, 3) or shift.shape != (3,)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-9, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-9, rtol=0)):
        raise ValueError("Supply a proper rigid rotation and translation in metres.")
    x = np.asarray(points, float) @ rotation.T + shift
    t = np.asarray(cells)
    p = np.asarray(pressure, float)
    if (x.ndim != 2 or x.shape[1] != 3 or not 4 <= len(x) <= 150000
            or p.shape != (len(x),) or not np.isfinite(x).all() or not np.isfinite(p).all()
            or t.ndim != 2 or t.shape[1] != 3 or not 4 <= len(t) <= 300000
            or t.dtype.kind not in "iu" or t.min() < 0 or t.max() >= len(x)
            or len(np.unique(t)) != len(x) or len(np.unique(x, axis=0)) != len(x)):
        raise ValueError("Invalid sampled wall mesh or nonfinite pressure.")
    edges = np.concatenate([t[:, (0,1)], t[:, (1,2)], t[:, (2,0)]])
    unique, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    if (np.any(counts != 2) or np.any(unique[:, 0] == unique[:, 1])
            or len(np.unique(edges, axis=0)) != len(edges)):
        raise ValueError("Use a consistently oriented closed wall without open or duplicated edges.")
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    graph = coo_matrix((np.ones(len(unique)), tuple(unique.T)), shape=(len(x), len(x)))
    if connected_components(graph, directed=False, return_labels=False) != 1:
        raise ValueError("Select a single connected wall.")
    xyz = x[t] - x.mean(axis=0)
    cross = np.cross(xyz[:, 1]-xyz[:, 0], xyz[:, 2]-xyz[:, 0])
    volume = np.sum(xyz[:, 0]*cross)/6
    if not np.isfinite(volume) or volume == 0 or np.any(np.linalg.norm(cross, axis=1) == 0):
        raise ValueError("Degenerate sampled surface.")
    if volume < 0:
        t = t[:, [0,2,1]]
    model = config.get("flow_model", "incompressible")
    if model == "incompressible":
        rho = float(config["rho"])
        zero = float(transform["gauge_zero_pa"])
        if not np.isfinite(rho) or rho <= 0 or not np.isfinite(zero) or zero <= 0:
            raise ValueError("Incompressible pressure needs explicit density and gauge zero.")
        p = p*rho + zero
    elif model != "transonic":
        raise ValueError("Only steady incompressible or transonic modelSurface pressure is supported.")
    if not np.isfinite(p).all() or np.any(p <= 0):
        raise ValueError("Invalid absolute wall pressure.")
    return x, t, p


def pressure_from_slipstream(root, marker, opposing, checkpoint):
    if marker != "modelSurface":
        raise ValueError("Select modelSurface for a Slipstream pressure run.")
    names = inventory(root)
    if any((root/n).exists() for n in ("receipt.json", "execution.json", "admission.json")):
        raise ValueError("Ambiguous CFD evidence.")
    identity = sha256(_read(root/RECEIPT, 2*1024**2)).hexdigest()
    transform = json.loads(_read(root/FRAME, 16*1024))
    if transform.get("evidence_sha256") != identity or transform.get("units") != "m":
        raise ValueError("Confirm the SI wall alignment for this exact Slipstream run.")
    checkpoint()
    report = review(root)
    if (report["integrity"] != "passed" or report["execution"] != "done"
            or report.get("execution_evidence") != "owned_captured" or report.get("derived_files")
            or report["numerical_checks"] != "passed" or not report["quality_gates"]
            or not all(g["passed"] for g in report["quality_gates"])):
        raise ValueError("Slipstream evidence, solver ownership or numerical checks failed.")
    config = json.loads(_read(root/"whisper-inputs/request.json", 2*1024**2))["config"]
    if config.get("symmetry"):
        raise ValueError("A half-model cannot supply a closed structural wall.")
    post = backend("post")
    path = post._find_sampled(root/"case", "modelSurface")
    if (not path or path.suffix != ".vtk" or path.relative_to(root).as_posix() not in names
            or path.stat().st_size > 64*1024**2):
        raise ValueError("A sealed legacy ASCII VTK modelSurface is required.")
    coeffs = post.parse_dat(post._latest_dat(root/"case", "forceCoeffs1", "coefficient.dat"))
    final_time = float(coeffs["Time"][-1])
    if not np.isfinite(final_time) or final_time != float(path.parent.name):
        raise ValueError("Use a sampled wall from the final solver time.")
    checkpoint()
    points, cells, fields = post._load_legacy_polydata(path)
    if "p" not in fields:
        raise ValueError("The sampled wall has no p field.")
    x, t, p = oriented_surface(points, cells, fields["p"], transform, config)
    # Reconcile the reconstructed pressure force in native axes before
    # exposing it to ANVIL. Slipstream reports viscous drag separately.
    faces = x[t]
    areas = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]) / 2
    force = -((p[t].mean(axis=1) - opposing) @ areas)
    projected = float(force @ np.asarray(transform["rotation"], float)[:, 0])
    native_drag = float(report["coefficients"]["drag_pressure_N"])
    if not np.isfinite(projected) or not np.isclose(projected, native_drag, atol=1e-6, rtol=.01):
        raise ValueError("Sampled wall pressure does not reproduce native pressure drag within 1%.")
    checkpoint()
    return dict(format="whisper-pressure-surface", schema_version=1, units="SI",
                frame="+x aft, +y right, +z up", normal_convention="solid_outward",
                marker=marker, reference_pressure_pa=float(opposing), global_point_ids=list(range(len(x))),
                points_m=x.tolist(), triangles=t.tolist(), absolute_pressure_pa=p.tolist(),
                source_kind="slipstream", source_run_id=report["run_id"], source_execution_sha256=identity,
                sample_time=final_time, native_pressure_drag_n=native_drag,
                frame_sha256=sha256(_read(root/FRAME, 16*1024)).hexdigest(),
                criteria=ConvergenceCriteria().model_dump(mode="json"), allow_initially_converged=False,
                pressure_source="OpenFOAM modelSurface p, point samples or cell-to-point averaging",
                scope="Steady pressure only. Slipstream numerical review. No shear or thermal loads.")
