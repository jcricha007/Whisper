"""Isolated Gmsh CAD-to-STL worker for the pinned, sharp-TE M6 geometry."""

import hashlib
import sys
from pathlib import Path

from whisper.service import write_json

from .wing_case import ROOT_CHORD_M, STEP_SHA256


def triangulate(source, output):
    import gmsh
    import numpy as np

    source, output = Path(source), Path(output)
    if hashlib.sha256(source.read_bytes()).hexdigest() != STEP_SHA256:
        raise ValueError("ONERA STEP differs from the reviewed TMR pin.")
    gmsh.initialize()
    try:
        gmsh.option.setString("Geometry.OCCTargetUnit", "M")
        gmsh.model.occ.importShapes(str(source))
        gmsh.model.occ.synchronize()
        solids = gmsh.model.getEntities(3)
        if len(solids) != 1:
            raise ValueError("Expected the unchanged single ONERA solid.")
        gmsh.model.occ.dilate(solids, 0, 0, 0, *([1 / ROOT_CHORD_M] * 3))
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.option.setNumber("Mesh.MeshSizeMin", 0.002)
        gmsh.option.setNumber("Mesh.MeshSizeMax", 0.018)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 30)
        gmsh.option.setNumber("Mesh.Binary", 0)
        gmsh.model.mesh.generate(2)
        _, xyz, _ = gmsh.model.mesh.getNodes()
        xyz = np.asarray(xyz).reshape(-1, 3)
        lo, hi = xyz.min(axis=0), xyz.max(axis=0)
        if abs(lo[1]) > 1e-6 or not 1.50 < hi[1] < 1.51 or not 1.41 < hi[0] < 1.42:
            raise ValueError(
                "ONERA unit/frame check failed after explicit mm-to-metre import and root-chord normalization."
            )
        gmsh.write(str(output))
        result = {
            "source_sha256": STEP_SHA256,
            "stl_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "gmsh_version": gmsh.__version__,
            "source_root_chord_m": ROOT_CHORD_M,
            "normalization": "Gmsh OCC target M, then uniform 1/root_chord_m scale; no repair or shape modification",
            "bounds_m": [float(v) for pair in zip(lo, hi) for v in pair],
        }
        write_json(output.with_suffix(".json"), result)
        return result
    finally:
        gmsh.finalize()


if __name__ == "__main__":
    triangulate(sys.argv[1], sys.argv[2])
