"""Manufactured OpenFOAM evidence for pressure replay. No solver is launched."""
from hashlib import sha256
import json
import numpy as np
import pytest

from whisper.pressure_exchange import export_pressure, inspect_pressure
from whisper.slipstream.evidence import seal, review
from whisper.slipstream.layer_evidence import BASIS
from whisper.slipstream.pressure import oriented_surface, inventory


WALL = """# vtk DataFile Version 2.0
unit tetrahedron
ASCII
DATASET POLYDATA
POINTS 4 float
0 0 0 1 0 0 0 1 0 0 0 1
POLYGONS 4 16
3 0 2 1
3 0 1 3
3 1 2 3
3 2 0 3
POINT_DATA 4
FIELD attributes 1
p 1 4 float
0 -5 0 0
"""
FRAME = dict(rotation=np.eye(3).tolist(), translation_m=[0, 0, 0], units="m", gauge_zero_pa=101325)


def sample(tmp_path, *, wall=WALL, time=40, residual=1e-6):
    root = tmp_path/"fixture"
    def put(name, data):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data, encoding="utf-8")
    cfg = dict(rho=1.2, flow_model="incompressible", wind_speed=10, quality="coarse", mesh_from="fixture")
    put("whisper-inputs/request.json", json.dumps(dict(config=cfg)))
    layers = dict(coverage_basis=BASIS, faces=4, coverage_pct=100, layers=3)
    put("whisper-inputs/reused-mesh-evidence.json", json.dumps(dict(layer_coverage=dict(model=layers))))
    put("case/log.checkMesh", "Mesh OK.\nNumber of regions: 1\nMin volume = 1\n"
        "Mesh non-orthogonality Max: 15\nMax skewness = 1\n")
    put("case/log.yPlus", "patch model y+ : min = 40, max = 90, average = 60\n")
    log = "".join(f"Solving for {n}, Initial residual = {residual}, Final residual = 0\n"
                  for n in ("p", "Ux", "Uy", "Uz", "k", "omega"))
    put("case/log.simpleFoam", (log+"continuity errors : sum local = 1e-7, global = 0\n")*40)
    put("case/postProcessing/maxU/0/fieldMinMax.dat", "40 mag(U) 0 (0 0 0) 0 11 (0 0 0) 0\n")
    put("case/postProcessing/forceCoeffs1/0/coefficient.dat", "# Time Cd Cl Cs CmPitch CmRoll CmYaw\n" +
        "".join(f"{i} {1/60} 0 0 0 0 0\n" for i in range(1, 41)))
    put("case/postProcessing/forces1/0/force.dat", "# Time pressure_x viscous_x\n40 1 0\n")
    put(f"case/postProcessing/surfaces1/{time}/modelSurface.vtk", wall)
    model = dict(frontal_area_m2=1, bbox_m=[[0, 0, 0], [1, 1, 1]])
    stage = dict(command="simpleFoam -parallel", status="completed", return_code=0)
    seal(root, dict(status="done", model=model), [stage],
         dict(identities=["manufactured"], unchanged_at_terminal=True))
    digest = sha256((root/"whisper-evidence.json").read_bytes()).hexdigest()
    put("anvil-frame.json", json.dumps(dict(FRAME, evidence_sha256=digest)))
    return root


def export(root, target):
    return export_pressure(root, target, marker="modelSurface", reference_pressure_pa=101325)


def test_sealed_wall_roundtrip_and_frame_binding(tmp_path):
    root = sample(tmp_path)
    assert all(g["passed"] for g in review(root)["quality_gates"])
    out = tmp_path/"bundle"
    packet = export(root, out)
    assert packet == inspect_pressure(out)
    assert packet["source_kind"] == "slipstream"
    assert packet["absolute_pressure_pa"] == [101325, 101319, 101325, 101325]
    frame = out/"source/anvil-frame.json"
    data = json.loads(frame.read_text())
    data["translation_m"][0] = 2
    frame.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="replay"):
        inspect_pressure(out)
    (root/"case/log.simpleFoam").write_text("changed")
    with pytest.raises(ValueError, match="checks failed"):
        export(root, tmp_path/"changed")
    assert not (tmp_path/"changed").exists()


def test_reject_failed_review_and_unbound_inputs(tmp_path):
    root = sample(tmp_path, residual=0.5)
    with pytest.raises(ValueError, match="checks failed"):
        export(root, tmp_path/"rejected")
    (root/"anvil-frame.json").unlink()
    with pytest.raises(ValueError, match="alignment"):
        export(root, tmp_path/"rejected")
    receipt = root/"whisper-evidence.json"
    data = json.loads(receipt.read_text())
    data["files"]["case/../../other"] = "0"*64
    receipt.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="path"):
        inventory(root)


def test_orientation_units_and_topology():
    points = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
    inward = [[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]]
    cfg = dict(flow_model="transonic")
    x, t, p = oriented_surface(points, inward, [100000]*4, FRAME, cfg)
    assert list(t[0]) == [0, 2, 1] and p[0] == 100000
    with pytest.raises(ValueError):
        oriented_surface(x, t, p, dict(FRAME, rotation=-np.eye(3)), cfg)
    with pytest.raises(ValueError):
        oriented_surface(x, t, p, FRAME, dict(flow_model="supersonic"))
    with pytest.raises(ValueError):
        oriented_surface(x, t[:-1], p, FRAME, cfg)
    with pytest.raises(ValueError):
        oriented_surface(x, t, [0, 1, np.nan, 3], FRAME, cfg)


def test_stale_sample_and_inconsistent_native_force(tmp_path):
    with pytest.raises(ValueError, match="final solver time"):
        export(sample(tmp_path/"stale", time=25), tmp_path/"out")
    with pytest.raises(ValueError, match="native pressure drag"):
        export(sample(tmp_path/"wrong", wall=WALL.replace("0 -5", "0 -10")), tmp_path/"out")
