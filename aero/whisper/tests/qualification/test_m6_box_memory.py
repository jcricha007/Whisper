"""Check separate stage peaks, all active equations and strict size limits."""
import json
import os
from pathlib import Path
import runpy

import pytest

if not (Path(__file__).resolve().parents[2] / "validation/m6_recovery/level5-stages.json").is_file():
    pytest.skip("Requires the separate WHISPER validation archive (m6_recovery/level5-stages.json)", allow_module_level=True)


PROFILE = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/profile_m6_memory.py"))
MESH = """cells: 38400
Total volume = 600
Min volume = 0.015625
Mesh non-orthogonality Max: 0
Max skewness = 0
Mesh OK.
End
"""


def test_fixed_boxes_preserve_fields_and_exclude_wing_geometry():
    from whisper.qualification.wing_case import case_files
    original = case_files(iterations=40)
    for s in (2, 3, 4):
        inputs = PROFILE["box"](s)
        for k, v in original.items():
            if k.startswith(("constant/", "0/", "system/fv")):
                assert inputs[k] == v
        grid = inputs["system/blockMeshDict"]
        assert grid.count("(0 3 2 1)") == 1
        assert f"({24*s} {10*s} {20*s})" in grid and "wing {type wall;" in grid
        assert "system/snappyHexMeshDict" not in inputs
        assert "wing.stl" not in str(inputs)
        assert "endTime 3;" in inputs["system/controlDict"]
        assert "writeInterval 3;" in inputs["system/controlDict"]
    for bad in (1, 2., 5, "2", True):
        with pytest.raises(ValueError):
            PROFILE["box"](bad)
    with pytest.raises(SystemExit):
        PROFILE["main"](["unused"])


@pytest.mark.parametrize("bad", ["***Small determinant\n", "Failed 1 mesh checks\n", "truncated"])
def test_mesh_gate(bad):
    assert PROFILE["mesh_check"](MESH, 2)["complete"]
    for candidate in (MESH + bad, bad + "\n" + MESH if bad != "truncated" else "",
                      MESH.replace("End", ""), MESH.replace("38400", "38401"),
                      MESH.replace("Max: 0", "Max: 66")):
        with pytest.raises(ValueError):
            PROFILE["mesh_check"](candidate, 2)


def test_failed_mesh_never_dispatches_solver(tmp_path, monkeypatch):
    commands = []

    def stage(case, runtime, name, *args):
        commands.append((name, args))
        return 1000, MESH.replace("Mesh OK.", "Failed 2 mesh checks.")

    sample = PROFILE["sample"]
    monkeypatch.setitem(sample.__globals__, "stage", stage)
    with pytest.raises(ValueError, match="did not admit"):
        sample(tmp_path, 2, object())
    assert commands == [("blockMesh", ()), ("checkMesh", ("-allGeometry", "-allTopology"))]


def test_equations_and_steps():
    line = "".join(f"Solving for {eq}, Initial residual = 0.1,\n" for eq in PROFILE["EQUATIONS"])
    text = "".join(f"Time = {i}\n{line}" for i in (1, 2, 3)) + "End\n"
    assert len(PROFILE["solver_check"](text)) == 3
    for bad in ("FOAM FATAL\n" + text, text.replace("omega", "missing", 1), text[:-5],
                text.replace("Time = 3", "Time = 4"), text.replace("0.1", "inf", 1)):
        with pytest.raises(ValueError):
            PROFILE["solver_check"](bad)


def test_incremental_peak_uses_solver_and_handles_noisy_samples():
    rows = [dict(cells=c, solver_peak_kib=1000 + c // 2, check_peak_kib=800000)
            for c in (38400, 129600, 307200)]
    assert PROFILE["slopes"](rows) == [512., 512.]
    with pytest.raises(ValueError):
        PROFILE["slopes"](rows[::-1])
    rows[2]["solver_peak_kib"] = rows[1]["solver_peak_kib"]
    assert PROFILE["slopes"](rows) == [512., None]
    rows[2]["solver_peak_kib"] = -1
    with pytest.raises(ValueError):
        PROFILE["slopes"](rows)


def test_observed_slope_only_tightens_screen(tmp_path, capsys):
    mem = PROFILE["MEM"]
    report = json.loads((mem["DATA"] / "box-memory-native.json").read_bytes())
    rows = report["samples"]
    for row in rows:
        row["solver_peak_kib"] = 96000 + 2 * row["cells"]
    report["incremental_bytes_per_cell"] = [2048., 2048.]
    p = tmp_path / "test.json"
    p.write_text(json.dumps(report))
    assert mem["main"](["--recorded", "--box-report", str(p)]) == 2
    actual = json.loads(capsys.readouterr().out)["screen"]
    assert actual["model_bytes_per_cell"] == 2048
    assert actual["fixed_bytes"] == 96000 * 1024
    assert actual["available_cell_budget"] < 11834983
    assert not actual["flow_authorized"] and not actual["fits_snapshot"]
    for key in ("runtime_sha256", "source_sha256", "profiler_sha256", "receipt_sha256"):
        p.write_text(json.dumps(report | {key: "changed"}))
        with pytest.raises(ValueError):
            mem["profile"](p)
    for row in rows:
        row["solver_peak_kib"] = 20000 + row["cells"] // 8
        row["build_peak_kib"] = row["check_peak_kib"] = 10000
    p.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="growth"):
        mem["profile"](p)
    report["incremental_bytes_per_cell"] = [128., 128.]
    p.write_text(json.dumps(report))
    assert mem["main"](["--recorded", "--box-report", str(p)]) == 2
    cheaper = json.loads(capsys.readouterr().out)["screen"]
    assert cheaper["model_bytes_per_cell"] == 1742
    assert cheaper["available_cell_budget"] == 11834983
    with pytest.raises(ValueError, match="changed"):
        mem["profile"](p, pin=mem["PROFILE_SHA256"])
    rows[-1]["checks"]["mesh_ok"] = False
    p.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Incomplete mesh"):
        mem["profile"](p)


@pytest.mark.skipif(not os.getenv("WHISPER_WING_REPLAY"), reason="Requires historical log files")
def test_parser_against_native_logs():
    case = Path(os.environ["WHISPER_WING_REPLAY"]) / "case"
    with pytest.raises(ValueError):
        PROFILE["mesh_check"]((case / "log.checkMesh.full").read_text(), 2)
    text = (case / "log.rhoSimpleFoam").read_text().split("\nTime = 4\n", 1)[0]
    assert len(PROFILE["solver_check"](text + "\nEnd\n")) == 3
