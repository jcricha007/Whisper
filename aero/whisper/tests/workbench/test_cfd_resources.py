import csv
import json
import os
from pathlib import Path

import pytest

from whisper.workbench import cfd_resources as resources
from whisper.workbench.cfd_preflight import build_preflight
from whisper.workbench.cfd_run3d import build_run3d_case
from whisper.workbench.cfd_transfer import inspect_3d_mesh, write_3d_case
from test_cfd_transfer import MESH


CONFIG = """SOLVER= RANS
TIME_DOMAIN= NO
KIND_TURB_MODEL= SA
LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_PREC= ILU
LINEAR_SOLVER_ITER= 10
MGLEVEL= 0
TIME_DISCRE_FLOW= EULER_IMPLICIT
CONV_NUM_METHOD_FLOW= JST
"""
ARCHIVE = Path(__file__).resolve().parents[2] / "validation" / "su2_m6"


def test_measured_peaks_and_scaling():
    with (ARCHIVE / "refinement/memory.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["grid"] for row in rows] == ["F", "X"]
    columns = "cells", "points", "peak_working_set_bytes", "peak_process_commit_bytes"
    assert tuple(tuple(int(row[k]) for k in columns) for row in rows) == resources.M6_SAMPLES
    for cells, nodes, ram, commit in resources.M6_SAMPLES:
        plan = resources.memory_plan(dict(cells=cells, nodes=nodes), CONFIG)
        assert not plan["outside_sample_sizes"] and not plan["different_flux"]
        assert plan["working_set_bytes"] >= ram and plan["commit_bytes"] >= commit
    for cells, nodes in [(5_105_448, 1_040_077), (2_552_724, 2_080_154)]:
        assert resources.memory_plan(dict(cells=cells, nodes=nodes), CONFIG)["working_set_bytes"] >= 2*7_919_005_696


def test_refinement_warning_preserves_current_case(monkeypatch):
    mesh = dict(cells=7_102_527, nodes=2_862_170)
    plan = resources.memory_plan(mesh, CONFIG.replace("TIME_DOMAIN= NO\n", ""))
    assert plan == resources.memory_plan(mesh, CONFIG)
    finer = plan["uniform_refinement_example"]
    assert finer["cells"] == pytest.approx(mesh["cells"] * 1.4**3, abs=1)
    assert finer["outside_sample_sizes"] and not plan["outside_sample_sizes"]
    monkeypatch.setattr(resources, "available_memory", lambda: (30*1024**3, 40*1024**3))
    text = resources.memory_guidance(plan)
    assert "finer mesh would exceed" in text and "Warning." not in text


def test_memory_on_separate_inboard_run():
    folder = ARCHIVE / "inboard"
    with (folder / "memory.csv").open(newline="") as stream:
        measurement, = csv.DictReader(stream)
    with (folder / "workbench.csv").open(newline="") as stream:
        replay, = [r for r in csv.DictReader(stream) if r["variant"] == measurement["variant"]]
    mesh = json.loads((folder / "mesh.json").read_text())
    assert (mesh["cells"], mesh["nodes"]) not in [sample[:2] for sample in resources.M6_SAMPLES]
    assert mesh["sha256"] == measurement["mesh_sha256"]
    assert replay["receipt_sha256"] == measurement["receipt_sha256"]
    plan = resources.memory_plan(mesh, CONFIG)
    for key, actual in (("working_set_bytes", "peak_working_set_bytes"), ("commit_bytes", "peak_process_commit_bytes")):
        assert plan[key] == int(replay[key])
        # Regression check on this particular capture, not an accuracy guarantee.
        assert plan[key] == pytest.approx(int(measurement[actual]), rel=.002)
    assert replay["force_check"] == "needs review" and "newtons" in replay["warnings"]


@pytest.mark.parametrize("key,value", [("TIME_DOMAIN", "YES"), ("SOLVER", "INC_RANS"),
                         ("SOLVER", "EULER"), ("KIND_TURB_MODEL", "SST"), ("MGLEVEL", "1"),
                         ("KIND_TRANS_MODEL", "LM"), ("LINEAR_SOLVER_ITER", "30"),
                         ("LINEAR_SOLVER_PREC", "JACOBI"), ("TIME_DISCRE_FLOW", "RUNGE-KUTTA_EXPLICIT")])
def test_no_estimate_for_other_profiles(key, value):
    plan = resources.memory_plan(dict(cells=3000000, nodes=1300000), CONFIG + f"{key}= {value}\n")
    assert set(plan) == {"unavailable"}
    assert "GiB" not in resources.memory_guidance(plan)


def test_saved_headers_and_separate_limits(monkeypatch):
    mesh = b"% NELEM= 12\nNDIME=3\r\n  NELEM = 2552724 % cells\n% NPOIN=1\nNPOIN=1040077 0\n"
    for free, warning in [((1, 1), "RAM and commit"), ((1, 2**40), "RAM exceeds"),
                          ((2**40, 1), "commit exceeds"), (None, "unknown")]:
        monkeypatch.setattr(resources, "available_memory", lambda: free)
        text = resources.saved_memory_guidance(CONFIG.encode(), mesh)
        assert warning in text and "Extrapolation" not in text
    assert "No memory estimate" in resources.saved_memory_guidance(CONFIG.encode(), b"% NELEM= 1")


def test_review_preflight_save_and_reopen(tmp_path, monkeypatch):
    mesh = tmp_path / "wing.su2"
    mesh.write_text(MESH)
    def build():
        return build_run3d_case(mesh, dict(REF_AREA="1", REF_LENGTH=".7", SOLVER="RANS",
                                        REYNOLDS_LENGTH=".7"), walls=["aircraft"], farfield=["outer"], symmetry=[])
    monkeypatch.setattr(resources, "available_memory", lambda: (0, 0))
    config, audit = build()
    assert "cell_types" not in inspect_3d_mesh(mesh)
    assert audit["mesh"]["cell_types"] == dict(tetrahedra=1, prisms=0, pyramids=0, hexahedra=0)
    assert any("No prism" in w for w in audit["warnings"])
    text = resources.review_text(audit, config)
    assert all(word in text for word in ("Extrapolation", "JST", "exceeds availability"))
    assert build_preflight(mesh, config, audit)["memory_plan"] == audit["memory_plan"]
    path = write_3d_case(tmp_path / "saved", mesh, config, audit)
    monkeypatch.setattr(resources, "available_memory", lambda: (2**40, 2**40))
    assert (config, audit) == build()
    assert json.loads(path.with_name("case.json").read_text()) == audit
    message = resources.saved_memory_guidance(path.read_bytes(), path.with_name("mesh.su2").read_bytes())
    assert message == resources.memory_guidance(audit["memory_plan"], show_refinement=False)
    assert "exceeds availability" not in message
    audit["mesh"]["cells"] += 1
    with pytest.raises(ValueError, match="counts"):
        build_preflight(mesh, config, audit)


@pytest.mark.skipif(not os.getenv("WHISPER_M6_INBOARD_MESH"), reason="Requires the full inboard mesh")
def test_real_mesh_through_ordinary_3d_preflight(monkeypatch):
    """Exercise the production intake, independent of the benchmark case builder."""
    from whisper.qualification.su2_m6 import VARIANTS
    mesh = Path(os.environ["WHISPER_M6_INBOARD_MESH"])
    inputs = dict(SOLVER="RANS", MACH_NUMBER=".8395", AOA="3.06", REF_AREA=".762169",
                  REF_LENGTH=".64607", REYNOLDS_LENGTH=".64607", REYNOLDS_NUMBER="11.72e6",
                  REF_ORIGIN_MOMENT_X=".25", CONV_NUM_METHOD_FLOW="JST")
    config, audit = build_run3d_case(mesh, inputs, walls=["WING"], farfield=["FARFIELD"],
                                     symmetry=["SYMMETRY"])
    assert audit["mesh"]["sha256"] == VARIANTS["cad-series-inboard"][0]
    assert audit["mesh"]["cell_types"] == dict(tetrahedra=841668, prisms=1894970, pyramids=0, hexahedra=0)
    assert not any("No prism" in line for line in audit["warnings"])
    report = build_preflight(mesh, config, audit)
    assert (report["cells"], report["nodes"]) == (2736638, 1106162)
    plan = report["memory_plan"]
    assert plan == audit["memory_plan"] and not plan["outside_sample_sizes"]
    monkeypatch.setattr(resources, "available_memory", lambda: None)
    assert resources.saved_memory_guidance(config.encode(), mesh.read_bytes()) == resources.memory_guidance(
        plan, show_refinement=False)
