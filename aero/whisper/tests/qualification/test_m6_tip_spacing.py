"""Checks for matched tip experiments and the provenance of the two reduced runs."""
import csv
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

from whisper.qualification import m6_interior as core, m6_tip_normal as normal, su2_m6
from whisper.qualification.capture import digest, verify
from whisper.qualification.m6_decision import MAX_PEAK, POLICY
from whisper.qualification.m6_mixed import read_grid
from whisper.qualification.m6_surface import SEMISPAN

BASE = Path(__file__).resolve().parents[2]
ROOT = BASE/"validation/su2_m6/tip-spacing"
spec = importlib.util.spec_from_file_location("chain", BASE/"scripts/audit_m6_record_chain.py")
chain = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chain)


def read(name):
    with (ROOT/name).open(newline="") as f:
        return list(csv.DictReader(f))


def test_shared_parent_and_disjoint_changes():
    a, b = [json.loads((ROOT/k/"mesh.json").read_bytes()) for k in ("core2", "normal")]
    parent = json.loads((ROOT.parent/"tip-core/mesh.json").read_bytes())
    assert a["parent"] == b["parent"] == parent["sha256"] == su2_m6.VARIANTS[core.TIP_CORE][0]
    assert a["before"] == parent["after"]
    assert a["after"]["median_mm"] < a["before"]["median_mm"] and a["pass_number"] == 2
    assert a["unchanged_prisms"] == b["type_13_cells"] == parent["type_13_cells"]
    assert b["nodes"] == parent["nodes"] and b["cells"] == parent["cells"]
    assert b["minimum_changed_eta"] > .96 and b["full_columns"] > 0
    assert b["moved_nodes"] == 22*(b["full_columns"]+b["transition_columns"])
    assert b["median_edge_um_after"]/b["median_edge_um_before"] == pytest.approx(.425/.60)
    for mesh, name in [(a, core.TIP_FINER), (b, normal.TIP_NORMAL)]:
        assert su2_m6.VARIANTS[name] == (mesh["sha256"], (mesh["wing_nodes"], mesh["wing_faces"], 3))
        assert mesh["type_10_minimum_jacobian"] > 0 and mesh["type_13_minimum_jacobian"] > 0
        assert mesh["layers"] == parent["layers"] == 23


def sample():
    # Three complete columns and one shared edge. The first three nodes
    # are fully weighted, while the fourth falls outside the patch.
    eta = np.array([.98,.98,.99,.96])
    y = eta*SEMISPAN
    x = .57735*y + (.810492-.29642*y)*[.16,.17,.16,.17]
    points = np.vstack([np.column_stack([x, y, np.full(4,.02+.0001*i)]) for i in range(24)])
    faces = np.array([[0,1,2], [1,3,2]])
    blocks = np.vstack([np.c_[faces+i*4, faces+(i+1)*4] for i in range(23)])
    return points, {13:blocks, 10:np.array([[0, 1, 2, 3]])}, {"WING":{5:faces}}


@pytest.mark.parametrize("tag,variant", [("core2", core.TIP_FINER), ("normal", normal.TIP_NORMAL)])
def test_matched_loads_and_independent_mass_receipts(tag, variant):
    source, *children = read("summary.csv")
    assert source == read("../tip-core/summary.csv")[-1]
    result, = [r for r in children if r["variant"] == variant+"-matched"]
    mesh = json.loads((ROOT/tag/"mesh.json").read_bytes())
    assert source["mesh_sha256"] == mesh["parent"] and result["mesh_sha256"] == mesh["sha256"]
    assert result["rows"] == source["rows"] == "1201"
    assert result["drag_converged"] == result["preliminary_history_passed"] == "True"
    parts = [r for r in read("load-change.csv") if r["trial"] == variant]
    assert [r["region"] for r in parts] == ["target", "other_tip", "inboard"]
    assert all(r["control"] == core.TIP_CORE for r in parts)
    assert sum(int(r["nodes"]) for r in parts) == mesh["wing_nodes"]
    assert sum(float(r["pressure_counts"]) for r in parts) == pytest.approx(
        1e4*(float(result["pressure_CD"])-float(source["pressure_CD"])), abs=1e-8)
    moments = {r["receipt_sha256"]: float(r["pressure_cmy"]) for r in read("pitch.csv")}
    budget, = [r for r in read("pitch.csv") if r["variant"] == variant]
    assert budget["reference"] == core.TIP_CORE
    assert float(budget["delta_force_cmy"])+float(budget["delta_arm_cmy"]) == pytest.approx(
        moments[result["receipt_sha256"]]-moments[source["receipt_sha256"]], abs=1e-11)
    assert sum(float(r["pressure_cmy"]) for r in parts) == pytest.approx(
        moments[result["receipt_sha256"]]-moments[source["receipt_sha256"]], abs=1e-11)
    verify(ROOT/tag/"decision", POLICY)
    decision = json.loads((ROOT/tag/"decision/decision.json").read_bytes())
    assert not decision["qualified"] and not decision["anvil_eligible"]
    assert set(decision["blockers"]) == {"grid", "pressure", "domain"}
    candidate = decision["candidate"]
    assert candidate["variant"] == variant and candidate["receipt_sha256"] == result["receipt_sha256"]
    mass = decision["gates"]["mass"]
    flux, = read(f"{tag}/flux-summary.csv")
    assert mass["status"] == "passed"
    assert mass["parent_receipt"] == flux["parent_receipt"] == candidate["receipt_sha256"]
    history = read(f"{tag}/flux-history.csv")
    assert [int(r["iteration"]) for r in history] == list(range(20))
    assert max(float(r["imbalance"]) for r in history) == mass["max_imbalance"] < float(flux["mass_limit"])
    review = json.loads((ROOT/tag/"wall-review.json").read_bytes())
    assert review["source_sha256"] == mesh["sha256"] and review["receipt_sha256"] == result["receipt_sha256"]
    wall = review["coverage"]["markers"]["WING"]
    assert wall["depth"] == [dict(layers=23, faces=86750, area=1.)]
    assert wall["peak_y_plus"] == float(result["yplus_max"]) < 1
    assert wall["y_plus_area"] == wall["requested_area"] == 1
    patch, taper = [r for r in read("tip-wall.csv") if r["variant"] == variant]
    geometry = json.loads((ROOT/"normal/mesh.json").read_bytes())
    assert int(patch["nodes"]) == geometry["full_columns"] == int(parts[0]["nodes"])
    assert int(taper["nodes"]) == geometry["transition_columns"]
    assert float(patch["peak_abs_cp"]) == float(parts[0]["peak_abs_cp"])
    expected = geometry["first_ratio"] if tag == "normal" else 1.
    assert float(patch["p05_ratio"]) < expected < float(patch["p95_ratio"])
    assert abs(float(patch["median_ratio"])-expected) < .01
    pressure = decision["gates"]["pressure"]
    assert pressure["passed"] == int(result["passed_sections"])
    expected_misses = [.9, .99] if tag == "core2" else [.9]
    assert [(r["eta"], r["side"]) for r in pressure["misses"]] == [(eta, "upper") for eta in expected_misses]


def test_original_tap_assignments_and_shock_bracket():
    baseline = read("../tip-core/taps.csv")
    def identity(rows):
        return [(r["eta"], r["side"], r["tap"], r["x_over_c"], r["experiment"]) for r in rows]
    original = identity([r for r in baseline if r["variant"] == core.TIP_CORE+"-matched"])
    assert len(original) == 272 and len({(row[0], row[2]) for row in original}) == 271
    spacing = read("registration/spacing.csv")
    patches = [dict(r, variant="") for r in spacing if r["variant"] == core.TIP_CORE+"-matched"]
    for run in read("summary.csv"):
        def select(data):
            return [r for r in data if r["variant"] == run["variant"]]
        assert patches == [dict(r, variant="") for r in select(spacing)] and patches
        rows = select(read("taps.csv"))
        assert identity(rows) == original
        sections = select(read("sections.csv"))
        assert sum(r["passed"] == "True" for r in sections) == int(run["passed_sections"])
        for section in sections:
            branch = [r for r in rows if (r["eta"], r["side"]) == (section["eta"], section["side"])]
            peak = max(abs(float(r["su2"])-float(r["experiment"])) for r in branch)
            assert peak == pytest.approx(float(section["peak_abs_error"]))
        nose, = select(read("registration/nose-bounds.csv"))
        assert float(nose["best_peak_within_first_tenth"]) > MAX_PEAK
        bracket, = [r for r in select(read("registration/shock-bracket.csv")) if r["code"] == "SU2"]
        tip = {r["tap"]: r for r in rows if r["eta"] == "0.99" and r["side"] == "upper"}
        for name, prefix in [("su2", "nominal"), ("experiment", "observed")]:
            a, b, c = (float(tip[k][name]) for k in ("37", "36", "35"))
            assert (b-a)/(c-a) == pytest.approx(float(bracket[prefix+"_fraction_by_36"]))


def test_normal_only_retains_endpoints_columns_and_all_connectivity():
    parent = sample()
    xyz, facts = normal.redistribute(parent)
    assert facts["moved_nodes"] == 22*3 and facts["full_columns"] == 3
    assert np.array_equal(parent[0][3::4], xyz[3::4])
    assert np.array_equal(parent[0][[0,1,2,-4,-3,-2]], xyz[[0,1,2,-4,-3,-2]])
    assert normal.check_normal(parent, (xyz,*parent[1:])) == facts
    xyz[4,0] += 1e-9
    with pytest.raises(ValueError, match="Unexpected"):
        normal.check_normal(parent, (xyz,*parent[1:]))
    parent[1][10][0,0] = 4
    with pytest.raises(ValueError, match="boundary"):
        normal.redistribute(parent)


def test_local_wall_quantities_use_the_same_vertices():
    xyz = sample()[0][:4].copy()
    xyz[-1, 0] += .57735*.007*SEMISPAN
    xyz[-1, 1] += .007*SEMISPAN
    field = (xyz, np.ones(4), np.ones(4), np.zeros_like(xyz))
    trial = xyz, np.arange(4.), np.array([.5,.6,.7,.9]), np.ones_like(xyz)
    base, taper = normal.wall_response(field, trial)
    assert (base["nodes"], taper["nodes"]) == (3, 1)
    assert base["median_ratio"] == .6 and taper["median_ratio"] == .9
    assert base["max_delta_cf_vector"] == pytest.approx(3**.5)
    with pytest.raises(ValueError, match="ordered"):
        list(normal.wall_response(field, (xyz[::-1], *trial[1:])))


def test_mislabelled_mesh_rejected(tmp_path):
    source = tmp_path/"unknown.su2"
    source.write_text("unknown")
    for f in (normal.normal_grid, lambda s,t: core.interior_grid(s,t,core.TIP_FINER)):
        with pytest.raises(ValueError, match="pinned"):
            f(source,tmp_path/"grid.su2")


def test_run_headers_rounding_and_three_tap_drop():
    headers = read("records/headers.csv")
    for case, run in (("2308","308"),("2565","565")):
        h = [r for r in headers if r["file_test"] == case]
        assert {r["zone_run"] for r in h} == {run}
        assert [int(r["taps"]) for r in h] == [34]*4+[45]*3
    assert sum(int(r["count"]) for r in read("records/rounding.csv")) == 271
    assert all(int(r["outside_half_increment"]) == 0 for r in read("records/rounding.csv"))
    pairs = read("records/port-intervals.csv")
    for r in pairs:
        assert float(r["cp1"])-float(r["cp2"]) == pytest.approx(float(r["difference"]))
        if r["first"] != "1":
            continue
        other, = [s for s in pairs if s["station"] == r["station"] and s["test"] == r["test"]
                  and s["first"] == "45"]
        assert float(r["fraction_1_to_44"])+float(other["fraction_1_to_44"]) == pytest.approx(1)
        assert float(r["fraction_1_to_44"]) > .99 if r["station"] == "5" else (
            .47 < float(r["fraction_1_to_44"]) < .56)


@pytest.mark.skipif(not os.getenv("WHISPER_M6_TIP_SPACING"), reason="Native runs and original pressure files")
def test_pinned_tunnel_file_replay():
    for name, rows in chain.inventory(Path(os.environ["WHISPER_M6_TIP_SPACING"])).items():
        assert [{k: str(v) for k,v in r.items()} for r in rows] == read(f"records/{name}.csv")


@pytest.mark.skipif(not os.getenv("WHISPER_M6_TIP_SPACING"), reason="Full M6 grids")
@pytest.mark.parametrize("tag,check", (("core2", lambda a,b: core.check_interior(a,b,tip=True)),
                                      ("normal", normal.check_normal)))
def test_serialized_grids(tag, check):
    root = Path(os.environ["WHISPER_M6_TIP_SPACING"])
    record = json.loads((ROOT/tag/"mesh.json").read_bytes())
    def load(name, pin):
        path = root/f"series-tip-{name}-run"/su2_m6.MESH
        assert digest(path) == pin
        return read_grid(path)
    parent = load("core",record["parent"])
    child = load(tag,record["sha256"])
    info = check(parent, child)
    if tag == "normal":
        changed = np.any(child[0] != parent[0], axis=1)
        assert int(changed.sum()) == record["moved_nodes"]
        ids = np.unique(parent[2]["WING"][5].ravel(), return_index=True)
        first = parent[1][13][:record["wing_faces"],3:].ravel()[ids[1]]
        # The VTU patch classification must match the genuinely moved columns.
        weights = normal.weight(parent[0][ids[0]].astype(np.float32).astype(float))
        assert np.array_equal(changed[first], weights > 0)
        assert np.count_nonzero(weights >= 1-1e-12) == record["full_columns"]
    for key, value in info.items():
        assert record[key] == value
