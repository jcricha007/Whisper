"""Local checks of the M6 policy and optional replay of real Windows receipts."""
import os
from pathlib import Path

import pytest

from whisper.qualification import m6_decision as d, m6_flux, m6_registration as reg, su2_m6
from whisper.qualification.capture import read_json, seal, verify
from whisper.qualification.m6_drag import sensitivity


def sample(name="cad-refined", level=0):
    """Manufactured review data only, never accepted by the production CLI."""
    mesh, (_, faces, _) = d.VARIANTS[name]
    stacks, intervals, sections = [], [], []
    for i, eta in enumerate(d.SPAN_LIMITS):
        stacks.append(dict(eta_start=eta, faces=faces//8 + int(i < faces % 8),
                           area_m2=.1, layers=20+level, first_mean_m=1e-6/2**level, first_min_m=1e-7))
        intervals.append(dict(eta_start=eta, nodes=5, area_m2=.1, fraction_le_one=.99))
        if i:
            n = 20 if i <= 3 else 19
            for side in ("upper", "lower"):
                sections.append(dict(eta=eta, side=side, taps=[(j/n, 0, .01) for j in range(n)],
                                     samples=n, reference_count=n, coverage=1., passed=True, peak=.3, rmse=.15))
    q = (1.16, 1.04, 1.01)[level]
    return dict(variant=name, mesh_sha256=mesh, matched=True, rows=1201, recipe="tunnel",
                configuration_sha256="same", receipt_sha256=name, jst_fourth=.02, threads=None,
                execution={"sha256": m6_flux.STOCK}, warnings=[], marker_mass={},
                wall=dict(nodes=40, intervals=intervals, maximum=1.5, prism_stacks=stacks),
                spatial=[dict(name=s, passed=True) for s in d.EQUATIONS], criteria={},
                history_failures=[], drag_converged=True, preliminary_history_passed=True, density_drop=3.,
                cl=.27*q, cd=.019*q, cmy=-.09*q, sections=sections, passed_sections=14,
                surface_loads=dict(max_absolute_difference=1e-5, reference_area_m2=reg.TMR_AREA,
                                   pressure={"CD": .014*q}, friction={"CD": .005*q}),
                boundary_balance=dict(volume_cells=1000*8**level, bounds_m=[0]*3+[1]*3,
                                      farfield_nodes=100*(level+1)))


@pytest.mark.parametrize("gate", d.GATES)
def test_no_waivers(gate):
    gates = {k: d._gate(True) for k in d.GATES}
    good = d._decision(gates)
    assert good["qualified"] and not good["anvil_eligible"] and good["physical_validation"] == "not_assessed"
    for replacement in (d._missing("absent"), d._gate(False)):
        hold = d._decision({**gates, gate: replacement})
        assert not hold["qualified"] and hold["blockers"] == [gate]
    del gates[gate]
    with pytest.raises(ValueError, match="inventory"):
        d._decision(gates)


def test_local_admission():
    r = sample()
    assert all(g["status"] == "passed" for g in d._local(r).values())
    for change in (dict(threads=6), dict(jst_fourth=.01), dict(recipe="tmr"), dict(matched=False),
                   dict(mesh_sha256="unknown"), dict(execution={"sha256": "observer"})):
        assert d._local({**r, **change})["identity"]["status"] == "failed"
    assert d._local(sample("cad-closure"))["identity"]["status"] == "failed"
    assert d._local(dict(r, warnings=["WARNING distorted elements"]))["mesh"]["status"] == "failed"
    r["wall"]["intervals"][-1]["fraction_le_one"] = .989
    r["wall"]["prism_stacks"][0]["layers"] = 9
    r["spatial"].pop()
    r["surface_loads"]["max_absolute_difference"] = .000011
    r["sections"][0]["peak"] = .301
    gates = d._local(r)
    assert {k for k, g in gates.items() if g["status"] == "failed"} == {
        "mesh", "wall", "history", "loads", "pressure"}
    r["sections"][0]["peak"] = .30
    r["sections"][1]["taps"].pop()
    assert d._local(r)["pressure"]["status"] == "failed"


def test_domain_requires_exact_interior_and_both_shells():
    trio = [sample(name) for name in ("cad-refined", "cad-far2", "cad-far4")]
    assert d._domain(trio)["status"] == "passed"
    assert d._domain([sample("cad-volume"), *trio[1:]])["status"] == "failed"
    assert d._domain(trio[::-1])["status"] == "failed"
    for key, value in [("configuration_sha256", "other"), ("rows", 1202), ("cl", .01), ("cmy", -.1)]:
        assert d._domain([*trio[:2], dict(trio[2], **{key: value})])["status"] == "failed"
    trio[2]["sections"][0]["taps"][0] = (0, 0, .031)
    assert d._domain(trio)["status"] == "failed"
    trio[2]["sections"][0]["taps"][0] = (0, .02, .01)
    with pytest.raises(ValueError, match="support"):
        d._domain(trio)


def family():
    return [sample(n, i) for i, n in enumerate(("cad-core", "cad-refined", "cad-fine"))]


def test_grid_refuses_repeat_local_and_domain_changes(tmp_path):
    for name in ("cad-series-inboard", "cad-series-fixed", "cad-series-interior", "cad-series-interior2",
                 "cad-series-tip", "cad-series-tip-core", "cad-series-tip-core2", "cad-series-tip-normal"):
        local = [sample(n, i) for i, n in enumerate(("cad-series-m", "cad-series-f", name))]
        assert "systematic" in d._grid(local, 1., tmp_path)["reason"]
    for key, value in [("volume_cells", 8001), ("bounds_m", [0]*6), ("farfield_nodes", 200)]:
        trio = family()
        trio[2]["boundary_balance"][key] = value
        assert d._grid(trio, 1., tmp_path)["status"] == "failed"
    trio = family()
    assert d._grid([trio[0]]*3, 1., tmp_path)["status"] == "failed"
    trio[-1]["wall"]["prism_stacks"][1]["layers"] = 21
    assert d._grid(trio, 1., tmp_path)["status"] == "failed"
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("names", [("cad-core", "cad-refined", "cad-fine"),
                                   ("cad-series-c", "cad-series-m", "cad-series-f"),
                                   ("cad-series-m", "cad-series-f", "cad-series-x")])
def test_grid_manufactured_with_pinned_worker(tmp_path, names):
    pytest.importorskip("pyGCS")
    check = d._grid([sample(n, i) for i, n in enumerate(names)], 1., tmp_path)
    assert check["status"] == "passed", check
    for result in check["checks"].values():
        assert result["order"] == pytest.approx(2.)
        assert result["fine_gci"] == pytest.approx(1.25*(.03/1.01)/3)


def test_grid_rejects_oscillations_and_failed_worker(tmp_path, monkeypatch):
    trio = family()
    trio[2]["cd"] = trio[0]["cd"]
    monkeypatch.setattr(d.pygcs, "execute", lambda *args: None)
    monkeypatch.setattr(d.pygcs, "inspect_result", lambda *args, **kw: dict(accepted=False, reason="worker"))
    report = d._grid(trio, 1., tmp_path)
    assert report["status"] == "failed" and "Nonmonotone" in report["checks"]["CD"]["reason"]
    assert report["checks"]["CL"]["reason"] == "worker"


def test_grid_records_rejected_order_without_accepting_gci(tmp_path, monkeypatch):
    monkeypatch.setattr(d.pygcs, "execute", lambda *args: None)
    monkeypatch.setattr(d.pygcs, "inspect_result", lambda *args, **kw: dict(
        accepted=False, worker_emitted_diagnostics=False, order_equation_defect=.02))
    result = d._grid(family(), 1., tmp_path)
    assert result["status"] == "failed"
    assert result["checks"]["pressure_CD"]["order_equation_defect"] == .02
    assert "fine_gci" not in result["checks"]["pressure_CD"]


def test_actual_x_spacing_rejects_premature_order_on_exact_power_law(tmp_path):
    """The signed stopping test can exit early even on these near-uniform spacings."""
    pytest.importorskip("pyGCS")
    cells = [7102527, 2552724, 898221]
    exact = 1.7
    inputs = dict(dimension=3, simulation_order=2, volume=3490.2, cells=cells,
                  solution=[1+.1*(cells[0]/n)**(exact/3) for n in cells])
    d.pygcs.execute(inputs, tmp_path)
    result = d.pygcs.inspect_result(tmp_path, inputs)
    assert not result["worker_emitted_diagnostics"]
    assert result["native"]["values"]["apparent_order"] == pytest.approx(1.7000464974, abs=1e-9)
    assert result["order_equation_defect"] > 4e-5
    assert not result["accepted"]


def test_expanded_interiors_cannot_replace_systematic_levels(tmp_path):
    skipped = [sample("cad-series-"+suffix, i) for i, suffix in enumerate("cfx")]
    assert "consecutive" in d._grid(skipped, 1., tmp_path)["reason"]
    trio = [sample("cad-series-"+suffix) for suffix in ("f", "f2", "f4")]
    assert d._domain(trio)["status"] == "passed"
    assert d._domain([sample(), *trio[1:]])["status"] == "failed"
    assert "consecutive" in d._grid(trio, 1., tmp_path)["reason"]
    assert not list(tmp_path.iterdir())


def test_series_tracks_peak_and_all_outside_limit():
    from whisper.qualification.m6_family import LEVELS, EXTENSIONS, tap_changes
    systematic = [sample(name) for name in LEVELS]
    changes = list(tap_changes(systematic))
    assert len(changes) == 42 and changes[-1]["variant"] == "cad-series-x"
    runs = systematic[:3] + [sample(name) for name in EXTENSIONS]
    runs[1]["sections"][0]["taps"][1] = (.05, 0., .08)
    data = list(tap_changes(runs))
    assert len(data) == 56 and sum(r["above_limit"] for r in data) == 2
    assert data[0]["x_over_c"] == .05 and data[0]["peak_abs_change"] == pytest.approx(.07)
    with pytest.raises(ValueError, match="order"):
        list(tap_changes(runs[::-1]))
    runs[1]["sections"][0]["taps"][1] = (.051, 0., .08)
    with pytest.raises(ValueError, match="support"):
        list(tap_changes(runs))


def test_missing_inputs_tamper_and_freshness(tmp_path, monkeypatch):
    parent = tmp_path/"case"
    parent.mkdir()
    (parent/"data").write_text("test")
    seal(parent, "test")
    monkeypatch.setattr(d, "review", lambda path: sample())
    with pytest.raises(ValueError, match="outside"):
        d.qualify(parent, parent/"results")
    out = tmp_path/"result"
    result = d.qualify(parent, out)
    assert result["blockers"] == ["mass", "grid", "domain"]
    assert result == read_json(out/"decision.json")
    verify(out, d.POLICY)
    with pytest.raises(ValueError, match="fresh"):
        d.qualify(parent, out)
    (parent/"data").write_text("changed")
    with pytest.raises(ValueError):
        d.qualify(parent, tmp_path/"changed")
    assert not (tmp_path/"changed"/"receipt.json").exists()


def test_sa_neg_controls():
    cfg = (b"KIND_TURB_MODEL= SA\nCONV_STARTITER= 10\nITER= 999999\nMACH_NUMBER= 0.8395\n"
           b"FREESTREAM_TEMPERATURE= 288.15\nREYNOLDS_NUMBER= 11.72E6\nREYNOLDS_LENGTH= 0.64607\n"
           b"MU_T_REF= 273.15\nSUTHERLAND_CONSTANT= 110.4\n")
    negative, tmr = [su2_m6.reporting_config(cfg, False, matched=True, mass=True, recipe=s)
                     for s in ("negative", "tmr")]
    assert b"NEGATIVE, WITHFT2" in negative and b"MACH_NUMBER= 0.8395" in negative
    assert b"MACH_NUMBER= 0.84" in tmr and b"REYNOLDS_LENGTH= 0.810491484086" in tmr
    assert m6_flux.mass_scale("negative") == pytest.approx(324.587, abs=.001)
    assert m6_flux.mass_scale("tmr") == pytest.approx(332.552459, abs=.001)
    with pytest.raises(ValueError):
        su2_m6.reporting_config(cfg, False, matched=True, recipe="negative")
    with pytest.raises(ValueError):
        su2_m6.reporting_config(cfg+cfg, False, matched=True, mass=True, recipe="tmr")
    with pytest.raises(ValueError, match="recipes"):
        sensitivity(sample(), dict(sample(), recipe="negative"))


def test_flow_control_normalization():
    trio = [dict(sample(), recipe=k) for k in ("tmr", "negative", "tunnel")]
    for r in trio:
        r["surface_loads"]["reference_area_m2"] *= 2
    rows = list(reg.flow_controls(trio))
    assert rows[0]["recipe"] == "tunnel"
    r = trio[-1]
    assert rows[0]["CL"] == pytest.approx(2*r["cl"])
    assert rows[0]["CMy_origin"] == pytest.approx(
        2*(.64607*r["cmy"]-.25*(reg.COS*r["cl"]+reg.SIN*r["cd"]))/reg.TMR_MAC)
    assert rows[2]["pressure_change_counts"] == 0.
    for bad in (trio[1:], [*trio[:2], trio[1]], [*trio[:2], dict(r, mesh_sha256="different")]):
        with pytest.raises(ValueError):
            list(reg.flow_controls(bad))


@pytest.mark.parametrize("case", ["mid", "volume", "domain"])
def test_checked_in_evidence(case):
    root = Path(__file__).parents[2]/"validation/su2_m6/criteria"/case
    verify(root, d.POLICY)
    report = read_json(root/"decision.json")
    assert report["decision"] == "hold" and report["qualified"] is False
    assert report["blockers"] == d._decision(report["gates"])["blockers"]
    assert report["gates"]["pressure"]["status"] == "failed"
    if case == "domain":
        changes = report["gates"]["domain"]["changes"]
        assert all(c["relative"]["CD"] < d.MAX_RELATIVE_DOMAIN_CHANGE < c["relative"]["CL"]
                   for c in changes)
    elif case == "volume":
        assert max(report["gates"]["grid"]["ratios"]) < d.GRID.minimum_refinement_ratio


def test_fourth_grid_archive():
    folder = Path(__file__).parents[2]/"validation/su2_m6/refinement"
    verify(folder/"decision", d.POLICY)
    result = read_json(folder/"decision/decision.json")
    assert result["candidate"]["mesh_sha256"] == read_json(folder/"mesh.json")["sha256"] == d.VARIANTS["cad-series-x"][0]
    assert result["blockers"] == ["pressure", "grid", "domain"] and not result["qualified"]
    gates = result["gates"]
    assert gates["domain"]["status"] == "missing"
    assert gates["mass"]["mass_passed"] and gates["mass"]["samples"] == 20
    assert [s["eta"] for s in gates["pressure"]["misses"]] == [.20, .90]
    assert gates["grid"]["peak_cp_change"] > d.MAX_CP_CHANGE
    for key, check in gates["grid"]["checks"].items():
        root = folder/"decision"/"pygcs"/key
        inputs = read_json(root/"input.json")
        assert inputs["solution"] == check["values"][::-1]
        replay = d.pygcs.inspect_result(root, inputs)
        assert not replay["accepted"] and "fine_gci" not in check
        assert replay["order_equation_defect"] == pytest.approx(check["order_equation_defect"])


@pytest.mark.skipif(not os.getenv("WHISPER_M6_DECISION_REPLAY"), reason="external M6 receipt set")
def test_native_decision_and_controls(tmp_path):
    root = Path(os.environ["WHISPER_M6_DECISION_REPLAY"])
    mid = root/"phase-mid-run"
    result = d.qualify(mid, tmp_path/"mid", flux=root/"flux-replays"/mid.name)
    assert result["blockers"] == ["pressure", "grid", "domain"]
    assert [s["eta"] for s in result["gates"]["pressure"]["misses"]] == [.90, .99]
    assert result["gates"]["mass"]["samples"] == 20
    reports = [d.review(root/f"phase-{k}-run") for k in ("mid", "neg", "tmr")]
    assert len(list(reg.flow_controls(reports))) == 3
    assert all(d._local(r)["identity"]["status"] == "failed" for r in reports[1:])
