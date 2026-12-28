from copy import deepcopy
import os
from pathlib import Path

import pytest

from whisper.qualification import m6_staged_flow as stage
from whisper.qualification import m6_wall_resolution as wall
from whisper.service import write_json


def _study(mesh, count):
    rows = []
    for i, budget in enumerate((1000, 2000)):
        done = i < count
        rows.append(dict(iterations=budget, status="captured" if done else "pending",
                         execution="completed" if done else "not_acquired", error=None,
                         flow=dict(mode="screened_mesh", mesh_screening="passed", native_gates={}) if done else None))
    return dict(cases=rows, status="complete" if count == 2 else "incomplete",
                source_receipt_sha256=mesh, iteration_sensitivity="passed" if count == 2 else "blocked")


@pytest.fixture
def simulated(tmp_path, monkeypatch):
    """Check orchestration separately from native screening and solver tests."""
    events, states = [], {}
    profile = "compact20"
    recovery = stage.recovery
    controls = dict(runtime={"bin": "a" * 64}, surface_sha256="b" * 64)
    matrix = dict(selectable=[profile], meshes={profile: dict(status="eligible", receipt_sha256=profile)},
                  controls=controls)
    monkeypatch.setattr(recovery, "review", lambda _: matrix)
    monkeypatch.setattr(recovery, "definition", lambda _: recovery.plans(recovery.baseline()))
    monkeypatch.setattr(recovery, "native_only", lambda _: None)

    def acquire(path, plan, **kw):
        assert plan.layer_profile == profile and plan.mesh_profile == path.name
        assert plan.mode == "mesh"
        events.append("mesh " + path.name)
        path.mkdir(parents=True)

    def screen(path, request):
        return controls, dict(status="eligible", receipt_sha256=path.name)

    def prepare(source, plan, work, **kw):
        assert plan.diagnostic is False
        (work / "definition").mkdir(parents=True)
        write_json(work / "definition/plan.json", plan.model_dump(mode="json"))
        states[work] = _study(source.name, 0)

    def advance(work, **kw):
        assert kw["max_cases"] == 1
        previous = states[work]
        n = 1 + sum(r["status"] == "captured" for r in previous["cases"])
        events.append("solve " + work.name + " " + str(n * 1000))
        states[work] = _study(previous["source_receipt_sha256"], n)
        return states[work]

    def export(work, target, **kw):
        target.mkdir(parents=True)
        states[target] = deepcopy(states[work])

    monkeypatch.setattr(recovery, "acquire_wing", acquire)
    monkeypatch.setattr(recovery, "inspect_mesh_capture", screen)
    monkeypatch.setattr(stage.flow, "prepare_wing_flow_study", prepare)
    monkeypatch.setattr(stage.flow, "advance_wing_flow_study", advance)
    monkeypatch.setattr(stage.flow, "export_wing_flow_study", export)
    monkeypatch.setattr(stage.flow, "inspect_wing_flow_study", lambda p: states[p])
    monkeypatch.setattr(stage.sensitivity, "compare", lambda _: {"grid_convergence_index": "not_assessed"})
    return tmp_path, profile, events, states


def test_review_resume_and_full_order(simulated):
    root, profile, events, _ = simulated
    assert stage.run(root, profile)["next_action"] == "solve baseline 1000"
    assert events == [] and not (root / "flow").exists()
    assert stage.run(root, profile, limit=1)["next_action"] == "solve baseline 2000"
    assert stage.run(root, profile, limit=1)["next_action"] == "mesh background_medium"
    result = stage.run(root, profile, limit=11)
    assert result["status"] == "compared" and result["numerical_qualification"] == "blocked"
    assert stage.run(root, profile)["status"] == "compared"
    assert stage.run(root, profile, limit=11)["acquired"] == 0
    assert len(events) == 11
    assert events[:4] == ["solve baseline 1000", "solve baseline 2000",
                          "mesh background_medium", "solve background_medium 1000"]
    assert events[-1] == "solve expanded_domain 2000"


def test_no_screened_mesh_no_run(simulated):
    root, _, events, _ = simulated
    with pytest.raises(ValueError, match="screened profile"):
        stage.run(root, "baseline", limit=11)
    assert events == []


@pytest.mark.parametrize("fault", ["failed", "diagnostic", "iteration", "snapshot", "mesh"])
def test_interruption_or_mismatch_prevents_further_solves(simulated, fault):
    root, profile, events, states = simulated
    stage.run(root, profile, limit=2)
    study = states[root / "flow" / profile / "studies/baseline"]
    if fault == "failed":
        study["cases"][0]["execution"] = "failed"
    elif fault == "diagnostic":
        study["cases"][1]["flow"]["mode"] = "diagnostic"
    elif fault == "iteration":
        study["iteration_sensitivity"] = "blocked"
    elif fault == "snapshot":
        study["cases"][1]["flow"]["native_gates"] = {"reference_cp": False}
    else:
        study["source_receipt_sha256"] = "another"
    if fault in ("snapshot", "mesh"):
        with pytest.raises(ValueError):
            stage.run(root, profile, limit=11)
    else:
        assert stage.run(root, profile, limit=11)["status"] == "blocked"
    assert len(events) == 2


def test_failed_grid_does_not_reach_solver(simulated, monkeypatch):
    root, profile, events, _ = simulated
    original = stage.recovery.inspect_mesh_capture

    def failed(path, request):
        controls, row = original(path, request)
        return controls, row | {"status": "blocked"}

    monkeypatch.setattr(stage.recovery, "inspect_mesh_capture", failed)
    assert stage.run(root, profile, limit=11)["status"] == "blocked"
    assert events[-1] == "mesh background_medium" and len(events) == 3


def test_wall_bands_use_face_area_and_do_not_fill_unsupported_faces():
    rows = [dict(area_m2=a, eta=eta, layer_count=n, y_plus=y, first_cell_height_m=.01, face_id=i)
            for i, (a, eta, n, y) in enumerate([(1, 0, 0, 5), (3, .3, 0, 1), (2, .5, 9, 4), (1, 1, 10, 1)])]
    sample = dict(rows=rows, native_wall_faces=5, measured_wall_faces=4, geometry_issues=[dict(face_id=4)],
                  regions=[dict(span_bounds=[0, 1], faces=4, area_m2=7),
                           dict(span_bounds=[.5, 1], faces=2, area_m2=3)], y_plus_band=[0, 1])
    result = wall.distribution(sample)
    assert result["unsupported_faces"] == 1
    assert result["regions"][0]["no_layers"]["y_plus"]["area_weighted_mean"] == 2
    assert result["regions"][1]["no_layers"] is None
    assert result["regions"][1]["ten_or_more"]["faces"] == 1
    assert result["regions"][1]["below_target"]["faces"] == 1
    rows[1]["y_plus"] = None
    with pytest.raises(ValueError, match="Missing"):
        wall.distribution(sample)
    rows[1]["face_id"] = 4
    with pytest.raises(ValueError, match="exactly once"):
        wall.distribution(sample)


def test_native_report():
    if not os.environ.get("WHISPER_WING_REPLAY"):
        pytest.skip("Requires the retained 1000-iteration M6 solve.")
    result = wall.report(Path(os.environ["WHISPER_WING_REPLAY"]))
    assert result["iterations"] == 1000 and result["wall"]["unsupported_faces"] == 51
    overall = result["wall"]["regions"][0]
    assert overall["no_layers"]["faces"] == 5771
    assert overall["below_target"]["y_plus"]["area_weighted_mean"] == pytest.approx(57.36525436)
    assert overall["ten_or_more"] is None and not result["gates"]["full_wall"]
