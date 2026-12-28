"""Manufactured solver logs and mesh fields, real capture and replay code."""
import json

import pytest
from typer.testing import CliRunner

from test_wing_flow import native_fixture  # noqa: F401
from whisper.qualification import wing_flow_study as study
from whisper.qualification.cli import app
from whisper.qualification.wing_campaign import review_campaign, _wall_summary


def export(fixture, tmp_path, diagnostic=False, count=2):
    root, snapshot = tmp_path / "work", tmp_path / "snapshot"
    plan = study.WingFlowStudyPlan(iterations=[80, 160], diagnostic=diagnostic)
    study.prepare_wing_flow_study(fixture.root, plan, root)
    study.advance_wing_flow_study(root, max_cases=count)
    study.export_wing_flow_study(root, snapshot)
    return snapshot


@pytest.mark.parametrize("diagnostic", [False, True])
def test_review_keeps_iteration_and_qualification_separate(native_fixture, tmp_path, diagnostic):
    snapshot = export(native_fixture, tmp_path, diagnostic)
    before = len(native_fixture.calls)
    review = review_campaign(snapshot)
    assert review["iteration_sensitivity"] == ("blocked" if diagnostic else "passed")
    assert review["numerical_qualification"] == "blocked"
    assert review["grid_sensitivity"] == review["domain_sensitivity"] == "not_assessed"
    assert review["comparisons"][0]["budgets"] == [80, 160]
    for case in review["cases"]:
        evidence = case["evidence"]
        assert evidence["wall"]["y_plus"]["maximum"] == .5
        assert evidence["wall"]["first_cell_height_m"] is None
        assert evidence["boundary_flux"]["passed"]
        assert evidence["cp_sections"] == [{"eta": .2, "side": "upper"}]
        assert {"p", "Ux", "Uy", "Uz", "k", "h", "omega"} <= evidence["history"]["tail_maxima_by_equation"].keys()
    result = CliRunner().invoke(app, ["review-wing-campaign", str(snapshot)])
    assert result.exit_code == 0 and json.loads(result.stdout) == review
    assert len(native_fixture.calls) == before


def test_missing_budget_and_changed_log(native_fixture, tmp_path):
    snapshot = export(native_fixture, tmp_path, count=1)
    report = review_campaign(snapshot)
    assert report["cases"][1]["evidence"] is None
    assert report["comparisons"][0]["status"] == "not_assessed"
    assert report["comparisons"][0]["coefficients"] is None
    log = next((snapshot / "attempts").rglob("log.rhoSimpleFoam"))
    log.write_text("changed")
    with pytest.raises(ValueError):
        review_campaign(snapshot)
    with pytest.raises(ValueError):
        review_campaign(tmp_path / "work")


def test_partial_wall_cannot_hide_missing_values():
    row = _wall_summary(dict(coverage_complete=False, measured_wall_faces=2, native_wall_faces=3,
                             passed=False, regions=[], rows=[dict(y_plus=.1, first_cell_height_m=.002),
                                                            dict(y_plus=None, first_cell_height_m=.001)]))
    assert not row["coverage_complete"] and row["y_plus"] is None
    assert row["first_cell_height_m"] == {"minimum": .001, "maximum": .002, "measured": 2}
