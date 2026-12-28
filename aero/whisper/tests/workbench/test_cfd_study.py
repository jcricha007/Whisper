"""Numerical acceptance and staged workflow tests with analytic black-box cases."""
from dataclasses import replace
from pathlib import Path
import math

import numpy as np
import pytest

from whisper.workbench.cfd_mesh import MeshSettings
from whisper.workbench.cfd_run import DEFAULT_CONFIG, update_config
from whisper.workbench.cfd_study import (
    CaseFailed, CaseResult, MeshResult, Observation, Parameter, StudyEngine,
    StudyOptions, StudyStopped, Tolerance, assess_history, grid_metric,
    mesh_at_level, read_history, read_observations,
)
from whisper.workbench.cfd_study_run import validate_study


def test_sparse_drag_data_does_not_require_lift_or_moment():
    rows = read_observations("alpha_deg,cl,cd,cm,split\n0,,.012,,train\n4,.4,,,validation\n", mach=.15, reynolds=6e6)
    assert rows[0].values == {"cd": .012}
    assert rows[1].values == {"cl": .4}
    assert rows[1].mach == .15


@pytest.mark.parametrize("text", [
    "alpha_deg,cd\n0,nan", "alpha_deg,cd\n0,", "alpha_deg,cd,re\n0,.01,-1",
    "alpha_deg,cd,cd_tol\n0,.01,0", "alpha_deg,cd,split\n0,.01,validation",
    "alpha_deg,cd,split\n0,.01,train\n0,.01,validation", "alpha_deg,cd,cdd\n0,.01,.02",
    "alpha_deg,cd\n0,.01,extra", "alpha_deg,CD,cd\n0,.01,.02",
])
def test_invalid_data_rejected(text):
    with pytest.raises(ValueError):
        read_observations(text, mach=.15, reynolds=6e6)


def test_refinement_preserves_extent_and_scales_all_spacings():
    base = MeshSettings(boundary_layer_enabled=True)
    refined = mesh_at_level(base, 2, 1.5)
    assert refined.airfoil_size_fraction == pytest.approx(base.airfoil_size_fraction / 2.25)
    assert refined.farfield_size_fraction == pytest.approx(base.farfield_size_fraction / 2.25)
    assert refined.boundary_layer_first_height_fraction == pytest.approx(base.boundary_layer_first_height_fraction / 2.25)
    assert refined.boundary_layer_thickness_fraction == pytest.approx(
        base.boundary_layer_first_height_fraction * (1.2 ** 20 - 1) / .2)
    assert refined.farfield_radius_chords == base.farfield_radius_chords
    assert refined.boundary_layer_growth_ratio < base.boundary_layer_growth_ratio


def test_grid_estimate_for_unequal_refinement_ratios():
    nodes = [100, 225, 576]
    values = [1 + 2 / n for n in nodes]
    result = grid_metric(values, nodes, Tolerance(.01))
    assert result["pass"]
    assert result["order"] == pytest.approx(2)
    assert result["fine_uncertainty"] == pytest.approx(1.25 * 2 / 576)
    assert result["medium_uncertainty"] == pytest.approx(1.25 * 2 / 225)


@pytest.mark.parametrize("values", [[1, 1.01, .99], [1, 1.001, 1.01], [1, 1.1, 1.1]])
def test_small_last_difference_alone_cannot_certify_mesh(values):
    assert not grid_metric(values, [100, 225, 506], Tolerance(.001))["pass"]


def test_flat_zero_coefficients_have_absolute_range_test_not_fake_gci():
    result = grid_metric([0, 0, 0], [100, 225, 506], Tolerance(.001))
    assert result["pass"]
    assert result["order"] is None
    assert "GCI unresolved" in result["reason"]


def stable_history():
    return {"cl": [.3] * 40, "cd": [.01] * 40,
            "rmsrho": [-1] * 10 + [-9] * 30, "rmsnu": [-1] * 10 + [-9] * 30}


def test_run_acceptance_requires_residuals_and_stable_forces():
    options = StudyOptions(stability_window=10)
    history = stable_history()
    assert assess_history(history, ["cl", "cd"], options)[0]
    history["rmsnu"][-1] = -2
    assert not assess_history(history, ["cd"], options)[0]
    history = stable_history()
    history["cd"][-10:] = [.01, .02] * 5
    assert not assess_history(history, ["cd"], options)[0]
    history = stable_history()
    history["cd"][-10:] = [.0101] * 10
    assert not assess_history(history, ["cd"], options)[0]


@pytest.mark.parametrize("places, grid, run", [(0, .5, .05), (2, .005, .0005),
                                              (4, .00005, .000005), (8, 5e-9, 5e-10)])
def test_decimal_precision_resolves_half_place_grid_and_tighter_run(places, grid, run):
    original = StudyOptions(decimal_places={"cl": places})
    resolved = original.resolved_precision()
    assert resolved.grid["cl"].absolute == pytest.approx(grid)
    assert resolved.iteration["cl"].absolute == pytest.approx(run)
    assert resolved.grid["cl"].relative == resolved.iteration["cl"].relative == 0
    assert resolved.grid["cd"] == original.grid["cd"]
    assert original.grid["cl"] != resolved.grid["cl"]


@pytest.mark.parametrize("decimal_places", [{"cl": -1}, {"cd": 9}, {"cl": 2.5},
                                          {"cd": True}, {"lift": 2}])
def test_invalid_decimal_precision_is_rejected(decimal_places):
    with pytest.raises(ValueError, match="decimal|Unknown"):
        StudyOptions(decimal_places=decimal_places).resolved_precision()


def test_decimal_precision_respects_per_row_fit_limits_and_all_operating_points():
    options = StudyOptions(decimal_places={"cl": 2, "cd": 2})
    points = [Observation("train", 0, .15, 6e6, {"cl": .3, "cd": .01}),
              Observation("validation", 2, .15, 6e6, {"cd": .02}, {"cd": 1e-5}, "validation")]
    resolved = options.resolved_precision(points)
    assert resolved.grid["cd"].absolute == .005
    assert resolved.iteration["cd"].absolute == pytest.approx(2.5e-7)
    assert resolved.fit == options.fit
    study = StudyEngine(None, points, [], options)
    for point in points:
        for q in point.quantities:
            effective = study._grid_tolerance(point, q).absolute
            assert resolved.iteration[q].absolute <= .1 * effective


def test_decimal_precision_still_requires_window_stability_and_residuals():
    options = StudyOptions(stability_window=10, decimal_places={"cd": 2}).resolved_precision()
    history = stable_history()
    history["cd"][-20:-10] = [.0100] * 10
    history["cd"][-10:] = [.0104] * 10
    assert assess_history(history, ["cl", "cd"], options)[0]
    # Both values display as 0.01, but the solver must settle more tightly.
    history["cd"][-10:] = [.012] * 10
    assert not assess_history(history, ["cl", "cd"], options)[0]
    history = stable_history()
    history["cd"][-10:] = [.00945, .01055] * 5
    assert not assess_history(history, ["cl", "cd"], options)[0]
    history = stable_history()
    history["rmsnu"][-1] = -2
    assert not assess_history(history, ["cl", "cd"], options)[0]


def test_history_reads_real_su2_headers_and_rejects_nan(tmp_path):
    path = tmp_path / "history.csv"
    path.write_text('"Inner_Iter", "CL", "CD", "CMz", "rms[Rho]", "rms[nu]"\n0,.3,.01,0,-7,-8\n')
    history = read_history(path)
    assert history["cm"] == [0]
    assert history["rmsnu"] == [-8]
    path.write_text('"CD", "rms[Rho]"\nnan,-9\n')
    with pytest.raises(CaseFailed):
        read_history(path)


def test_protected_config_inputs_cannot_be_calibrated():
    for key in ("CFL_NUMBER", "REF_AREA", "AOA", "REYNOLDS_NUMBER", "JST_SENSOR_COEFF", "ITER"):
        with pytest.raises(ValueError):
            Parameter(key, 1, .1, 2).validate("SA")
    with pytest.raises(ValueError):
        Parameter("FREESTREAM_NU_FACTOR", 3, .1, 20).validate("SST")


class AnalyticBackend:
    """Known p-dependent continuum solution plus a second-order grid error."""
    def __init__(self, error=.0005, error_slope=0):
        self.error, self.error_slope = error, error_slope
        self.meshes = {}
        self.calls = []

    def check(self):
        pass

    def mesh(self, level):
        if level not in self.meshes:
            n = round(1000 * 1.5 ** (2 * level))
            self.meshes[level] = MeshResult(level, Path(f"mesh_{level}.su2"), n * 2, n, MeshSettings())
        return self.meshes[level]

    def evaluate(self, mesh, params, observations):
        p = params["FREESTREAM_NU_FACTOR"]
        self.calls.append((mesh.level, p, [o.split for o in observations]))
        return [CaseResult({"cd": .01 + .002 * p + .0001 * o.alpha +
                           (self.error + self.error_slope * (p - 1)) * 1000 / mesh.nodes,
                           "cl": .1 * o.alpha}, max_y_plus=.5) for o in observations]


def engine(backend=None, options=None, holdout=False):
    obs = [Observation("train", 0, .15, 6e6, {"cd": .016})]
    if holdout:
        obs.append(Observation("heldout", 4, .15, 6e6, {"cd": .0164}, split="validation"))
    return StudyEngine(backend or AnalyticBackend(), obs,
        [Parameter("FREESTREAM_NU_FACTOR", 1, .1, 5, False)], options or StudyOptions(max_levels=12))


def test_complete_black_box_study_fits_drag_only_and_validates_holdout():
    study = engine(holdout=True)
    result = study.run()
    assert result["status"] == "validated"
    assert result["parameters"]["FREESTREAM_NU_FACTOR"] == pytest.approx(3, abs=.3)
    assert result["fit_met"] and result["validation_met"]
    assert all(m["quantity"] == "cd" for g in result["grid_history"] for m in g["metrics"])
    assert any(g["stage"] == "final mesh verification" and g["confirmed"] for g in result["grid_history"])
    # Objective evaluation includes training rows only.
    assert any(splits == ["train"] for _, _, splits in study.backend.calls)


def test_finer_final_mesh_triggers_recalibration():
    result = engine(AnalyticBackend(error=.0001, error_slope=.02)).run()
    levels = {record["level"] for record in result["fit_history"]}
    assert len(levels) >= 2
    assert result["status"] == "calibrated_no_holdout"


def test_refinement_rolls_past_initial_triplet_and_reuses_meshes():
    study = engine(AnalyticBackend(error=.02))
    level = study.certify({"FREESTREAM_NU_FACTOR": 1}, 0, "test")
    assert level > 2
    assert study.grid_records[0]["pass"] is False
    assert len(study.backend.meshes) == max(study.backend.meshes) + 1
    assert study.grid_records[-1]["confirmed"]


def test_resource_limit_does_not_declare_grid_convergence():
    study = engine(AnalyticBackend(error=1), StudyOptions(max_levels=4))
    with pytest.raises(StudyStopped, match="not demonstrated"):
        study.run()


def test_impossible_fit_is_reported_not_claimed_success():
    study = engine()
    study.observations[0].values["cd"] = .1
    result = study.run()
    assert result["status"] == "fit_not_met"
    assert not result["fit_met"]


def test_model_and_boundary_layer_preflight():
    options = StudyOptions()
    obs = [Observation("point", 0, .15, 6e6, {"cd": .01})]
    p = [Parameter("FREESTREAM_NU_FACTOR", 3, .1, 20)]
    with pytest.raises(ValueError, match="RANS"):
        validate_study(DEFAULT_CONFIG, MeshSettings(), p, obs, options)
    cfg = update_config(DEFAULT_CONFIG, {"SOLVER": "RANS", "KIND_TURB_MODEL": "SA"})
    with pytest.raises(ValueError, match="boundary-layer"):
        validate_study(cfg, MeshSettings(), p, obs, options)
    validate_study(cfg, MeshSettings(boundary_layer_enabled=True), p, obs, options)


def test_iteration_error_cannot_dominate_grid_error():
    study = engine()
    study.options.iteration["cd"] = Tolerance(.1)
    with pytest.raises(ValueError, match="iteration tolerance"):
        study.run()


def test_holdout_mismatch_does_not_change_calibrated_parameter():
    good = engine(holdout=True).run()
    bad_study = engine(holdout=True)
    bad_study.validation[0].values["cd"] = .08
    bad = bad_study.run()
    assert bad["status"] == "validation_failed"
    assert bad["fit_met"] and not bad["validation_met"]
    assert bad["parameters"] == good["parameters"]


def test_missing_or_excessive_y_plus_cannot_certify_mesh():
    class PoorWall(AnalyticBackend):
        def evaluate(self, mesh, params, observations):
            return [replace(c, max_y_plus=20) for c in super().evaluate(mesh, params, observations)]
    study = engine(PoorWall(error=0), StudyOptions(max_levels=4))
    with pytest.raises(StudyStopped, match="not demonstrated"):
        study.run()
    assert not study.grid_records[-1]["wall_resolution_pass"]


def test_one_triplet_is_insufficient_even_if_flat():
    study = engine(AnalyticBackend(error=0))
    study.certify({"FREESTREAM_NU_FACTOR": 1}, 0, "test")
    assert list(study.backend.meshes) == [0, 1, 2, 3]
    assert study.grid_records[0]["pass"] and not study.grid_records[0]["confirmed"]
    assert study.grid_records[1]["confirmed"]


def test_no_observable_sensitivity_reports_fit_not_met():
    class Insensitive(AnalyticBackend):
        def evaluate(self, mesh, params, observations):
            return super().evaluate(mesh, {"FREESTREAM_NU_FACTOR": 1}, observations)
    result = engine(Insensitive()).run()
    assert result["status"] == "fit_not_met"
    assert "negligible" in result["fit_reason"]


def test_cm_only_used_when_supplied():
    class WithMoment(AnalyticBackend):
        def evaluate(self, mesh, params, observations):
            cases = super().evaluate(mesh, params, observations)
            for case in cases:
                case.values["cm"] = -.03
            return cases
    study = engine(WithMoment())
    study.observations[0].values["cm"] = -.03
    result = study.run()
    assert result["fit_met"]
    assert any(row["quantity"] == "cm" for row in result["comparisons"])


@pytest.mark.parametrize("kwargs", [{"max_levels": 3}, {"refinement_ratio": 1.01},
    {"fd_step": float("nan")}, {"workers": 0}, {"residual_log10": 1}, {"max_iterations": 10},
    {"convergence_check_interval": 0}, {"convergence_check_interval": -1},
    {"convergence_check_interval": 1.5}, {"convergence_check_interval": True}])
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        StudyOptions(**kwargs).validate()
