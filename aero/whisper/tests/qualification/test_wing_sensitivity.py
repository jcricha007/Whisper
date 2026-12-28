import pytest

from whisper.qualification import wing_sensitivity as study
from whisper.qualification.wing_case import case_files


def test_only_background_or_extent_changes():
    baseline = study.WingPlan(runtime={"root": "/opt/openfoam"}, layer_profile="compact20")
    matrix = study.requests(baseline)
    for name, plan in matrix.items():
        result = case_files(mesh_profile=name, layer_profile=plan.layer_profile)
        original = case_files(layer_profile=baseline.layer_profile)
        block = result.pop("system/blockMeshDict")
        base = original.pop("system/blockMeshDict")
        assert result == original
        if name == "expanded_domain":
            assert "(-8 0 -8)" in block and "(10 8 8)" in block
            assert "(36 16 32)" in block
        else:
            count = dict(baseline="(24 10 20)", background_medium="(36 15 30)", background_fine="(48 20 40)")
            assert block == base.replace("(24 10 20)", count[name])


@pytest.mark.parametrize("error", ["budget", "runtime", "repeat", "nan", None])
def test_matching_and_independent_differences(tmp_path, monkeypatch, error):
    def read(root, name):
        index = study.PROFILES.index(name)
        return dict(budget=1000 if error != "budget" or not index else 2000,
                    runtime="different" if error == "runtime" and index else "same"), dict(
            mesh_receipt_sha256="same" if error == "repeat" else name,
            coefficients=dict(cl=index, cd=.1, cm=float("nan") if error == "nan" else .2))
    monkeypatch.setattr(study, "_review", read)
    if error:
        with pytest.raises(ValueError):
            study.compare(tmp_path)
    else:
        report = study.compare(tmp_path)
        assert report["background_grid"][0]["cl"]["change"] == 1
        assert report["domain"]["cl"] == {"change": 3, "relative_to_first": None}
        assert report["grid_convergence_index"] == "not_assessed"


def test_unsealed_input_is_never_a_campaign(tmp_path):
    with pytest.raises((ValueError, OSError)):
        study.compare(tmp_path)
