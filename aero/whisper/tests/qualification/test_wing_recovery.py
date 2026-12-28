import pytest

from whisper.qualification.native_wing import WingPlan
from whisper.qualification.wing_case import case_files
from whisper.qualification.wing_recovery import plans, _override_report


def test_matrix_only_changes_the_two_declared_factors():
    source = WingPlan(runtime={"root": "/opt/openfoam"}, surface_level=5,
                      layer_shrinker="displacement_laplacian")
    matrix = plans(source)
    assert list(matrix) == ["baseline", "compact20", "strict_quality", "compact20_strict_quality"]
    for key, plan in matrix.items():
        assert plan.model_dump(exclude={"layer_profile"}) == source.model_dump(exclude={"layer_profile"})
        recipe = case_files(level=5, layer_shrinker=plan.layer_shrinker, layer_profile=key)
        before = case_files(level=5, layer_shrinker=plan.layer_shrinker)
        field = "system/snappyHexMeshDict"
        if key.startswith("compact20"):
            before[field] = before[field].replace("nSurfaceLayers 28;", "nSurfaceLayers 20;")
        if key.endswith("strict_quality"):
            before[field] = before[field].replace("minDeterminant 1e-8;", "minDeterminant 0.001;")
            before[field] = before[field].replace("minFaceWeight 0.01;", "minFaceWeight 0.05;")
        assert recipe == before


@pytest.mark.parametrize("settings", [dict(mode="solve"), dict(wall_treatment="wall_function"),
                                      dict(layer_profile="stack40")])
def test_no_unmatched_or_solver_requests(settings):
    with pytest.raises(ValueError):
        plans(WingPlan(runtime={"root": "/opt/openfoam"}, **settings))


def test_overrides_report_identity_without_removing_or_crediting_them(tmp_path):
    for rel, data in [("constant/polyMesh/points", b"old"), ("0/polyMesh/points", b"old"),
                      ("30/polyMesh/points", b"new"), ("40/polyMesh/points.gz", b"unknown")]:
        p = tmp_path / rel
        p.parent.mkdir(parents=True)
        p.write_bytes(data)
    items = _override_report(tmp_path)
    assert [row["identical_to_constant"] for row in items] == [True, False, None]
    assert all((tmp_path / item["member"]).is_file() for item in items)
