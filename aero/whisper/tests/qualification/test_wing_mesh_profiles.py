"""Profile tests exercise software contracts, not CFD accuracy."""
import hashlib
import json
import pytest

from whisper.qualification.native_wing import WingPlan
from whisper.qualification.wing_case import MESH_PROFILES, case_files


LEGACY = {
    "4/medial_axis": "3449358f1094589b9dd1d49d8eb36b148debfd4f94b9523be6e0d8b8690a8ec4",
    "4/displacement_laplacian": "86095b222e2d01d8ecc355a795eeacba3cd0cdfee23e75aa64b0362d76beff4c",
    "5/medial_axis": "6ddcdff205b3acf163e64e064a9b4d13579e55dded8bc3eccf3929be9192037c",
    "5/displacement_laplacian": "b6690467c7b3a4d30a8788f4c777a1165c495ed3982a2c67a3844badab4727f1",
    "6/medial_axis": "19aa791dab818370108b610076fc685f16d3a6162060fb4e8b759bb7a4c10cc2",
    "6/displacement_laplacian": "a4fa4e64531e1a584f8547a4c71557df2e05b20bf476c01ad9d988e12b38f2e8",
}


@pytest.mark.parametrize("identity,expected", LEGACY.items())
def test_legacy_recipe_bytes_remain_pinned(identity, expected):
    level, shrinker = identity.split("/")
    files = case_files(level=int(level), layer_shrinker=shrinker)
    assert hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest() == expected
    assert files == case_files(level=int(level), layer_shrinker=shrinker, mesh_profile="baseline")


@pytest.mark.parametrize("profile", MESH_PROFILES)
@pytest.mark.parametrize("wall_treatment", ["wall_resolved", "wall_function"])
def test_profiles_preserve_physics_quality_and_layer_targets(profile, wall_treatment):
    baseline = case_files(layer_shrinker="displacement_laplacian", wall_treatment=wall_treatment)
    changed = case_files(layer_shrinker="displacement_laplacian", wall_treatment=wall_treatment,
                         mesh_profile=profile)
    assert set(changed) == set(baseline)
    for name in baseline:
        if name not in {"system/snappyHexMeshDict", "system/fvSolution"}:
            assert changed[name] == baseline[name]
    for section in ["addLayersControls", "meshQualityControls"]:
        # Neither profile changes first cell height, stack/growth or quality.
        assert changed["system/snappyHexMeshDict"].split(section, 1)[1] == baseline["system/snappyHexMeshDict"].split(section, 1)[1]
    assert "maxGlobalCells 1500000;" in changed["system/snappyHexMeshDict"]
    if profile.startswith("motion_min_iter2"):
        assert changed["system/fvSolution"].replace("minIter 2; ", "") == baseline["system/fvSolution"]
    else:
        assert changed["system/fvSolution"] == baseline["system/fvSolution"]


def test_regions_are_explicit_bounded_and_not_adaptive():
    files = case_files(mesh_profile="shock_wake")
    text = files["system/snappyHexMeshDict"]
    assert "shockEnvelope {type searchableBox; min (0.15 0 -0.2); max (1.55 1.65 0.2);}" in text
    assert "wakeEnvelope {type searchableBox; min (0.8 0 -0.25); max (3 1.65 0.4);}" in text
    assert "shockEnvelope {mode inside; levels ((1 4));}" in text
    assert "wakeEnvelope {mode inside; levels ((1 3));}" in text
    assert "dynamicMeshDict" not in " ".join(files)
    assert "refinementRegions {}" in case_files()["system/snappyHexMeshDict"]


@pytest.mark.parametrize("profile", ["", "automatic", "shock_wake;#include", None, 4])
def test_unknown_profile_rejected(profile):
    with pytest.raises(ValueError):
        case_files(mesh_profile=profile)
    with pytest.raises(ValueError):
        WingPlan(runtime={"root": "/opt/openfoam"}, mesh_profile=profile)


@pytest.mark.parametrize("profile", ["motion_min_iter2", "motion_min_iter2_shock_wake"])
def test_motion_profile_requires_correct_native_shrinker(profile):
    with pytest.raises(ValueError, match="displacement_laplacian"):
        case_files(mesh_profile=profile)
    with pytest.raises(ValueError, match="displacement_laplacian"):
        WingPlan(runtime={"root": "/opt/openfoam"}, mesh_profile=profile)


@pytest.mark.parametrize("profile", MESH_PROFILES)
def test_profile_survives_plan_round_trip(profile):
    plan = WingPlan(runtime={"root": "/opt/openfoam"},
                    layer_shrinker="displacement_laplacian", mesh_profile=profile)
    assert WingPlan.model_validate_json(plan.model_dump_json()) == plan
    assert WingPlan(runtime={"root": "/opt/openfoam"}).mesh_profile == "baseline"

@pytest.fixture
def profile_matrix(tmp_path, monkeypatch):
    from whisper.qualification import wing_mesh_profiles as service
    from whisper.qualification.capture import seal
    from whisper.service import write_json
    root = tmp_path/"matrix"
    root.mkdir()
    for profile in MESH_PROFILES:
        capture = root/profile
        surface = capture/"case/constant/triSurface/wing.stl"
        surface.parent.mkdir(parents=True)
        surface.write_text("manufactured identity only; not native geometry")
        plan = WingPlan(runtime={"root": "/opt/openfoam"}, surface_level=5,
                        layer_shrinker="displacement_laplacian", mesh_profile=profile,
                        stage_timeout_seconds=900)
        write_json(capture/"plan.json", plan.model_dump(mode="json"))
        write_json(capture/"runtime.json", {"identities": {"snappyHexMesh": "a"*64}})
        seal(capture, "manufactured-capture")
    report = {"stages": [], "gates": {}, "wall": None,
              "numerical_qualification": "blocked"}
    monkeypatch.setattr(service, "inspect_wing", lambda _: report)
    return root, service


def test_profile_matrix_recomputes_and_preserves_failed_gates(profile_matrix):
    root, service = profile_matrix
    report = service.finalize_mesh_profiles(root)
    assert service.inspect_mesh_profiles(root) == report
    assert report["completed_cases"] == report["planned_cases"] == 4
    assert all(row["mesh_screening"] == "blocked" for row in report["cases"])
    assert len({row["runtime_identity_sha256"] for row in report["cases"]}) == 1
    with pytest.raises(ValueError, match="already sealed"):
        service.finalize_mesh_profiles(root)


@pytest.mark.parametrize("change", ["runtime", "runtime_malformed", "runtime_empty", "geometry", "profile", "plan"])
def test_matrix_rejects_confounded_or_mislabelled_case(profile_matrix, change):
    from whisper.qualification.capture import seal
    root, service = profile_matrix
    capture = root/"motion_min_iter2"
    if change.startswith("runtime"):
        path = capture/"runtime.json"
        identities = ("not-a-map" if change == "runtime_malformed" else
                      {} if change == "runtime_empty" else {"snappyHexMesh": "b"*64})
        path.write_text(json.dumps({"identities": identities}))
    elif change == "geometry":
        (capture/"case/constant/triSurface/wing.stl").write_text("different derived geometry")
    else:
        path = capture/"plan.json"
        plan = json.loads(path.read_text())
        plan["mesh_profile" if change == "profile" else "iterations"] = "baseline" if change == "profile" else 200
        path.write_text(json.dumps(plan))
    (capture/"receipt.json").unlink()
    seal(capture, "manufactured-capture")
    with pytest.raises(ValueError):
        service.finalize_mesh_profiles(root)
    assert not (root/"receipt.json").exists()


def test_matrix_rejects_receipt_change_even_with_valid_inventory(profile_matrix, monkeypatch):
    root, service = profile_matrix
    original = service.inspect_wing
    def changed(capture):
        path = capture/"receipt.json"
        path.write_text(path.read_text()+"\n")
        return original(capture)
    monkeypatch.setattr(service, "inspect_wing", changed)
    with pytest.raises(ValueError, match="receipt changed"):
        service.finalize_mesh_profiles(root)


def test_resealed_profile_summary_still_must_reproduce(profile_matrix):
    from whisper.qualification.capture import seal
    root, service = profile_matrix
    service.finalize_mesh_profiles(root)
    path = root/"summary.json"
    data = json.loads(path.read_text())
    data["cases"][0]["mesh_screening"] = "passed"
    path.write_text(json.dumps(data))
    (root/"receipt.json").unlink()
    seal(root, service.KIND)
    with pytest.raises(ValueError, match="does not reproduce"):
        service.inspect_mesh_profiles(root)
