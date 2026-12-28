"""Bounded layer experiment contracts; manufactured tests are not CFD evidence."""
import hashlib
import json
import re
import pytest

from whisper.qualification.native_wing import WingPlan
from whisper.qualification.wing_case import LAYER_PROFILES, WALL_RESOLVED_STACK_THICKNESS, case_files


@pytest.mark.parametrize("profile", LAYER_PROFILES)
def test_profile_changes_only_explicit_layer_controls(profile):
    baseline = case_files(layer_shrinker="displacement_laplacian")
    candidate = case_files(layer_shrinker="displacement_laplacian", layer_profile=profile)
    for name in baseline:
        if name != "system/snappyHexMeshDict":
            assert candidate[name] == baseline[name]
    old, new = baseline["system/snappyHexMeshDict"], candidate["system/snappyHexMeshDict"]
    assert new.split("meshQualityControls")[1] == old.split("meshQualityControls")[1]
    assert new.split("addLayersControls")[0] == old.split("addLayersControls")[0]
    assert "firstLayerThickness 1e-06; minThickness 1e-07;" in old
    assert "firstLayerThickness 1e-06;" in new
    assert "minThickness 1e-07;" in new
    if profile.startswith("stack40"):
        assert "nSurfaceLayers 40;" in new
        assert "thicknessModel firstAndOverall;" in new
        assert "expansionRatio" not in new
        requested = float(re.search(r"\bthickness ([0-9.e+-]+);", new)[1])
        assert requested == pytest.approx(sum(1e-6*1.3**n for n in range(28)), rel=1e-14)
        new = new.replace("nSurfaceLayers 40;", "nSurfaceLayers 28;")
        new = new.replace(f"thicknessModel firstAndOverall; firstLayerThickness 1e-06; thickness {WALL_RESOLVED_STACK_THICKNESS:.17g};", "expansionRatio 1.3; firstLayerThickness 1e-06;")
    if profile.endswith("buffer2"):
        assert "nBufferCellsNoExtrude 2;" in new
        new = new.replace("nBufferCellsNoExtrude 2;", "nBufferCellsNoExtrude 0;")
    assert new == old
    plan = WingPlan(runtime={"root": "/opt/openfoam"}, layer_profile=profile)
    assert WingPlan.model_validate_json(plan.model_dump_json()) == plan


@pytest.mark.parametrize("profile", ["", "automatic", None, 5, "stack40;#include"])
def test_unknown_layer_profile_rejected(profile):
    with pytest.raises(ValueError):
        case_files(layer_profile=profile)
    with pytest.raises(ValueError):
        WingPlan(runtime={"root": "/opt/openfoam"}, layer_profile=profile)


@pytest.mark.parametrize("profile", LAYER_PROFILES[1:])
def test_layer_profiles_require_wall_resolved(profile):
    with pytest.raises(ValueError, match="wall_resolved"):
        case_files(wall_treatment="wall_function", layer_profile=profile)
    with pytest.raises(ValueError, match="wall_resolved"):
        WingPlan(runtime={"root": "/opt/openfoam"}, wall_treatment="wall_function", layer_profile=profile)


def test_legacy_plan_and_default_recipe_unchanged():
    assert WingPlan(runtime={"root": "/opt/openfoam"}).layer_profile == "baseline"
    files = case_files(level=5, layer_shrinker="displacement_laplacian")
    assert hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest() == "b6690467c7b3a4d30a8788f4c777a1165c495ed3982a2c67a3844badab4727f1"


@pytest.fixture
def profile_matrix(tmp_path, monkeypatch):
    from whisper.qualification import wing_layer_profiles as service
    from whisper.qualification.capture import seal
    from whisper.service import write_json
    root = tmp_path/"matrix"
    root.mkdir()
    for profile in LAYER_PROFILES:
        capture = root/profile
        surface = capture/"case/constant/triSurface/wing.stl"
        surface.parent.mkdir(parents=True)
        surface.write_text("manufactured identity only; not native geometry")
        plan = WingPlan(runtime={"root": "/opt/openfoam"}, surface_level=5,
                        layer_shrinker="displacement_laplacian", layer_profile=profile,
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
    report = service.finalize_layer_profiles(root)
    assert service.inspect_layer_profiles(root) == report
    assert report["assessed_cases"] == report["planned_cases"] == 4
    assert all(row["mesh_screening"] == "blocked" for row in report["cases"])
    assert len({row["runtime_identity_sha256"] for row in report["cases"]}) == 1
    with pytest.raises(ValueError, match="already sealed"):
        service.finalize_layer_profiles(root)


@pytest.mark.parametrize("change", ["runtime", "runtime_malformed", "runtime_empty", "geometry", "profile", "plan"])
def test_matrix_rejects_confounded_or_mislabelled_case(profile_matrix, change):
    from whisper.qualification.capture import seal
    root, service = profile_matrix
    capture = root/"stack40"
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
        plan["layer_profile" if change == "profile" else "iterations"] = "baseline" if change == "profile" else 200
        path.write_text(json.dumps(plan))
    (capture/"receipt.json").unlink()
    seal(capture, "manufactured-capture")
    with pytest.raises(ValueError):
        service.finalize_layer_profiles(root)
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
        service.finalize_layer_profiles(root)


def test_resealed_profile_summary_still_must_reproduce(profile_matrix):
    from whisper.qualification.capture import seal
    root, service = profile_matrix
    service.finalize_layer_profiles(root)
    path = root/"summary.json"
    data = json.loads(path.read_text())
    data["cases"][0]["mesh_screening"] = "passed"
    path.write_text(json.dumps(data))
    (root/"receipt.json").unlink()
    seal(root, service.KIND)
    with pytest.raises(ValueError, match="does not reproduce"):
        service.inspect_layer_profiles(root)


@pytest.fixture
def thickness_data(monkeypatch):
    from whisper.qualification import wing_layer_profiles as service
    patches = {"wing": ("wall", 10, 3)}
    monkeypatch.setattr(service, "mesh_data", lambda _: ([], [], [], 4, patches))
    fields = {"thickness": [2e-4, 0, 9e-4], "thicknessFraction": [0.2, 0, 0.9]}
    def read(case, name, cells, supplied_patches, *, dimensions):
        assert cells == 4 and supplied_patches == patches
        assert dimensions == "[ 0 0 0 0 0 0 0 ]"
        return [], {"wing": fields[name.split("/")[-1]]}
    monkeypatch.setattr(service, "scalar_field", read)
    wall = {
        "regions": [{"span_bounds": [0, 1]}, {"span_bounds": [0.8, 1]}],
        "rows": [{"face_id": 10, "eta": 0.2, "area_m2": 3},
                 {"face_id": 11, "eta": 0.6, "area_m2": 1}],
        "geometry_issues": [{"face_id": 12}], "coverage_complete": False,
    }
    return service, fields, {"wall": wall}


def test_thickness_diagnostics_weight_only_supported_faces(thickness_data):
    service, fields, report = thickness_data
    result = service.thickness_summary("unused", report)
    assert result["native_wall_faces"] == 3
    assert result["unsupported_wall_faces"] == 1
    assert result["coverage_complete"] is False
    full, empty = result["regions"]
    assert full["admitted_area"] == 4
    assert full["thickness"]["area_weighted_mean"] == pytest.approx(1.5e-4)
    assert full["thicknessFraction"]["area_weighted_mean"] == pytest.approx(0.15)
    assert full["thickness"]["minimum"] == 0
    assert full["thickness"]["maximum"] == 2e-4
    assert empty["admitted_area"] == 0
    assert empty["thickness"] == {"minimum": None, "maximum": None, "area_weighted_mean": None}


@pytest.mark.parametrize("bad", [None, [], [0, 0], [0, -1, 0], [0, float("inf"), 0], [0, float("nan"), 0]])
@pytest.mark.parametrize("field", ["thickness", "thicknessFraction"])
def test_thickness_diagnostics_reject_bad_native_fields(thickness_data, bad, field):
    service, fields, report = thickness_data
    fields[field] = bad
    with pytest.raises(ValueError, match="Invalid native layer thickness"):
        service.thickness_summary("unused", report)


def test_thickness_without_wall_stays_unassessed():
    from whisper.qualification.wing_layer_profiles import thickness_summary
    assert thickness_summary("unused", {"wall": None})["assessed"] is False
