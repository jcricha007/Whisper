"""Physical mesh spacing stays fixed as the body and fluid domain grow."""
from copy import deepcopy
from dataclasses import asdict, replace
from unittest.mock import patch

import pytest

from whisper.workbench.cfd_mesh3d import (Mesh3dSettings, generate_step_mesh,
    settings_values_in_mm, validate_mesh_result, validate_settings)
from whisper.workbench.cfd_session import (LEGACY_MESH3D_DEFAULTS, MESH3D_DEFAULTS,
    migrate_mesh3d_form, resolve_legacy_mesh3d_form, PENDING_MESH3D_DEFAULTS)


def test_legacy_metadata_converts_using_its_original_body_length():
    old = {"body_size_fraction": .005, "farfield_size_fraction": .25,
           "refinement_distance_lengths": 1.5, "first_layer_height_m": 1e-5,
           "layer_total_thickness_m": .00105930555337}
    original = deepcopy(old)
    values = settings_values_in_mm(old, 1.6)
    assert values == pytest.approx({"body_size_mm": 8., "farfield_size_mm": 400.,
        "refinement_distance_mm": 2400., "first_layer_height_mm": .01,
        "layer_total_thickness_mm": 1.05930555337})
    assert old == original
    with pytest.raises(ValueError, match="reference length"):
        settings_values_in_mm(old)
    with pytest.raises(ValueError, match="Ambiguous"):
        settings_values_in_mm({"body_size_fraction": .01, "body_size_mm": 5}, 1.)


def test_invalid_physical_sizes_are_rejected():
    for key in ("body_size_mm", "farfield_size_mm", "refinement_distance_mm"):
        for value in (0., -1., float("nan"), float("inf")):
            with pytest.raises(ValueError):
                validate_settings(replace(Mesh3dSettings(), **{key: value}))
    with pytest.raises(ValueError, match="Farfield spacing"):
        validate_settings(Mesh3dSettings(body_size_mm=10, farfield_size_mm=5))
    with pytest.raises(ValueError, match="custom prism construction is not admitted"):
        validate_settings(Mesh3dSettings(layer_mode="prisms", first_layer_height_mm=.01,
            layer_count=3, layer_growth=1.5, layer_total_thickness_mm=1.))


def test_session_migration_preserves_unknown_scale_and_drafts_without_execution(tmp_path):
    old = dict(LEGACY_MESH3D_DEFAULTS, source=str(tmp_path / "missing.step"),
               body_size_fraction=".005", first_layer_height_m="unfinished edit")
    original = deepcopy(old)
    with patch("subprocess.run", side_effect=AssertionError("No implicit measurement")), \
         patch("subprocess.Popen", side_effect=AssertionError("No launch")):
        new = migrate_mesh3d_form(old)
        assert migrate_mesh3d_form(new) == new
    assert set(new) == set(PENDING_MESH3D_DEFAULTS)
    assert new["body_size_fraction"] == ".005"
    assert new["first_layer_height_m"] == "unfinished edit"
    assert new["body_size_mm"] == new["first_layer_height_mm"] == ""
    assert new["legacy_reference_length_m"] == ""
    assert old == original
    # Even old defaults with no geometry cannot truthfully imply a physical scale.
    assert migrate_mesh3d_form(LEGACY_MESH3D_DEFAULTS)["body_size_mm"] == ""
    with pytest.raises(ValueError, match="legacy_reference_length_m"):
        resolve_legacy_mesh3d_form(new)
    new["legacy_reference_length_m"] = "2"
    with pytest.raises(ValueError, match="first_layer_height_m"):
        resolve_legacy_mesh3d_form(new)
    assert new["first_layer_height_m"] == "unfinished edit"
    new["first_layer_height_m"] = ".00001"
    converted = resolve_legacy_mesh3d_form(new)
    assert set(converted) == set(MESH3D_DEFAULTS)
    assert converted["body_size_mm"] == "10.0"
    assert converted["farfield_size_mm"] == "1200.0"
    assert converted["first_layer_height_mm"] == "0.01"
    assert migrate_mesh3d_form(converted) == converted
    assert new["body_size_mm"] == ""  # conversion is nonmutating


@pytest.mark.parametrize("bad", ["", "unfinished", "0", "-1", "nan", "inf", "1e999"])
def test_explicit_reference_scale_rejects_invalid_drafts_without_mutation(bad):
    pending = migrate_mesh3d_form(LEGACY_MESH3D_DEFAULTS)
    pending["legacy_reference_length_m"] = bad
    original = deepcopy(pending)
    with pytest.raises(ValueError):
        resolve_legacy_mesh3d_form(pending)
    assert pending == original


def test_pending_shape_and_overflow_fail_closed():
    pending = migrate_mesh3d_form(LEGACY_MESH3D_DEFAULTS)
    for changed in (dict(pending, unexpected="value"),
                    {k: v for k, v in pending.items() if k != "body_size_fraction"},
                    dict(pending, legacy_reference_length_m=2.0)):
        with pytest.raises(ValueError):
            migrate_mesh3d_form(changed)
    pending.update(legacy_reference_length_m="1e308", body_size_fraction="1e308")
    with pytest.raises(ValueError, match="bounds"):
        resolve_legacy_mesh3d_form(pending)


def test_old_saved_mesh_result_still_loads(tmp_path):
    from whisper.workbench.cfd_transfer import digest, inspect_3d_mesh
    mesh = tmp_path / "legacy.su2"
    mesh.write_text("NDIME= 3\nNELEM= 1\n10 0 1 2 3 0\nNPOIN= 4\n"
        "0 0 0 0\n1 0 0 1\n0 1 0 2\n0 0 1 3\nNMARK= 2\n"
        "MARKER_TAG= aircraft\nMARKER_ELEMS= 1\n5 0 1 2\n"
        "MARKER_TAG= farfield\nMARKER_ELEMS= 3\n5 0 1 3\n5 0 2 3\n5 1 2 3\n")
    old = {k: v for k, v in LEGACY_MESH3D_DEFAULTS.items() if k not in ("source", "output", "open_run")}
    defaults = asdict(Mesh3dSettings())
    for key in old:
        if key in defaults:
            old[key] = defaults[key]
    result = dict(status="completed", mesh_path=str(mesh), mesh_sha256=digest(mesh),
        settings=old, reference_length_m=2., topology=inspect_3d_mesh(mesh))
    _, settings, _ = validate_mesh_result(result)
    assert settings.body_size_mm == 60.
    assert settings.first_layer_height_mm == .01


def test_native_gmsh_uses_same_mm_sizes_for_different_body_lengths(tmp_path):
    gmsh = pytest.importorskip("gmsh")
    settings = Mesh3dSettings(body_size_mm=150, farfield_size_mm=600, refinement_distance_mm=1000,
        upstream_lengths=.5, downstream_lengths=.5, lateral_lengths=.5, vertical_lengths=.5,
        curvature_points=8, distance_sampling=5, max_nodes=20000, max_cells=80000)
    measurements = []
    original_generate = gmsh.model.mesh.generate
    def generate(dimension):
        if dimension == 2:
            measurements.append((gmsh.option.getNumber("Mesh.MeshSizeMin"),
                gmsh.option.getNumber("Mesh.MeshSizeMax"), gmsh.model.mesh.field.getNumber(2, "DistMax"),
                gmsh.model.mesh.field.getNumber(2, "SizeMin")))
        return original_generate(dimension)
    for length_mm in (1000, 2000):
        source = tmp_path / f"body-{length_mm}.step"
        gmsh.initialize(interruptible=False)
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
            gmsh.model.occ.addBox(0, 0, 0, length_mm, 200, 100)
            gmsh.model.occ.synchronize()
            gmsh.write(str(source))
        finally:
            gmsh.finalize()
        with patch.object(gmsh.model.mesh, "generate", side_effect=generate):
            result = generate_step_mesh(source, tmp_path/f"mesh-{length_mm}", settings, job_id="units")
        validate_mesh_result(result)
        assert result["body_bounds_m"][3] == pytest.approx(length_mm/1000, abs=1e-5)
        assert result["reference_length_m"] == pytest.approx(length_mm/1000, abs=1e-5)
        assert result["settings"]["body_size_mm"] == 150
        assert result["domain_bounds_m"][0] == pytest.approx(-length_mm/2000, abs=1e-5)
    assert len(measurements) == 2
    for measurement in measurements:
        assert measurement == pytest.approx((.0001, .6, 1., .15))


def test_pre_feature_sessions_preserve_drafts_and_add_typed_controls():
    from whisper.workbench.cfd_session import PRE_FEATURE_MESH3D_DEFAULTS
    old = dict(PRE_FEATURE_MESH3D_DEFAULTS, body_size_mm=".05")
    upgraded = migrate_mesh3d_form(old)
    assert upgraded["minimum_size_mm"] == "0.05"
    assert upgraded["refine_edges"] is False
    assert upgraded["refine_narrow_features"] is False
    assert "minimum_size_mm" not in old
    assert set(upgraded) == set(MESH3D_DEFAULTS)
    upgraded.update(refine_edges=True, edge_size_mm="unfinished")
    assert migrate_mesh3d_form(upgraded) == upgraded
