"""Local sizing must refine CAD without changing its physical dimensions."""
from dataclasses import replace

import pytest

from whisper.workbench.cfd_mesh3d import Mesh3dSettings, validate_settings
from whisper.workbench.cfd_mesh_sizing3d import configure_feature_sizing


def test_active_refinement_inputs_and_inactive_drafts():
    validate_settings(Mesh3dSettings(edge_size_mm="draft", narrow_feature_size_mm="draft"))
    for changes in (dict(refine_edges=True, edge_size_mm=0),
                    dict(refine_edges=True, edge_size_mm=.01),
                    dict(refine_narrow_features=True, narrow_feature_width_mm=0),
                    dict(refine_narrow_features=True, narrow_feature_size_mm=.01),
                    dict(refine_edges=True, feature_transition_mm=0)):
        with pytest.raises(ValueError):
            validate_settings(replace(Mesh3dSettings(), **changes))


@pytest.mark.parametrize("edges", [False, True])
def test_native_thin_ring_has_matching_curves_and_local_refinement(edges):
    gmsh = pytest.importorskip("gmsh")
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        outer = gmsh.model.occ.addDisk(0, 0, 0, .01, .01)
        inner = gmsh.model.occ.addDisk(0, 0, 0, .00999, .00999)
        surfaces, _ = gmsh.model.occ.cut([(2,outer)], [(2,inner)])
        gmsh.model.occ.synchronize()
        walls = [tag for _,tag in surfaces]
        area = sum(gmsh.model.occ.getMass(2,tag) for tag in walls)
        base = gmsh.model.mesh.field.add("MathEval")
        gmsh.model.mesh.field.setString(base, "F", "0.005")
        settings = Mesh3dSettings(body_size_mm=5, minimum_size_mm=.1, refine_narrow_features=True,
                                  refine_edges=edges)
        report = configure_feature_sizing(gmsh, walls, settings, base)
        assert report["narrow_band_faces"] == walls
        assert len(report["feature_fields"]) == (2 if edges else 1)
        assert report["refined_edges"] == (2 if edges else 0)
        gmsh.model.mesh.generate(1)
        curves = gmsh.model.getBoundary(surfaces, oriented=False)
        counts = [len(gmsh.model.mesh.getElements(1,tag)[1][0]) for _,tag in curves]
        assert len(set(counts)) == 1
        assert min(counts) >= 300
        assert sum(gmsh.model.occ.getMass(2,tag) for tag in walls) == pytest.approx(area)
        assert report["minimum_size_mm"] == .1
    finally:
        gmsh.finalize()


def test_native_short_periodic_band_constrains_seam_without_changing_cad():
    gmsh = pytest.importorskip('gmsh')
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber('General.Terminal', 0)
        gmsh.model.occ.addCylinder(0, 0, 0, 0, 0, .00001, .01)
        gmsh.model.occ.synchronize()
        walls = [tag for dim, tag in gmsh.model.getEntities(2)
                 if gmsh.model.getType(dim, tag) == 'Cylinder']
        area = gmsh.model.occ.getMass(2, walls[0])
        base = gmsh.model.mesh.field.add('MathEval')
        gmsh.model.mesh.field.setString(base, 'F', '.005')
        settings = Mesh3dSettings(refine_narrow_features=True, narrow_feature_size_mm=.5)
        report = configure_feature_sizing(gmsh, walls, settings, base)
        assert report['narrow_band_faces'] == walls
        assert len(report['seam_node_counts']) == 1
        assert set(report['seam_node_counts'].values()) == {2}
        gmsh.model.mesh.generate(2)
        seam = int(next(iter(report['seam_node_counts'])))
        assert sum(len(tags) for tags in gmsh.model.mesh.getElements(1, seam)[1]) == 1
        assert gmsh.model.occ.getMass(2, walls[0]) == pytest.approx(area)
    finally:
        gmsh.finalize()
