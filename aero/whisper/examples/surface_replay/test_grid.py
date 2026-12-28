"""Small end-to-end grid recovery regression. Run with WHISPER's cfd and viewer extras."""

import json
import sys
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pv = pytest.importorskip("pyvista")
pytest.importorskip("scipy.spatial")

from grid import recovered_mesh, reference_surface
import replay
from whisper.validation import sha256_file
from whisper.workbench.cfd_transfer import inspect_3d_mesh


@pytest.fixture
def volume_case(tmp_path):
    inner = np.array([[1., 1., 1.], [1., -1., -1.], [-1., 1., -1.], [-1., -1., 1.]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    wedges = np.column_stack([np.full(4, 6), faces, faces + 4])
    grid = pv.UnstructuredGrid(wedges.ravel(), np.full(4, 13, dtype=np.uint8),
                               np.vstack([inner, inner * 2]))
    conditions = dict(mach=.3, pressure_pa=100000., temperature_k=280.)
    for name, value in zip(("Mach", "Pressure", "Temperature"), conditions.values(), strict=True):
        grid.point_data[name] = np.full(8, value)
    grid.point_data["Velocity"] = np.tile([100., 0., 0.], (8, 1))
    volume = tmp_path / "flow.vtu"
    grid.save(volume)
    return volume, inner, faces, conditions


def test_preserves_all_cells_and_recovers_reordered_inner_wall(tmp_path, volume_case):
    volume, inner, faces, conditions = volume_case
    mapping = np.array([2, 0, 3, 1])
    target = tmp_path / "mesh.su2"
    audit = recovered_mesh(volume, target, inner[mapping], np.argsort(mapping)[faces], conditions)
    assert audit["max_wall_mapping_distance_m"] == 0
    assert inspect_3d_mesh(target) == dict(dimension=3, nodes=8, cells=4,
                                           markers={"aircraft": 4, "farfield": 4})
    with pytest.raises(ValueError, match="reference wall"):
        recovered_mesh(volume, tmp_path / "wrong.su2", inner + 0.01, faces, conditions)
    with pytest.raises(ValueError, match="touches"):
        recovered_mesh(volume, tmp_path / "incomplete.su2", inner, faces[:-1], conditions)


def test_prepare_volume_without_a_solver(tmp_path, volume_case, monkeypatch):
    pytest.importorskip("yaml")
    volume, inner, faces, conditions = volume_case
    cells = np.column_stack([np.full(4, 3), faces])
    wall = pv.UnstructuredGrid(cells.ravel(), np.full(4, 5, dtype=np.uint8), inner)
    wall.point_data["Pressure"] = np.full(4, conditions["pressure_pa"])
    wall.point_data["Skin_Friction_Coefficient"] = np.zeros((4, 3))
    surface = tmp_path / "wall.vtk"
    wall.save(surface)
    workflow = tmp_path / "design.yaml"
    workflow.write_text("wing:\n  reference_area_m2: 7\n  mean_aerodynamic_chord_m: 2\n")
    output = tmp_path / "prepared"
    monkeypatch.setattr(sys, "argv", [
        "replay.py", "--surface", str(surface), "--volume", str(volume),
        "--workflow", str(workflow), "--output", str(output),
        "--mach", ".3", "--pressure-pa", "100000", "--temperature-k", "280",
    ])
    assert replay.main() == 0
    inputs = json.loads((output / "inputs.json").read_text())
    case = json.loads((output / "case.json").read_text())
    assert inputs["source_volume_sha256"] == sha256_file(volume)
    assert inputs["workflow_sha256"] == sha256_file(workflow)
    assert inputs["reference_surface_sha256"] == sha256_file(surface)
    assert inputs["mesh_sha256"] == case["geometry"]["sha256"] == sha256_file(output / "native/mesh.su2")
    assert case["reference"]["area_m2"] == 7
    assert case["reference"]["length_m"] == 2
    assert (output / "native/case.cfg").is_file()
    assert not (output / "comparison.json").exists()
    assert not (output / "run").exists()


@pytest.mark.parametrize("source, extra", [("--step", []), ("--volume", ["--solver", "SU2_CFD"])])
def test_windows_rejects_native_operations_before_creating_output(tmp_path, monkeypatch, source, extra, capsys):
    output = tmp_path / "unused"
    monkeypatch.setattr(replay, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(sys, "argv", [
        "replay.py", "--surface", "wall.vtk", source, "input", "--workflow", "design.yaml",
        "--mach", ".3", "--pressure-pa", "100000", "--temperature-k", "280",
        "--output", str(output), *extra,
    ])
    with pytest.raises(SystemExit) as error:
        replay.main()
    assert error.value.code == 2
    assert "Linux/WSL" in capsys.readouterr().err
    assert not output.exists()


def test_closed_wall_force_includes_pressure_and_friction(tmp_path):
    pts = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    cells = np.column_stack([np.full(4, 3), faces])
    wall = pv.UnstructuredGrid(cells.ravel(), np.full(4, 5, dtype=np.uint8), pts)
    cond = dict(gamma=1.4, pressure_pa=100000., temperature_k=280., mach=.3)
    wall.point_data["Pressure"] = cond["pressure_pa"] + 6 * pts[:, 2]
    wall.point_data["Skin_Friction_Coefficient"] = np.tile([.001, 0., 0.], (4, 1))
    path = tmp_path / "wall.vtk"
    wall.save(path)
    _, _, loads = reference_surface(path, cond)
    area = (3 + np.sqrt(3)) / 2
    np.testing.assert_allclose(loads["pressure_force_xyz_n"], [0., 0., -1.], atol=1e-10)
    np.testing.assert_allclose(loads["skin_friction_force_xyz_n"], [6.3 * area, 0., 0.])
