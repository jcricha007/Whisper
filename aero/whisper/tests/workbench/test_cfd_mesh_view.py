"""Reopening a saved mesh preserves its coordinates, cells and named boundaries."""
import importlib.util
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

from whisper.workbench.cfd_mesh_view import convert_su2, main, viewer_command
from test_cfd_transfer import MESH
from test_cfd_study_setup import root, ui


MESH2D = """NDIME= 2
NELEM= 2
5 0 1 2 0
9 1 3 4 2 1
NPOIN= 5
0 0 0
1 0 1
0 1 2
2 0 3
2 1 4
NMARK= 2
MARKER_TAG= airfoil
MARKER_ELEMS= 1
3 0 1
MARKER_TAG= farfield
MARKER_ELEMS= 1
3 3 4
"""


@pytest.mark.parametrize("data,dimension", [(MESH2D, 2), (MESH, 3)])
def test_conversion_loads_actual_nodes_elements_and_groups_in_gmsh(tmp_path, data, dimension):
    gmsh = pytest.importorskip("gmsh")
    source, output = tmp_path / "mesh.su2", tmp_path / "mesh.msh"
    source.write_text(data)
    before = source.read_bytes()
    info = convert_su2(source, output)
    gmsh.initialize(interruptible=False)
    try:
        gmsh.open(str(output))
        assert len(gmsh.model.mesh.getNodes()[0]) == info["nodes"]
        assert sum(len(tags) for tags in gmsh.model.mesh.getElements(dimension)[1]) == info["cells"]
        names = {gmsh.model.getPhysicalName(dim, tag) for dim, tag in gmsh.model.getPhysicalGroups()}
        assert names == {"fluid", *info["boundaries"]}
        assert gmsh.model.mesh.getNode(1)[0] == pytest.approx([0, 0, 0])
    finally:
        gmsh.finalize()
    assert source.read_bytes() == before


@pytest.mark.parametrize("data", [MESH2D.replace("0 0 0", "nan 0 0"),
    MESH2D.replace("5 0 1 2", "5 0 1 99"), MESH2D.replace("3 0 1", "3 0"),
    MESH2D.replace("2 1 4", "2 1 90"), MESH2D + "NZONE= 2\n",
    MESH2D.replace("MARKER_TAG= farfield", "MARKER_TAG= airfoil")])
def test_malformed_mesh_is_rejected(tmp_path, data):
    source = tmp_path / "bad.su2"
    source.write_text(data)
    with pytest.raises(ValueError):
        convert_su2(source, tmp_path / "mesh.msh")


@pytest.mark.parametrize("selected_name", ["selected.su2", ""])
def test_view_buttons_prompt_even_with_completed_mesh_and_restored_run_path(ui, tmp_path, monkeypatch, selected_name):
    generated = tmp_path / "generated.su2"
    generated.write_text(MESH2D)
    restored = tmp_path / "restored.su2"
    restored.write_text(MESH2D)
    selected = tmp_path / selected_name if selected_name else None
    if selected:
        selected.write_text(MESH2D)
    opened, prompts = [], []
    def choose_mesh(**kwargs):
        prompts.append(kwargs)
        return str(selected) if selected else ""
    monkeypatch.setattr("whisper.workbench.cfd_ui.filedialog.askopenfilename", choose_mesh)
    monkeypatch.setattr("whisper.workbench.cfd_mesh_view.MeshViewer.open", lambda self, path: opened.append(path))
    ui.run_mesh_path.set(str(restored))
    ui._view_mesh()
    ui._mesh2d_last_path = str(generated)
    ui._view_mesh()
    assert opened == ([selected, selected] if selected else [])
    assert ui.run_mesh_path.get() == str(restored)
    assert ui.run_process is None
    ui.dimension.set("3D")
    ui._refresh_tabs()
    ui.run3d_frame.mesh.set(str(restored))
    ui.mesh3d_frame.view_mesh()
    ui.mesh3d_frame.latest_result = {"mesh_path": str(generated)}
    ui.mesh3d_frame.view_mesh()
    assert opened == ([selected] * 4 if selected else [])
    assert ui.run3d_frame.mesh.get() == str(restored)
    assert len(prompts) == 4
    assert all(prompt["filetypes"] == (("SU2 mesh", "*.su2"),) for prompt in prompts)


def test_viewer_failure_reports_error_without_blocking_tk(root, ui, tmp_path, monkeypatch):
    source = tmp_path / "bad.su2"
    source.write_text("Not a mesh")
    errors = []
    monkeypatch.setattr("whisper.workbench.cfd_mesh_view.messagebox.showerror", lambda *a, **kw: errors.append(a))
    from test_cfd_results_ui import wait_for
    ui._view_mesh(source)
    responsive = []
    root.after(1, lambda: responsive.append(True))
    wait_for(root, lambda: bool(errors))
    assert responsive and not ui.mesh_viewer.jobs
    assert "Unable to view mesh" in errors[0][0]


def test_native_viewer_main_and_packaged_dispatch(tmp_path, monkeypatch):
    gmsh = pytest.importorskip("gmsh")
    source = tmp_path / "mesh.su2"
    source.write_text(MESH2D)
    opened = []
    filenames = []
    def view():
        opened.append(len(gmsh.model.mesh.getNodes()[0]))
        filenames.append(gmsh.model.getFileName())
    monkeypatch.setattr(gmsh.fltk, "run", view)
    assert main([str(source)]) == 0 and opened == [5]
    assert filenames == [str(source.resolve())]
    with patch.object(sys, "frozen", True, create=True):
        assert viewer_command(source)[1:] == ["--mesh-viewer", str(source)]
    spec = importlib.util.spec_from_file_location("mesh_view_launcher", Path(__file__).resolve().parents[1] / "packaging/whisper_launcher.py")
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    with patch("sys.argv", ["app.exe", "--mesh-viewer", str(source)]), patch("whisper.workbench.cfd_mesh_view.main", return_value=0) as worker:
        assert launcher.main() == 0
        worker.assert_called_once_with([str(source)])


def test_packaged_viewer_error_is_reported_without_console(tmp_path, monkeypatch):
    source, error = tmp_path / "bad.su2", tmp_path / "error.txt"
    source.write_text("Invalid mesh")
    monkeypatch.setattr(sys, "stderr", None)
    assert main([str(source), "--error-file", str(error)]) == 1
    assert "Unable to view mesh" in error.read_text()


def test_mixed_3d_cell_connectivity_is_retained(tmp_path):
    gmsh = pytest.importorskip("gmsh")
    source, output = tmp_path / "mixed.su2", tmp_path / "mixed.msh"
    source.write_text("NDIME= 3\nNELEM= 3\n12 0 1 2 3 4 5 6 7\n13 0 1 2 4 5 6\n14 0 1 2 3 4\nNPOIN= 8\n"
                      "0 0 0\n1 0 0\n1 1 0\n0 1 0\n0 0 1\n1 0 1\n1 1 1\n0 1 1\n"
                      "NMARK= 1\nMARKER_TAG= body\nMARKER_ELEMS= 1\n9 0 1 2 3\n")
    convert_su2(source, output)
    gmsh.initialize(interruptible=False)
    try:
        gmsh.open(str(output))
        for code, expected in ((5, list(range(1, 9))), (6, [1, 2, 3, 5, 6, 7]), (7, [1, 2, 3, 4, 5])):
            assert list(gmsh.model.mesh.getElementsByType(code)[1]) == expected
    finally:
        gmsh.finalize()
