"""An exported diagnostic mesh must not imply run eligibility."""
import pytest
from typer.testing import CliRunner

from whisper import cli, owned_step
from whisper.workbench.cfd_mesh3d import Mesh3dSettings, generate_step_mesh


@pytest.mark.parametrize("eligible", [False, None])
def test_diagnostic_export_is_a_cli_failure(tmp_path, monkeypatch, eligible):
    path = tmp_path / "input.step"
    path.write_bytes(b"placeholder")
    monkeypatch.setattr(cli, "_owned_step_platform", lambda: True)
    report = dict(structural_status="passed")
    if eligible is not None:
        report["eligible_for_run"] = eligible
    monkeypatch.setattr(owned_step, "execute_step", lambda *a, **kw: dict(report=report))
    monkeypatch.setattr(owned_step, "export_step_mesh", lambda result, folder: folder / "mesh.su2")
    result = CliRunner().invoke(cli.app, ["mesh3d", str(path), "--output", str(tmp_path / "mesh"),
                                        "--evidence-dir", str(tmp_path / "capture")])
    assert result.exit_code == 2
    assert "not eligible" in result.output and "DIAGNOSTIC MESH" in result.output
    assert "structural: passed" not in result.output


def test_closed_cavity_reports_si_volume_and_refuses_export(tmp_path):
    gmsh = pytest.importorskip("gmsh")
    path = tmp_path / "hollow.step"
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        gmsh.model.add("sealed")
        occ = gmsh.model.occ
        outer = occ.addBox(0, 0, 0, 1000, 1000, 1000)
        inner = occ.addBox(100, 100, 100, 100, 100, 100)
        occ.cut([(3, outer)], [(3, inner)])
        occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    with pytest.raises(ValueError, match=r"disconnected fluid regions \(2\).*m\^3: 0\.001,"):
        generate_step_mesh(path, tmp_path / "mesh", Mesh3dSettings(), job_id="hollow")
    assert not (tmp_path / "mesh/mesh.su2").exists()
