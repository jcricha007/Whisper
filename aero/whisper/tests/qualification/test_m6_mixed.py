"""Mixed-grid geometry, topology, and extended-run guardrails."""
import pytest

from whisper.qualification import su2_m6 as m6

np = pytest.importorskip("numpy")
from whisper.qualification import m6_mixed as mixed


def test_extended_run_keeps_physics_and_stopping_threshold():
    original = (b"SOLVER= RANS\r\nITER= 999999\r\nCONV_STARTITER= 10\r\n"
                b"CONV_CAUCHY_EPS= 1E-6\r\nLINEAR_SOLVER_ITER= 10\r\n")
    ordinary = m6.reporting_config(original, False)
    assert ordinary == original + m6.WHISPER_HISTORY_OVERRIDE
    delayed = m6.reporting_config(original, True)
    assert delayed == ordinary.replace(b"999999", b"6000").replace(
        b"CONV_STARTITER= 10", b"CONV_STARTITER= 4500")
    with pytest.raises(ValueError, match="controls"):
        m6.reporting_config(original * 2, True)
    with pytest.raises(ValueError, match="comparison mesh"):
        m6.run(None, None, None, extended=True)


def test_repair_rejects_different_connectivity_before_using_indices(tmp_path):
    path = tmp_path / "mesh.su2"
    path.write_bytes(b"NDIME= 3")
    with pytest.raises(ValueError, match="wall grid"):
        mixed.repair_tip(path, tmp_path / "repair")
    with pytest.raises(ValueError, match="STEP core"):
        mixed.layer_mesh(path, tmp_path / "layer")


def test_checkpoints_use_native_iteration_numbers_and_deduplicate_final():
    from types import SimpleNamespace
    values = list(range(2013))
    h = SimpleNamespace(iterations=values, lifts=values, drags=values,
                        pitching_moments=values, density_residuals=[-v/1000 for v in values])
    rows = m6.history_checkpoints(h)
    assert [r["iteration"] for r in rows] == [0, 500, 1000, 1500, 2012]
    assert rows[-1]["cl"] == 2012 and rows[-1]["density_drop"] == pytest.approx(2.012)


def test_prism_interior_fold_even_with_positive_end_faces():
    # Two axes reverse at different heights. The interior determinant
    # (1-3t)(1-1.5t) is negative between the two roots.
    p = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[1,0,1],[0,1,1]], float)
    assert mixed.prism_minimum(p[None])[0] == pytest.approx(1)
    p[4,0], p[5,1] = -2, -.5
    assert mixed.prism_minimum(p[None])[0] == pytest.approx(-.125)


def test_hex_bernstein_screen_includes_interior():
    p = np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],
                  [0,0,1],[1,0,1],[1,1,1],[0,1,1]], float)
    assert mixed.hex_jacobian_bound(p[None])[0] == pytest.approx(1)
    p[4:, :2] *= [-2, -.5]
    assert mixed.hex_jacobian_bound(p[None])[0] < 0


def test_mixed_grid_round_trip_and_marker_accounting(tmp_path):
    pytest.importorskip("scipy")
    x = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[1,0,1],[0,1,1],[0,0,2]], float)
    t = np.array([[3,4,5,6]])
    p = np.array([[0,1,2,3,4,5]])
    cells = {10:t, 13:p}
    markers = {"WING": {5:np.array([[0,2,1]])},
               "FARFIELD": {5:np.array([[3,4,6],[4,5,6],[5,3,6]])},
               "SYMMETRY": {9:np.array([[0,1,4,3],[1,2,5,4],[2,0,3,5]])}}
    info = mixed.validate_grid(x, cells, markers)
    assert info["type_13_minimum_jacobian"] == pytest.approx(1)
    path = tmp_path / "mixed.su2"
    mixed.write_grid(path, x, cells, markers)
    assert mixed.validate_grid(*mixed.read_grid(path)) == info
    with pytest.raises(FileExistsError):
        mixed.write_grid(path, x, cells, markers)
    with pytest.raises(ValueError, match="Jacobian"):
        mixed.validate_grid(x, {10:t[:, [1,0,2,3]], 13:p}, markers)
    markers["WING"][5] = np.array([[3,4,5]])
    with pytest.raises(ValueError, match="exterior"):
        mixed.validate_grid(x, cells, markers)


def test_external_comparison_checks_pins_and_uses_no_extrapolation(tmp_path):
    from whisper.qualification.m6_references import SURFACES, compare_sections, read_surfaces

    (tmp_path / SURFACES["CFL3D"][0]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="CFL3D"):
        read_surfaces(tmp_path)
    section = dict(eta=.9, side="upper", taps=[[0, 5, 6], [.2, 0, .9], [.4, .75, .6]])
    curves = {(.9, "upper"): np.array([[.1, 1.], [.3, .6], [.4, .5]])}
    row, = compare_sections("variant", [section], {"code": curves})
    assert row["samples"] == 3 and row["supported"] == 2
    assert row["su2_vs_code_rmse"] == pytest.approx(.1)
    assert row["code_vs_tunnel_peak"] == pytest.approx(.8)
    assert row["peak_x_over_c"] == .2
    assert row["su2_peak_x_over_c"] == .2
    section["taps"][1][2] = 0.
    section["taps"][2][2] = -.3
    row, = compare_sections("changed", [section], {"code": curves})
    assert row["peak_x_over_c"] == .2
    assert row["su2_peak_x_over_c"] == .4
    assert row["code_at_su2_peak"] == .5


def test_prism_stacks_measure_projected_thickness_and_require_continuity():
    from whisper.qualification.m6_surface import prism_stacks

    wing = np.array([[0, 1, 2]])
    base = np.array([[0.,0,0],[1,0,0],[0,1,0]])
    xyz = np.vstack([base, base + [.1,0,.01], base + [.2,0,.03]])
    prisms = np.array([[0,1,2,3,4,5], [3,4,5,6,7,8]])
    row, = prism_stacks(xyz, wing, prisms, limits=(0,))
    assert row["layers"] == 2 and row["area_m2"] == .5
    assert row["first_mean_m"] == pytest.approx(.01)
    assert row["total_min_m"] == pytest.approx(.03)
    prisms[1, 0] = 0
    with pytest.raises(ValueError, match="Discontinuous"):
        prism_stacks(xyz, wing, prisms, limits=(0,))


def test_optional_native_mixed_replay():
    """Exercise real mixed-cell exports only when completed captures are supplied."""
    import os
    from pathlib import Path

    root = os.environ.get("WHISPER_M6_MIXED_REPLAY")
    if not root:
        pytest.skip("Set WHISPER_M6_MIXED_REPLAY to the local M6 capture directory.")
    if (Path(root) / "wall-wake").is_dir():
        prior = Path(root) / "wall-wake" / "history.csv"
        delayed = Path(root) / "serial-wall" / "history.csv"
        assert delayed.read_bytes().startswith(prior.read_bytes())
    for case, variant, extended in [("clean-run", "clean", True),
                                    ("long-wall", "wall-wake", True),
                                    ("serial-wall", "wall-wake", True),
                                    ("cad-core-run", "cad-core", False),
                                    ("cad-run", "cad-layer", False),
                                    ("cad-deep-run", "cad-deep", False),
                                    ("cad-tip-run", "cad-tip", False),
                                    ("cad-refined-run", "cad-refined", False)]:
        result = m6.review(Path(root) / case)
        assert result["variant"] == variant and result["extended"] is extended
        assert result["threads"] == (6 if case == "long-wall" else None)
        assert len(result["sections"]) == 14 and not result["qualified"]
        assert sum(s["samples"] for s in result["sections"]) == 272
        assert sum(i["nodes"] for i in result["wall"]["intervals"]) == result["wall"]["nodes"]
        assert result["boundary_balance"]["markers"]["FARFIELD"]["incoming_fraction"] == 1.
        assert set(result["surface_loads"]["total"]) == {"CL","CD","CSF","CMx","CMy","CMz"}
        if variant == "clean":
            assert not any("distorted" in line for line in result["warnings"])
        if variant in {"cad-layer", "cad-deep", "cad-refined", "cad-tip"}:
            stacks = result["wall"]["prism_stacks"]
            assert len(stacks) == 8
            assert sum(s["faces"] for s in stacks) == m6.VARIANTS[variant][1][1]
            assert {s["layers"] for s in stacks} == {12 if variant == "cad-layer" else 21}
