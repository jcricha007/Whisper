import json
import math

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from whisper.willow_flow import run, solve


def passage():
    return dict(schema="willow-annulus-1", revision="sha256:"+"a"*64, hub_m=.02,
                tip_m=.049, rotor_z_m=[.02,.04], blade_count=9,
                stations_m=[[.06,.05],[.04,.05],[.02,.05],[0,.05]])


SETTINGS = dict(flow=.1, rpm=12000, rise=150, density=1.2)


def test_exact_cylindrical_flow():
    report, _, _, fields = solve(passage(), **SETTINGS)
    area = math.pi*(.05**2-.02**2)
    np.testing.assert_allclose(fields["axial_m_s"], -.1/area, atol=1e-9)
    assert np.abs(fields["radial_m_s"]).max() < 1e-9
    assert report["volume_m3"] == pytest.approx(.06*area)
    assert report["ideal_air_power_w"] == 15
    assert report["blade_passing_hz"] == 1800
    assert np.ptp(fields["static_pa_relative_to_inlet_total"]) == pytest.approx(150)
    assert np.all((fields["relative_tangential_m_s"] < 0) == fields["rotor_zone"])


def test_contraction_files_and_refinement(tmp_path):
    meshio = pytest.importorskip("meshio")
    case = passage()
    case["stations_m"][-1][1] = .04
    source = tmp_path/"passage.json"
    source.write_text(json.dumps(case))
    coarse = run(source, tmp_path/"case", radial=6, **SETTINGS)
    fine, _, _, _ = solve(case, radial=12, **SETTINGS)
    assert coarse["flux_error_relative"] < 1e-9 and fine["flux_error_relative"] < 1e-9
    assert fine["volume_m3"] == pytest.approx(coarse["volume_m3"])
    mesh = meshio.read(tmp_path/"case/passage.vtu")
    assert len(mesh.cells_dict["triangle"]) == coarse["cells"]
    with pytest.raises(ValueError):
        run(source, tmp_path/"case", **SETTINGS)


@pytest.mark.parametrize("change", [dict(hub_m=.055), dict(rotor_z_m=[.03,.04]),
                                    dict(tip_m=.051),dict(blade_count=True)])
def test_bad_profile(change):
    with pytest.raises(ValueError):
        solve(passage() | change, **SETTINGS)


@pytest.mark.parametrize("change", [dict(rpm=0), dict(flow=float("nan")), dict(radial=1000)])
def test_bad_settings(change):
    with pytest.raises(ValueError):
        solve(passage(), **(SETTINGS | change))
