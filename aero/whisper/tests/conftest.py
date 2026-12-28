import hashlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def su2_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mesh = tmp_path / "mesh.su2"
    mesh.write_text("NDIME= 2\nNPOIN= 0\nNELEM= 0\n", encoding="utf-8")
    payload = {
        "schema_version": "1.0", "case_id": "whisper-003-su2-test",
        "geometry": {"uri": "mesh.su2",
            "sha256": hashlib.sha256(mesh.read_bytes()).hexdigest(), "length_unit": "m",
            "coordinates": {"forward": "+x", "up": "+z"},
            "watertight_required": False, "boundary_names": ["airfoil"]},
        "reference": {"area_m2": 1.0, "length_m": 1.0, "span_m": 1.0,
            "chord_m": 1.0, "moment_center_m": [0.0, 0.0, 0.0]},
        "atmosphere": {"altitude_m": 0.0, "pressure_pa": 101325.0,
            "temperature_k": 288.15, "density_kg_m3": 1.225,
            "dynamic_viscosity_pa_s": 0.000017894},
        "flow": {"mach": 0.2, "angle_of_attack_deg": 2.0,
            "sideslip_deg": 0.0, "reynolds_number": 1000000.0},
        "fidelity": 2, "backend": "su2", "physics_recipe": "external-native-case",
        "source": "standalone", "metadata": {}
    }
    case = tmp_path / "case.json"
    case.write_text(json.dumps(payload), encoding="utf-8")
    native = tmp_path / "native"
    native.mkdir()
    (native / "mesh.su2").write_bytes(mesh.read_bytes())
    config = native / "case.cfg"
    rows = [f'{index},{-2.0 - index * 0.25:.8f},{0.3 + (30-index) * 0.000001:.8f},'
        f'{0.02 + (30-index) * 0.0000001:.9f},-0.01'
        for index in range(1, 31)]
    history = '"Inner_Iter","rms[Rho]","CL","CD","CMz"\n' + '\n'.join(rows) + '\n'
    config.write_text("MESH_FILENAME = 'mesh.su2'\nfrom pathlib import Path\n"
        f"Path('history.csv').write_text({history!r})\nprint('fake SU2 complete')\n",
        encoding="utf-8")
    import sys
    monkeypatch.setenv("WHISPER_SU2_COMMAND", sys.executable)
    return case, native, config.name
