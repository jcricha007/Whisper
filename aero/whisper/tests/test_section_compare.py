import hashlib
import json

import pytest

from whisper.adapters.neuralfoil import SectionRequest
from whisper.section_compare import compare_section, main


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def files(tmp_path):
    root = tmp_path / "screen"
    root.mkdir()
    for name in ("airfoil.dat", "stdout.log", "stderr.log"):
        (root / name).write_bytes(b"fixture")
    airfoil_sha = digest(b"fixture")
    request = SectionRequest(airfoil_sha256=airfoil_sha, alpha_deg=[2, 0],
                             reynolds_number=1_000_000)
    write(root / "request.json", request.model_dump(mode="json"))
    native = dict(CL=[0.2, 0], CD=[0.01, 0.01], CM=[0, 0], analysis_confidence=[1, 1],
                  Top_Xtr=[1, 1], Bot_Xtr=[1, 1])
    write(root / "native.json", {"native": native,
          "versions": dict(neuralfoil="0.3.3", aerosandbox="fixture", numpy="fixture", scipy="fixture"),
          "neuralfoil_resources": {k: "0" * 64 for k in (
              "main.py", "nn_weights_and_biases/nn-large.npz",
              "nn_weights_and_biases/scaled_input_distribution.npz")}})
    write(root / "screening-execution.json", {"execution": "completed", "return_code": 0,
          "elapsed_seconds": 1, "artifacts": {p.name: digest(p.read_bytes()) for p in root.iterdir()}})
    source = tmp_path / "retained.txt"
    source.write_bytes(b"synthetic offline producer evidence")
    capture_path = tmp_path / "capture.json"
    capture = {"format": "whisper-scirocco-capture", "schema_version": "1.0",
               "source_build_sha256": "9" * 64, "source_result_sha256": digest(source.read_bytes()),
               "version": "fixture", "airfoil_sha256": airfoil_sha,
               "coefficient_convention": "unit-chord-2d-quarter-chord-neuralfoil-signs",
               "reynolds_number": 1_000_000, "mach": 0, "mode": "viscous",
               "n_crit": 9, "xtr_upper": 1, "xtr_lower": 1,
               "points": [dict(alpha_deg=a, cl=c, cd=0.015, cm=0, converged=True)
                          for a, c in [(0, 0), (2, 0.3)]]}
    write(capture_path, capture)
    return root, capture_path, source, capture


def test_read_only_exact_angle_join(files, capsys):
    root, path, source, _ = files
    before = {p: p.read_bytes() for p in [*root.iterdir(), path, source]}
    assert main([str(root), str(path), str(source)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert [row["alpha_deg"] for row in report["points"]] == [2, 0]
    assert report["points"][0]["cl"]["scirocco_minus_neuralfoil"] == pytest.approx(0.1)
    assert report["status"] == "screening_comparison_only"
    assert report["physical_validation"] == "not_assessed"
    assert all(p.read_bytes() == data for p, data in before.items())


@pytest.mark.parametrize("key,value,message", [
    ("mach", 0.1, "mach"),
    ("mode", "inviscid", "mode"),
    ("n_crit", 8, "n_crit"),
    ("reynolds_number", 999_999, "reynolds_number"),
    ("coefficient_convention", "other-moment-reference", "coefficient_convention"),
    ("airfoil_sha256", "1" * 64, "airfoil_sha256"),
])
def test_rejects_incompatible_conditions(files, key, value, message):
    root, path, source, capture = files
    capture[key] = value
    write(path, capture)
    with pytest.raises(ValueError, match=message):
        compare_section(root, path, source)


@pytest.mark.parametrize("key,value,message", [
    ("alpha_deg", 2, "one Scirocco point"),
    ("alpha_deg", 1, "one Scirocco point"),
    ("converged", False, "convergence"),
    ("converged", 1, "valid boolean"),
    ("cl", float("nan"), "finite"),
    ("cd", -0.1, "greater than or equal"),
])
def test_rejects_invalid_points(files, key, value, message):
    root, path, source, capture = files
    capture["points"][0][key] = value
    write(path, capture)
    with pytest.raises(ValueError, match=message):
        compare_section(root, path, source)


def test_source_receipt_and_neuralfoil_drift(files):
    root, path, source, _ = files
    original = source.read_bytes()
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="source result hash mismatch"):
        compare_section(root, path, source)
    source.write_bytes(original)
    (root / "native.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Screening artifact mismatch"):
        compare_section(root, path, source)


def test_duplicate_json_fields_are_refused(files):
    root, path, source, _ = files
    path.write_text('{"schema_version":"1.0","schema_version":"2.0"}')
    with pytest.raises(ValueError, match="Duplicate JSON field"):
        compare_section(root, path, source)


def test_confidence_gate_cannot_be_treated_as_a_comparison(files):
    root, path, source, _ = files
    native_path = root / "native.json"
    native = json.loads(native_path.read_text())
    native["native"]["analysis_confidence"][0] = 0
    write(native_path, native)
    execution_path = root / "screening-execution.json"
    execution = json.loads(execution_path.read_text())
    execution["artifacts"]["native.json"] = digest(native_path.read_bytes())
    write(execution_path, execution)
    with pytest.raises(ValueError, match="confidence gate"):
        compare_section(root, path, source)


def test_rejects_oversized_capture(files):
    from whisper.section_compare import MAX_CAPTURE_BYTES

    root, path, source, _ = files
    path.write_bytes(b" " * (MAX_CAPTURE_BYTES + 1))
    with pytest.raises(ValueError, match="regular file no larger"):
        compare_section(root, path, source)
