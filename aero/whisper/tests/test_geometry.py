import json
from pathlib import Path

from whisper.geometry import qualify_geometry
from whisper.validation import load_case


EXAMPLE = Path(__file__).parents[1] / "examples" / "minimal_case.json"


def test_example_geometry_qualification_passes() -> None:
    case = load_case(EXAMPLE)
    result = qualify_geometry(case, EXAMPLE)
    assert result.passed
    assert result.size_bytes and result.size_bytes > 0
    assert result.actual_sha256 == case.geometry.sha256


def test_hash_mismatch_fails_without_repair(tmp_path: Path) -> None:
    payload = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    source = EXAMPLE.parent / payload["geometry"]["uri"]
    geometry = tmp_path / "changed.stl"
    geometry.write_bytes(source.read_bytes() + b"\nchanged\n")
    payload["geometry"]["uri"] = geometry.name
    case_path = tmp_path / "case.json"
    case_path.write_text(json.dumps(payload), encoding="utf-8")

    result = qualify_geometry(load_case(case_path), case_path)
    assert not result.passed
    assert any(check.name == "sha256" and check.status.value == "fail" for check in result.checks)

