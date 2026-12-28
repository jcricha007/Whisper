import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from whisper.models import AnalysisCase, CoordinateSystem


EXAMPLE = Path(__file__).parents[1] / "examples" / "minimal_case.json"


def test_example_case_is_valid() -> None:
    case = AnalysisCase.model_validate_json(EXAMPLE.read_text(encoding="utf-8"))
    assert case.case_id == "whisper-001-geometry-check"
    assert int(case.fidelity) == 0


def test_unknown_fields_are_rejected() -> None:
    payload = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    payload["silently_ignored"] = True
    with pytest.raises(ValidationError):
        AnalysisCase.model_validate(payload)


def test_tier_zero_requires_geometry_backend() -> None:
    payload = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    payload["backend"] = "su2"
    with pytest.raises(ValidationError, match="Tier 0"):
        AnalysisCase.model_validate(payload)


def test_coordinate_axes_must_be_distinct() -> None:
    with pytest.raises(ValidationError, match="different physical axes"):
        CoordinateSystem(forward="+x", up="-x")

