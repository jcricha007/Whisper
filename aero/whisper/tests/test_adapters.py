import os
import json
from unittest.mock import patch

from typer.testing import CliRunner

from whisper.adapters import discover_adapters
from whisper.cli import app
from whisper.adapters.probes import python_backend
from whisper.models import FidelityTier


runner = CliRunner()


def test_registry_contains_approved_candidates() -> None:
    names = {item.name for item in discover_adapters()}
    assert names == {"geometry", "aerosandbox", "neuralfoil", "nfoil", "slipstream", "su2", "openfoam"}


def test_only_implemented_adapters_can_execute() -> None:
    enabled = {item.name for item in discover_adapters() if item.execution_enabled}
    assert "geometry" in enabled
    assert enabled <= {"geometry", "su2", "neuralfoil"}


def test_an_unadmitted_neuralfoil_version_is_detected_but_cannot_execute():
    with patch('whisper.adapters.probes.importlib.util.find_spec', return_value=object()), \
         patch('whisper.adapters.probes.importlib.metadata.version', return_value='0.4.0'):
        capability = python_backend(name='neuralfoil', module='neuralfoil', distribution='neuralfoil',
            role='section screening', source_url='https://github.com/peterdsharpe/NeuralFoil',
            license_id='MIT', tiers=(FidelityTier.SCREENING,), execution_supported=True,
            supported_versions=('0.3.3',))
    assert capability.available
    assert not capability.execution_enabled
    assert 'not admitted' in capability.detail


def test_su2_execution_enabled_when_detected(su2_case) -> None:
    capabilities = {item.name: item for item in discover_adapters()}
    assert capabilities["su2"].available
    assert capabilities["su2"].execution_enabled is (os.name != "nt")
    if os.name == "nt": assert capabilities["su2"].version is None
    assert not capabilities["openfoam"].execution_enabled


def test_numerical_authority_stays_with_external_tools() -> None:
    capabilities = {item.name: item for item in discover_adapters()}
    assert not capabilities["geometry"].numerical_authority
    for name in {"aerosandbox", "neuralfoil", "nfoil", "slipstream", "su2", "openfoam"}:
        assert capabilities[name].numerical_authority


def test_adapters_json_is_machine_readable() -> None:
    result = runner.invoke(app, ["adapters", "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert {item["name"] for item in payload} >= {"su2", "openfoam", "slipstream"}
    assert all("source_url" in item and "license_id" in item for item in payload)

