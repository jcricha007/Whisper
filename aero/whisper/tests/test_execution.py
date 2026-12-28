import os
import json
from pathlib import Path

import pytest

from whisper.adapters.su2 import execute_su2
from whisper.execution import run_process
from whisper.models import ExecutionStatus


def test_su2_native_case_executes_and_preserves_evidence(su2_case, tmp_path: Path):
    if os.name == 'nt':
        case,native,config=su2_case
        with pytest.raises(RuntimeError,match='Raw Windows'):
            execute_su2(case_path=case,native_case=native,config=config,output_directory=tmp_path/'run')
        assert not (tmp_path/'run').exists()
        return
    case, native, config = su2_case
    output = tmp_path / "run"
    record = execute_su2(case_path=case, native_case=native, config=config,
        output_directory=output, timeout_seconds=10)
    assert record.status == ExecutionStatus.COMPLETED
    assert record.return_code == 0
    assert (output / "native_case" / "history.csv").is_file()
    assert (output / "execution.json").is_file()
    assert (output / "manifest.json").is_file()
    assert "fake SU2 complete" in (output / "stdout.log").read_text()
    assert {x.path for x in record.input_artifacts} == {"case.cfg", "mesh.su2"}
    payload = json.loads((output / "execution.json").read_text())
    assert "not aerodynamic validation" in payload["warning"]
    assert payload["schema_version"] == "1.2"
    assert payload["case_sha256"]
    assert payload["geometry_sha256"]
    assert payload["config_path"] == "case.cfg"


def test_existing_output_is_never_overwritten(su2_case, tmp_path: Path):
    if os.name == 'nt':
        case,native,config=su2_case
        output=tmp_path/'run';output.mkdir();(output/'sentinel').write_bytes(b'preserve existing output')
        with pytest.raises(RuntimeError,match='Raw Windows'):
            execute_su2(case_path=case,native_case=native,config=config,output_directory=tmp_path/'run')
        assert (output/'sentinel').read_bytes()==b'preserve existing output'
        assert {p.name for p in output.iterdir()}=={'sentinel'}
        return
    case, native, config = su2_case
    output = tmp_path / "run"; output.mkdir()
    with pytest.raises(ValueError, match="already exists"):
        execute_su2(case_path=case, native_case=native, config=config,
            output_directory=output)


def test_config_must_stay_inside_native_case(su2_case, tmp_path: Path):
    if os.name == 'nt':
        case,native,config=su2_case
        with pytest.raises(RuntimeError,match='Raw Windows'):
            execute_su2(case_path=case,native_case=native,config='../case.cfg',output_directory=tmp_path/'run')
        assert not (tmp_path/'run').exists()
        return
    case, native, _ = su2_case
    with pytest.raises(ValueError, match="relative path"):
        execute_su2(case_path=case, native_case=native, config="../case.cfg",
            output_directory=tmp_path / "run")


def test_native_mesh_must_match_canonical_hash(su2_case, tmp_path: Path):
    if os.name == 'nt':
        case,native,config=su2_case
        (native/'mesh.su2').write_text('different mesh',encoding='utf-8')
        with pytest.raises(RuntimeError,match='Raw Windows'):
            execute_su2(case_path=case,native_case=native,config=config,output_directory=tmp_path/'run')
        assert not (tmp_path/'run').exists()
        return
    case, native, config = su2_case
    (native / "mesh.su2").write_text("different mesh", encoding="utf-8")
    with pytest.raises(ValueError, match="mesh hash does not match"):
        execute_su2(case_path=case, native_case=native, config=config,
            output_directory=tmp_path / "run")


def test_process_timeout_is_recorded(tmp_path: Path):
    import sys
    script = tmp_path / "slow.py"
    script.write_text("import time\ntime.sleep(2)\n", encoding="utf-8")
    result = run_process(command=[sys.executable, str(script)], working_directory=tmp_path,
        stdout_path=tmp_path / "out", stderr_path=tmp_path / "err", timeout_seconds=0.05)
    assert result.status == ExecutionStatus.TIMED_OUT
    assert result.timed_out

