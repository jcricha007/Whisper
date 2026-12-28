"""Exercise the real wrapper gate with stock execution dependencies isolated."""
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import whisper.slipstream as slipstream

from test_layer_face_evidence import native


@pytest.fixture
def runner(tmp_path, monkeypatch):
    service = ModuleType('whisper.service'); service.write_json = lambda *args: None
    validation = ModuleType('whisper.validation'); validation.sha256_file = lambda *args: ''
    monkeypatch.setitem(sys.modules, 'whisper.service', service)
    monkeypatch.setitem(sys.modules, 'whisper.validation', validation)
    evidence_path = Path(slipstream.__file__).with_name('evidence.py')
    evidence_spec = importlib.util.spec_from_file_location('whisper.slipstream._layer_evidence_test', evidence_path)
    evidence_module = importlib.util.module_from_spec(evidence_spec)
    evidence_spec.loader.exec_module(evidence_module)
    monkeypatch.setitem(sys.modules, 'whisper.slipstream.evidence', evidence_module)
    original = slipstream.backend
    def backend(name):
        if name == 'runner':
            return SimpleNamespace(Runner=type('StockRunner', (), {}), _Cancelled=RuntimeError)
        return original(name)
    monkeypatch.setattr(slipstream, 'backend', backend)
    path = Path(slipstream.__file__).with_name('runner.py')
    spec = importlib.util.spec_from_file_location('whisper.slipstream._layer_gate_test', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    cls = module.runner_class({}, 60)
    obj = cls.__new__(cls)
    obj.get = lambda run_id: {'config': {'layers': {'count': 3}}}
    case = tmp_path / 'case'; case.mkdir()
    (case / 'log.checkMesh').write_text('Mesh OK.\nNumber of regions: 1\nMin volume = 1e-5\n')
    return obj, case


def test_wrapper_blocks_100_percent_thickness_without_native_faces(runner):
    obj, case = runner
    (case / 'log.snappyHexMesh').write_text('model 100 3 3 0.01 100\n')
    with pytest.raises(ValueError, match='Thickness percentage'):
        obj._admit_solver_mesh(case, 'run')


def test_wrapper_uses_native_face_count(runner):
    obj, case = runner
    native(case / 'whisper-layer-evidence', [3, 3, 3, 0])
    obj._admit_solver_mesh(case, 'run')


def test_wrapper_blocks_low_native_face_count_even_with_full_thickness(runner):
    obj, case = runner
    native(case / 'whisper-layer-evidence', [3, 0, 0, 0])
    (case / 'log.snappyHexMesh').write_text('model 4 3 3 0.01 100\n')
    with pytest.raises(ValueError, match='solving is blocked'):
        obj._admit_solver_mesh(case, 'run')
