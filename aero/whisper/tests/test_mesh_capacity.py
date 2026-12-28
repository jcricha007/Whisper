"""High-capacity boundaries and structural replay; never execute native tools."""
from dataclasses import asdict
import hashlib
from pathlib import Path
import pytest
from whisper import capacity, mesh_capsule, mesh_inspection
from whisper.owned_step import mesh_limits
from whisper.workbench.cfd_mesh3d import Mesh3dSettings
from whisper.workbench.mesh_presets import presets, MAXIMUM_NAME
from test_mesh_capsule import STEP
from test_preparation_3d import MESH


def request(settings):
    return dict(protocol=1,operation='mesh3d',job_id='capacity-test',settings=asdict(settings),
                source_sha256=hashlib.sha256(STEP).hexdigest())


def test_maximum_mesh_request_and_process_contract():
    owner=pytest.importorskip('oxcart_owned_process.capacity')
    from oxcart_owned_process.mesh_process import MeshProcessLimits
    from oxcart_owned_process.serial_su2 import Su2ProcessLimits
    settings=Mesh3dSettings(max_seconds=float(capacity.MAX_SECONDS),threads=capacity.MAX_THREADS)
    admitted=mesh_capsule.admit_mesh(STEP,request(settings))
    assert admitted.record['operation']=='mesh3d'
    limits=mesh_limits(settings.max_seconds,settings.threads)
    assert limits.cpu_seconds==capacity.MAX_SECONDS*capacity.MAX_THREADS
    assert capacity.MAX_MESH_BYTES==owner.MAX_FILE_BYTES==limits.file_bytes==Su2ProcessLimits().file_bytes
    assert capacity.MAX_OUTPUT_BYTES==owner.MAX_TOTAL_BYTES==limits.total_bytes
    assert 0<MeshProcessLimits().memory_bytes<=owner.MAX_MEMORY_BYTES
    assert Su2ProcessLimits().cpu_seconds==capacity.MAX_SECONDS


@pytest.mark.parametrize('key,ceiling',[('max_nodes',capacity.MAX_NODES),('max_cells',capacity.MAX_CELLS),
    ('threads',capacity.MAX_THREADS),('max_seconds',capacity.MAX_SECONDS)])
def test_above_ceiling_request_refused(key,ceiling):
    settings=Mesh3dSettings(**{key:ceiling+1})
    with pytest.raises(ValueError):mesh_capsule.admit_mesh(STEP,request(settings))


def test_maximum_preset_is_explicit_and_preserves_marker_names():
    values=presets(3)[MAXIMUM_NAME]
    assert values['max_nodes']==capacity.MAX_NODES and values['max_cells']==capacity.MAX_CELLS
    assert values['max_seconds']==capacity.MAX_SECONDS and 1<=values['threads']<=capacity.MAX_THREADS
    assert values['algorithm_3d']==10 and not any(key.endswith('_marker') for key in values)
    assert MAXIMUM_NAME not in presets(2)


def test_million_cell_mesh_passes_former_bytes_counts_and_lines_limits(tmp_path):
    # Repeated topology exercises size handling only, not a physically valid grid.
    path=tmp_path/'large.su2'
    with path.open('wb') as stream:
        stream.write(b'NDIME=3\nNELEM=1000001\n')
        chunk=b'10 0 1 2 3 000000\n'*10000
        for _ in range(100):stream.write(chunk)
        stream.write(b'10 0 1 2 3 000000\nNPOIN=250001\n')
        for _ in range(25):stream.write(b'0 0 0\n'*10000)
        stream.write(b'0 0 0\nNMARK=2\nMARKER_TAG=body\nMARKER_ELEMS=1\n5 0 1 2\nMARKER_TAG=outer\nMARKER_ELEMS=1\n5 1 2 3\n')
    assert path.stat().st_size>16*1024**2
    report=mesh_inspection.inspect_mesh_file(path)
    assert report['cells']==1000001 and report['nodes']==250001
    assert mesh_inspection.inspect_mesh_bytes(path.read_bytes())==report


@pytest.mark.parametrize('header,detail',[(b'NELEM=250000001\n','NELEM'),(b'NPOIN=50000001\n','NPOIN')])
def test_limit_error_identifies_the_count(header,detail):
    with pytest.raises(mesh_inspection.MeshInspectionBudgetExceeded,match=detail):
        mesh_inspection.inspect_mesh_bytes(header)


def test_streamed_inspection_checks_digest_and_cancellation(tmp_path):
    path=tmp_path/'mesh.su2';path.write_text(MESH)
    with pytest.raises(ValueError,match='changed'):
        mesh_inspection.inspect_mesh_file(path,expected_sha256='0'*64)
    def cancel():raise InterruptedError('cancel')
    with pytest.raises(InterruptedError):mesh_inspection.inspect_mesh_file(path,checkpoint=cancel)


def test_legacy_receipt_reinspected_without_rewriting(owned,tmp_path,monkeypatch):
    from whisper import owned_step
    from test_owned_step import _real_mesh_limits
    monkeypatch.setattr(owned_step,'mesh_limits',_real_mesh_limits)
    pytest.importorskip('oxcart_owned_process.mesh_process')
    outcome=owned_step.execute_step(owned[0],tmp_path/'evidence',settings=asdict(Mesh3dSettings()))
    root=Path(outcome['root'])
    import json
    receipt=json.loads((root/'mesh_receipt.json').read_bytes())
    legacy=mesh_capsule.build_mesh_receipt(root,receipt['termination'],
        expected_admission_sha256=receipt['admission_sha256'],expected_runtime_sha256=receipt['runtime_sha256'],inspection_policy=1)
    raw=mesh_capsule._encoded(legacy);(root/'mesh_receipt.json').write_bytes(raw)
    report=mesh_capsule.inspect_mesh(root,expected_receipt_sha256=hashlib.sha256(raw).hexdigest())
    assert report['eligible_for_run'] and report['integrity']=='passed'
    assert (root/'mesh_receipt.json').read_bytes()==raw


from test_owned_step import owned
