"""Manufactured streaming/parser fixtures; no CFD accuracy claims."""
import hashlib
import tracemalloc

import pytest

from whisper.qualification import mesh_stream as stream
from whisper.qualification.openfoam_walls import Tokens, _list, _face
from whisper.qualification.wing_fields import mesh_data



def consume(tokens):
    result = []
    while tokens.peek() is not None:
        result.append(tokens.pop())
    tokens.done()
    return result


@pytest.mark.parametrize('width', [1, 2, 3, 7, 17, 65536])
def test_chunk_boundaries_match_eager_grammar(width):
    text = '/* comment */ FoamFile {version 2.0; format ascii; object faces; class faceList;} // tail\n2(3(0 1 2)4(1 2 3 4))'
    chunks = (text[i:i+width] for i in range(0, len(text), width))
    assert consume(stream.StreamTokens(chunks)) == consume(Tokens(text.encode()))


@pytest.mark.parametrize('text', [
    '/* never closed', '"never closed', '"bad\nquote"', '#include x',
    '$variable', 'ok /* comment */ #codeStream {}',
])
@pytest.mark.parametrize('width', [1, 7])
def test_malformed_and_directives_fail_at_all_chunk_boundaries(text, width):
    with pytest.raises(ValueError):
        consume(stream.StreamTokens(text[i:i+width] for i in range(0, len(text), width)))


def test_unbounded_token_and_metadata_are_rejected(monkeypatch):
    monkeypatch.setattr(stream, 'MAX_TOKEN_BYTES', 16)
    with pytest.raises(ValueError, match='token bound'):
        consume(stream.StreamTokens(iter(['x'*8]*10)))
    monkeypatch.setattr(stream, 'MAX_METADATA_TOKENS', 8)
    with pytest.raises(ValueError, match='metadata bound'):
        stream.StreamTokens(['{ key ' + 'x '*20 + '; }']).dictionary()


def test_token_and_list_limits_remain(monkeypatch):
    monkeypatch.setattr(stream, 'MAX_TOKENS', 4)
    with pytest.raises(ValueError, match='token bound'):
        consume(stream.StreamTokens(['a b c d e']))
    with pytest.raises(ValueError):
        stream.mesh_list(stream.StreamTokens(['2000001()']), 'faces')
    for text in ['1(3(0 1 2)3(0 1 2))', '2(3(0 1 2))', '1(3(0 0 1))', '1(65())']:
        with pytest.raises(ValueError):
            stream.mesh_list(stream.StreamTokens([text]), 'faces')


def test_packed_lists_match_existing_semantics():
    text = b'2(3(0 1 2)4(1 2 3 4))'
    result = stream.mesh_list(stream.StreamTokens([text.decode()]), 'faces')
    assert list(result) == [tuple(x) for x in _list(Tokens(text), _face)]
    assert result[-1] == (1, 2, 3, 4)
    assert result[:] == [(0, 1, 2), (1, 2, 3, 4)]
    with pytest.raises(IndexError):
        result[2]


def mesh_file(tmp_path, body, name='faces'):
    case = tmp_path/'case'
    mesh = case/'constant/polyMesh'
    mesh.mkdir(parents=True, exist_ok=True)
    path = mesh/name
    path.write_bytes(('FoamFile {version 2.0; format ascii; class faceList; object '+name+';}\n'+body).encode())
    return case, path


def test_large_file_streams_without_file_sized_allocation(tmp_path):
    case, path = mesh_file(tmp_path, '1(3(0 1 2))\n/*')
    # More than the previous 32 MiB file limit. Streamed comments also test
    # bounded lexer state, rather than merely admitting a short sparse file.
    with path.open('ab') as f:
        for _ in range(513):
            f.write(b' '*65536)
        f.write(b'*/\n')
    tracemalloc.start()
    with stream.MeshSources(case) as sources:
        result = stream.mesh_list(sources.tokens('faces', 'faceList'), 'faces')
        identities = sources.verify()
        _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert list(result) == [(0, 1, 2)]
    assert peak < 2*1024**2
    with path.open('rb') as f:
        assert identities['constant/polyMesh/faces'] == hashlib.file_digest(f, 'sha256').hexdigest()


def test_compact_large_connectivity_storage():
    count = 100_000
    chunks = iter([str(count)+'(', *(['3(0 1 2)'*1000]*100), ')'])
    faces = stream.mesh_list(stream.StreamTokens(chunks), 'faces')
    assert len(faces) == count
    assert len(faces.values)*faces.values.itemsize + len(faces.offsets)*faces.offsets.itemsize == 16*count+4


def test_aggregate_bound_and_mutation(tmp_path, monkeypatch):
    case, path = mesh_file(tmp_path, '1(3(0 1 2))')
    size = path.stat().st_size
    other = path.with_name('another')
    other.write_bytes(path.read_bytes().replace(b'object faces;', b'object another;'))
    monkeypatch.setattr(stream, 'MAX_AGGREGATE_BYTES', size+5)
    with stream.MeshSources(case) as sources:
        stream.mesh_list(sources.tokens('faces', 'faceList'), 'faces')
        with pytest.raises(ValueError, match='oversized'):
            sources.tokens('another', 'faceList')
    with stream.MeshSources(case) as sources:
        stream.mesh_list(sources.tokens('faces', 'faceList'), 'faces')
        path.write_bytes(path.read_bytes().replace(b'0 1 2', b'0 2 1'))
        with pytest.raises(ValueError, match='changed'):
            sources.verify()


@pytest.mark.parametrize('tail', [b'\xff', b' #include bad', b' /* unclosed'])
def test_tail_is_fully_validated(tmp_path, tail):
    case, path = mesh_file(tmp_path, '1(3(0 1 2))')
    with path.open('ab') as f:
        f.write(tail)
    with stream.MeshSources(case) as sources, pytest.raises(ValueError):
        stream.mesh_list(sources.tokens('faces', 'faceList'), 'faces')


def test_compressed_ambiguity_and_incomplete_read(tmp_path):
    case, path = mesh_file(tmp_path, '1(3(0 1 2))')
    with stream.MeshSources(case) as sources:
        sources.tokens('faces', 'faceList')
        with pytest.raises(ValueError, match='completely consumed'):
            sources.verify()
    path.with_name('faces.gz').write_bytes(b'')
    with stream.MeshSources(case) as sources, pytest.raises(ValueError, match='ambiguous'):
        sources.tokens('faces', 'faceList')


@pytest.mark.parametrize('owners,neighbors,count', [
    ([0], [0], 1), ([0], [1, 2], 1), ([0, 2], [], 2), ([], [], 0),
])
def test_invalid_connectivity_census(owners, neighbors, count):
    with pytest.raises(ValueError):
        stream.cell_census(owners, neighbors, count)



def replay_module():
    import runpy
    from pathlib import Path
    return runpy.run_path(str(Path(__file__).parents[2]/'scripts/Replay-M6-Streaming.py'))['main']


def test_replay_refuses_to_write_inside_source(tmp_path, monkeypatch):
    import sys
    main = replay_module()
    source = tmp_path/'snapshot'
    monkeypatch.setattr(sys, 'argv', ['replay', str(source), str(source/'output')])
    with pytest.raises(SystemExit):
        main()
    assert not source.exists()


def test_replay_keeps_failed_gates_and_source_hashes(tmp_path, monkeypatch):
    import copy
    import json
    import sys
    from whisper.qualification.capture import seal, verify
    main = replay_module()
    source, output = tmp_path/'snapshot', tmp_path/'replay'
    for case in ('level-6-medial-axis', 'level-6-displacement-laplacian'):
        capture = source/'attempts'/case/'attempt-001/capture'
        mesh = capture/'case/constant/polyMesh'
        mesh.mkdir(parents=True)
        (mesh/'faces').write_text('manufactured byte identity; not CFD')
        seal(capture, 'native-onera-m6-v1')
    seal(source, 'manufactured-snapshot')
    before = verify(source)
    report = {
        'rows': [{'layer_count': 0}], 'native_wall_faces': 2,
        'measured_wall_faces': 1, 'geometry_issues': [{'face_id': 1}],
        'coverage_complete': False, 'passed': False,
        'regions': [{'layer_area_fraction': 0.0}],
    }
    monkeypatch.setitem(main.__globals__, 'wall_evidence', lambda _: copy.deepcopy(report))
    monkeypatch.setattr(sys, 'argv', ['replay', str(source), str(output)])
    main()
    result = json.loads((output/'acceptance.json').read_text())
    assert result['snapshot_receipt_sha256']
    assert result['numerical_qualification'] == 'blocked'
    assert all(not case['passed'] for case in result['cases'])
    assert verify(source) == before
    saved = json.loads((output/'level-6-medial-axis.json').read_text())
    assert saved['rows_omitted'] == 1 and 'rows' not in saved
    assert saved['mesh_source_sha256']
    assert len(saved['rows_sha256']) == 64
