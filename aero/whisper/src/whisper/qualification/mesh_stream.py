"""Bounded streaming ASCII polyMesh input, without whole-file token copies.

The 128 MiB budget is shared by all admitted mesh sources. Parsed numeric
storage is compact; dictionary metadata, individual tokens, and lexer lookahead
have separate small bounds. This admits a large faces file, not larger meshes
or weaker scientific gates.
"""
from array import array
from collections.abc import Sequence
from contextlib import ExitStack
import hashlib
import re

from .capture import local
from .openfoam_walls import (
    MAX_AGGREGATE_BYTES, MAX_ITEMS, MAX_TOKENS, Tokens, _face, _point,
)

CHUNK_BYTES = 64 * 1024
MAX_TOKEN_BYTES = 4096
MAX_METADATA_TOKENS = 65536
_WORD = re.compile(r'[^\s{}();\[\]"]+')
_SPACE = re.compile(r'\s+')


class MeshSources:
    """Shared byte quota and exact-byte identities for a quiescent mesh."""

    def __init__(self, case):
        self.case = case
        self.total = 0
        self.sources = {}
        self.stack = ExitStack()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return self.stack.__exit__(*args)

    def tokens(self, name, cls):
        relative = 'constant/polyMesh/' + name
        path = local(self.case, relative)
        if local(self.case, relative + '.gz').exists():
            raise ValueError('Compressed or ambiguous native mesh evidence is unsupported.')
        if not path.is_file() or path.stat().st_size > MAX_AGGREGATE_BYTES - self.total:
            raise ValueError('Missing or oversized native mesh evidence: ' + relative)
        if relative in self.sources:
            raise ValueError('Native mesh source cannot be admitted twice.')
        stream = self.stack.enter_context(path.open('rb'))
        record = {'size': 0, 'hash': hashlib.sha256(), 'complete': False}
        self.sources[relative] = record

        def chunks():
            while True:
                raw = stream.read(CHUNK_BYTES)
                if not raw:
                    record['complete'] = True
                    return
                self.total += len(raw)
                record['size'] += len(raw)
                if self.total > MAX_AGGREGATE_BYTES:
                    raise ValueError('Aggregate native mesh evidence exceeds 128 MiB.')
                record['hash'].update(raw)
                try:
                    yield raw.decode('ascii')
                except UnicodeDecodeError as exc:
                    raise ValueError('Only uncompressed ASCII OpenFOAM files are supported.') from exc

        return StreamTokens(chunks()).header(name, [cls])

    def verify(self):
        """Recheck exact size/hash, including tails and comments, before use."""
        for name, record in self.sources.items():
            if not record['complete']:
                raise ValueError('Native mesh source was not completely consumed.')
            path = local(self.case, name)
            if local(self.case, name + '.gz').exists() or not path.is_file():
                raise ValueError('Native mesh evidence changed during reading.')
            digest = hashlib.sha256()
            size = 0
            with path.open('rb') as stream:
                while raw := stream.read(min(CHUNK_BYTES, record['size'] + 1 - size)):
                    size += len(raw)
                    digest.update(raw)
                    if size > record['size']:
                        break
            if size != record['size'] or digest.digest() != record['hash'].digest():
                raise ValueError('Native mesh evidence changed during reading.')
        return {name: row['hash'].hexdigest() for name, row in self.sources.items()}


def _lex(chunks):
    """Chunk-boundary independent lexer; comments never accumulate in memory."""
    chunks = iter(chunks)
    buffer = ''
    end = False
    mode = None
    while True:
        if not end and (not buffer or mode is not None):
            try:
                buffer += next(chunks)
            except StopIteration:
                end = True
        if mode == 'line':
            offset = buffer.find('\n')
            if offset < 0:
                buffer = ''
                if end:
                    return
                continue
            buffer = buffer[offset + 1:]
            mode = None
        elif mode == 'block':
            offset = buffer.find('*/')
            if offset < 0:
                if end:
                    raise ValueError('Unterminated OpenFOAM comment.')
                buffer = buffer[-1:] if buffer.endswith('*') else ''
                continue
            buffer = buffer[offset + 2:]
            mode = None
        if not buffer:
            if end:
                return
            continue
        match = _SPACE.match(buffer)
        if match:
            buffer = buffer[match.end():]
            continue
        if buffer.startswith('//'):
            buffer = buffer[2:]
            mode = 'line'
            continue
        if buffer.startswith('/*'):
            buffer = buffer[2:]
            mode = 'block'
            continue
        if buffer[0] in '{}();[]':
            yield buffer[0]
            buffer = buffer[1:]
            continue
        if buffer[0] == '"':
            offset = buffer.find('"', 1)
            if '\n' in buffer[:offset if offset >= 0 else len(buffer)]:
                raise ValueError('Malformed OpenFOAM quoted token.')
            match_end = offset + 1 if offset >= 0 else len(buffer)
        else:
            match = _WORD.match(buffer)
            if not match:
                raise ValueError('Unsupported OpenFOAM token.')
            match_end = match.end()
        # A token touching the chunk edge might continue in the next chunk.
        if match_end == len(buffer) and not end:
            if len(buffer) > MAX_TOKEN_BYTES:
                raise ValueError('OpenFOAM individual token bound exceeded.')
            try:
                buffer += next(chunks)
            except StopIteration:
                end = True
            continue
        token = buffer[:match_end]
        if len(token) > MAX_TOKEN_BYTES:
            raise ValueError('OpenFOAM individual token bound exceeded.')
        if token.startswith('"') and (len(token) < 2 or not token.endswith('"')):
            raise ValueError('Malformed OpenFOAM quoted token.')
        if any(c in token for c in '#$'):
            raise ValueError('Dictionary directives and substitutions are not supported.')
        yield token
        buffer = buffer[match_end:]


class StreamTokens(Tokens):
    """One-token lookahead; inherited strict numeric/header/dictionary grammar."""

    def __init__(self, chunks):
        self.iterator = iter(_lex(chunks))
        self.lookahead = None
        self.count = 0

    def peek(self):
        if self.lookahead is None:
            self.lookahead = next(self.iterator, None)
            if self.lookahead is not None:
                self.count += 1
                if self.count > MAX_TOKENS:
                    raise ValueError('OpenFOAM token bound exceeded.')
        return self.lookahead

    def pop(self):
        value = self.peek()
        if value is None:
            raise ValueError('Unexpected end of OpenFOAM input.')
        self.lookahead = None
        return value

    def dictionary(self, depth=0):
        # Metadata cannot consume the mesh-sized token allowance in a list.
        start = self.count
        original = self.iterator
        def bounded():
            for token in original:
                if self.count - start >= MAX_METADATA_TOKENS:
                    raise ValueError('OpenFOAM mesh metadata bound exceeded.')
                yield token
        self.iterator = iter(bounded())
        try:
            return super().dictionary(depth)
        finally:
            self.iterator = original

    def done(self):
        if self.peek() is not None:
            raise ValueError('Unexpected trailing OpenFOAM tokens.')


class PackedRows(Sequence):
    """Compact numeric sequence retaining ordinary row/slice indexing."""

    def __init__(self, kind):
        self.kind = kind
        self.values = array('d' if kind == 'points' else 'I')
        self.offsets = array('I', [0]) if kind == 'faces' else None

    def append(self, row):
        self.values.extend(row)
        if self.offsets is not None:
            self.offsets.append(len(self.values))

    def __len__(self):
        return len(self.values) // 3 if self.offsets is None else len(self.offsets) - 1

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        start, end = ((3*index, 3*index+3) if self.offsets is None
                      else (self.offsets[index], self.offsets[index+1]))
        return tuple(self.values[start:end])


def mesh_list(tokens, kind):
    count = tokens.integer()
    tokens.expect('(')
    result = PackedRows(kind) if kind in {'points', 'faces'} else array('I')
    read = _point if kind == 'points' else _face if kind == 'faces' else lambda t: t.integer()
    for _ in range(count):
        result.append(read(tokens))
    tokens.expect(')')
    tokens.done()
    return result


def cell_census(owners, neighbors, face_count):
    if len(owners) != face_count or len(neighbors) > face_count:
        raise ValueError('Native wing mesh labels/counts disagree.')
    cells = max(max(owners, default=-1), max(neighbors, default=-1)) + 1
    if not cells or cells > MAX_ITEMS:
        raise ValueError('Invalid native cell label census.')
    seen = bytearray(cells)
    for label in owners:
        seen[label] = 1
    for index, label in enumerate(neighbors):
        if owners[index] == label:
            raise ValueError('Native internal face owner equals its neighbour.')
        seen[label] = 1
    if not all(seen):
        raise ValueError('Incomplete native cell label census.')
    return cells
