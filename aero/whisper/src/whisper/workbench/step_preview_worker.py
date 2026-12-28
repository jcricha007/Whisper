"""Tessellate a captured STEP for display only; never generate an analysis mesh."""
import hashlib
import json
from pathlib import Path
import struct
import sys

MAX_SOURCE_BYTES = 256 * 1024**2
MAX_TRIANGLES = 150000


def identity(path):
    info = Path(path).stat()
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]


def build_preview(source, root):
    source, root = Path(source), Path(root)
    before = identity(source)
    if source.suffix.lower() not in {'.step', '.stp'} or before[2] > MAX_SOURCE_BYTES:
        raise ValueError('Choose a STEP file no larger than 256 MiB.')
    captured = root/'source.step'
    digest, count = hashlib.sha256(), 0
    with source.open('rb') as inp, captured.open('xb') as out:
        for chunk in iter(lambda: inp.read(1024**2), b''):
            count += len(chunk)
            if count > MAX_SOURCE_BYTES:
                raise ValueError('STEP file exceeds the preview limit.')
            digest.update(chunk)
            out.write(chunk)
    if identity(source) != before:
        raise ValueError('STEP changed while loading. Link it again.')
    import gmsh
    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber('General.Terminal', 0)
        gmsh.option.setNumber('General.NumThreads', 1)
        gmsh.option.setString('Geometry.OCCTargetUnit', 'M')
        gmsh.option.setNumber('Mesh.StlLinearDeflection', .002)
        gmsh.option.setNumber('Mesh.StlAngularDeflection', .4)
        gmsh.option.setNumber('Mesh.Binary', 1)
        gmsh.model.occ.importShapes(str(captured))
        gmsh.model.occ.synchronize()
        faces = gmsh.model.getEntities(2)
        if not faces:
            raise ValueError('No displayable surfaces were found in the STEP file.')
        # Gmsh exports OCC's display triangulation when no mesh exists. Do not
        # call mesh.generate: there is no air domain, volume mesh or solver.
        target = root/'preview.stl'
        gmsh.write(str(target))
        with target.open('rb') as stream:
            header = stream.read(84)
        if len(header) != 84:
            raise ValueError('STEP preview produced no triangles.')
        triangles = struct.unpack('<I', header[80:])[0]
        if not 0 < triangles <= MAX_TRIANGLES or target.stat().st_size != 84 + 50*triangles:
            raise ValueError('STEP exceeds the display triangle limit.')
        if identity(source) != before:
            raise ValueError('STEP changed while loading. Link it again.')
        return dict(source=str(source), identity=before, source_sha256=digest.hexdigest(),
                    solids=len(gmsh.model.getEntities(3)), surfaces=len(faces),
                    triangle_count=triangles, units='m')
    finally:
        gmsh.finalize()


def main(source, root):
    try:
        result = build_preview(source, root)
        code = 0
    except Exception as exc:
        result, code = {'error': str(exc)}, 1
    Path(root, 'result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
    return code


if __name__ == '__main__':
    # The result file carries errors. Suppress native chatter on the owned pipes.
    import os
    with open(os.devnull, 'wb') as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
