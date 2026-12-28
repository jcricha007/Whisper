"""Exact pinned wedge transcription, not a general mesh converter or remesher."""
from __future__ import annotations

import hashlib
from pathlib import Path

ASCII_SHA256 = '769b153457cac24a5a2872c48944ac061e039a012ccf1b64ed6c72346b46cb6f'
ASCII_BYTES = 257255
ASCII_FILENAME = 'mesh_wedge_inv.su2'


def transcribe_pinned_wedge(mesh):
    """Return pinned LF/ASCII bytes with original nodes, cells and boundary IDs.

    VTK is optional at acquisition only. Offline replay validates the independently
    pinned result digest and requires neither VTK nor the original solver.
    """
    from .wedge import MESH_SHA256
    from .qualification.capture import digest, local
    mesh = Path(mesh).absolute()
    local(mesh.parent, mesh.name)
    if mesh.stat().st_size != 180224 or digest(mesh) != MESH_SHA256:
        raise ValueError('Expected the exact pinned official SU2 wedge CGNS mesh.')
    try:
        import vtk
    except ImportError as exc:
        raise ValueError('ASCII wedge acquisition requires the optional VTK viewer dependency.') from exc
    reader = vtk.vtkCGNSReader()
    errors = []
    reader.AddObserver('ErrorEvent', lambda *_: errors.append(True))
    reader.SetFileName(str(mesh))
    reader.DoublePrecisionMeshOn()
    reader.LoadBndPatchOn()
    reader.Update()
    try:
        result = _serialize(reader.GetOutput(), vtk)
    except (AttributeError, IndexError, TypeError) as exc:
        raise ValueError('Unexpected pinned wedge CGNS structure.') from exc
    if errors or len(result) != ASCII_BYTES or hashlib.sha256(result).hexdigest() != ASCII_SHA256:
        raise ValueError('CGNS transcription differs from the reviewed pinned ASCII mesh.')
    return result


def _serialize(output, vtk):
    if output.GetNumberOfBlocks() != 1 or output.GetBlock(0).GetNumberOfBlocks() != 1:
        raise ValueError('Expected one CGNS base and zone.')
    zone = output.GetBlock(0).GetBlock(0)
    if zone.GetNumberOfBlocks() != 2:
        raise ValueError('Expected internal grid and boundary patches.')
    grid, patches = zone.GetBlock(0), zone.GetBlock(1)
    if grid.GetNumberOfPoints() != 3750 or grid.GetNumberOfCells() != 3626 or patches.GetNumberOfBlocks() != 4:
        raise ValueError('Unexpected pinned wedge mesh inventory.')
    lines = ['NDIME= 2', 'NELEM= 3626']
    for i in range(grid.GetNumberOfCells()):
        cell = grid.GetCell(i)
        if cell.GetCellType() != 9 or cell.GetNumberOfPoints() != 4:
            raise ValueError('Expected pinned quadrilateral volume cells.')
        lines.append(' '.join(map(str, [9, *[cell.GetPointId(j) for j in range(4)], i])))
    lines.append('NPOIN= 3750')
    for i in range(grid.GetNumberOfPoints()):
        x, y, z = grid.GetPoint(i)
        if z != 0:
            raise ValueError('Expected planar pinned wedge coordinates.')
        lines.append(f'{x:.17g} {y:.17g} {i}')
    lines.append('NMARK= 4')
    for b, (name, count) in enumerate((('inlet', 49), ('lower', 74), ('outlet', 49), ('upper', 74))):
        patch = patches.GetBlock(b)
        if patches.GetMetaData(b).Get(vtk.vtkCompositeDataSet.NAME()) != name or patch.GetNumberOfCells() != count:
            raise ValueError('Unexpected pinned boundary marker inventory.')
        lines.extend([f'MARKER_TAG= {name}', f'MARKER_ELEMS= {count}'])
        for i in range(count):
            cell = patch.GetCell(i)
            if cell.GetCellType() != 3 or cell.GetNumberOfPoints() != 2:
                raise ValueError('Expected boundary line cells.')
            ids = [cell.GetPointId(j) for j in range(2)]
            if any(patch.GetPoint(k) != grid.GetPoint(k) for k in ids):
                raise ValueError('Boundary point IDs differ from volume mesh IDs.')
            lines.append('3 ' + ' '.join(map(str, ids)))
    return ('\n'.join(lines) + '\n').encode('ascii')
