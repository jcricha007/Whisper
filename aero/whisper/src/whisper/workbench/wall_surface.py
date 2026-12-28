"""Extract measured wall triangles using pvpython; no volume exterior is inferred."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path


def extract_surface(path, output, *, pressure_field, association, shear_field=None,
                    coordinate_scale_m=1.0):
    from paraview import servermanager, simple as pv
    from paraview.vtk.vtkFiltersGeometry import vtkDataSetSurfaceFilter
    from paraview.vtk.vtkFiltersCore import vtkTriangleFilter

    path, output = Path(path).resolve(), Path(output).resolve()
    if path == output:
        raise ValueError('Choose a different output path')
    if path.suffix.lower() not in {'.vtk','.vtp','.vtu'}:
        raise ValueError('Choose a serial VTK wall surface (.vtk, .vtp or .vtu)')
    if association not in {'POINTS','CELLS'}:
        raise ValueError('Declare POINTS or CELLS field association')
    scale = float(coordinate_scale_m)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('Coordinate scale to metres must be positive and finite')
    before = path.stat()
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024),b''):
            digest.update(chunk)
    source_hash = digest.hexdigest()
    reader = pv.OpenDataFile(str(path))
    if reader is None:
        raise ValueError('ParaView cannot read the selected surface')
    try:
        reader.UpdatePipeline()
        data = servermanager.Fetch(reader)
        if not data or not data.IsA('vtkDataSet') or data.GetNumberOfCells() == 0:
            raise ValueError('Choose a nonempty, single serial surface dataset')
        if any(data.GetCell(i).GetCellDimension() != 2 for i in range(data.GetNumberOfCells())):
            raise ValueError('Choose wall faces only: volume, line and point cells are not wall surface facets')
        surface = vtkDataSetSurfaceFilter()
        surface.SetInputData(data)
        surface.Update()
        triangles = vtkTriangleFilter()
        triangles.SetInputConnection(surface.GetOutputPort())
        triangles.PassVertsOff()
        triangles.PassLinesOff()
        triangles.Update()
        grid = triangles.GetOutput()
        if grid.GetNumberOfCells() == 0:
            raise ValueError('Surface triangulation produced no faces')
        arrays = grid.GetPointData() if association == 'POINTS' else grid.GetCellData()
        pressure = arrays.GetArray(pressure_field)
        if pressure is None or pressure.GetNumberOfComponents() != 1:
            raise ValueError('Select an existing scalar pressure array in the declared association')
        traction = arrays.GetArray(shear_field) if shear_field else None
        if shear_field and (traction is None or traction.GetNumberOfComponents() != 3):
            raise ValueError('Select an existing three-component fluid-on-body shear traction array')
        expected = grid.GetNumberOfPoints() if association == 'POINTS' else grid.GetNumberOfCells()
        if pressure.GetNumberOfTuples()!=expected or (traction and traction.GetNumberOfTuples()!=expected):
            raise ValueError('Field tuple coverage does not match the surface')
        spec = importlib.util.spec_from_file_location('wall_loads',Path(__file__).with_name('wall_loads.py'))
        loads = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loads)
        rows = []
        for i in range(grid.GetNumberOfCells()):
            cell = grid.GetCell(i)
            if cell.GetNumberOfPoints()!=3:
                raise ValueError('Surface triangulation left non-triangular cells')
            ids = [cell.GetPointId(j) for j in range(3)]
            points = [tuple(scale*v for v in grid.GetPoint(j)) for j in ids]
            edge1 = tuple(b-a for a,b in zip(points[0],points[1]))
            edge2 = tuple(b-a for a,b in zip(points[0],points[2]))
            area_vector = loads.cross(edge1,edge2)
            double_area = math.hypot(*area_vector)
            if not math.isfinite(double_area) or double_area <= 0:
                raise ValueError('Surface contains a degenerate triangle')
            center = tuple(math.fsum(p[j] for p in points)/3 for j in range(3))
            normal = tuple(v/double_area for v in area_vector)
            indices = ids if association=='POINTS' else [i]
            p = math.fsum(pressure.GetTuple1(j) for j in indices)/len(indices)
            shear = [math.fsum(traction.GetTuple(j)[k] for j in indices)/len(indices) for k in range(3)] if traction else []
            row = [double_area/2,*center,*normal,p,*shear]
            if not all(math.isfinite(v) for v in row):
                raise ValueError('Surface contains nonfinite geometry or fields')
            rows.append(row)
        after = path.stat()
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
            raise ValueError('Surface changed during extraction; use completed saved results')
        with output.open('w',newline='',encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow((*loads.REQUIRED,*(loads.SHEAR if traction else ())))
            writer.writerows(rows)
        return {'source_path':str(path),'source_sha256':source_hash,'triangles':len(rows),
                'coordinate_scale_m':scale,'pressure_field':pressure_field,'shear_field':shear_field,
                'association':association,'orientation':'triangle vertex winding; analyst must declare body/fluid outward',
                'interpolation':'triangle vertex mean' if association=='POINTS' else 'cell constant'}
    finally:
        pv.Delete(reader)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--pressure-field',required=True)
    parser.add_argument('--association',required=True,choices=('POINTS','CELLS'))
    parser.add_argument('--shear-field')
    parser.add_argument('--coordinate-scale-m',type=float,default=1)
    args=parser.parse_args()
    try:
        report=extract_surface(args.source,args.output,pressure_field=args.pressure_field,
                               association=args.association,shear_field=args.shear_field,
                               coordinate_scale_m=args.coordinate_scale_m)
        print('WHISPER_SURFACE '+json.dumps(report),flush=True)
    except (OSError,ValueError,RuntimeError,OverflowError) as exc:
        parser.exit(2,str(exc)+'\n')


if __name__=='__main__':
    main()
