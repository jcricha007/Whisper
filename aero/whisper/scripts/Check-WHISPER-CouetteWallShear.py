"""Read actual SU2 wall output with pvpython and integrate each Couette wall.

Specific to the unit cube, rho=1, Uref=1 setup in Run-WHISPER-NativeCouette.py.
SU2's signed Skin_Friction_Coefficient vector is fluid-on-wall traction / qref.
No magnitude-only conversion is used: the two exact forces have opposite signs.
"""
import argparse
import json
import math
from pathlib import Path


def integrate(points, cells, coefficients, nx, nz):
    if len(points) != len(coefficients) or not points or not cells:
        raise ValueError('Missing or incomplete wall point data')
    if not all(len(p) == 3 and all(math.isfinite(v) for v in p)
               for p in list(points) + list(coefficients)):
        raise ValueError('Nonfinite or non-vector wall data')
    walls = {name: {'area_m2': 0.0, 'cells': 0, 'force_n': [0.0, 0.0, 0.0]}
             for name in ('bottom', 'top')}
    expected = {(name, tuple(sorted(((i,k), (i+1,k), (i+1,k+1), (i,k+1)))))
                for name in walls for k in range(nz) for i in range(nx)}
    seen = set()
    for ids in cells:
        if len(ids) != 4 or len(set(ids)) != 4 or any(i < 0 or i >= len(points) for i in ids):
            raise ValueError('Expected valid quadrilateral wall faces')
        vertices = [points[i] for i in ids]
        ys = [p[1] for p in vertices]
        if all(abs(y) < 1e-12 for y in ys):
            name = 'bottom'
        elif all(abs(y - 1.0) < 1e-12 for y in ys):
            name = 'top'
        else:
            raise ValueError('Surface contains a face outside the two walls')
        lattice = []
        for x, _, z in vertices:
            i, k = round(x*nx), round(z*nz)
            if (i < 0 or i > nx or k < 0 or k > nz
                    or abs(x-i/nx) > 1e-6 or abs(z-k/nz) > 1e-6):
                raise ValueError('Wall point is outside the expected structured lattice')
            lattice.append((i,k))
        key = (name, tuple(sorted(lattice)))
        if key not in expected or key in seen:
            raise ValueError('Duplicated or invalid structured wall face')
        seen.add(key)
        area = 0.0
        for j, k in ((1, 2), (2, 3)):
            a = [vertices[j][i] - vertices[0][i] for i in range(3)]
            b = [vertices[k][i] - vertices[0][i] for i in range(3)]
            cross = [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
            area += .5 * math.sqrt(sum(v*v for v in cross))
        polygon_area = .5 * abs(sum(vertices[i][0]*vertices[(i+1)%4][2]
                                   - vertices[(i+1)%4][0]*vertices[i][2] for i in range(4)))
        if area <= 0 or abs(polygon_area-area) > 1e-12:
            raise ValueError('Degenerate or crossed wall face')
        walls[name]['area_m2'] += area
        walls[name]['cells'] += 1
        for axis in range(3):
            # Bilinear point interpolation on each planar regular quad.
            walls[name]['force_n'][axis] += .5 * area * sum(coefficients[i][axis] for i in ids) / 4
    if seen != expected:
        raise ValueError('Missing structured wall faces')
    for name, wall in walls.items():
        if wall['cells'] == 0 or abs(wall['area_m2'] - 1) > 1e-10:
            raise ValueError(f'Incomplete {name} wall; expected area 1 m2')
        reference = .1 if name == 'bottom' else -.1
        wall['reference_force_n'] = [reference, 0.0, 0.0]
        wall['relative_vector_error'] = math.sqrt(sum(
            (value-ref)**2 for value, ref in zip(wall['force_n'], wall['reference_force_n']))) / .1
    return {'walls': walls,
            'net_force_n': [sum(wall['force_n'][axis] for wall in walls.values()) for axis in range(3)],
            'convention': 'fluid_on_wall_signed_traction',
            'coefficient_conversion': {'qref_pa': .5, 'density_kg_m3': 1, 'velocity_reference_m_s': 1}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gap-cells', type=int, required=True)
    args = parser.parse_args(argv)
    if args.gap_cells < 8 or args.gap_cells % 4:
        parser.error('Gap cells must be >=8 and divisible by 4')
    from paraview import simple, servermanager
    reader = simple.OpenDataFile(str(args.case / 'surface_flow.vtk'))
    if reader is None:
        raise ValueError('ParaView could not open the saved wall surface')
    try:
        reader.UpdatePipeline()
        data = servermanager.Fetch(reader)
        array = data.GetPointData().GetArray('Skin_Friction_Coefficient')
        if array is None or array.GetNumberOfComponents() != 3 or array.GetNumberOfTuples() != data.GetNumberOfPoints():
            raise ValueError('Missing three-component wall skin-friction data')
        if any(data.GetCellType(i) != 9 for i in range(data.GetNumberOfCells())):
            raise ValueError('Expected quadrilateral SU2 wall output')
        points = [data.GetPoint(i) for i in range(data.GetNumberOfPoints())]
        cells = [[data.GetCell(i).GetPointId(j) for j in range(4)] for i in range(data.GetNumberOfCells())]
        values = [array.GetTuple(i) for i in range(data.GetNumberOfPoints())]
        report = integrate(points, cells, values, args.gap_cells//2, args.gap_cells//4)
        report['paraview_version'] = str(simple.GetParaViewVersion())
        report['source'] = 'surface_flow.vtk'
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    finally:
        simple.Delete(reader)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
