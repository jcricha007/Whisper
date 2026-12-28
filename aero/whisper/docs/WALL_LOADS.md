# Area-weighted wall statistics and dimensional loads

`whisper.workbench.wall_loads` integrates explicit, cell-associated wall facets.
The existing point statistics remain unchanged and labeled point-weighted.
The new report includes area-weighted pressure/scalar means, standard deviation,
min/max and an area P95, pressure force and moment, optional shear force and
moment, and component/norm differences from supplied dimensional solver loads.

Choose **Results** > **Surface analysis** > **Wall loads** in the SU2 workspace.
The CLI also works independently.

```text
python -m whisper.workbench.wall_loads wall.csv --normals body_outward --pressure-reference-pa 101325 --moment-origin-m 0 0 0 --solver-force-n -10 0 0
```

The command prints a JSON report; redirect it to a new file to retain it. The
report includes the source SHA-256, pressure reference and moment origin.
Comparisons require the same coordinate frame, wall patches, load contribution,
time/sample and pressure reference as the solver. A zero solver vector has no
relative norm difference. A comparison never automatically passes convergence
or physics validation.

## Explicit facet CSV contract

Each row is one wall face, with positive area, face centroid, unit normal and
face-mean pressure. All eight required columns must occur exactly once:

```csv
area_m2,cx_m,cy_m,cz_m,nx,ny,nz,pressure_pa,tx_pa,ty_pa,tz_pa,scalar:y+
1,0,0,0,1,0,0,101335,0,2,0,2
9,0,1,0,1,0,0,101345,0,2,0,4
```

- Area is m²; centroid is m; pressure is Pa, never kinematic pressure or Cp.
- `body_outward` means normals point from body into fluid; pressure acts as
  `-(pressure-reference)*area*normal`. `fluid_outward` uses the opposite sign.
- Optional `tx_pa,ty_pa,tz_pa` must appear together on every face. They are
  dimensional fluid-on-body shear traction components, not Cf or a stress tensor.
  No sign conversion of shear is inferred from the normal declaration.
- Omitted shear produces a **pressure-only** report. It is not silently reported
  as a known zero viscous force or a complete total force.
- Extra scalar fields use `scalar:name`; these must be finite on every face.
- Nonfinite data, invalid areas, non-unit normals, incomplete columns, or
  inconsistent field coverage fail the report instead of dropping faces.

CSV export/conversion from the solver must establish these quantities. A raw
SU2 point surface CSV does not supply face area or topology and is not accepted
as this contract. The optional ParaView surface adapter below measures triangle area from a selected
VTK wall surface. Direct native OpenFOAM case loading remains outside this adapter. The UI requires explicit confirmation of
units and conventions. Arbitrary point density does not define surface weights.

Area statistics use piecewise-constant face values. The P95 is the first value
whose cumulative face area reaches 95%; it is not a linearly interpolated point
percentile. Moments use each supplied face centroid and the declared origin.
Finer quadrature within a face is not reconstructed. Normal orientation and
closed/complete wall coverage are analyst declarations, not inferred validation.

## Verification

Analytical tests cover nonuniform areas, uniform pressure cancellation on a
closed box, pressure/shear force and moment, changed moment origins, opposite
normal conventions, zero solver references, CSV lineage and rejected incomplete
inputs. These validate the integration arithmetic and input contract. Native
solver reconciliation and the Windows dialog still require installed acceptance.

Reference for separated pressure/viscous force and moment accounting:
[OpenFOAM forces documentation](https://doc.openfoam.com/2606/tools/post-processing/function-objects/forces/forces/).

## Direct serial VTK wall surfaces

The dialog also accepts `.vtk`, `.vtp` and `.vtu` wall surfaces. Enter the
`pvpython` executable, exact pressure array name, POINTS/CELLS association,
optional 3-component shear array, and coordinate scale to metres. Pressure and
shear must already be in Pa. Kinematic pressure, Cp, Cf, or a stress tensor
require an explicit conversion before use. The existing declaration checkbox
covers those units and the fluid-on-body traction convention.

The adapter runs in ParaView's runtime, measures triangles from the surface
geometry, and passes normalized facets to the same integration service. It
rejects volume cells instead of silently extracting the farfield boundary.
Vertex winding defines normal direction; it does not automatically orient a
wall. Cell values remain piecewise constant. Point values use the triangle
vertex mean, so pressure force is exact for a linear field on each triangle,
while centroid-based moments remain a face approximation.

Command-line use (run with the ParaView executable):

```text
pvpython path/to/whisper/workbench/wall_surface.py surface_flow.vtu wall.csv --pressure-field Pressure --association POINTS --coordinate-scale-m 1
```

The extraction receipt records the source hash, field mapping, coordinate scale,
association and interpolation. The dialog retains this receipt with the load
report. Its extraction timeout is 120 seconds. No rendering display is needed.

Four native ParaView checks cover quadrilateral triangulation, measured area,
POINTS versus CELLS pressure, force/moment integration, shear mapping, millimetre
scaling and rejection of volume input. Together with the 15 integration tests:

```text
WHISPER_TEST_PVPYTHON=/usr/bin/pvpython python -m pytest tests/workbench/test_wall_loads.py tests/workbench/test_wall_surface.py
```

These are analytical geometry/field fixtures. A saved solver wall surface and
matching solver force history still require end-to-end numerical reconciliation;
Windows dialog acceptance is also pending.
