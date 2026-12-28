# Low-angle NACA 0012 lift check

Run this standalone diagnostic with the WHISPER CFD dependencies installed. It uses WHISPER's airfoil reader and Gmsh path to produce a real SU2-format mesh. A separate linear finite-element calculation solves for the incompressible streamfunction on those triangles. SU2 and OpenFOAM do not run in this test.

```powershell
& .\.venv\Scripts\python.exe tools\naca0012_lift_check.py --sensitivity
```

Gmsh prints progress before the JSON report. The command returns 1 if any screening criterion fails. Temporary meshes are removed after the calculation. A failed comparison is a diagnostic result. It does not establish a defect in the mesher or either external solver.

## Experiment

- Use the first six stations in the tripped 80-grit series from [Ladson's experimental force data](https://github.com/TMBWG/turbmodels/blob/main/NACA0012_validation/CLCD_Ladson_expdata.dat). They cover −4.04° through 6.09° at Mach 0.15 and chord Reynolds number 6 million. No angle shifts, fits or data interpolation are applied.
- The underlying wind-tunnel measurements are from C. L. Ladson, [NASA TM 4074](https://ntrs.nasa.gov/citations/19880019495), Langley Low-Turbulence Pressure Tunnel, 1988.
- Use the unit-chord, sharp trailing-edge definition from the [Turbulence Modeling Resource](https://tmbwg.github.io/turbmodels/naca0012_val.html). This definition extends and rescales the airfoil. It differs slightly from the wind-tunnel geometry.

## Numerical method and screening

The solver enforces uniform flow on a circular far field and constant streamfunction along the wall. Two independent inflow directions and a constant-wall basis share one sparse factorization. The reaction at the trailing-edge node sets the circulation by the discrete Kutta condition. Summed wall flux gives the circulation, from which the code computes section lift with a Prandtl–Glauert correction. Speed and chord are normalized to one.

| Check | Diagnostic limit |
| --- | --- |
| Interior equation residual, maximum absolute | Below 1 × 10⁻⁹ |
| Zero-angle lift magnitude on the primary grid | At most 0.005 |
| Largest lift change from the middle to the primary grid | At most 0.005 |
| Largest lift difference from any extra sensitivity grid | At most 0.005 |
| Largest absolute section lift error at the six measured angles | At most 0.05 |

These are local screening choices, independent of the published experimental uncertainty. The three target wall spacings are 0.016, 0.008 and 0.004 chord at a 20-chord outer radius. The optional checks halve the fine spacing, double the domain radius and combine both changes. The comparison always uses the 0.004-chord primary grid. The grids are independently generated, so these checks do not quantify formal discretization uncertainty.

This potential-flow model neglects boundary layers, transition and separation. The experimental Reynolds number identifies the comparison series only. Lift discrepancies can remain even with small residuals and low mesh sensitivity. No drag, stall, turbulence-model or three-dimensional validation follows from this test.
