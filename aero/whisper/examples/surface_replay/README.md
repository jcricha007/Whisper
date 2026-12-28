# Compare a local SU2 surface solution in WHISPER

This example takes local VTK exports, a design workflow YAML and explicit freestream conditions. It supports a closed triangular aircraft wall in metres, with +X downstream, +Y right, +Z up and nominal zero incidence and sideslip. The reference integrates dimensional static pressure and the vector skin-friction coefficient over the surface. The force comparison uses newtons, so changes to coefficient reference area are accounted for.

### Run

From `aero/whisper` in Linux or WSL, use Python 3.12+ and a Linux SU2 installation. In the active virtual environment run `python -m pip install -e '.[cfd,viewer,test]'`. Set the three shell variables below to the freestream from the source run.

```bash
python examples/surface_replay/replay.py \
  --surface /path/to/surface_flow.vtk --volume /path/to/flow.vtu \
  --workflow /path/to/design.yaml --mach "$MACH" \
  --pressure-pa "$PRESSURE_PA" --temperature-k "$TEMPERATURE_K" \
  --solver SU2_CFD --output "$HOME/whisper-volume-replay"
```

Windows also supports surface integration and preparation from an exported volume. This PowerShell command prepares the mesh and solver inputs using the same Python extras.

```powershell
python examples/surface_replay/replay.py --surface $Surface --volume $Volume --workflow $Workflow --mach $Mach --pressure-pa $PressurePa --temperature-k $TemperatureK --output $Output
```

Set the variables to the local files, freestream conditions and a fresh output directory. A preparation run ends after writing `case.json`, `inputs.json` and `native/case.cfg`. Use the Linux/WSL command above for an independent solution.

With `--volume`, the runner recovers the reference wall by matching vertices and triangle connectivity. It preserves every supported volume cell and checks the remaining outer boundary and freestream. The volume export must contain Mach, Pressure, Temperature and Velocity point fields. The wall export must contain Pressure and Skin_Friction_Coefficient point fields. The supported outer boundary is a single connected farfield. The case starts from freestream.

Replace `--volume /path/to/flow.vtu` with `--step /path/to/aircraft.step` and use another output directory to generate an independent WHISPER tetrahedral mesh from CAD. Review its near-wall resolution when interpreting drag differences. Omit `--solver` to prepare inputs only. Supply only the surface, freestream and output arguments to reintegrate the reference without a solver.

The reproduction assumes steady compressible RANS with standard SA, an adiabatic wall, ideal-gas air, Sutherland viscosity and default WHISPER spatial settings. Original solver settings and convergence histories improve interpretation. For the volume path the example checks the farfield medians against the entered conditions. Use the actual exterior freestream direction and SI units when selecting a case.

### Evidence

Each invocation requires a fresh output directory. `reference-loads.json` records the reference pressure and skin-friction contributions and source hash. `inputs.json` records the chosen geometry or volume source, workflow and resulting mesh identities. After native execution, `comparison.json` records the reference forces, WHISPER forces, signed deltas, and independent numerical and execution status. A failed numerical gate or missing component yields a nonzero exit. Provisional forces may be available for diagnosing such runs. A successful run has no implied force-agreement tolerance.

The native run retains `run/native_case/history.csv`, `run/result.json`, and `run/job.json`. Run `python -m pytest examples/surface_replay/test_grid.py` for the synthetic closed-wall and volume-boundary regressions.
