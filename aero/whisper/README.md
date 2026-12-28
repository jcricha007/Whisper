# WHISPER CFD workbench

Start with the [Windows setup and launch instructions](../../README.md). For the command line, use `python -m whisper.cli --help` in the installed environment.

## From a drawing to a case

1. In **Airframe home**, link the STEP for a 3D study. For a section study, switch to 2D and select airfoil coordinates. Confirm the physical units, axes and reference dimensions.
2. In **Mesh**, choose a starting preset and review the sizing, domain and markers. Generate the mesh and inspect its boundary names and orientation. See [STEP workflow](docs/OWNED_STEP_WORKFLOW.md) and [mesh inspection](docs/MESH_INSPECTION.md).
3. In **Cases & studies**, set the flow conditions and boundary roles. Check the generated configuration and the preflight before running a solver. The [parameter study guide](docs/analyze-parameter-studies.md) covers sweeps.
4. Choose [SU2](docs/WINDOWS_SU2_SETUP.md) or [OpenFOAM through Slipstream](docs/WHISPER_EMBEDDED_SLIPSTREAM.md). The two engines use separate case formats and runtime environments. See [OpenMP](docs/WINDOWS_OPENMP.md) for threaded SU2 runs.
5. In **Results**, inspect the stop reason, residuals, force history, mesh quality and wall treatment. Review [3D fields](docs/PARAVIEW_EMBEDDED.md), [field comparisons](docs/PARAVIEW_COMPARISON.md) and [wall loads](docs/WALL_LOADS.md). A completed run alone does not demonstrate convergence or physical accuracy.

Save the editable session as a `.whisper-cfd` file. Keep any linked external files with the case. The [project guide](docs/WHISPER_008_PROJECTS.md) covers analysis packages. **Verify & Compare** supports new studies and separately supplied reference data. Historical campaign logs and results are excluded from this public distribution.
