# Analyze: single cases and parameter studies

The Analyze workflow is Mesh → Cases & studies → Results. In Case & execution,
choose Single case or Parameter study. Both modes use the same mesh, boundary
assignments, physics, reference dimensions, numerical methods, convergence
settings and output controls. The old Supersonic suite sidebar entry is removed.

## Watching a run

Choose **Run SU2_CFD** for a single case or **Run selected point** in a study.
After confirmation, **Run monitor → Live run** shows startup, solver activity
and finalization. Elapsed time includes setup. The sample age tells you how long
the monitor has gone without another complete history row.

The bar measures the fraction of the saved iteration limit used. SU2 numbers
iterations from zero, so row 999 completes iteration 1,000. The bar can reach
100% without convergence or stop below 100% when SU2 converges early.

For steady runs, **Falling** means the monitored log10 RMS residual is moving
down. **Rising** means it is moving up. The display compares the medians of
two consecutive windows of up to ten samples each. It starts after six samples
and labels differences within ±0.02 as **Flat**. Check the target line and the
CL and CD traces alongside this short-term trend. A run that stops on lift or
drag stability shows the mean absolute change between recent samples alongside
its configured tolerance. SU2 makes the stopping decision.

On Windows, the monitor reads the current attempt's `native_case/history.csv`,
`stdout.log` and `stderr.log`. It reports convergence or an iteration-limit exit
only when SU2 explicitly says so. WHISPER's independent numerical and physical
assessments remain unchanged.

## Preparing a study

1. Set up the mesh and shared case in the normal editor.
2. Choose Parameter study and enter comma-separated Mach, angle-of-attack and
   sideslip values. Incompressible RANS uses speed in m/s instead of Mach.
3. Set the wall-time budget per point and choose Prepare study.
4. Choose a fresh folder. Preparation captures the mesh and generates a separate
   configuration for every combination. It does not start SU2.
5. In Study points, review the captured configuration, confirm the coordinate
   frame and run a selected point. Use Retry selected to retain an earlier
   attempt and start a new one. Cancel retains any captured execution evidence.

The matrix supports up to 1,000 combinations. There is no supersonic-only Mach
filter: compressible inputs use the ordinary case builder. The normal owned-run
wall-time range is 1–604800 seconds per point, with a default of 86400 seconds.
One explicit point runs at a time. Preparation stores one shared mesh, rather
than duplicating a large mesh for every pending point. Executed attempts retain
their own source and solver evidence.

Changes to the live editor do not change prepared studies. Prepare a new study
to use revised settings. Open prepared study verifies the saved capture; it does
not replace the current editor draft. The saved study's model and time settings
are displayed above its points. Study drafts and the prepared-folder reference
survive session save/reopen. Prepared folders are external results, not embedded
into the session archive; keep them when relocating work.

## Physics and fidelity

Study configurations preserve the controls from Cases & studies, including
laminar Navier–Stokes, RANS/turbulence, transition, transient/incompressible
settings, thermal walls, spatial schemes, references and output selections.
These are the existing case-builder capabilities, not new solver models or a
claim that the aircraft result is validated.

Freestream initialization also follows the shared editor. A Reynolds-initialized
viscous study keeps the specified Reynolds number; pressure/density can change as
Mach changes. Select thermodynamic initialization when the intended study holds
the specified pressure and temperature fixed.

The in-app point runner uses the existing Windows owned single-process runner
and optional OpenMP. Its admission rules remain unchanged. Unsupported settings
(including transient, transition or incompressible configurations outside that
profile) are identified before launch; the captured configuration is never
silently simplified. Save selected case exports an ordinary portable case for
review or external execution. MPI and unattended batch execution are not added.

## Results and retained tools

Study points shows execution, attempt count and the last available CL, CD and CMy
values. Coefficients are dimensionless; last values are not convergence claims.
Convergence and physical validation remain explicitly unassessed by this runner.
View point results opens the existing Results workspace for plots and ParaView.
Run monitor follows the active point's history as output appears. Plot
coefficients sends the comparison CSV to the normal Results plots/table tools.
Export study CSV includes conditions, coefficients, execution and assessment
status. Interrupted/failed attempts are retained and retry requires an explicit
action.

Case actions retains Attached-shock reference, Field diagnostics, and Open legacy
supersonic study. Existing captured supersonic studies keep their original
execution, numerical-check and replay contracts; they are not converted into
the new format or relabelled as higher fidelity. Older session files still load.

## Shared file selections

One WHISPER workspace shares its SU2 executable across cases, projects, studies,
the flat plate and the wedge. A 3D mesh and new case parent are shared with Case
transfer. The project setup also sees the current 3D mesh. Check the markers and
confirm the coordinate frame for a replacement mesh. Saving a completed, eligible
mesh fills an empty case without starting a solve or replacing a previous selection.

The two airfoil studies share a results parent and create separate study folders.
Older sessions with two different parents retain both. The M6 tools share their
Linux OpenCFD root and use a separate saved M6 mesh selection for flow studies.
Comparison baselines, new evidence folders and 2D versus 3D meshes stay separate.
