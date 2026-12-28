# Embedded ParaView fields (initial integration)

In WHISPER's CFD **View** tab, select a saved field dataset, then click
**View 3D here**. The **3D fields · ParaView** panel displays frames rendered
by ParaView inside WHISPER. **Open in ParaView** still opens the full external
application. No solver is launched by the viewer.

Select a Python-enabled ParaView installation in **ParaView executable**.
The embedded viewer finds `pvpython` beside the selected executable; without
an explicit installation, it searches PATH. If an explicit installation has no
pvpython, it reports the problem instead of using a different installation.
A separately installed Python `paraview` package is not needed in WHISPER.

## Controls

- Point and cell fields are listed separately, even when names match. Vector
  coloring uses magnitude. Solid color is the initial view.
- Surface, mesh edges, and X/Y/Z planar slices use the actual loaded dataset.
  Slice position is a percentage of that axis's dataset bounds.
- Drag and release to orbit, or use the camera buttons; Zoom and Fit change the
  camera. Frames update after interaction, not continuously during dragging.
- Select a time exposed by the reader, including a PVD collection's time values.
  The initial frame uses the last available time.
- Save image exports the last completed 960 × 600 PNG. The panel downsamples
  that frame to fit its available space.
- Stop viewer terminates only the dedicated renderer. Leaving/destroying this
  panel or changing the selected result closes its renderer and removes its
  temporary files. Render requests time out after 120 seconds.

Fields retain solver units; the viewer does not infer units, compute missing
fields, or certify convergence. Color ranges rescale per frame, so screenshots
from different times do not have a fixed comparison scale. Surface display of
volume data includes the exterior domain; use a wall output for wall quantities.
Open completed, stable result files. Reopen a result to reload modified output.

The reader supports the existing View dataset types (VTU, VTK, VTP, PVTU, PVTP,
VTM, PVD, OpenFOAM, and EnSight), subject to the readers in the installed
ParaView build. Referenced companion files must remain accessible. The initial
native test covers serial VTU; the other formats need desktop qualification.

## Architecture and validation

Tk owns all widgets. One persistent `pvpython` child owns the reader, slice
filter, render view, and arrays. A JSON pipe carries requests and frame metadata;
PNG frames stay in a private temporary directory. No TCP server or browser is
started. The reader remains loaded between camera/filter requests. The full
ParaView application and its pipeline browser are not embedded.

Run the focused tests from `aero/whisper`:

```powershell
python -m pytest tests/workbench/test_paraview_embedded.py
$env:WHISPER_TEST_PVPYTHON = 'C:\Program Files\ParaView\bin\pvpython.exe'
$env:WHISPER_TEST_PV_RENDER = '1'
python -m pytest tests/workbench/test_paraview_embedded.py
```

Replace the example executable with the installed path. Without
`WHISPER_TEST_PV_RENDER`, the native test exercises real readers, filters,
point/cell field association and recovery after an invalid field, but substitutes
screenshot output so it can run without a display. With both variables set it
also requires actual PNG rendering. Linux desktop builds may still require an
X display despite the offscreen flag.

Desktop acceptance remains required: open a completed 3D solve, color pressure
and velocity, slice the volume, orbit/zoom, select a transient time, save a PNG,
change results, stop a busy render, and switch/close WHISPER within SKYFALL.
The entire application's regression suite and Windows rendering must pass
before considering this integration qualified.

API references: [ParaView Python](https://www.paraview.org/paraview-docs/latest/python/paraview.simple.html)
and [command-line options](https://docs.paraview.org/en/latest/UsersGuide/commandLineArguments.html).

### Windows embedded-panel acceptance

The desktop test generates a small analytical Couette-flow volume (27 points,
8 hexahedra, velocity 0–1 m/s across the gap, pressure 101325 Pa). This is an
exact field fixture for visualization testing, not evidence of a numerical
solver run. It opens the actual Tk panel and checks point/cell selection,
velocity magnitude, a slice, orbit, zoom, PNG export, hide/reopen and teardown.

From `aero/whisper`, with your installed `pvpython.exe` selected above:

```powershell
$env:WHISPER_TEST_PV_RENDER = '1'
$env:WHISPER_TEST_PV_DESKTOP = '1'
python -m pytest tests/workbench/test_paraview_embedded.py tests/workbench/test_paraview_desktop.py -v --junitxml=paraview-desktop-results.xml
```

Once explicitly enabled, lack of a display or executable fails the desktop test
rather than silently skipping it. The default test run skips this desktop-only
check. Passing it is still followed by an actual saved CFD solve in WHISPER's
full View tab and a SKYFALL app-switch check.
