# WHISPER

WHISPER is a desktop CFD workbench for external flow around aircraft and fixed bodies. It prepares geometry, meshes and cases, runs external solvers, and reviews convergence, fields and surface loads. The desktop and CLI run independently of SKYFALL.

## Start on Windows

Clone this repository and open PowerShell in its root. Use 64-bit CPython 3.12 with Tk and a new virtual environment. The two local packages must come from the same checkout. This keeps worker processes on the same code as the desktop.

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -e .\software\owned-process -e ".\aero\whisper[cfd,windows-mesh,viewer,slipstream-view]"
& $python .\run_whisper.py --check
& $python .\run_whisper.py
```

For later launches, run `& .\.venv\Scripts\python.exe .\run_whisper.py` in the repository root. For command-line analysis, use `& .\.venv\Scripts\python.exe -m whisper.cli --help`.

The setup check imports the desktop, checks the shared process interfaces, verifies the pinned Slipstream files and reads the sample airframe. It runs without a display or a solver. Windows STEP meshing uses Gmsh 4.15.2, NumPy 2.3.5 and the local process manager 0.3.1.

## Open a case

Start in **Airframe home**. Link a local STEP file or reopen a saved `.whisper-cfd` session. Keep external result files available at their saved locations. For 2D work, choose the airfoil workflow. The [application guide](aero/whisper/README.md) covers case setup, the run monitor and **Verify & Compare**.

| Task | What you need |
| --- | --- |
| Use SU2 on Windows | Select a separate SU2 executable. See [SU2 setup](aero/whisper/docs/WINDOWS_SU2_SETUP.md) and [OpenMP](aero/whisper/docs/WINDOWS_OPENMP.md). |
| Use OpenFOAM | Configure a Linux or WSL workspace with OpenCFD v2606 and the Linux `slipstream` extra. See [embedded Slipstream](aero/whisper/docs/WHISPER_EMBEDDED_SLIPSTREAM.md). |
| View 3D fields | Provide a local ParaView installation for the [embedded viewer](aero/whisper/docs/PARAVIEW_EMBEDDED.md). |
| Use the full Vulcan sample | The preview is bundled. The full Rev 001 STEP lives in OXCART Git LFS. Select a hydrated copy of `aero/Dumb_Bodies_CFD/Vulcan/Rev_001/aircraft_cfd.step` from that checkout. WHISPER checks the sample identity. The original Git LFS download script requires the OXCART checkout. |

Existing solver installations, WSL cases, machine settings and personal projects stay where they are. Review the mesh, convergence and validation evidence for each case before using the results.

## Move a saved case

Choose **Project → SKYFALL and VALINOR copies** to recover a saved WHISPER workspace or transfer a session to a new project file. Ordinary sessions and SKYFALL import work without the optional VALINOR build. See the [project transfer guide](integration/valinor/README.md) and [SKYFALL parity audit](docs/SKYFALL_PARITY.md).

## Run local checks

Install the test extras in the environment above. The Slipstream integration tests import Trimesh even on Windows.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -e ".\aero\whisper[test]" "trimesh==5.2.0"
& $python -m pytest -c pytest.ini -q tests aero/whisper/tests/test_desktop_info_flags.py aero/whisper/tests/test_models.py aero/whisper/tests/test_airframe_home.py aero/whisper/tests/test_slipstream_integration.py aero/whisper/tests/workbench/test_mesh_presets.py
```

The full suite also includes tests that read historical solver captures. Those tests require the original private evidence directories. Some tests open temporary windows. Platform-specific checks and live campaigns need their named tools or data.

The [NACA 0012 lift check](docs/NACA0012_LIFT_CHECK.md) compares an independent inviscid solution on WHISPER meshes against wind-tunnel measurements. Run it separately from the application tests.

## Source and boundaries

The application was extracted on December 27, 2026 from Project OXCART at `24c815a6`. The original desktop, CLI, worker code, Slipstream assets and Windows process manager matched that source at import. This repository has its own history. Changes do not sync between the two projects.

| Component | Git tree at extraction |
| --- | --- |
| [Application source](aero/whisper/src) | `460601b055c7681eecee6f86e14ed5f32f5b9f4c` |
| [Windows process manager](software/owned-process/src) | `5edfe36b9419d408ff2dfa8c60a5d021a51c3a39` |

The workbench reads compatible geometry and reference files locally. The SKYFALL host and its integration checks, other applications, VALINOR registration and CI workflows remain separate. No host is required for the workbench.

This public source release excludes research notes, historical CFD results, run logs and the private validation archive. The original evidence locations are `aero/whisper/validation`, `aero/whisper/docs/evidence` and `aero/whisper/tests/evidence`. Scripts and checks that replay those records require a separate local copy. Examples and tests use generic paths.

See the [license](LICENSE) and [third-party notices](aero/whisper/THIRD_PARTY_NOTICES.md). The owner's individual name is omitted from this copy. The original proprietary terms still apply.
