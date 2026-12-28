# Whisper 010: Slipstream wind tunnel

> Historical walkthrough for Whisper 0.10.0. For the current Windows setup,
> engine version recovery and **Analyze → OpenFOAM** navigation, use the
> [embedded Slipstream guide](WHISPER_EMBEDDED_SLIPSTREAM.md).

Whisper 0.10.0 includes the original Slipstream web interface/backend at commit
`11a127cfa138ca7a73b39753df79719809ca4c9b` (MIT). It opens in a local browser
from the desktop **Slipstream** tab. No Node installation is needed to use it.
The standalone SU2 workbench and Projects & jobs remain available.

## Update, check and open on Windows

From the repository root after switching to the PR branch:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\aero\whisper\scripts\Start-Whisper.ps1
```

The script finds Whisper relative to itself, creates its Python 3.12 environment
if needed, installs the extras, checks the version and pinned component, runs
Whisper's tests and opens the desktop. It stops on failure. Expect **0.10.0**.
It does not install WSL or run CFD without a separate action. Native OpenFOAM
acceptance checks run on Linux/WSL only and are opt-in.

## First-time Windows/WSL engine setup

Use Ubuntu 24.04 on WSL2, an ordinary Linux user with sudo, and Internet access
for the upstream OpenCFD packages and Python dependencies. OpenFOAM Foundation
releases, macOS wrappers and other OpenCFD versions are not admitted here.

If Ubuntu is not installed, run this in PowerShell, restart if Windows requests
it, then open Ubuntu and finish creating its Linux username/password:

```powershell
wsl --install -d Ubuntu-24.04
```

Once that distribution is ready, from the repository root:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\aero\whisper\scripts\Start-Whisper.ps1 -SetupSlipstream -Distribution Ubuntu-24.04
```

This explicitly invokes `setup-slipstream-wsl.sh`, installs checksum-pinned
OpenCFD v2606 packages if absent, builds a Linux engine environment, installs the
current Whisper source, writes `aero/whisper/slipstream.local.json`, probes the
runtime and opens the Windows desktop. Sudo may prompt in the console. The
upstream packages are labelled `2606.0~rc2-1` by their distributor; no automatic
upgrade to another numerical version occurs. The runtime remains external.
Re-run with `-SetupSlipstream` after later Whisper upgrades to refresh the
separate Linux engine installation. Existing run folders are retained.

The default Linux workspace is `$HOME/whisper-slipstream`; cases stay on the
Linux filesystem. Source is mapped with `wslpath`, not copied to an assumed
Windows checkout. Engine Python/workspace/OpenFOAM paths must be absolute Linux
paths without whitespace. The default loopback port is 8765; change it in the
configuration if occupied. An existing service on that port is never terminated.

## First walkthrough

1. Open **Slipstream**, select the generated configuration if it is not already
   filled in, and click **Check installation**. An installation check does not
   mesh or solve. **Create configuration** also supports manual native Linux or
   WSL settings when the automated recipe is unsuitable.
2. Click **Open Slipstream**. Keep Whisper open: it owns the engine. The browser
   opens the original interface inside a thin WHISPER header for evidence review.
3. Import an STL and explicitly set its units. Preserve Slipstream's convention:
   flow +X, up +Z; the model is scaled, centred, rolled, pitched and yawed.
   Positive pitch is upstream nose-down. This is not PRISM's aircraft frame.
   The source STL and numerical setup are captured separately from generated
   native inputs. Use the explicit repair tools only after inspecting changes.
4. Choose flow model, speed, density/viscosity, attitude and reference area.
   Keep a first test incompressible and low speed. The original interface uses
   cm² for an entered reference area and grams for actuator thrust; native case
   conversion and the review receipt retain those semantics. If no area is
   supplied, upstream uses projected frontal area, not aircraft wing area.
5. Set quality/refinement and layer controls, then run. The engine executes
   `surfaceFeatureExtract`, `blockMesh`, `snappyHexMesh`, mesh checks and the
   selected native solver. Logs and histories are live. Requested layer failure
   stops instead of silently disabling layers. A mesh must pass native checks,
   contain one connected positive-volume region and, for generated/reused
   layered meshes, show at least 70% model coverage before solving.
6. Inspect forces, pressure versus viscous drag, y+, pressure surface, arbitrary
   slices and streamlines. Original sweep, mesh-study, comparison, mesh-import,
   symmetry/ground, powered-disk and trim controls remain in their stock places.
   Compressible/transient/powered models remain separately unqualified; their
   controls being present does not demonstrate accuracy.
7. Select a terminal run in the outer header and click **Review evidence**.
   Integrity, execution, preliminary numerical gates and physical validation are
   separate. The coarse smoke case deliberately does not earn physical
   validation. Do not interpret upstream “done” or “converged” as that claim.
8. **Export evidence** downloads a `.whisper-slipstream` bundle. The desktop's
   **Import evidence bundle** creates a fresh offline folder; **Review saved
   evidence** reads it. Import does not queue a solve or add executable jobs.
   Compact/delete actions remove raw fields and invalidate complete WHISPER
   evidence; export before intentionally reclaiming those run files.
9. **Stop engine**, closing Whisper, or Ctrl+C in the CLI stops owned solver,
   conversion and sampling process groups. Closing only the browser leaves the
   engine available until its owner stops it. Interrupted jobs never auto-requeue
   on restart; use an explicit Re-run.

## CLI parity

```text
python -m whisper.cli slipstream schema
python -m whisper.cli slipstream verify-component
python -m whisper.cli slipstream doctor slipstream.local.json
python -m whisper.cli slipstream launch slipstream.local.json
python -m whisper.cli slipstream review SAVED_RUN_FOLDER
python -m whisper.cli slipstream export SAVED_RUN_FOLDER --output run.whisper-slipstream
python -m whisper.cli slipstream import run.whisper-slipstream --output NEW_FOLDER
python -m whisper.cli slipstream capture EXTERNAL_TERMINAL_RUN --output NEW_FOLDER
```

`review` exits 3 when integrity or preliminary numerical checks do not pass;
this is expected for incomplete/unqualified examples. External captures retain
unknown producer/runtime status and never acquire owned-execution evidence.
The local API accepts only its loopback authority, session credentials and same
origin. Source hashes are checked before startup. Never expose the port remotely.

## Actual numerical smoke check

In the configured Linux/WSL environment:

```bash
export WHISPER_NATIVE_OPENFOAM=/usr/lib/openfoam/openfoam2606
python -m pytest tests/test_native_slipstream_acceptance.py -ra
```

This is opt-in and creates/solves a coarse sphere, samples fields, reuses its mesh
for a second solve and checks a portable evidence roundtrip. Run from an installed
source checkout with test/engine extras. The helper can also be invoked directly:

```bash
python examples/native_slipstream_smoke.py --root /usr/lib/openfoam/openfoam2606 --output /home/YOUR_USER/whisper-smoke-001
```

Choose a fresh output directory. See [verification](VALIDATION_010.md) for limits.
