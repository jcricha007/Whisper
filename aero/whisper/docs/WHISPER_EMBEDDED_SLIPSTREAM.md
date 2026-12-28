# OpenFOAM inside Analyze

Analyze now provides an SU2 / OpenFOAM selector. SU2 retains Mesh, Cases & studies,
and Results. OpenFOAM selects the Slipstream workspace in the same content area.
The Solver Tools navigation section is removed. Existing saved `Slipstream` tab
identities still restore correctly; selecting a saved SU2 page restores the SU2
selector. The legacy supersonic reference tools remain in the Case actions menu.

Start / reopen starts the configured engine without launching a browser, then
attaches the local interface to a native child window. Reopening the viewer does
not restart the engine. Settings & evidence contains configuration, installation
checks, launch log location, saved evidence review and bundle import. Stop engine
also closes the viewer. Navigating away hides the viewer without stopping a run.

The Windows desktop requires `whisper-cfd[slipstream-view]` (PySide6 6.10.2).
Both Windows launch/install scripts include that extra. The Linux/WSL engine
still requires the existing `slipstream` extra, OpenCFD v2606 and a configured
Linux workspace. The CLI external browser workflow remains available; embedded
viewing currently targets Windows.

The browser runs in a separate process with an off-the-record profile. Its local
authenticated URL is passed over stdin, not the command line. Requests are
restricted to the configured loopback origin; the host exposes no Python-to-JS
bridge. Chromium's sandbox is retained. A viewer failure leaves engine stop and
evidence controls available. A live engine blocks conflicting WHISPER execution
and session replacement. Cancel during startup is handled after startup returns.

This integrates the interface, not the numerical conventions. Slipstream keeps
its native geometry intake, units, centring, attitude signs and OpenFOAM settings.
SU2 fields and geometry are not automatically translated. Physical validation
remains unassessed.

## Check access from the Windows session that runs WHISPER

A connected Windows device can still deny one application access to
Ubuntu. Run these read-only checks in the PowerShell session you use
for WHISPER. Substitute your configured distribution if it differs.

```powershell
wsl.exe --version
wsl.exe --list --verbose
wsl.exe -d Ubuntu-24.04 --exec id -un
```

The first command checks the launcher. The next two check distribution
access and the Linux user. If the application reports `Wsl/E_ACCESSDENIED`
while these checks pass in your regular Windows session, start WHISPER
from that session. A memory change cannot grant distribution access.
If the named distribution is missing, use the registered name in
**Settings & evidence**. Once access works, **Check installation**
checks OpenCFD. A successful probe does not size a particular mesh.

## Set up or refresh the Windows/WSL engine

The Windows desktop and the Linux engine are separate Python installations.
Use the same Oxcart checkout for both. For first-time setup, have Python 3.12 on
Windows and Ubuntu 24.04 on WSL2, with the Linux account initialized. From the
matching Oxcart repository root, run:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\aero\whisper\scripts\Start-Whisper.ps1 -SetupSlipstream -Distribution Ubuntu-24.04
```

This installs the checkout's WHISPER in the Windows environment and runs its
local tests. It then sets up the WSL engine, installs checksum-pinned OpenCFD
v2606 if needed, writes `aero/whisper/slipstream.local.json`, checks the runtime,
and launches the desktop. The Linux install may ask for sudo. If you customized
the checkout's configuration file, save a copy before running setup. Existing
run folders stay in the Linux workspace. No calculation starts automatically.

In WHISPER, select **Analyze → OpenFOAM → Settings & evidence**. If the engine
configuration is blank or points elsewhere, click **Browse** and select the
JSON for this checkout. **Check installation** checks the component and the
OpenFOAM runtime; it does not confirm the engine's WHISPER version. **Start /
reopen** checks the engine identity before opening the viewer.

If you see “Host and Linux engine versions differ,” repeat setup from the
checkout that supplies the running Windows desktop. Installing only the
Windows viewer or browsing to the same outdated engine will not update WSL.
The version printed by the Windows launcher should match the WHISPER package
installed in the Linux Python named by the configuration JSON.

For native Linux and external browser usage, see the
[Slipstream CLI commands](WHISPER_010_SLIPSTREAM.md#cli-parity). That guide's
standalone desktop walkthrough is historical and does not describe Analyze.

## Validation status

The normal Windows desktop smoke check passed on 2026-12-09 at commit
ad24b7767da19de57d35a0a0e060aeab015a3db4. The user ran the supplied command,
and the retained JSON report was inspected directly. Passed checks:

- Local page load and WebGL context creation.
- Native child attachment inside the Tk viewport.
- Full viewport sizing at 800x600 and 1400x900 (device pixel ratio 1).
- Hide/show and browser reload.
- Clean renderer shutdown, exit code 0.

Worker events confirm WebEngine replaced its initial native window handle during
surface initialization. The outer QWidget host and current-HWND checks recovered
the attachment before reporting the page loaded. The separate native Qt test also
passes after resetting window flags/surface, checking child styles, sizing and exit.
Navigation, origin restrictions, startup cancellation and engine lifecycle tests
have passed; Linux/WSL-specific engine tests remain skipped on this host.

The recorded desktop smoke check uses a local fixture, not an OpenFOAM engine.
It establishes embedded-renderer behavior, not complete Slipstream workflow
acceptance. A separate Windows check confirmed keyboard input with a version-
matched WSL engine. That check did not establish STL intake, export download or
numerical performance. No OpenFOAM calculation was run in these checks.

## Running the desktop smoke check

From normal PowerShell with WHISPER and the slipstream-view extra installed:

```powershell
python scripts/check_embedded_slipstream.py --report desktop-check.json
```

An optional `--viewer-python` selects a separate interpreter with PySide6. The
check retains a JSON report on success or failure and starts no CFD engine.

Restricted automation hosts can deny Chromium's required desktop creation.
Direct CreateDesktopW and CreateWindowStationW checks returned Windows error 5
in this host, matching https://github.com/openai/codex/issues/57505. The worker
checks temporary-desktop access before initializing WebEngine and returns an
actionable diagnostic. It does not switch desktops, modify permissions or disable
Chromium sandboxing. Run the browser acceptance check from normal PowerShell.
