# WHISPER desktop parity

Audit date December 27, 2026. The standalone baseline is `a1ff2e8`. The reference is the WHISPER application used by SKYFALL at OXCART `24c815a6`. The comparison uses tracked paths, Git object IDs and modes. It covers the saved-file and desktop boundaries separately from the application source.

## What carried over

| Original area | Identical | Changed | Omitted |
| --- | ---: | ---: | ---: |
| WHISPER runtime, including Slipstream | 432 | 0 | 0 |
| Examples | 19 | 0 | 0 |
| Scripts | 91 | 0 | 5 |
| Tests | 234 | 17 | 13 |
| Application-level files | 4 | 1 | 3 |
| Guides and documentation | 15 | 2 | 211 |
| Research notes | 0 | 0 | 5 |
| Validation records | 0 | 0 | 544 |
| Windows process package | 15 | 1 | 0 |

The first seven rows cover 1,596 tracked files. All eight Windows process runtime files match. The package difference is in a test. The public checkout excludes machine-specific records, other applications and internal evidence. Archive-dependent checks require the corresponding records. The bundled Vulcan preview is present. The complete sample STEP still requires a separately supplied copy.

This branch changes the native desktop's menu setup and adds standalone copy tools. It leaves the meshing, solver, convergence, visualization and Windows process implementations unchanged.

## Where the controls live

| Capability | Standalone path | Remaining boundary |
| --- | --- | --- |
| Start and switch analyses | Opens **Airframe home** in 3D. **Analysis** exposes both dimensions and the active label. The header still offers both modes. | The host owns its own window and ribbon. |
| Native cases and quality gates | **Cases** invokes the same editor through the workbench action provider. | The host's selection and shared reference approvals remain in SKYFALL. |
| Geometry and grids | STEP preview, reference import, 2D airfoil, Gmsh settings, layer sizing, SALOME controls and mesh inspection use the original code. | File-based exchange covers compatible inputs. Live upstream geometry delivery and automatic reruns require a host. |
| Run and review | SU2, OpenMP controls, progress, stopping criteria, Slipstream, projects and jobs, optimization, benchmarks, field visualization and loads use the original implementations. | Solver installations, WSL, ParaView and any qualified datasets remain external. Source parity does not establish numerical accuracy. |
| Save and recover | **Project** opens and saves sessions. **SKYFALL and VALINOR copies** reads a saved workspace, preserving the native session byte for byte. | Separate mesh drafts, host bindings, material pins, other apps, suite undo and live tracking stay with the original suite. |
| Portable handoff | [Copy a saved case](../integration/valinor/README.md) to a new or existing VALINOR project and recover it later. | Registration, signing and live editing in the host remain pending. |

## Reproduce the comparison

From the standalone checkout, point the audit at a separate local reference repository. The command reads Git objects without checking out files or changing either tree.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python tools\audit_whisper.py ..\Project-Oxcart --source 24c815a6 --target a1ff2e8 --require-identical-runtime
& $python tools\audit_whisper.py ..\Project-Oxcart --source 24c815a6 --target HEAD
```

Use the first command for the frozen import. The second identifies intentional divergence on the current commit. Counts under the application tree exclude standalone repository files such as the launcher and this audit.

For a functional check, select a 3D mesh preset and change a dimension. Embed an airfoil, save the suite, then move the source airfoil aside in a disposable test directory. Import to a new session and reopen it. Check that the setting and airfoil survive. Compare the ten workflow tabs, active tab, dimension actions, and native case command. Verify that switching is refused during an active task. Keep the original suite as the authoritative record for host-only work.
