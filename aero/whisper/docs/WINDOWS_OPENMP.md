# Windows OpenMP for saved 3D cases

In **Case & execution → Execution**, select **serial**, enable **OpenMP**, and set
**Threads per solver process**. Here, serial selects one process; OpenMP controls
the CPU threads inside that process. This applies to the saved **3D Run** and
**Transfer** routes, both standalone and hosted in SKYFALL. MPI, canonical
Projects & jobs, manual configuration runs, and optimization are not expanded by
this change. Disabling OpenMP preserves the existing one-thread behavior.

Install the matching ownership package from the same checkout:

```powershell
python -m pip install ./software/owned-process "./aero/whisper[cfd,windows-owned]"
```

The package is `oxcart-owned-process==0.3.1`. Use the official **SU2 8.5.0
Windows OpenMP** distribution (`SU2-v8.5.0-win64-omp.zip`) or an equivalent build
supporting `OMP_DISPLAY_ENV`. Keep its runtime DLLs beside `SU2_CFD.exe`. The
existing executable selection and SU2 version admission remain in force.

## Execution and evidence

The UI, saved-case admission, and owner validate integer thread counts 1–256.
Choose counts appropriate to available CPU cores; more threads need not improve
performance. The runner passes `--threads N` and sets `OMP_NUM_THREADS` and
`OMP_THREAD_LIMIT` to N with dynamic teams disabled. It isolates inherited OpenMP
settings and keeps BLAS/MKL at one thread. This is CPU execution, not GPU support.

The bounded `--help` probe uses the selected environment. A `--threads` help
option alone cannot establish OpenMP support: SU2 advertises it in serial builds
too. For N > 1, WHISPER requires the runtime's `OMP_DISPLAY_ENV=VERBOSE` output to
acknowledge the requested count/limit and disabled dynamic teams before staging.
It rechecks the solve log before publishing a successful capsule receipt.
Missing or contradictory diagnostics produce an actionable refusal; there is no
silent serial fallback. These diagnostics establish runtime configuration, not
CPU utilization, speedup, or the number of busy threads in every parallel region.

`admission.json` binds the requested count; `runtime.json` records the OpenMP
mode/environment and probe hashes. Replay verifies the same count and retained
runtime diagnostics. Existing serial capsules and canonical serial receipts keep
their previous schemas and semantics. The shared Job still admits one process;
its default aggregate CPU-time ceiling scales with thread count while explicit
CPU budgets remain absolute. Wall-time, memory, output, cancellation, input pinning,
and confirmed cleanup controls remain active.

## Native acceptance

From the updated checkout and its Python environment:

```powershell
& .\aero\whisper\scripts\Validate-WHISPER-OpenMP.ps1 `
  -PythonExe (Get-Command python).Source `
  -Su2Exe 'C:\path\to\SU2\bin\SU2_CFD.exe'
```

The script creates a fresh 216-cell hexahedral 3D Euler case: Mach 0.2 uniform
flow parallel to an inviscid planar wall. It executes the same saved inputs at
1, 2, 4, and 8 threads through the Windows owned runner and retains each capsule
plus `summary.json`. It requires all five final log residuals below −8, finite
history values, volume output, and force/moment coefficients within `1e-8` of
zero and the serial baseline. The case is a workflow smoke check, not an aircraft
validation or useful scaling benchmark. Its source case is never overwritten.

The Windows CI workflow additionally exercises actual Job cleanup on normal exit,
cancellation, and timeout with a harmless threaded child. It downloads the pinned
official SU2 archive and retains the complete native smoke campaign as an artifact.
Desktop checks still require selecting OpenMP in WHISPER, running a representative
case, viewing its results, and canceling a longer run on the target Windows device.

## Recorded reference run

The Linux direct-reference campaign passed at 1/2/4/8 threads using the official
SU2 8.5.0 OpenMP executable. Each run wrote 11 history rows; final density residuals
were approximately −14.50 and energy residuals approximately −9.03. Maximum
absolute force/moment coefficient was below `2e-15`. Summary, histories, and runtime
diagnostics are retained under `validation/openmp_3d_reference/`.

This POSIX reference validates the case, runtime diagnostics, and numerical checks.
It does not validate Windows Jobs, the packaged Windows solver, or desktop behavior.
Windows acceptance must pass separately before merge.
