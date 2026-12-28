# Oxcart owned process (API 1)

This independent, standard-library-only package contains the shared Windows
creation-time Job primitive and bounded serial SU2 owner. Importing it never probes
or starts software. It does not import WHISPER, SKYFALL or HELIX. It is not a CFD
qualification, general command runner, filesystem sandbox, or hard disk quota.

## Install the standalone Windows serial SU2 feature

From a reviewed repository root, in the intended isolated Python 3.12+ environment:

```console
python -m pip install ./software/owned-process "./aero/whisper[windows-owned]"
```

Both local projects must be supplied. This package is not assumed to be on PyPI.
For a prebuilt release, supply a reviewed wheelhouse containing this package,
WHISPER and their dependencies:

```console
python -m pip install --no-index --find-links WHEELHOUSE "whisper-cfd[windows-owned]"
```

A plain WHISPER installation does not promise the optional Windows execution
feature. Its execution bridge must refuse missing or incompatible ownership
packages, never fall back to an unowned process. Removing SKYFALL does not remove
this distribution or WHISPER. Removing this distribution disables owned execution.
SKYFALL remains source-run: install this package first, or include
`software/owned-process/src` in the explicitly reviewed process-local source roots.
No implicit sys.path mutation, global environment changes, or execution-policy
changes are required.

## API and preserved bounds

Call `oxcart_owned_process.require_compatible()` before using API 1. The reviewed
0.1.0 and 0.2.0 implementations are admitted; unknown versions fail closed.

- `windows_process.SuspendedProcess` and `OwnedProcessStartError`: exact retained
  handles, process creation with Job membership, no shell or breakaway.
- `windows_job.WindowsJob`: HELIX default two processes, serial SU2 explicitly one.
- `serial_su2.OwnedSu2Process`, `Su2ProcessLimits`: unchanged fixed SU2 commands,
  selected image pin, bounded diagnostics/output, CPU/memory/wall limits and
  retained ownership until cleanup is proved. No generic argv extension.
- `local_paths` and `log_capture`: process-specific local-only admission and bounded
  diagnostic reads. Read-only host resource browsing remains independent. Admission is optimistic, not a lock against concurrent filesystem changes.

Cleanup proof requires live handles, an exited root, empty Job and drained readers.
The Job helper's historical closed-handle active count is not cleanup evidence.
Disk budgets are polling limits and can overshoot; numerical/physical validation
remains the application's separate responsibility.

## Verification

Run shared tests and the existing SKYFALL owned-export/owned-SU2/native integration
suites with this source root available. Cloud fake tests do not qualify Windows Job
behavior. Windows acceptance must rerun exact-head creation membership, HELIX
process-two behavior, serial process-one behavior, owner death, cancellation,
timeout, output bounds and retained-cleanup tests using harmless test processes.
Do not launch an installed solver as part of package installation or import tests.

## Fixed STEP worker capability (0.2.0)

The serial SU2 and existing API-1 primitives retain their prior interfaces.
`require_compatible()` admits only the reviewed 0.1.0 and 0.2.0 releases;
`require_mesh_compatible()` additionally requires 0.2.0 and mesh API 1.
Read-only consumers do not need this optional execution package.

`mesh_process.OwnedMeshProcess` accepts an immutable host-built `MeshLaunchPlan`,
not an arbitrary command or a deserialized user launch request. Its command is
fixed to the selected, pinned Python image and `-I -S -B bootstrap.py` in the
fresh admitted root. The trusted runtime factory must restrict that image and
bootstrap, capture the dependency closure, bind the gate and original inputs,
and supply source/runtime guards. Hashes establish consistency, not publisher
trust. CPython startup and operating-system libraries remain platform trust
boundaries; this is not a hostile-code or filesystem sandbox.

A Windows Job owns creation before resume and admits two processes for the
venv redirector and its interpreter. Before native imports the fixed bootstrap
emits a bounded protocol-1 READY record. The owner verifies its PID's Job
membership, the gate hash, pinned runtime payload and caller guard before
sending `GO`. Cancellation before that gate never grants import permission.
The parent must retain and poll the exact owner until `finished`; cleanup
uncertainty never becomes success and cannot justify deleting evidence.

Mesh-specific ceilings: wall/CPU 3600 seconds (default 1200), 4 GiB memory,
256 MiB per file, 1 GiB root content, 8192 entries/depth 16, 8 MiB per log.
The larger entry bound includes captured dependency payloads, not a larger
result-import allowance. Native mesh settings keep their own node/cell bounds.
Captured thread count 1 through 8 is propagated unchanged to the private child
environment; measurement uses one. Environment limits are not an OS thread
quota. Filesystem/output limits are monitored, not hard quotas. Runtime hash
inventory is separately bounded to 4096 files and 2 GiB, with cancellation
checkpoints during admission hashing. Terminal verification retains pins until
cleanup and does not mistake an earlier cancellation flag for runtime drift.


## Windows single-process OpenMP (0.3.1)

`OwnedSu2Process(..., threads=N)` accepts integer counts 1–256. The default
remains one thread with the original serial command. Multithreaded solves append
`--threads N`; help probes keep `--help`. Both use an isolated environment with
`OMP_NUM_THREADS=N`, `OMP_THREAD_LIMIT=N`, and `OMP_DYNAMIC=FALSE`. For N > 1,
`OMP_DISPLAY_ENV=VERBOSE` lets the caller verify the loaded runtime configuration.
BLAS/MKL remain at one thread and inherited OpenMP settings are not forwarded.

The Job still admits only one process. Default aggregate CPU-time allowance scales
with N; an explicit `Su2ProcessLimits.cpu_seconds` stays an absolute CPU-second
budget. Wall timeout, memory/output bounds, input pins, cancellation, and cleanup
proof retain their existing semantics. `require_openmp_compatible()` rejects older
packages before launch. Serial and mesh callers remain compatible with API 1.
