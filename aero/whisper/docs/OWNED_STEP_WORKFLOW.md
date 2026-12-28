# Owned Windows STEP operations

The Mesh 3D Generate and explicit Measure STEP reference actions use a captured
STEP and explicit unchanged settings. They ask for a parent directory and retain
a new `whisper-step-…` evidence child. Cancelling the folder chooser does not
create a job. Settings/source drift during the chooser refuses the action.
Measurement reports maximum bounding-box extent in metres, not chord or area;
it does not convert saved mesh settings or infer coordinate axes.

The supported runtime is the explicitly inventoried Windows CPython 3.12 x64
runtime. The [Windows mesh extra](../pyproject.toml) pins oxcart-owned-process
0.3.1, Gmsh 4.15.2 and NumPy 2.3.5. Use the owner from the same checkout.
Inspection and opening saved settings do not import Gmsh or start a worker.
A fixed bootstrap waits for its owned interpreter to be verified before native
imports. Exact requested thread count and time budget are preserved. Gmsh user
configuration is disabled. Runtime hashes establish consistency, not vendor
signature authentication or numerical qualification.

`whisper mesh3d input.step --evidence-dir fresh-evidence --output fresh-export`
retains evidence separately from the explicitly requested mesh export. Neither
folder may overlap the other, and existing output is never replaced. Export
failure leaves evidence available and does not rerun the operation.
`whisper measure-step input.step --evidence-dir fresh-measurement` performs only
explicit measurement. POSIX mesh3d behavior is unchanged.

`mesh_receipt.json` is the bounded read-only inspection entry point. Execution,
input/runtime integrity, structural inspection and engineering qualification are
separate. Numerical and physical validation remain unassessed. Meshes above the
structural reader budgets (16 MiB, lines, counts, tokens and markers), or incomplete meshes, can be retained and saved
without being admitted automatically to Run. This does not reduce meshing
settings or silently simplify geometry. Saving an eligible mesh fills an empty Run
mesh field and its markers. An existing mesh selection or saved case stays in place.
Use **Load saved mesh into Run** to replace the selection. Neither action starts SU2.
Existing preview is a separate user action outside the owned meshing guarantee.

The UI shows bounded diagnostic tails from the owned supervisor, coalescing updates
without reading live output files. These logs are diagnostics, not completion or
scientific evidence. Stage-specific legacy progress events are not replayed.

The UI remains busy while the exact worker owns live processes. Cancellation and
window closure request cancellation without PID-based reconstruction or taskkill;
draft cleanup is leased until the worker is finished. A late completion can retain
evidence even when it is no longer promoted into the UI. Interrupted evidence
finalization never implies permission to rerun a mesher. The native `finalize_step`
API accepts saved admission/runtime/terminal pins and performs no execution.
This is a trusted local single-writer workflow, not a hostile-filesystem sandbox.

## Embedded project form (protocol 1)

`whisper.mesh_embedding.mount(parent, reserve_attempt=callback)` embeds the same
native settings/progress form inside a host workspace. It does not launch another
application or probe a runtime. The controller accepts a frozen `SourceBinding`
with exact SHA256, original producer, label, units/frame note and warnings. These
association notes remain visible while progress/status changes. The first SKYFALL
host intake is limited to registered STEP references up to16MiB; standalone input
limits remain unchanged. Mounting does not infer units or frame declarations.

The owner-thread reserve callback receives operation and explicit settings and
returns `MeshAttempt(directory, job_id, pre_launch_guard)` or `None`/`False` to
cancel. Only the trusted, thread-safe non-Tk guard enters the worker. It checks
host authority before staging, process resume and native import. The independently
captured STEP bytes must match the supplied SHA before staging. No commands,
executable paths, module names or environments come from the binding or request.

The controller owns the existing native StepTask, rather than wrapping it in a
second launch worker. `running`, `cancel`, `request_close`, `unmount`, and
`take_outcome` are owner-thread methods. Closing or rebinding cannot discard a live
task; `unmount` refuses until exact cleanup. A completed result is collected through
normal form delivery, with a value-only fallback if the view has failed. Late
cancellation/source revocation does not delete terminal evidence. `take_outcome`
returns `{attempt, outcome, error}` once; it never registers an artifact. A pending
unconsumed outcome prevents another launch, and rebinding does not erase it.

Source picking, arbitrary save locations, external viewers and standalone Run
navigation are visibly unavailable in embedded mode. Host acceptance is separate:
retain the receipt, explicitly accept its mesh, and only then prepare a case.
Host source/reference generation checks and artifact lineage remain host authority;
original STEP producer ownership is preserved. Existing standalone controls and
physics remain unchanged. No scientific or campaign qualification is implied.

A host may supply `MeshAttempt.retain_outcome`, a trusted non-Tk callback bound to
its original attempt directory. It runs after native terminal evidence is finalized
and before the task becomes done, independent of GUI polling. Sink failure keeps
the native result/path and reports a separate host-retention error; it does not
rerun geometry or claim host registration succeeded. The host must keep this sink
small, bounded and idempotent, and must not bind it to a Tk panel or current selection.
`clear_source()` immediately revokes future starts and clears the displayed binding;
it cancels but does not discard a live immutable attempt or an unconsumed outcome.
