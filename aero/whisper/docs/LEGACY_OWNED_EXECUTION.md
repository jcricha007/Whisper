# Preserved saved-3D owned execution on Windows

This explicit action captures a supported saved configuration without replacing
its physics with a canonical recipe. It is a separate **capsule**, not a
canonical WHISPER job or evidence of numerical/physical qualification.

## Human workflow

1. In saved 3D or Transfer, review and save the original case. The original
   remains editable/exportable. Run uses that saved snapshot, not later form
   edits. Only configurations accepted by the closed capsule profile proceed;
   not all Transfer calibration profiles are supported.
2. Select an explicit local `SU2_CFD.exe`, serial mode, one process and one
   thread. Click Run saved case. Confirm that the saved mesh is in metres with
   forward -x, right +y and up +z. This is never inferred from mesh names.
3. Explicitly choose a 1–3600 second wall-time budget and a fresh capsule folder
   outside the original case. Config, mesh and saved audit are pinned before
   confirmation and checked again when the worker admits them.
4. Strict configuration/mesh admission occurs before any runtime probe. The
   selected executable receives one bounded, owned `--help` admission probe.
   The shared Windows Job owner then runs only fixed `case.cfg` in the capsule,
   with one process/one thread and bounded diagnostic/output policy. Input pins
   are rechecked before resume. No MPI, WSL, wrappers, accuracy campaigns,
   arbitrary commands or hidden fallback are permitted.
5. Cancel or close the view requests owned cancellation. Busy ownership remains
   until exact cleanup is proved. The worker is non-daemon; a UI scheduling
   failure requests cancellation without discarding ownership. Pending cleanup
   is not a successful result or permission to rerun.
6. View results performs a background read-only capsule inspection of the
   retained capsule, not the original saved case or its old results. It displays
   execution/integrity separately from numerical/physical **not assessed**.
7. If terminal facts were saved but evidence publication was interrupted, use
   **Finalize capsule evidence**. It uses saved local pins and terminal facts;
   it never probes, reruns a solver, recovers a PID, or kills by PID. Missing or
   conflicting pins/facts refuse. Local pins are consistency checks, not
   authenticated publisher signatures.

Initial configuration coverage follows the pure capsule whitelist: generated
saved-3D Euler, laminar Navier–Stokes, and RANS SA/SA_NEG/SST families under the
admitted steady serial options. Other numerical/model options may refuse. Some
Transfer profiles omit required explicit defaults or use unsupported SA options.
Refusal preserves the original, does not normalize scientific settings, and
occurs before probe/output publication. Edit/review/save a supported explicit
case, or create a separately reviewed canonical recipe in Projects & jobs.
There is no automatic scientific conversion between these workflows.

The optional explicit viscosity pair is supported only as
`VISCOSITY_MODEL=CONSTANT_VISCOSITY` with one finite, positive scalar
`MU_CONSTANT`. Supply both or neither. If both are absent, existing behavior
is unchanged: the capsule does not insert a model or coefficient default.
When present, both original value strings are preserved, including dormant
Euler settings. Other explicit viscosity models, lists/mixtures, missing pairs,
zero/negative/nonfinite coefficients and additional property-file options are
refused before probing. This admission adds no file access or scientific
qualification.

Raw/manual Windows execution is refused before its save/launch path. Its editing
and Save/Save As remain available. Existing POSIX legacy execution is unchanged.
Other study/mesher/qualification tools are not migrated or covered by this
capsule ownership guarantee.

## Native API and ownership boundaries

`legacy_owned_run.execute_saved_case` is an explicit execution API, not an import,
open or inspection side effect. `read_saved_case` only reads bounded saved inputs.
Pure admission/capture/replay belongs to `legacy_capsule`; the shared process
owner package remains unchanged. `finalize_capsule`,
`retry_capsule_finalization` and `retry_saved_capsule` never launch processes.
The last helper uses local `finalization-request.json` consistency pins; callers
with external authority can use the explicit-pin retry API instead.

Terminal persistence follows cleanup. A failed persistence operation cannot
release a live owner. A pending-status write failure requests cancellation and
waits before surfacing the I/O error. `terminal.json` uses the existing exact
8-field ownership contract. `receipt.json` is deterministic, no-clobber and
replayable; repeats preserve matching bytes. Partial/conflicting files are not
silently overwritten. Terminal evidence may survive a failed receipt build.

This is trusted local single-writer work, not a hostile-filesystem sandbox or
filesystem compare-and-swap. A crash before terminal persistence cannot be
repaired by guessing that a process exited. No restart PID actions are provided.
Shared output limits are polled software limits, not hard filesystem quotas.
The installed executable hash and parsed supported version are consistency
identities, not proof of DLL provenance, arbitrary-build compatibility or CFD
engineering qualification.

## Windows legacy-test classification

Six legacy subprocess-positive tests remain POSIX-only: saved Transfer MPI,
saved 3D multi-thread subprocess, manual 2D OpenMP, saved 3D accuracy controller,
manual 2D accuracy controller, and saved 3D legacy live-view capture. Their
parser/editing/stop helper tests are not skipped. Replacement tests in
`test_legacy_owned_run.py` exercise both Windows saved-3D/Transfer dispatches,
strict pre-probe refusal of MPI/threads/campaigns/configuration changes, manual
refusal before save, owner-aware cancel without taskkill, repeated clicks,
separate capsule review, metadata-only retry, and lifecycle I/O/UI failures.
Fake ownership tests do not replace actual Windows Job containment acceptance
or live desktop usability checks.
