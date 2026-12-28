# Owned SU2 protocol 1: authoritative integration contract

This file defines the shared interface. There are no alternate/alias termination
schemas. Native helpers do not launch, probe, kill or discover executables.
SKYFALL is the sole direct process owner; standalone legacy execution remains a
separate pathway pending equivalent ownership work.

Module: `whisper.owned_su2`; `OWNED_SU2_PROTOCOL = 1`.

## Explicit runtime probe admission

`PROBE_ARGUMENTS = ('--help',)`; timeout 5 seconds, total probe output 64 KiB.
`SUPPORTED_SU2_VERSION = '8.5.0'`.

`admit_runtime(executable, executable_sha256, stdout, stderr, termination)` returns
an informational runtime receipt after a successful explicitly owned probe. It
parses the official SU2 v8.5.0 banner. It does not establish authenticity or pin
all DLL dependencies. Host pre/post hash and path admission remain mandatory.
The `native-windows-serial` mode describes direct launch with one process and
`OMP_NUM_THREADS=1`, not proof of OpenMP/MPI build flavor. A matching banner is
version admission, not arbitrary-build qualification. Real acceptance must name
the exact tested executable hash separately; another build requiring helpers is
refused by the owner limits rather than silently expanding process authority.

## Stage / execute / finalize

`prepare_owned_run(project_root, request, output, checkpoint=...)` prepares a
fresh job directory, immutable canonical request, admission, captured original
project record and native inputs. It never starts a process.

Request exact fields: `protocol`, `operation_id`, `project_revision`,
`capture_revision`, `runtime`, `timeout_seconds`, `criteria`.

Native returns `job_id`, `request_sha256`, `admission_sha256`, `command`,
`working_directory`, `stdout_path`, `stderr_path`, `timeout_seconds`, `environment`.
The command is the explicitly admitted executable and fixed `case.cfg` argument.
Native staging does not create logs: the sole process owner creates each log
exclusively. Completed execution requires both genuine retained logs. Never-started
or failed/incomplete paths can retain owner/state diagnostics without them; native
code never invents empty logs or truncates existing output.
Host verifies runtime and source authority immediately before resume. Native
files cannot authorize execution themselves. Runtime admission is session-local.

`finalize_owned_run(output, termination, checkpoint=...)` accepts exactly the
following **simple termination schema**, with no other fields:

```json
{
  "status": "completed",
  "return_code": 0,
  "elapsed_seconds": 1.0,
  "timed_out": false,
  "root_exited": true,
  "cleanup_verified": true,
  "output_budget_exceeded": false,
  "executable_unchanged": true
}
```

Status values: `completed`, `failed`, `cancelled`, `timed_out`, `blocked`, `unresolved`.
Elapsed seconds must be finite/nonnegative; return code is an integer or null.
All boolean fields require exact booleans. Never-created launch is `blocked` or `cancelled` with null return code,
`root_exited:false` and `cleanup_verified:true` only when the owner confirms
no process was created. Never claim root exit for a nonexistent process.
Uncertain cleanup uses `unresolved` and `cleanup_verified:false`; native retains
only owner/state metadata without reading live outputs or assessing results. Completed requires zero exit,
root exit, verified cleanup, no timeout/output overrun and unchanged executable.

Finalization retains `owner.json` with `protocol:1`, `request_sha256` and those
termination fields. It generates canonical `execution.json` plus terminal state;
metadata timestamps describe capture/finalization, with elapsed runtime supplied
by the owner. Native computes hashes from fixed retained log paths itself.
Host registration pins returned request/admission/owner/execution hashes.
Recovery never launches or terminates by stored PID.

## Shared evidence bounds

128 MiB total retained snapshot, 32 MiB per file, 256 files, depth 4;
logs 8 MiB each; metadata 1 MiB; history 8 MiB and 100,000 rows. The input mesh
remains limited to 16 MiB and is captured in both inputs and native_case.
These are monitored admission limits, not a hard disk quota. Oversized or
unverified output is incomplete/unavailable, never numerical success.

The selected backend manifest must bypass `discover_adapters` entirely. Pure
native preparation/finalization cannot invoke an executor. Existing
native numerical assessment remains the authority; preliminary checks and process
completion do not establish physical validation.

Primary source for probe argument/banner:
https://github.com/su2code/SU2/blob/v8.5.0/SU2_CFD/src/SU2_CFD.cpp
CLI help parsing precedes config parsing and solver initialization.

A genuine zero elapsed-duration owner fact remains zero in `owner.json`.
The canonical execution model requires a positive duration, so its compatibility
representation uses `max(owner elapsed, 0.000001)` seconds. Replay checks that
same explicit mapping; this floor is not a measured process duration.

## Explicit interrupted-finalization recovery

`retry_owned_run` requires caller-held request/admission/project/capture/runtime
identity pins, the operation identity and exact confirmed terminal owner facts.
It never probes, resumes or reruns a process. Unresolved cleanup is refused;
never-started terminal recovery reads only fixed metadata, not solver outputs.
For executed runs it captures and rechecks a bounded output snapshot, verifies
both native launch files against the pinned request, and replays canonical
manifest semantics. Older intents did not save original manifest bytes: this
semantic check is not original-byte authenticity. The original environment and
resolved-source-path observations are retained, not reconstructed as authority.

All conflicting retained records are rejected before source writes. Matching
owner/execution records retain their exact bytes; missing records are published
exclusively with no replacement. State advances last, preserving an existing
terminal timestamp and the original start time. An interruption between these
publications leaves a retryable partial result, not permission to rerun. Repeated
successful recovery is byte-idempotent. A new concurrent change is rejected by
bounded pre-publication hash/inventory checks; this is a trusted single-writer
local workflow, not a hostile-filesystem transaction or multiwriter lock.
Registered immutable snapshots must be reviewed read-only by the host, never
rewritten through recovery.

Recovery requires exclusive local workflow ownership: do not externally modify
or repair the job concurrently. Stable conflicts and changes detected by the
checks are refused. The final state update is an atomic replacement, not a
filesystem compare-and-swap; the checks do not eliminate the last check/write
race against an external writer. The original `finalize_owned_run` remains the
fresh-run finalization entry point with its existing behavior. It is not covered
by `retry_owned_run`'s validate-before-mutation conflict guarantee and must not be
used as the explicit recovery action.
