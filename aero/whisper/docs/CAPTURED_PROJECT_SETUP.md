# Captured case preparation protocol 1

`whisper.captured_project_setup` supplies a standalone native boundary for a
trusted desktop host. It prepares a canonical case from an already-admitted SU2
mesh. It neither discovers nor starts a solver. Preparing a case does not establish
numerical verification, mesh suitability for a physical regime, or validation.
Existing boundary, unit, frame, thermodynamic and supported-physics checks remain
owned by WHISPER's `ProjectSetup` and canonical preparation implementation.

## Contract

- `CAPTURED_SETUP_PROTOCOL = 1`
- `validate_request(request)` returns detached, normalized settings.
- `prepare_captured_case(request, mesh_bytes, output, checkpoint=...)` creates a
  fresh canonical project and returns its captured identity report.
- `inspect_captured_case(output, checkpoint=...)` verifies fixed captured members,
  replays native preparation and returns the same report for registration recovery.
  It is background work, not a synchronous UI metadata read.

The request contains exactly:

```json
{
  "protocol": 1,
  "operation_id": "wc_0123456789abcdef0123456789abcdef",
  "mesh_sha256": "<64 lowercase hex characters>",
  "lineage": {
    "host_project_id": "host-project",
    "source_id": "admitted-mesh",
    "source_revision": "sha256:<mesh SHA-256>",
    "host_revision": "sha256:<saved host file SHA-256>"
  },
  "settings": {
    "confirmed_mesh_frame": true,
    "walls": ["body"],
    "farfield": ["outer"],
    "solver": "EULER"
  }
}
```

Settings accept native `ProjectSetup` fields except `mesh` and `revision`.
The native boundary supplies a fixed private staged mesh and the admitted source
revision. No request field can choose a path, executable, module or output.
Settings use exact JSON scalar types; strings and booleans are not silently
coerced into numerical values. Defaults have the same native semantics as the
standalone setup API. The host must show its selected/defaulted settings before
explicit preparation and obtain explicit frame confirmation.

The fixed supported limit is **16 MiB of nonempty SU2 mesh bytes**. Oversized
models are rejected rather than truncated or simplified. Metadata members are
limited to 1 MiB each. Request shape, strings, markers, depth and total nodes are
bounded. The trusted caller must confine, identity-check and capture its source
before passing bytes; native code independently verifies the admitted SHA-256.

`output` is trusted caller-selected authority beneath an existing, admitted
parent directory. Native code does not create missing parent directories. It
rejects links/reparse points in existing path components and publishes only a
fresh directory. Windows `rename` and Linux `renameat2(RENAME_NOREPLACE)` prevent
replacement, including a destination created during preparation. Other platforms
refuse publication instead of falling back to an overwrite-capable rename.

## Retention and recovery

The result contains `project_id`, `project_revision`, `capture_revision`, raw
project/capture/prepared-receipt hashes, `mesh_sha256`, `operation_id`, `lineage`
and normalized `settings`. `capture.json` binds the request and hashes of all
seven canonical project/preparation files. The prepared mesh is self-contained:
its canonical URI is `native/mesh.su2`. Moving or reopening the project requires
neither the original external mesh nor the temporary staging directory.

Receipt replay checks both file hashes and correspondence of request settings to
the canonical case and recipe. These hashes prove consistency of captured bytes,
not producer authenticity or a scientific result. A caller should pin the
returned receipt/project revisions in its own dependency records. Numerical and
physical validation are explicitly `not_assessed`, and `solver_started` is false.

Native publication and host registration are distinct. A host must retain a
published project if registration fails, keep its operation journal and retry
registration after inspection rather than silently preparing another copy.

## Cancellation and concurrency

The caller owns the background worker and supplies a checkpoint that raises on
cancellation or revoked source authority. Checks surround capture, native
preparation, verification and final publication. Existing mesh parsing and file
operations are not interruptible; there is no hard timeout, process sandbox, or
instantaneous cancellation guarantee. The UI must retain worker ownership until
completion and withhold stale delivery.

Cancellation or error before final publication removes only private staging.
After a successful atomic publication there is deliberately **no cancellation
checkpoint** that could convert that success into an ambiguous canceled result.
The completed output must be retained, then registered or explicitly recovered.
The host must not delete it simply because a late cancellation was requested.

Filesystem checks are optimistic and bounded, not an isolation boundary against
hostile concurrent directory replacement. Trusted output directories must not
have an adversarial concurrent writer. No unrelated files or processes are
modified by preparation or replay.

`failure_reason(exception)` supplies a small fixed UI category for known settings,
marker, malformed-mesh, changed-source, collision and cancellation failures.
Unknown failures map to `unavailable`. Hosts should provide a fixed actionable
explanation for that category, never render arbitrary exception/path text.
