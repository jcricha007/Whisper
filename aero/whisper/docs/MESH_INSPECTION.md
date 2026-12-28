# Bounded mesh inspection and explicit marker roles

The Projects & jobs setup dialog offers **Inspect mesh / assign markers** before
creating a project. Inspection runs in a background worker and reads only the
selected file. Its report shows the exact SHA-256, 3D point/cell counts, marker
names and boundary element counts. It does not execute SU2, a mesher or a probe,
modify the source, repair geometry, transform coordinates or validate mesh
quality. Private temporary copies are removed after inspection.

Every marker starts **unassigned**. Conservative name-based suggestions are
shown separately, including no suggestion for unknown/ambiguous names. Select
each role explicitly and click **Apply explicit marker roles**. Every marker
must be assigned exactly once to wall, farfield or symmetry, with at least one
wall and one farfield. Applying roles does not confirm metres or the mesh frame.
The existing explicit metre/forward -x/right +y/up +z checkbox remains required.
No units or axes can be inferred from mesh coordinates or marker names.

Changing the selected file or assigned role draft requires inspection/apply
again. At capture the file is reread with the same bounds, its digest is checked,
and all roles are independently validated. Preparation consumes that exact
private captured copy, not the mutable original path. A changed digest refuses
capture; no previous inspection result is a substitute for the new read.

## Native API (protocol 1)

`whisper.mesh_inspection.MESH_INSPECTION_PROTOCOL == 1` identifies the optional
capability; callers using an older installed package should disable inspection
with an actionable upgrade message, not probe or install a runtime implicitly.

- `inspect_mesh_bytes(mesh_bytes, expected_sha256=None, checkpoint=...)` returns
  protocol, raw mesh_sha256, byte_count, dimension, nodes, cells, marker records
  (name, element_count, suggested_role), assignments_confirmed=false, units=null,
  frame=null and a narrow validation_scope. It accepts immutable bytes only.
- `validate_marker_roles(mesh_bytes, expected_sha256, roles, checkpoint=...)`
  independently replays those bytes and validates a complete explicit mapping.
  It returns the inspection report, not a persisted authorization or a claim
  that units/frame were confirmed. Missing/unknown roles never become defaults.
- `read_mesh_bytes(path)` reads a bounded regular trusted-local file and rejects
  links/reparse components. Host applications remain responsible for accepted
  source/workspace authority. This is not a hostile-filesystem sandbox.
- `create_from_setup(..., expected_mesh_sha256=..., checkpoint=...)` adds the
  exact-byte revalidation path used by this setup UI. Omitting the new keyword
  preserves the pre-existing headless API; older callers do not automatically
  gain this inspection receipt or its limits.

Limits are 16 MiB, 250,000 physical lines, 2,048 bytes per line, 16 whitespace
separated tokens per line, 128 bytes per token, 128 markers and 128 bytes per
marker name. Comments count toward these limits. Section counts are checked
before the existing topology parser, and each must fit the line/marker budget.
Only single-zone 3D ASCII SU2 sections and safe preparation marker tokens are
supported. Unsupported additional sections refuse rather than being discarded.
These conservative limits intentionally exclude larger meshes for this workflow.

Cancellation is cooperative during bounded admission scanning and around the
existing synchronous topology parser, not a hard time or memory quota. Closing
inspection discards its result; repeated Inspect clicks reuse the live dialog.
Capture cancellation is checked before recapture and before existing canonical
preparation; once that synchronous preparation begins, it may publish its normal
result. No callback after publication misreports a completed project as absent.

A structurally admitted mesh is not evidence of positive cell volumes, boundary
closure, near-wall adequacy, mesh independence, solution convergence or physical
validation. The existing preparation and numerical assessment gates still apply.

Mesh selection changes and applying newly inspected roles reset the frame
checkbox, so a declaration about an older input cannot authorize the new one.
The full draft is checked again after the destination picker returns. A closed
inspection's bounded worker must finish before another inspection can start in
that Projects & jobs client; cancellation/reopen cannot accumulate workers.
Published canonical projects keep the portable `native/mesh.su2` URI and digest,
not the deleted temporary capture path as alleged original-source provenance.
