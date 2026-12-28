# Scoped project inspection protocol 1

`whisper.scoped_project_inspection` is a standalone read-only API for clients that
already hold a confined, bounded file capability. It imports no SKYFALL modules.
It does not accept a filesystem path, open files itself, launch a process, write,
parse a mesh, or invoke `open_project`, `verify_prepared`, or result assessment.

- `inspect_project(resources, checkpoint=...)` captures `project.json` plus
  `prepared/case.json`, `recipe.json`, and `receipt.json`. It validates the native
  models and their case/receipt links, and lists immediate job directory names.
- `inspect_job(resources, job_id, checkpoint=...)` recaptures those four files,
  then reads only the chosen `request.json` and `state.json`. It checks full
  project/case/recipe identity, native-input *recorded* hashes, request checksum,
  and job IDs. It never reads a cached result or solver output.

The capability provides `read_bytes(relative, scope='project')` and
`list_children(relative, scope='project')`. The latter returns `.entries` with
`.path` (a single name relative to the requested directory) and `.kind`
(`directory` for job entries). Listing is nonrecursive. Providers must reject
links/reparse points, escapes, unsupported entries, source replacement and
unstable reads, and enforce allocation/traversal limits **before** returning
data. A missing directory/record is an explicit error, not an empty success.
These requirements also apply to standalone clients; this module is not a
filesystem sandbox. Exceptions and checkpoint cancellation propagate.

Native defensive limits are 2 MiB per record, 8 MiB per call, 32 JSON levels,
50,000 JSON nodes per record, and 1,000 job choices. Duplicate keys, nonfinite
numbers, unknown native model fields, and scalar coercion are rejected. Provider
limits may be stricter. Native byte checks occur after capability retrieval and
do not replace provider allocation limits.

Outputs are detached JSON-compatible snapshots. `source_files` maps exact read
paths to raw-byte SHA-256; `source_sha256` hashes that map canonically. Selected
job output also supplies `project_source_sha256` for the four recaptured project
records. Clients must bind these to the accepted source and discard stale
completion. The project hash does **not** cover the directory listing. Job choices are
captured names only, not a claim of current completeness or an atomic project
snapshot. Refresh discovers changed choices; selecting a captured name rereads
its records and rejects missing or mismatched evidence. A client requiring
current listing identity must additionally retain/revalidate its signature. Hashes
provide consistency, not producer authentication. A caller can mutate its own
returned dictionary, but cannot thereby alter a later inspection.

`record_consistency: passed` is intentionally narrower than native integrity.
The mesh/configuration/preparation audit and recorded solver evidence are not
replayed. `native_integrity`, `numerical_checks`, and `physical_validation` remain
`not_assessed`. A job's `recorded_phase` is historical lifecycle metadata, not
live-process evidence or scientific readiness. A running record is never resumed.
