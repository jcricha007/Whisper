# Bounded retained owned-job report export

Introduced in WHISPER 0.13.0. Export/replay schema version is independent of
the producer package version.

`whisper.bounded_run_export.export_retained_run(job_directory, destination,
request, checkpoint=...)` publishes a fresh local directory from an exact saved
assessment. Both paths must be absolute local paths. `ExportRequest` is a strict
protocol-1 model with mandatory saved request, admission, project revision,
runtime, owner, execution and whole-source SHA-256 pins. It accepts no paths,
executable commands or arbitrary report templates. The host must additionally
exclude its project and managed authority roots from destination selection.

This API supports the retained **owned-job** layout consumed by
`bounded_run_evidence`, not standalone 0.12 canonical run directories. Missing
admission or owner records are never manufactured. The native API can be used
by a trusted human-facing host or agent with explicit saved pins, without
importing SKYFALL or installing the optional process-owner package.

## Evidence and output

Fixed metadata and confirmed owner cleanup/root-exit gates are verified before
any full output traversal. During capture the original owner identity/hash and
fixed pins are rechecked. Only integrity-passed source can export; failed or
inconclusive numerical gates remain visibly failed/inconclusive. Physical
validation remains `not_assessed`. No solver, probe or rendering executable is
launched. Cached result summaries are not authoritative.

The fixed bundle contains:

- `index.html`: escaped, self-contained static report, no scripts, remote assets
  or automatic network requests. Only fixed report/CSV links are clickable.
- `report.json`: canonical assessment, supported coordinates/reference/flow
  context, criteria, limitations and explicit renderer schema.
- `coefficients.csv`: fixed dimensionless coefficient columns, numeric values
  or blanks. No admitted coefficients means header only, never invented zeros.
- `convergence.csv`: fixed numeric columns containing the inspector's display
  samples, not necessarily the full history. HTML/JSON state original/display
  counts, sampling method and that numerical gates used the full admitted data.
- `gates.csv`: numeric gate index, explicit pass indicator (1/0) and numeric
  measurement or blank. Names/text/units are in JSON/HTML, not spreadsheet cells.
- `source/`: exact bounded source bytes for independent replay. Arbitrary source
  files are not linked, inlined, endorsed for opening or executed.
- `receipt.json`: protocol, renderer schema, producer version, saved pins,
  file hashes, counts, sizes and limitations. It does not hash itself; the
  returned typed `ExportReceipt.receipt_sha256` provides that external pin.

Source limits are inherited from bounded evidence: 128 MiB total, 32 MiB per
ordinary file, 256 files, depth 4, 8 MiB logs/history and 100,000 history rows.
Derived output has a separate 8 MiB total cap including its receipt: HTML up to
4 MiB, machine report 2 MiB, each CSV 1 MiB and receipt 1 MiB. Display history is
at most 2,000 rows; diagnostic tails disclose their original byte count and
truncation. Missing series stay absent, not zero-filled. Temporary private
captures require additional bounded working space; these are admission limits,
not filesystem quotas.

## Replay and publication

`inspect_exported_run(directory, expected_receipt_sha256=None, checkpoint=...)`
validates exact bundle members, captures and independently replays source,
regenerates derived bytes and rechecks original hashes before returning. With
no external receipt pin it proves internal consistency only. Even with a pin,
hashes are not publisher signatures or proof of physical correctness.

`renderer_schema="whisper-static-report-v1"` defines deterministic version-1
rendering. Future style/report changes must preserve this renderer's replay or
introduce and dispatch a new schema deliberately. Producer package version is
observational metadata; it is not the renderer authority or a reason to reject
otherwise supported evidence.

Source/destination overlap, UNC/device/traversal paths, symlinks/reparse points
and existing destinations are refused. Publication is atomic no-replace. The
source stays untouched on failure, and unpublished private staging is removed.
The final source recheck precedes publication; no cancellation callback runs
after that commit point. A late cancel must retain and report the published
export, not claim nothing happened. Use a fresh destination for another export.

This is a trusted single-writer local workflow. Do not externally modify source
or bundle while exporting/replaying. Detected conflicts refuse, but hash checks
are not an OS compare-and-swap lock or hostile-filesystem sandbox. Standalone
canonical-run export, file sharing/upload, signature verification and physical
qualification are outside this API.

Basenames beginning `.whisper-export-` (case-insensitive) are reserved for
private staging and refused as export destinations and replay roots before
filesystem reads. A complete stage surviving a crash before rename is not a
published export. This prevents accidental stage promotion by inspection in the
trusted local workflow; it does not authenticate publication against someone
externally copying or renaming a stage. Receipt hashes remain consistency pins,
not publication signatures.
