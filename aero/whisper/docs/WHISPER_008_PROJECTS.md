# Whisper 008: captured projects and job history

Version 0.8.0 builds on merged PR215 (main 5524cf4e). All changes remain under
`aero/whisper`; PRISM and ANVIL are neither dependencies nor modified clients.

The new **Projects & jobs** desktop tab creates a persistent project from the
canonical case JSON and 3D recipe JSON already accepted by `prepare-3d`.
Choose the two inputs and **Create project**, entering a fresh destination.
The project freezes and replays the mesh/configuration/state before publishing.
**Run captured case** submits that frozen definition through the common run
service. It does not apply later edits in the legacy Run form.

The tab shows the owned job's bounded stdout tail, supports cancellation and
requests cancellation on close. **Review history** rechecks all retained native
inputs and histories against captured requests, ignoring cached result JSON.
The displayed review includes six coefficients, quality gates, criteria, recipe,
identity and independent execution/integrity/numerical/physical states. A running
record without a live owner remains unresolved; opening/importing never resumes
it. Long review/archive operations use a worker and never start native tools.

Equivalent headless commands:

```powershell
whisper project create .\case.json --recipe .\recipe.json --output .\project
whisper project run .\project --executable SU2_CFD --timeout 3600
whisper project review .\project
whisper project export .\project --output .\project.whisper-project
whisper project import .\project.whisper-project --output .\imported-project
```

To check saved setup settings without accessing the referenced mesh, run
`whisper project validate-setup .\setup.json`. The report reflects the settings
model only; it does not verify marker assignments against the mesh, prepare a
project, or execute a solver.

To reassess only one retained job, run
`whisper project review-job <project/jobs/wj_id>`. This uses the existing evidence
reader, not a fresh solver run. Exit 2 means the records could not be read;
3 means completed evidence failed its checks; 4 means no completed execution.

Each job captures its request, recipe, convergence criteria, exact native input
hashes and lifecycle record in `jobs/wj_*/`; its `run/` holds the standard
canonical evidence bundle. Job review survives removal of the original source
files. Invalid native inputs and unsupported/missing tools fail explicitly;
blocked jobs retain their request/error. CLI run exits 3 for failed preliminary
checks and 4 for failed execution. None of these paths declares physical validity.

Archives preserve bytes and checksummed inventories. Import rejects traversal,
duplicate/case-colliding names, symlinks, device/special/encrypted entries,
checksum errors and resource-limit violations. Default bounds are 20,000 files,
8 GiB uncompressed content and a 4 MiB receipt. Choose a fresh destination;
existing projects and bundles are never overwritten. Running/invalid job records
block export/import. Hash receipts detect drift and are not authenticity signatures.

## Verification and remaining scope

A real external SU2 8.5 Euler project completed, retained six coefficients and
intact evidence, and survived export/import. The coarse 15-iteration sphere
correctly failed preliminary convergence and stayed physically unqualified.
Application checks cover immutable capture, original-source removal, native job
review, ignored cached statuses, corrupted histories, archive traversal/budgets,
blocked-job retention, CLI parity and desktop worker cancellation on close.

The broader legacy 2D/3D mesh/run form has not been migrated. This release adds
an explicit canonical project client rather than silently relabeling legacy
runs. Direct numeric case editing in this tab, resume/recovery of abandoned
jobs, parallel scheduling, content-addressed storage and full field visualization
remain future work. Source mesh copies and histories can consume substantial
space. External near-wall meshing and physical benchmark qualification remain
the next numerical gates. PRISM integration still requires separate admission.

For Windows acceptance, use the new branch at
`C:\path\to\Whisper`, install `.[test,cfd,tier1-neuralfoil]`,
run `python -m pytest -ra`, and launch `python -m whisper`. Verify create/open,
run/cancel, review, export/import and close-during-run on the installed platform.
The user reported PR215's corrected checkout checks clean before merging; this
new desktop/project milestone still needs its own Windows acceptance.

Recorded verification: expanded regression with an actual virtual Tk display
completed **700 passed, 39 skipped** in 167.13 s. The new desktop ownership test
and project tests passed separately (**12 passed**); the ownership test was
added after the broad run started. A clean 0.8.0 wheel loaded project contracts
and CLI without NumPy or PRISM. Compilation and whitespace checks passed. The
Projects & jobs layout was rendered and inspected at the standard window size.
