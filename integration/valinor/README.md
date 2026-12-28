# Saved WHISPER projects

Use **Project → SKYFALL and VALINOR copies** to transfer files from disk. Save outstanding edits first. Every operation writes a new file and leaves the current editor and original files alone. Reopen a recovered session with **Project → Open session**.

## Recover a SKYFALL case

Choose **Import SKYFALL** and a new `.whisper-cfd` destination. This works without a VALINOR installation. It accepts a saved suite with a WHISPER workspace or a standalone workspace packet. The importer checks the outer and inner package entries and digests, validates the session envelope and embedded input hashes, and copies the native bytes. It does not open paths named in the document during transfer. The desktop performs the full settings and linked-file checks when you open the copy.

The copy retains native settings, embedded airfoils, selected meshes and geometry. A generated mesh still sitting in a separate SKYFALL draft stays in the suite. Load that mesh into Run and save again to include it. Linked solver configurations and results need their original files for review. File paths inside a saved session may reveal personal information. Review any session before sharing.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python run_whisper.py --valinor import-skyfall Study.skyfall Recovered.whisper-cfd
& $python run_whisper.py --valinor preview Recovered.whisper-cfd
```

## Set up the optional helper

Use a separate trusted checkout of VALINOR with the portable project library. The M6 library and protocol used for development match the pending M6 branch as of December 27. The baseline VALINOR main at `8b094740` lacks this project library. The host and its binaries are supplied separately.

Build the host project library in its own checkout first. Use Windows x64 and the .NET 10 SDK. From the WHISPER root, adjust the first path to your checkout.

```powershell
$hostRoot = (Resolve-Path ..\VALINOR).Path
dotnet build "$hostRoot\src\Valinor.Projects\Valinor.Projects.csproj" -c Release
if ($LASTEXITCODE) { throw "Project library build failed" }
dotnet build integration\valinor\Bridge.csproj -c Release -p:ValinorRoot="$hostRoot"
if ($LASTEXITCODE) { throw "WHISPER helper build failed" }
& $python run_whisper.py
```

The helper links the host's protocol at build time and uses its verified project reader and writer. Keep the build directory local. The standalone desktop does not need .NET for ordinary work. The helper requires the x64 .NET 10 runtime.

## Create, add, revise or extract

| Action | Behavior |
| --- | --- |
| New VALINOR | Create a project with one saved WHISPER session. |
| Inspect VALINOR | Verify a closed project and browse current or historical WHISPER documents. Distinguish repeated names by document ID. |
| Add to copy | Create a new document in a copy, keeping other documents and the prior project revision. |
| Revise in copy | Replace the selected current WHISPER document with a saved session. Its ID and name stay fixed and its sequence increments. Verify the selection since native sessions have no permanent identity. |
| Extract session | Recover the chosen version into a fresh file. Previous revisions are read-only. |

Close the project before transfer. Keep enough temporary space for the source content and the verified copy. Each individual transferred session is limited to 512 MiB. No attachment, external link or result directory is silently collected. A changed project requires a fresh inspection.

```powershell
& $python run_whisper.py --valinor create Recovered.whisper-cfd Study.valinor
$p = & $python run_whisper.py --valinor list Study.valinor | ConvertFrom-Json
$p.documents | Format-Table id, name, session, sequence
$id = $p.documents[0].id
& $python run_whisper.py --valinor extract Study.valinor Edit.whisper-cfd --document $id --expected $p.snapshot
# After editing and saving Edit.whisper-cfd in WHISPER
& $python run_whisper.py --valinor revise Study.valinor Edit.whisper-cfd Revised.valinor --document $id --expected $p.snapshot
& $python run_whisper.py --valinor add Study.valinor Other.whisper-cfd Pair.valinor --expected $p.snapshot
```

Supply a history ID from `list` using `--revision` with `list` or `extract`. The snapshot token covers the closed project file. A new copy gets its own token.

## Host readiness

The proposed owner is `whisper.cfd`, the release is `0.17.0` and the portable format is `whisper-cfd-session/1`. The helper's `--review` mode is a read-only v1 protocol trial. Pass the small JSON summary returned by `preview` as draft text. The worker accepts selection checkpoints on unchanged text and refuses edits. It never reads a project based on draft text. Session bytes use the project library.

The local [review page](view/index.html) displays the selected dimension, solver, finite flow values, embedded input sizes, and the roles of external links. The summary omits filenames and paths. The page needs no remote resources. It preserves the original text and selection when the host moves the view, and clears the old case if a subsequent summary is unreadable.

Run `python -m pytest -c pytest.ini -q -rs tests/test_exchange.py` after building the helper. The tests generate disposable cases. Registration, signed distribution, host routing to the review page and a live save and recovery workflow remain pending. This branch does not change the host catalog or trust settings.
