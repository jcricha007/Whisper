# Windows SU2 setup for Whisper

Whisper uses an official external SU2 executable and does not bundle a solver.
The recommended first Windows installation is the official SU2 v8.5.0 OpenMP
archive. It avoids the extra Microsoft MPI dependency while supporting local
shared-memory parallelism.

Run the following in PowerShell. The commands download the official release,
verify its published SHA-256, extract it under the current user's local
application directory, locate `SU2_CFD.exe`, and configure user-level
`SU2_RUN` and `Path` values.

```powershell
$Su2Version = "8.5.0"
$Su2Archive = Join-Path $env:TEMP "SU2-v$Su2Version-win64-omp.zip"
$Su2Root = Join-Path $env:LOCALAPPDATA "Programs\SU2\v$Su2Version"
$Su2Url = "https://github.com/su2code/SU2/releases/download/v$Su2Version/SU2-v$Su2Version-win64-omp.zip"
$ExpectedSha256 = "4466fe21aedb5e0bad57afd45f829acbdec6ec79fe8c3f8954ddea06a4b4bc11"

Invoke-WebRequest -Uri $Su2Url -OutFile $Su2Archive

$ActualSha256 = (Get-FileHash $Su2Archive -Algorithm SHA256).Hash.ToLowerInvariant()
if ($ActualSha256 -ne $ExpectedSha256) {
    throw "SU2 archive hash mismatch. Expected $ExpectedSha256 but received $ActualSha256."
}

New-Item -ItemType Directory -Force -Path $Su2Root | Out-Null
Expand-Archive -Path $Su2Archive -DestinationPath $Su2Root -Force

$NestedArchive = Get-ChildItem -Path $Su2Root -Recurse -Filter "win64-omp.zip" |
    Select-Object -First 1
if (-not $NestedArchive) {
    throw "The signed SU2 wrapper did not contain win64-omp.zip."
}
$RuntimeRoot = Join-Path $Su2Root "runtime"
New-Item -ItemType Directory -Force -Path $RuntimeRoot | Out-Null
Expand-Archive -Path $NestedArchive.FullName -DestinationPath $RuntimeRoot -Force

$Su2Exe = Get-ChildItem -Path $RuntimeRoot -Recurse -Filter "SU2_CFD.exe" |
    Select-Object -First 1
if (-not $Su2Exe) {
    throw "SU2_CFD.exe was not found after extracting the nested runtime archive."
}
$Su2Bin = $Su2Exe.Directory.FullName

[Environment]::SetEnvironmentVariable("SU2_RUN", $Su2Bin, "User")
$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
$PathEntries = @($UserPath -split ";" |
    Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
if ($PathEntries -notcontains $Su2Bin) {
    [Environment]::SetEnvironmentVariable(
        "Path", (($PathEntries + $Su2Bin) -join ";"), "User"
    )
}

$env:SU2_RUN = $Su2Bin
$env:Path = "$Su2Bin;$env:Path"

Get-Command SU2_CFD.exe
& $Su2Exe.FullName --help | Select-Object -First 12
```

The environment changes persist for new terminals. The two `$env:` assignments
also make SU2 available immediately in the current PowerShell session.

After installing Whisper in editable mode, verify detection and launch the
standalone client:

```powershell
cd C:\path\to\Whisper\aero\whisper

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[test]"

whisper adapters
whisper-gui
```

The adapter table should report SU2 as available with execution enabled. The
GUI's **Check SU2** button should resolve the same `SU2_CFD.exe`. Use the
executable browser if a deliberately isolated SU2 installation should be used
without changing `Path`.

The MPI archive is not required for the initial Whisper workflow. It can be
qualified later with Microsoft MPI when distributed-memory execution is needed.
