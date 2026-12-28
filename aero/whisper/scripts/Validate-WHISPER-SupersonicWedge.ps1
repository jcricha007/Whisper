[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$ExpectedHead,
    [Parameter(Mandatory=$true)][string]$PythonExe,
    [string]$RepositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path,
    [string]$NativeSu2Executable = '',
    [string]$MeshPath = ''
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version 2
$Root = (Resolve-Path -LiteralPath $RepositoryRoot).Path
$Python = (Resolve-Path -LiteralPath $PythonExe).Path
if ([bool]$NativeSu2Executable -ne [bool]$MeshPath) { throw 'Native SU2 executable and pinned mesh must be supplied together.' }
$OldPath = $env:PYTHONPATH
$OldExe = $env:WHISPER_WEDGE_SU2_EXECUTABLE
$OldMesh = $env:WHISPER_WEDGE_MESH
$LogRoot = Join-Path $env:LOCALAPPDATA ('Temp\wwedge-' + [guid]::NewGuid().ToString('N').Substring(0,12))
New-Item -ItemType Directory -Path $LogRoot | Out-Null
Push-Location $Root
try {
    $Head = (& git -C $Root rev-parse HEAD).Trim()
    if ($LASTEXITCODE -ne 0 -or $Head -ne $ExpectedHead) { throw 'Expected source commit does not match this worktree.' }
    $Dirty = & git -C $Root status --porcelain -- aero/whisper
    if ($LASTEXITCODE -ne 0 -or $Dirty) { throw 'WHISPER source must be clean before validation.' }
    $env:PYTHONPATH = Join-Path $Root 'aero\whisper\src'
    Remove-Item Env:WHISPER_WEDGE_SU2_EXECUTABLE -ErrorAction SilentlyContinue
    Remove-Item Env:WHISPER_WEDGE_MESH -ErrorAction SilentlyContinue
    if ($NativeSu2Executable) {
        $env:WHISPER_WEDGE_SU2_EXECUTABLE = (Resolve-Path -LiteralPath $NativeSu2Executable).Path
        $env:WHISPER_WEDGE_MESH = (Resolve-Path -LiteralPath $MeshPath).Path
    }
    & $Python -c 'import pathlib,whisper; assert pathlib.Path(whisper.__file__).resolve().is_relative_to(pathlib.Path("aero/whisper/src").resolve())' > (Join-Path $LogRoot 'identity.stdout.log') 2> (Join-Path $LogRoot 'identity.stderr.log')
    if ($LASTEXITCODE -ne 0) { throw 'Source import identity failed.' }
    & $Python -m pytest aero/whisper/tests/test_wedge.py -q -rs --basetemp (Join-Path $LogRoot 'pt') > (Join-Path $LogRoot 'tests.stdout.log') 2> (Join-Path $LogRoot 'tests.stderr.log')
    $TestsExit = $LASTEXITCODE
    Get-Content -LiteralPath (Join-Path $LogRoot 'tests.stdout.log')
    Get-Content -LiteralPath (Join-Path $LogRoot 'tests.stderr.log')
    if ($TestsExit -ne 0) { throw "Wedge tests failed with exit $TestsExit. Logs: $LogRoot" }
    [pscustomobject]@{ status='passed'; head=$Head; native_requested=[bool]$NativeSu2Executable; logs=$LogRoot; physical_validation='not_assessed' } | ConvertTo-Json
} finally {
    $env:PYTHONPATH = $OldPath
    $env:WHISPER_WEDGE_SU2_EXECUTABLE = $OldExe
    $env:WHISPER_WEDGE_MESH = $OldMesh
    Pop-Location
    Write-Host "Keep all logs: $LogRoot"
}
