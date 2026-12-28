[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][ValidatePattern('^[0-9a-fA-F]{40}$')][string]$ExpectedHead,
    [Parameter(Mandatory=$true)][string]$PythonExe,
    [switch]$FullRegression,
    [string]$ExistingCapture = '',
    [switch]$Open
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$Package = Join-Path $Root 'aero\whisper'
$Head = (& git -C $Root rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0 -or $Head -ne $ExpectedHead) { throw 'The checkout differs from the reviewed commit.' }
$Changes = @(& git -C $Root status --porcelain --untracked-files=normal -- aero/whisper)
if ($LASTEXITCODE -ne 0 -or $Changes.Count -gt 0) { throw 'WHISPER source differs from the reviewed commit.' }
$Python = (Resolve-Path -LiteralPath $PythonExe).Path
$Folder = Join-Path $env:LOCALAPPDATA ('WHISPER\checks\supersonic-fields-' + [guid]::NewGuid().ToString('N').Substring(0,8))
New-Item -ItemType Directory -Path $Folder | Out-Null
$Previous = $env:PYTHONPATH
Push-Location $Package
try {
    $env:PYTHONPATH = Join-Path $Package 'src'
    @{head=$Head;python=$Python;package=$Package;full_regression=[bool]$FullRegression} | ConvertTo-Json | Set-Content -Encoding utf8 (Join-Path $Folder 'source.json')
    $Tests = @('tests/test_supersonic_fields.py','tests/test_supersonic_fields_cli.py','tests/test_supersonic_fields_ui.py','tests/test_supersonic.py','tests/test_wedge.py')
    if ($FullRegression) { $Tests = @('tests') }
    $JUnit = Join-Path $Folder 'regression.xml'
    & $Python -m pytest @Tests --capture=sys -ra --junitxml=$JUnit 2>&1 | Tee-Object -FilePath (Join-Path $Folder 'regression.log')
    if ($LASTEXITCODE -ne 0) { throw 'Supersonic field regression failed.' }
    [xml]$Results = Get-Content -Raw $JUnit
    foreach ($Skip in $Results.SelectNodes('//testcase/skipped')) {
        if (($Skip.message + ' ' + $Skip.InnerText) -match '(?i)display required|display unavailable|no display|tkinter|tclerror') { throw 'Desktop checks were skipped; Windows acceptance is incomplete.' }
    }
    if ($ExistingCapture) {
        & $Python -m whisper.cli supersonic replay-fields $ExistingCapture | Out-File -Encoding utf8 (Join-Path $Folder 'replayed-fields.json')
        if ($LASTEXITCODE -ne 0) { throw 'Existing field capture did not reproduce.' }
    }
    Write-Host 'Software acceptance passed. No CFD execution, numerical qualification or physical validation is implied.'
    if ($Open) {
        & $Python -m whisper
        if ($LASTEXITCODE -ne 0) { throw 'WHISPER desktop exited unsuccessfully.' }
    }
} finally {
    $env:PYTHONPATH = $Previous
    Pop-Location
    Write-Host "Retain diagnostics: $Folder"
}
