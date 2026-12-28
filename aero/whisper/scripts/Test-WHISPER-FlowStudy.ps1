[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][ValidatePattern('^[0-9a-fA-F]{40}$')][string]$ExpectedHead,
    [Parameter(Mandatory=$true)][string]$PythonExe,
    [string]$ExistingStudy = '',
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
$Folder = Join-Path $env:LOCALAPPDATA ('WHISPER\checks\flow-study-' + [guid]::NewGuid().ToString('N').Substring(0,8))
New-Item -ItemType Directory -Path $Folder | Out-Null
$Previous = $env:PYTHONPATH
Push-Location $Package
try {
    $env:PYTHONPATH = Join-Path $Package 'src'
    @{ head=$Head; python=$Python; package=$Package } | ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $Folder 'source.json')
    $JUnit = Join-Path $Folder 'regression.xml'
    & $Python -m pytest tests/qualification tests/test_cli.py tests/test_supersonic.py --capture=sys -ra --junitxml=$JUnit 2>&1 | Tee-Object -FilePath (Join-Path $Folder 'regression.log')
    if ($LASTEXITCODE -ne 0) { throw 'WHISPER flow-study regression failed.' }
    [xml]$Results = Get-Content -Raw $JUnit
    foreach ($Skip in $Results.SelectNodes('//testcase/skipped')) {
        if (($Skip.message + ' ' + $Skip.InnerText) -match '(?i)display required|display unavailable|no display|tkinter|tclerror') { throw 'Desktop checks were skipped; Windows acceptance is incomplete.' }
    }
    if ($ExistingStudy) {
        & $Python -m whisper.cli qualification inspect-wing-flow-study $ExistingStudy | Out-File -Encoding utf8 (Join-Path $Folder 'replay-study.json')
        if ($LASTEXITCODE -ne 0) { throw 'Existing study failed independent offline replay.' }
    }
    Write-Host 'Flow-study software regression passed. No CFD run or physical validation is implied.'
    if ($Open) {
        & $Python -m whisper
        if ($LASTEXITCODE -ne 0) { throw 'WHISPER desktop exited unsuccessfully.' }
    }
} finally {
    $env:PYTHONPATH = $Previous
    Pop-Location
    Write-Host "Retain diagnostics: $Folder"
}
