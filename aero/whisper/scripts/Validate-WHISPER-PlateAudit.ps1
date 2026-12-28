[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$ExpectedHead,
    [Parameter(Mandatory=$true)][string]$PythonExe,
    [string]$Su2Executable='',
    [string]$Sources='',
    [string]$ExistingSuite='',
    [string]$LongerSuite='',
    [switch]$FullStudy,
    [switch]$IterationStudy,
    [switch]$Open
)
$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$Python = (Resolve-Path -LiteralPath $PythonExe).Path
$Actual = (& git -C $Root rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0 -or $Actual -ne $ExpectedHead) { throw 'Checkout differs from the requested commit.' }
$Dirty = & git -C $Root status --porcelain -- aero/whisper
if ($LASTEXITCODE -ne 0 -or $Dirty) { throw 'Validation requires a clean WHISPER checkout.' }
if ($IterationStudy -and ($ExistingSuite -or $LongerSuite)) { throw 'Use IterationStudy for new paired runs, or supply existing suites.' }
if (-not $ExistingSuite) {
    if (-not $Su2Executable) { throw 'Supply Su2Executable for new native runs.' }
    $Solver = (Resolve-Path -LiteralPath $Su2Executable).Path
}
if ($Sources) { $Sources = (Resolve-Path -LiteralPath $Sources).Path }
$Folder = Join-Path $env:LOCALAPPDATA ('WHISPER\checks\audit-' + [guid]::NewGuid().ToString('N').Substring(0,8))
New-Item -ItemType Directory -Path $Folder -Force | Out-Null
$Package = Join-Path $Root 'aero\whisper'
$Saved = @{}
foreach ($Name in @('PYTHONPATH','WHISPER_PLATE_SU2','WHISPER_PLATE_REPLAY','WHISPER_PLATE_LONGER','WHISPER_PLATE_SOURCES','WHISPER_PLATE_VIEWER')) {
    $Saved[$Name] = [Environment]::GetEnvironmentVariable($Name, 'Process')
}
Push-Location $Package
try {
    $env:PYTHONPATH = Join-Path $Package 'src'
    $env:WHISPER_PLATE_SU2 = ''
    $env:WHISPER_PLATE_REPLAY = ''
    $env:WHISPER_PLATE_LONGER = ''
    $env:WHISPER_PLATE_VIEWER = ''
    $env:WHISPER_PLATE_SOURCES = $Sources
    & $Python -c 'import pathlib,sys,whisper; assert pathlib.Path(whisper.__file__).resolve() == pathlib.Path(sys.argv[1]).resolve()' (Join-Path $Package 'src\whisper\__init__.py')
    if ($LASTEXITCODE -ne 0) { throw 'Source import does not match the checkout.' }
    & $Python -m pytest -o addopts= -q -rs tests/qualification --junitxml (Join-Path $Folder 'qualification.xml')
    if ($LASTEXITCODE -ne 0) { throw 'Qualification regression checks failed.' }
    $Mode = if ($FullStudy) { 'study' } else { 'single' }
    if ($ExistingSuite) {
        $Suite = (Resolve-Path -LiteralPath $ExistingSuite).Path
    } else {
        $Suite = Join-Path $Folder 'suite'
        $RunArgs = @('-m','whisper.cli','qualification','native-plate','--output',$Suite,'--executable',$Solver,'--mode',$Mode,'--family','wall-focused')
        if ($Sources) { $RunArgs += @('--sources',$Sources) }
        & $Python @RunArgs | Out-File -Encoding utf8 (Join-Path $Folder 'acquisition.json')
        if ($LASTEXITCODE -ne 0) { throw 'Native acquisition failed. Inspect retained solver logs.' }
    }
    if ($IterationStudy) {
        $LongerSuite = Join-Path $Folder 'longer'
        $LongArgs = @('-m','whisper.cli','qualification','native-plate','--output',$LongerSuite,'--executable',$Solver,'--mode',$Mode,'--family','wall-focused','--iterations','12000','--timeout-seconds','1200')
        if ($Sources) { $LongArgs += @('--sources',$Sources) }
        & $Python @LongArgs | Out-File -Encoding utf8 (Join-Path $Folder 'longer-acquisition.json')
        if ($LASTEXITCODE -ne 0) { throw 'Longer native acquisition failed. Inspect retained logs.' }
    }
    $Audit = Join-Path $Folder 'drag-audit'
    $AuditArgs = @('-m','whisper.cli','qualification','audit-plate-drag',$Suite,'--output',$Audit)
    if ($LongerSuite) {
        $LongerSuite = (Resolve-Path -LiteralPath $LongerSuite).Path
        $AuditArgs += @('--longer',$LongerSuite)
    }
    & $Python @AuditArgs | Out-File -Encoding utf8 (Join-Path $Folder 'audit.json')
    if ($LASTEXITCODE -ne 0) { throw 'Native drag audit failed.' }
    & $Python -m whisper.cli qualification inspect-plate-drag $Audit | Out-File -Encoding utf8 (Join-Path $Folder 'replay.json')
    if ($LASTEXITCODE -ne 0) { throw 'Portable audit replay failed.' }
    $Report = Get-Content -Raw (Join-Path $Folder 'replay.json') | ConvertFrom-Json
    $Report.cases | Select-Object case,@{Name='SurfaceCD';Expression={$_.drag.surface_cd}},@{Name='FinalSolverCD';Expression={$_.drag.final_history_cd}},@{Name='Reconciled';Expression={$_.drag.reconciliation.status}},@{Name='WorstCfErrorX_m';Expression={$_.existing_face_comparison.worst_x_m}} | Format-Table
    if (@($Report.cases | Where-Object { $_.drag.reconciliation.status -ne 'passed' }).Count -gt 0) {
        throw 'Surface and solver drag did not reconcile. Keep the audit for review.'
    }
    $env:WHISPER_PLATE_REPLAY = $Suite
    $env:WHISPER_PLATE_LONGER = $LongerSuite
    & $Python -m pytest -o addopts= -q -rs tests/qualification/test_plate_audit.py tests/qualification/test_native_plate.py --junitxml (Join-Path $Folder 'native-replay.xml')
    if ($LASTEXITCODE -ne 0) { throw 'Native replay or desktop checks failed.' }
    Write-Host "Grid drag trend: $($Report.grid_diagnostics.total_cd_trend)"
    Write-Host "Station Cf trend: $($Report.grid_diagnostics.station_cf_trend)"
    if ($Report.iteration_comparison) {
        $Report.iteration_comparison.cases | Select-Object case,additional_iterations_completed,relative_tail_cd_change | Format-Table
    }
    Write-Host 'Software and drag-accounting checks passed. Original scientific gates remain separate.'
    Write-Host "Native suite: $Suite"
    Write-Host "Portable drag audit: $Audit"
    if ($Open) { Start-Process -FilePath $Python -ArgumentList '-m','whisper' -WorkingDirectory $Package }
} finally {
    Pop-Location
    foreach ($Name in $Saved.Keys) { [Environment]::SetEnvironmentVariable($Name, $Saved[$Name], 'Process') }
    Write-Host "Keep validation results: $Folder"
}
