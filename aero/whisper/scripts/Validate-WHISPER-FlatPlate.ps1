[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$ExpectedHead,
    [Parameter(Mandatory=$true)][string]$PythonExe,
    [Parameter(Mandatory=$true)][string]$Su2Executable,
    [string]$Sources='',
    [switch]$FullStudy,
    [switch]$FieldMap,
    [switch]$Open
)
$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$Python = (Resolve-Path -LiteralPath $PythonExe).Path
$Solver = (Resolve-Path -LiteralPath $Su2Executable).Path
$Actual = (& git -C $Root rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0 -or $Actual -ne $ExpectedHead) { throw 'Checkout differs from the requested commit.' }
$Dirty = & git -C $Root status --porcelain -- aero/whisper
if ($LASTEXITCODE -ne 0 -or $Dirty) { throw 'Validation requires a clean WHISPER checkout.' }
$Folder = Join-Path $env:LOCALAPPDATA ('WHISPER\checks\plate-' + [guid]::NewGuid().ToString('N').Substring(0,8))
New-Item -Type Directory -Path $Folder -Force | Out-Null
$Package = Join-Path $Root 'aero\whisper'
$Suite = Join-Path $Folder 'suite'
$SavedPath = $env:PYTHONPATH
$SavedNative = $env:WHISPER_PLATE_SU2
Push-Location $Package
try {
    $env:PYTHONPATH = Join-Path $Package 'src'
    $env:WHISPER_PLATE_SU2 = ''
    & $Python -c 'import pathlib,sys,whisper; assert pathlib.Path(whisper.__file__).resolve() == pathlib.Path(sys.argv[1]).resolve()' (Join-Path $Package 'src\whisper\__init__.py')
    if ($LASTEXITCODE -ne 0) { throw 'Source import does not match the checkout.' }
    & $Python -m pytest -o addopts= -q -rs tests/qualification/test_native_plate.py tests/workbench/test_cfd_mesh3d.py --junitxml (Join-Path $Folder 'tests.xml')
    if ($LASTEXITCODE -ne 0) { throw 'Focused software checks failed.' }
    $Mode = if ($FullStudy) { 'study' } else { 'single' }
    $ArgsList = @('-m','whisper.cli','qualification','native-plate','--output',$Suite,'--executable',$Solver,'--mode',$Mode,'--family','wall-focused')
    if ($Sources) { $ArgsList += @('--sources',(Resolve-Path -LiteralPath $Sources).Path) }
    & $Python @ArgsList | Out-File -Encoding utf8 (Join-Path $Folder 'acquisition.json')
    if ($LASTEXITCODE -ne 0) { throw 'Native acquisition failed. Inspect retained solver logs.' }
    & $Python -m whisper.cli qualification inspect-native-plate $Suite | Out-File -Encoding utf8 (Join-Path $Folder 'replay.json')
    if ($LASTEXITCODE -ne 0) { throw 'Offline replay failed.' }
    $Report = Get-Content -Raw (Join-Path $Folder 'replay.json') | ConvertFrom-Json
    $Report.cases | Select-Object case,status,exported_evidence_checks,@{Name='cells';Expression={$_.mesh.cells}},@{Name='CD';Expression={$_.iterations.qoi_mean}} | Format-Table
    if ($FullStudy) { Write-Host "Three-grid checks: $($Report.grid_study.exported_study_checks). Domain checks: $($Report.domain_check.status)." }
    if ($FieldMap) {
        $View = Join-Path $Folder 'field-map'
        & $Python -m whisper.cli qualification plate-field-map $Suite --output $View --field Velocity | Out-File -Encoding utf8 (Join-Path $Folder 'field-map.json')
        if ($LASTEXITCODE -ne 0) { throw 'Optional field map export failed.' }
        Write-Host "Field map: $View\field.png"
    }
    Write-Host "Retained native evidence: $Suite"
    if ($Open) { Start-Process -FilePath $Python -ArgumentList '-m','whisper' -WorkingDirectory $Package }
} finally {
    Pop-Location
    $env:PYTHONPATH = $SavedPath
    $env:WHISPER_PLATE_SU2 = $SavedNative
    Write-Host "Keep validation results: $Folder"
}
