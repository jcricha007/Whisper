[CmdletBinding()]
param(
    [string]$OpenRun,
    [string]$Comparison,
    [string]$Python = 'python',
    [string]$Solver,
    [string]$ResultsRoot = (Join-Path (Get-Location) 'validation-runs')
)
$ErrorActionPreference = 'Stop'
$driver = Join-Path $PSScriptRoot 'vulcan_mach070.py'
$viewer = Join-Path $PSScriptRoot 'vulcan_mach070_view.py'
foreach ($path in @($driver, $viewer)) {
    if (!(Test-Path -LiteralPath $path)) { throw "Missing local WHISPER dependency: $path" }
}
$oldBytecode = $env:PYTHONDONTWRITEBYTECODE
try {
    $env:PYTHONDONTWRITEBYTECODE = '1'
    if ($OpenRun -and $Comparison) { throw 'Choose an existing run or a comparison folder.' }
    if ($OpenRun) {
        $run = (Resolve-Path -LiteralPath $OpenRun).Path
        if (!(Test-Path -LiteralPath (Join-Path $run 'solve\job.json'))) {
            throw "No completed WHISPER job in $run."
        }
        & $Python $driver $run
    } else {
        if (!$Comparison) { throw 'Supply -Comparison containing vulcan-results or use -OpenRun.' }
        if (!$Solver -and $env:SU2_RUN) { $Solver = Join-Path $env:SU2_RUN 'SU2_CFD.exe' }
        if (!$Solver) { $Solver = (Get-Command SU2_CFD.exe -CommandType Application -ErrorAction Stop).Source }
        $Solver = (Resolve-Path -LiteralPath $Solver).Path
        $baseline = Join-Path $Comparison 'vulcan-results'
        $run = Join-Path $ResultsRoot ('Vulcan-Mach070-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + [guid]::NewGuid().ToString('N').Substring(0,6))
        Write-Host "Vulcan Rev 001 | Mach 0.70 | standalone WHISPER"
        Write-Host "Results: $run"
        & $Python $driver $run --baseline $baseline --executable $Solver
    }
    if ($LASTEXITCODE -ne 0) { throw "WHISPER returned exit $LASTEXITCODE. Retained results: $run" }
} finally {
    $env:PYTHONDONTWRITEBYTECODE = $oldBytecode
}
