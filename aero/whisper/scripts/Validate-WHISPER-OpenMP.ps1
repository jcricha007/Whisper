param(
    [Parameter(Mandatory=$true)][string]$PythonExe,
    [Parameter(Mandatory=$true)][string]$Su2Exe,
    [string]$OutputDirectory = (Join-Path $env:LOCALAPPDATA ('WHISPER\checks\openmp-' + [guid]::NewGuid().ToString('N')))
)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) { throw 'PythonExe must name the WHISPER Python executable.' }
if (-not (Test-Path -LiteralPath $Su2Exe -PathType Leaf)) { throw 'Su2Exe must name an OpenMP-enabled SU2 8.5.0 SU2_CFD.exe.' }
& $PythonExe (Join-Path $PSScriptRoot 'validate_openmp.py') --su2 $Su2Exe --output $OutputDirectory --threads 1 2 4 8
if ($LASTEXITCODE -ne 0) { throw "OpenMP validation failed; retained evidence: $OutputDirectory" }
Write-Host "OpenMP smoke checks passed. Results: $(Join-Path $OutputDirectory 'summary.json')"
