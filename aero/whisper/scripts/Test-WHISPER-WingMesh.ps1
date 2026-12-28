[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][ValidatePattern('^[0-9a-fA-F]{40}$')][string]$ExpectedHead,
    [string]$PythonExe = '',
    [string]$Distribution = '',
    [string]$OpenFoamRoot = '/usr/lib/openfoam/openfoam2606',
    [ValidateRange(4,6)][int]$SurfaceLevel = 4,
    [switch]$SoftwareOnly,
    [switch]$Open
)
$ErrorActionPreference = 'Stop'
# Native exit codes are checked explicitly on both Windows PowerShell and PS7.
$PSNativeCommandUseErrorActionPreference = $false
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$Session = Join-Path $env:LOCALAPPDATA ('WHISPER\checks\wing-preflight-' + [guid]::NewGuid().ToString('N').Substring(0,8))
New-Item -ItemType Directory -Path $Session | Out-Null
$Logging = $false
try {
    Start-Transcript -Path (Join-Path $Session 'validation.log') | Out-Null
    $Logging = $true
    Get-Command git -ErrorAction Stop | Out-Null
    $Actual = & git -C $Root rev-parse HEAD
    if ($LASTEXITCODE -ne 0 -or "$Actual".Trim() -ne $ExpectedHead) {
        throw "Expected commit $ExpectedHead; actual: $Actual. Use the PR's isolated checkout."
    }
    $Dirty = & git -C $Root status --porcelain -- 'aero/whisper'
    if ($LASTEXITCODE -ne 0 -or $Dirty) { throw 'Validation requires a clean WHISPER checkout.' }
    if (-not $SoftwareOnly) {
        Get-Command wsl.exe -ErrorAction Stop | Out-Null
        if (-not $Distribution) {
            $Distros = @(& wsl.exe --list --quiet)
            if ($LASTEXITCODE -ne 0) { throw 'Could not list WSL distributions.' }
            $Distros = @($Distros | ForEach-Object { ($_ -replace "`0", '').Trim() } | Where-Object { $_ -like 'Ubuntu*' })
            if ($Distros.Count -ne 1) { throw "Specify -Distribution explicitly; detected Ubuntu distributions: $($Distros -join ', ')" }
            $Distribution = $Distros[0]
        }
        & wsl.exe -d $Distribution --exec test -f ($OpenFoamRoot.TrimEnd('/') + '/etc/bashrc')
        if ($LASTEXITCODE -ne 0) { throw "OpenFOAM not found in $Distribution at $OpenFoamRoot. Supply -OpenFoamRoot for your installation." }
        & wsl.exe -d $Distribution --exec python3 -c 'import venv,ensurepip'
        if ($LASTEXITCODE -ne 0) { throw 'Install Python 3 venv/ensurepip support in the selected WSL distribution.' }
    }
    if (-not $PythonExe) {
        Get-Command py.exe -ErrorAction Stop | Out-Null
        & py.exe -3.12 -m venv (Join-Path $Session 'venv')
        if ($LASTEXITCODE -ne 0) { throw 'Python 3.12 environment creation failed. Supply -PythonExe to use an existing environment.' }
        $PythonExe = Join-Path $Session 'venv\Scripts\python.exe'
    }
    $PythonExe = (Resolve-Path -LiteralPath $PythonExe).Path
    & $PythonExe -c 'import sys; print(sys.executable); print(sys.version); assert sys.version_info >= (3,12)'
    if ($LASTEXITCODE -ne 0) { throw 'WHISPER needs Python 3.12 or newer.' }
    Write-Host "Reviewed checkout: $Root"
    Write-Host "Validation log: $Session"
    $Arguments = @{ ExpectedHead=$ExpectedHead; PythonExe=$PythonExe; Open=[bool]$Open }
    if (-not $SoftwareOnly) {
        $Arguments.RunWingMeshStudy = $true
        $Arguments.Distribution = $Distribution
        $Arguments.OpenFoamRoot = $OpenFoamRoot
        $Arguments.WingSurfaceLevel = $SurfaceLevel
    }
    & (Join-Path $PSScriptRoot 'Validate-WHISPER-PlateWing.ps1') @Arguments
} catch {
    $_ | Format-List * -Force | Out-String | Set-Content -Encoding UTF8 (Join-Path $Session 'failure.txt')
    Write-Host "Validation stopped: $($_.Exception.Message)" -ForegroundColor Red
    throw
} finally {
    Write-Host "Retain diagnostics: $Session"
    if ($Logging) { Stop-Transcript | Out-Null }
}
