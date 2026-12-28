[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][ValidatePattern('^[0-9a-fA-F]{40}$')][string]$ExpectedHead,
    [Parameter(Mandatory=$true)][string]$PythonExe,
    [string]$Distribution = '',
    [string]$MeshCapture = '',
    [string]$LinuxMeshCapture = '',
    [ValidateRange(40,10000)][int]$Iterations = 1000,
    [ValidateRange(40,10000)][int]$LongerIterations = 2000,
    [ValidateRange(1,14400)][int]$StageTimeout = 3600,
    [string]$ExistingFlow = '',
    [string]$ExistingComparison = '',
    [switch]$Diagnostic,
    [switch]$RunNative,
    [switch]$Open
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$Package = Join-Path $Root 'aero\whisper'
$Python = (Resolve-Path -LiteralPath $PythonExe).Path
if ($LongerIterations -le $Iterations) { throw 'LongerIterations must exceed Iterations.' }
if ($MeshCapture -and $LinuxMeshCapture) { throw 'Choose MeshCapture or LinuxMeshCapture.' }
if ($RunNative -and -not ($MeshCapture -or $LinuxMeshCapture)) { throw 'RunNative requires an explicit saved mesh capture.' }
if (-not $RunNative -and ($MeshCapture -or $LinuxMeshCapture -or $Diagnostic)) { throw 'Mesh capture and Diagnostic options require RunNative.' }
if ($RunNative -and ($ExistingFlow -or $ExistingComparison)) { throw 'Choose native acquisition or existing evidence replay.' }
$Folder = Join-Path $env:LOCALAPPDATA ('WHISPER\checks\wing-flow-' + [guid]::NewGuid().ToString('N').Substring(0,8))
New-Item -ItemType Directory -Path $Folder | Out-Null
$PreviousPythonPath = $env:PYTHONPATH
$PreviousVulcanStep = $env:WHISPER_VULCAN_STEP
try {
    if ($Open) {
        $env:WHISPER_VULCAN_STEP = & (Join-Path $PSScriptRoot 'Get-WHISPER-Vulcan.ps1') -ExpectedHead $ExpectedHead
        @{ path=$env:WHISPER_VULCAN_STEP; bytes=(Get-Item -LiteralPath $env:WHISPER_VULCAN_STEP).Length;
            sha256=(Get-FileHash -LiteralPath $env:WHISPER_VULCAN_STEP -Algorithm SHA256).Hash.ToLowerInvariant() } |
            ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $Folder 'vulcan-step.json')
    }
    & (Join-Path $PSScriptRoot 'Test-WHISPER-WingMesh.ps1') -ExpectedHead $ExpectedHead -PythonExe $Python -SoftwareOnly
    $env:PYTHONPATH = Join-Path $Package 'src'
    $NativeExit = 0
    if ($RunNative) {
        Get-Command wsl.exe -ErrorAction Stop | Out-Null
        if (-not $Distribution) {
            $Distros = @(& wsl.exe --list --quiet)
            if ($LASTEXITCODE -ne 0) { throw 'Could not list WSL distributions.' }
            $Distros = @($Distros | ForEach-Object { ($_ -replace "`0", '').Trim() } | Where-Object { $_ -like 'Ubuntu*' })
            if ($Distros.Count -ne 1) { throw "Supply -Distribution explicitly; detected: $($Distros -join ', ')" }
            $Distribution = $Distros[0]
        }
        if ($MeshCapture) {
            $MeshCapture = (Resolve-Path -LiteralPath $MeshCapture).Path
            $LinuxMeshCapture = & wsl.exe -d $Distribution --exec wslpath -a -u $MeshCapture
            if ($LASTEXITCODE -ne 0) { throw 'Could not map the saved mesh into WSL.' }
        }
        $LinuxSource = & wsl.exe -d $Distribution --exec wslpath -a -u $Package
        if ($LASTEXITCODE -ne 0) { throw 'Could not map the reviewed source into WSL.' }
        $LinuxOutput = & wsl.exe -d $Distribution --exec wslpath -a -u $Folder
        if ($LASTEXITCODE -ne 0) { throw 'Could not map the evidence folder into WSL.' }
        $Bootstrap = @'
import pathlib,subprocess,sys,tempfile
with tempfile.TemporaryDirectory(prefix="whisper-flow-launch-") as folder:
    script=pathlib.Path(folder)/"validate.sh"
    script.write_bytes(pathlib.Path(sys.argv[1]).read_bytes().replace(b"\r\n",b"\n"))
    sys.exit(subprocess.run(["bash",str(script),*sys.argv[2:]],check=False).returncode)
'@
        $Encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($Bootstrap))
        $Mode = if ($Diagnostic) { 'diagnostic' } else { 'screened' }
        Write-Host "Running two fresh flow budgets on the exact saved mesh. Diagnostics: $Folder"
        & wsl.exe -d $Distribution --exec python3 -c "import base64;exec(base64.b64decode('$Encoded'))" "$LinuxSource/scripts/Validate-WHISPER-WingFlowWSL.sh" $LinuxSource $LinuxOutput $LinuxMeshCapture ([string]$Iterations) ([string]$LongerIterations) ([string]$StageTimeout) $Mode
        $NativeExit = $LASTEXITCODE
        if ($NativeExit -ne 0 -and $NativeExit -ne 3) { throw "WSL flow acquisition failed with exit code $NativeExit. Keep the Linux runner and Windows diagnostics." }
        foreach ($Name in @('baseline','longer')) {
            $Capture = Join-Path $Folder $Name
            if (Test-Path -LiteralPath (Join-Path $Capture 'receipt.json')) {
                & $Python -m whisper.cli qualification inspect-wing-flow $Capture | Out-File -Encoding utf8 (Join-Path $Folder ("replay-windows-$Name.json"))
                if ($LASTEXITCODE -ne 0) { throw "Windows replay failed for $Name." }
            }
        }
        if (Test-Path -LiteralPath (Join-Path $Folder 'comparison\receipt.json')) {
            $ExistingComparison = Join-Path $Folder 'comparison'
        }
    }
    if ($ExistingFlow) {
        & $Python -m whisper.cli qualification inspect-wing-flow $ExistingFlow | Out-File -Encoding utf8 (Join-Path $Folder 'replay-flow.json')
        if ($LASTEXITCODE -ne 0) { throw 'Saved-mesh flow failed offline replay.' }
    }
    if ($ExistingComparison) {
        & $Python -m whisper.cli qualification inspect-wing-flow-comparison $ExistingComparison | Out-File -Encoding utf8 (Join-Path $Folder 'replay-comparison.json')
        if ($LASTEXITCODE -ne 0) { throw 'Iteration comparison failed offline replay.' }
        $Report = Get-Content -Raw (Join-Path $Folder 'replay-comparison.json') | ConvertFrom-Json
        $Report.coefficients | Format-Table -AutoSize
        Write-Host "Iteration sensitivity: $($Report.iteration_sensitivity). Numerical qualification: $($Report.numerical_qualification)."
        Write-Host "Comparison and coefficients.csv: $ExistingComparison"
    }
    if ($NativeExit -eq 3) { throw 'A native solve was incomplete. Failure evidence is retained; do not interpret execution as qualification.' }
    if ($Open) { Start-Process -FilePath $Python -ArgumentList '-m','whisper' -WorkingDirectory $Package | Out-Null }
} catch {
    $_ | Format-List * -Force | Out-String | Set-Content -Encoding UTF8 (Join-Path $Folder 'failure.txt')
    throw
} finally {
    $env:PYTHONPATH = $PreviousPythonPath
    $env:WHISPER_VULCAN_STEP = $PreviousVulcanStep
    Write-Host "Retain flow diagnostics: $Folder"
}
