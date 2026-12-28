[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][ValidatePattern('^[0-9a-fA-F]{40}$')][string]$ExpectedHead,
    [Parameter(Mandatory=$true)][string]$PythonExe,
    [string]$Distribution = '',
    [string]$OpenFoamRoot = '/usr/lib/openfoam/openfoam2606',
    [ValidatePattern('^[456](,[456]){0,2}$')][string]$SurfaceLevels = '4',
    [ValidateRange(1,6)][int]$MaxCases = 1,
    [string]$LinuxStudy = '',
    [string]$RetryCase = '',
    [string]$ExistingSnapshot = '',
    [switch]$RunNative,
    [switch]$Open
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$Package = Join-Path $Root 'aero\whisper'
$Python = (Resolve-Path -LiteralPath $PythonExe).Path
if ($RunNative -and $ExistingSnapshot) { throw 'Choose native acquisition or an existing snapshot.' }
if (($LinuxStudy -or $RetryCase) -and -not $RunNative) { throw 'LinuxStudy and RetryCase require RunNative.' }
if ($RetryCase -and -not $LinuxStudy) { throw 'RetryCase requires an existing LinuxStudy.' }
if (@($SurfaceLevels.Split(',') | Select-Object -Unique).Count -ne $SurfaceLevels.Split(',').Count) {
    throw 'SurfaceLevels must be unique.'
}
$Folder = Join-Path $env:LOCALAPPDATA ('WHISPER\checks\wing-study-' + [guid]::NewGuid().ToString('N').Substring(0,8))
New-Item -ItemType Directory -Path $Folder | Out-Null
$PreviousPythonPath = $env:PYTHONPATH
try {
    # Shared source checks and qualification/CLI/supersonic regressions, including 029.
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
        & wsl.exe -d $Distribution --exec test -f ($OpenFoamRoot.TrimEnd('/') + '/etc/bashrc')
        if ($LASTEXITCODE -ne 0) { throw "OpenFOAM was not found at $OpenFoamRoot in $Distribution." }
        $LinuxSource = & wsl.exe -d $Distribution --exec wslpath -a -u $Package
        if ($LASTEXITCODE -ne 0) { throw 'Could not map the source checkout into WSL.' }
        $LinuxOutput = & wsl.exe -d $Distribution --exec wslpath -a -u $Folder
        if ($LASTEXITCODE -ne 0) { throw 'Could not map the evidence folder into WSL.' }
        $Bootstrap = @'
import pathlib,subprocess,sys,tempfile
with tempfile.TemporaryDirectory(prefix="whisper-wsl-launch-") as folder:
    script=pathlib.Path(folder)/"validate.sh"
    script.write_bytes(pathlib.Path(sys.argv[1]).read_bytes().replace(b"\r\n",b"\n"))
    sys.exit(subprocess.run(["bash",str(script),*sys.argv[2:]],check=False).returncode)
'@
        $Encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($Bootstrap))
        $StudyArgument = if ($LinuxStudy) { $LinuxStudy } else { '-' }
        $RetryArgument = if ($RetryCase) { $RetryCase } else { '-' }
        Write-Host "Running at most $MaxCases native mesh cases. Progress log: $Folder\native-progress.log"
        & wsl.exe -d $Distribution --exec python3 -c "import base64;exec(base64.b64decode('$Encoded'))" "$LinuxSource/scripts/Validate-WHISPER-WingStudyWSL.sh" $LinuxSource $LinuxOutput $OpenFoamRoot $SurfaceLevels ([string]$MaxCases) $StudyArgument $RetryArgument
        $NativeExit = $LASTEXITCODE
        if ($NativeExit -ne 0 -and $NativeExit -ne 3) { throw "WSL study failed with exit code $NativeExit. Keep the printed Linux runner and $Folder." }
        $ExistingSnapshot = Join-Path $Folder 'study-snapshot'
        Write-Host 'Working study for the next invocation (-LinuxStudy):'
        Get-Content -LiteralPath (Join-Path $Folder 'linux-study-path.txt')
    }
    if ($ExistingSnapshot) {
        $ExistingSnapshot = (Resolve-Path -LiteralPath $ExistingSnapshot).Path
        & $Python -m whisper.cli qualification inspect-wing-study $ExistingSnapshot | Out-File -Encoding utf8 (Join-Path $Folder 'replay-windows.json')
        if ($LASTEXITCODE -ne 0) { throw 'Study snapshot did not replay on Windows.' }
        $Report = Get-Content -Raw (Join-Path $Folder 'replay-windows.json') | ConvertFrom-Json
        $Report.cases | Select-Object -Property @('name','status','execution','mesh_screening','attempts') | Format-Table -AutoSize
        Write-Host "Snapshot and CSV tables: $ExistingSnapshot"
        Write-Host "Mesh screening: $($Report.mesh_screening). Numerical qualification: $($Report.numerical_qualification)."
    }
    if ($NativeExit -eq 3) { throw 'Acquisition was incomplete. The snapshot retains failure evidence; inspect advance.json and native-progress.log before an explicit retry.' }
    if ($Open) { Start-Process -FilePath $Python -ArgumentList '-m','whisper' -WorkingDirectory $Package | Out-Null }
} catch {
    $_ | Format-List * -Force | Out-String | Set-Content -Encoding UTF8 (Join-Path $Folder 'failure.txt')
    throw
} finally {
    $env:PYTHONPATH = $PreviousPythonPath
    Write-Host "Retain study diagnostics: $Folder"
}
