[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$ExpectedHead,
    [Parameter(Mandatory = $true)][string]$PythonExe,
    [string]$RepositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path,
    [string]$Distribution = 'Ubuntu-24.04',
    [string]$OpenFoamRoot = '/usr/lib/openfoam/openfoam2606'
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version 2
$script:ValidatedRoot = $null

function Quote-ProcessArgument([string]$Value) {
    if ($Value -notmatch '[\s"]') { return $Value }
    return '"' + ($Value -replace '(\\*)"', '$1$1\"' -replace '(\\+)$', '$1$1') + '"'
}

function Invoke-CapturedProcess {
    param(
        [string]$FilePath,
        [string[]]$ArgumentList,
        [string]$Name,
        [hashtable]$Environment = @{},
        [int]$TimeoutSeconds = 900
    )
    $stdout = Join-Path $script:LogRoot ($Name + '.stdout.log')
    $stderr = Join-Path $script:LogRoot ($Name + '.stderr.log')
    $info = New-Object System.Diagnostics.ProcessStartInfo
    $info.FileName = $FilePath
    $info.Arguments = (($ArgumentList | ForEach-Object { Quote-ProcessArgument $_ }) -join ' ')
    if (-not $script:ValidatedRoot) { throw 'Validated process root is not initialized.' }
    $info.WorkingDirectory = $script:ValidatedRoot
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    foreach ($key in $Environment.Keys) { $info.EnvironmentVariables[$key] = [string]$Environment[$key] }
    $process = New-Object System.Diagnostics.Process
    $process.StartInfo = $info
    if (-not $process.Start()) { throw "Could not start $FilePath" }
    $outTask = $process.StandardOutput.ReadToEndAsync()
    $errTask = $process.StandardError.ReadToEndAsync()
    if (-not $process.WaitForExit($TimeoutSeconds * 1000)) {
        try { $process.Kill() } finally { $process.WaitForExit() }
        throw "$Name exceeded its $TimeoutSeconds second bound; partial logs are $stdout and $stderr"
    }
    $outTask.GetAwaiter().GetResult() | Set-Content -LiteralPath $stdout -Encoding UTF8
    $errTask.GetAwaiter().GetResult() | Set-Content -LiteralPath $stderr -Encoding UTF8
    return [pscustomobject]@{ ExitCode = $process.ExitCode; Stdout = $stdout; Stderr = $stderr }
}

$resolvedRoot = (Resolve-Path -LiteralPath $RepositoryRoot).Path
$resolvedPython = (Resolve-Path -LiteralPath $PythonExe).Path
$script:ValidatedRoot = $resolvedRoot
$stamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')
$script:LogRoot = Join-Path ([IO.Path]::GetTempPath()) ("whisper-openfoam-evidence-$stamp-$PID")
New-Item -ItemType Directory -Path $script:LogRoot | Out-Null

$head = (& git -C $resolvedRoot rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0 -or $head -ne $ExpectedHead) { throw "Source pin mismatch: expected $ExpectedHead, found $head" }
$scopeStatus = & git -C $resolvedRoot status --porcelain -- aero/whisper
if ($LASTEXITCODE -ne 0 -or $scopeStatus) { throw 'aero/whisper must be clean before validation.' }

$identity = Invoke-CapturedProcess $resolvedPython @('-c', 'import json,sys;print(json.dumps({"executable":sys.executable,"version":sys.version}))') 'python-identity'
if ($identity.ExitCode -ne 0) { throw "Python identity failed; see $($identity.Stderr)" }
$actualPython = ((Get-Content -LiteralPath $identity.Stdout -Raw | ConvertFrom-Json).executable | Resolve-Path).Path
if ($actualPython -ne $resolvedPython) { throw "Python executable mismatch: $actualPython" }

$fast = Invoke-CapturedProcess $resolvedPython @('-c', 'raise SystemExit(0)') 'process-zero'
$nonzero = Invoke-CapturedProcess $resolvedPython @('-c', 'raise SystemExit(7)') 'process-seven'
if ($fast.ExitCode -ne 0 -or $nonzero.ExitCode -ne 7) { throw 'Process exit-code handling regression.' }

$source = Join-Path $resolvedRoot 'aero\whisper\src'
$environment = @{ PYTHONPATH = $source; TEMP = $script:LogRoot; TMP = $script:LogRoot }
$sourceIdentity = Invoke-CapturedProcess $resolvedPython @('-c',
    'import json,os,whisper;print(json.dumps({"cwd":os.getcwd(),"module":whisper.__file__}))') 'source-identity' $environment
if ($sourceIdentity.ExitCode -ne 0) { throw "Source identity failed; see $($sourceIdentity.Stderr)" }
$sourceReport = Get-Content -LiteralPath $sourceIdentity.Stdout -Raw | ConvertFrom-Json
$actualWorkingDirectory = (Resolve-Path -LiteralPath $sourceReport.cwd).Path
$actualModule = (Resolve-Path -LiteralPath $sourceReport.module).Path
if ($actualWorkingDirectory -ne $resolvedRoot -or -not $actualModule.StartsWith($source, [StringComparison]::OrdinalIgnoreCase)) {
    throw "Child process escaped pinned worktree: cwd=$actualWorkingDirectory module=$actualModule"
}
$pytestTemp = Join-Path $script:LogRoot 'pytest-base'
$tests = Invoke-CapturedProcess $resolvedPython @('-m','pytest',
    'aero\whisper\tests\qualification\test_openfoam_walls.py',
    'aero\whisper\tests\test_slipstream_integration.py','--basetemp',$pytestTemp,'-q') 'focused-pytest' $environment
if ($tests.ExitCode -ne 0) { throw "Focused tests failed; see $($tests.Stdout) and $($tests.Stderr)" }

$probeCode = @'
import json,sys
from whisper.slipstream.models import FoamRuntime
from whisper.slipstream.runtime import probe
runtime=FoamRuntime(mode='wsl',distribution=sys.argv[1],root=sys.argv[2],version='2606')
report=probe(runtime)
print(json.dumps({'format':report['format'],'runtime':report['runtime'],'identities':len(report['identities'])},sort_keys=True))
'@
$probe = Invoke-CapturedProcess $resolvedPython @('-c',$probeCode,$Distribution,$OpenFoamRoot) 'openfoam-runtime-probe' $environment
if ($probe.ExitCode -ne 0) { throw "OpenFOAM runtime probe failed; see $($probe.Stdout) and $($probe.Stderr)" }
$probeReport = Get-Content -LiteralPath $probe.Stdout -Raw | ConvertFrom-Json
if ($probeReport.format -ne 'whisper-openfoam-runtime' -or $probeReport.identities -lt 20) { throw 'Incomplete OpenFOAM runtime identity capture.' }

[pscustomobject]@{
    status = 'passed'
    source_sha = $head
    python = $resolvedPython
    openfoam = $probeReport.runtime
    runtime_identities = $probeReport.identities
    logs = $script:LogRoot
} | ConvertTo-Json -Depth 5
