[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$ExpectedHead,
    [Parameter(Mandatory = $true)][string]$PythonExe,
    [string]$RepositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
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
        try {
            if (-not $process.HasExited) { $process.Kill() }
        } finally {
            $process.WaitForExit()
            $outTask.GetAwaiter().GetResult() | Set-Content -LiteralPath $stdout -Encoding UTF8
            $errTask.GetAwaiter().GetResult() | Set-Content -LiteralPath $stderr -Encoding UTF8
        }
        throw "$Name exceeded its $TimeoutSeconds second bound; partial logs are $stdout and $stderr"
    }
    $outTask.GetAwaiter().GetResult() | Set-Content -LiteralPath $stdout -Encoding UTF8
    $errTask.GetAwaiter().GetResult() | Set-Content -LiteralPath $stderr -Encoding UTF8
    return [pscustomobject]@{ ExitCode = $process.ExitCode; Stdout = $stdout; Stderr = $stderr }
}

$callerTemp = $env:TEMP
$callerTmp = $env:TMP
$resolvedRoot = (Resolve-Path -LiteralPath $RepositoryRoot).Path
$resolvedPython = (Resolve-Path -LiteralPath $PythonExe).Path
$script:ValidatedRoot = $resolvedRoot
$shortParent = Join-Path $env:LOCALAPPDATA 'Temp'
if (-not (Test-Path -LiteralPath $shortParent -PathType Container)) { throw "Missing writable short temp parent: $shortParent" }
$stamp = [DateTime]::UtcNow.ToString('yyyyMMddHHmmssfff')
$script:LogRoot = Join-Path $shortParent ("wpf-$stamp-$PID")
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
$timeoutObserved = $false
try {
    Invoke-CapturedProcess $resolvedPython @('-c', 'import time;print("timeout-marker",flush=True);time.sleep(10)') 'process-timeout' @{} 1
} catch {
    if ($_.Exception.Message -notmatch 'exceeded its 1 second bound') { throw }
    $timeoutObserved = $true
}
$timeoutLog = Join-Path $script:LogRoot 'process-timeout.stdout.log'
if (-not $timeoutObserved -or -not (Test-Path -LiteralPath $timeoutLog) -or
        (Get-Content -LiteralPath $timeoutLog -Raw) -notmatch 'timeout-marker') {
    throw 'Timeout handling did not preserve partial process output.'
}

$source = Join-Path $resolvedRoot 'aero\whisper\src'
$environment = @{ PYTHONPATH = $source; TEMP = $script:LogRoot; TMP = $script:LogRoot }
$sourceIdentity = Invoke-CapturedProcess $resolvedPython @('-c',
    'import json,os,whisper;print(json.dumps({"cwd":os.getcwd(),"module":whisper.__file__,"temp":os.environ["TEMP"],"tmp":os.environ["TMP"]}))') 'source-identity' $environment
if ($sourceIdentity.ExitCode -ne 0) { throw "Source identity failed; see $($sourceIdentity.Stderr)" }
$sourceReport = Get-Content -LiteralPath $sourceIdentity.Stdout -Raw | ConvertFrom-Json
$actualWorkingDirectory = (Resolve-Path -LiteralPath $sourceReport.cwd).Path
$actualModule = (Resolve-Path -LiteralPath $sourceReport.module).Path
if ($actualWorkingDirectory -ne $resolvedRoot -or -not $actualModule.StartsWith($source, [StringComparison]::OrdinalIgnoreCase)) {
    throw "Child process escaped pinned worktree: cwd=$actualWorkingDirectory module=$actualModule"
}
if ($sourceReport.temp -ne $script:LogRoot -or $sourceReport.tmp -ne $script:LogRoot) {
    throw 'Child process did not receive the short scoped TEMP/TMP root.'
}

$pytestTemp = Join-Path $script:LogRoot 'pt'
$tests = Invoke-CapturedProcess $resolvedPython @('-m','pytest',
    'aero\whisper\tests\qualification\test_openfoam_walls.py',
    'aero\whisper\tests\test_slipstream_integration.py',
    'aero\whisper\tests\test_checkout_integrity.py::test_windows_checkout_preserves_entire_slipstream_snapshot',
    '--basetemp',$pytestTemp,'-q') 'physical-flux-pytest' $environment
if ($tests.ExitCode -ne 0) { throw "Physical-flux tests failed; see $($tests.Stdout) and $($tests.Stderr)" }

if ($env:TEMP -ne $callerTemp -or $env:TMP -ne $callerTmp) { throw 'Validator changed caller TEMP/TMP.' }
[pscustomobject]@{
    status = 'passed'
    source_sha = $head
    python = $resolvedPython
    child_temp = $script:LogRoot
    caller_environment_restored = $true
    logs = $script:LogRoot
} | ConvertTo-Json -Depth 5
