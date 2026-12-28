# PowerShell 5.1 launcher for a reviewed commit and fresh native WSL results.
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[0-9a-f]{40}$')]
    [string]$ExpectedCommit,
    [string]$Checkout = (Join-Path $env:TEMP 'whisper-salome-5d9bc5c2f5964713ab19061adb9a0fb4'),
    [string]$Distribution = 'Ubuntu-24.04',
    [string]$LogDirectory = (Join-Path $env:TEMP 'whisper-salome-launcher-logs')
)

$ErrorActionPreference = 'Stop'
if (!(Test-Path -LiteralPath $Checkout -PathType Container)) {
    throw "Checkout missing: $Checkout"
}

git -C $Checkout fetch --depth 1 origin $ExpectedCommit
if ($LASTEXITCODE -ne 0) { throw 'Git fetch failed.' }

git -C $Checkout checkout --detach $ExpectedCommit
if ($LASTEXITCODE -ne 0) {
    throw 'Checkout stopped; preserve any local changes.'
}

$ActualHead = (git -C $Checkout rev-parse HEAD | Out-String).Trim()
if ($LASTEXITCODE -ne 0 -or $ActualHead -ne $ExpectedCommit) {
    throw 'Checkout does not match the reviewed commit.'
}

$LinuxCheckout = (wsl.exe -d $Distribution --exec wslpath -a -u $Checkout | Out-String).Trim()
if ($LASTEXITCODE -ne 0 -or !$LinuxCheckout) { throw 'WSL path conversion failed.' }

[void](New-Item -ItemType Directory -Path $LogDirectory -Force)
$ConsoleLog = Join-Path $LogDirectory ("salome-vulcan-{0}.log" -f [guid]::NewGuid().ToString('N'))
Write-Host "Saving native console output: $ConsoleLog"
wsl.exe -d $Distribution --exec bash "$LinuxCheckout/aero/whisper/scripts/validate-salome-native.sh" --case vulcan |
    Tee-Object -FilePath $ConsoleLog
$NativeExitCode = $LASTEXITCODE
Write-Host "Console log: $ConsoleLog"
if ($NativeExitCode -ne 0) {
    throw "Vulcan validation stopped (exit $NativeExitCode). Keep $ConsoleLog and the WSL Results path."
}
