[CmdletBinding()]
param(
    [switch]$SetupSlipstream,
    [string]$Distribution = 'Ubuntu-24.04'
)
& {
    $ErrorActionPreference = 'Stop'
    $whisperRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
    Set-Location $whisperRoot
    if (-not (Test-Path '.\.venv\Scripts\python.exe')) {
        py -3.12 -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw 'Python 3.12 virtual environment creation failed.' }
    }
    $python = (Resolve-Path '.\.venv\Scripts\python.exe').Path
    & $python -m pip install -e '.[test,cfd,tier1-neuralfoil,slipstream,slipstream-view,qualification]'
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
    $env:WHISPER_NATIVE_NEURALFOIL = '1'
    & $python -m whisper.cli --version
    if ($LASTEXITCODE -ne 0) { throw 'Version check failed.' }
    & $python -m whisper.cli slipstream verify-component
    if ($LASTEXITCODE -ne 0) { throw 'Pinned Slipstream component check failed.' }
    & $python -m pytest -ra
    if ($LASTEXITCODE -ne 0) { throw 'Checks failed. Copy the failure output here.' }
    $configPath = Join-Path $whisperRoot 'slipstream.local.json'
    if ($SetupSlipstream) {
        if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) {
            throw 'Install WSL first: wsl --install -d Ubuntu-24.04. Restart if Windows requests it, complete Ubuntu account setup, then rerun this command.'
        }
        $linuxHome = & wsl.exe --distribution $Distribution --exec printenv HOME
        if ($LASTEXITCODE -ne 0) { throw "WSL distribution unavailable. Run: wsl --install -d $Distribution. Complete Ubuntu account setup, then rerun this script." }
        $linuxHome = ($linuxHome -join '').Trim()
        if (-not $linuxHome.StartsWith('/')) { throw 'Could not resolve the Linux home directory.' }
        $linuxSource = & wsl.exe --distribution $Distribution --exec wslpath -a -u $whisperRoot
        if ($LASTEXITCODE -ne 0) { throw 'Windows-to-WSL source path mapping failed.' }
        $linuxSource = ($linuxSource -join '').Trim()
        $workspace = "$linuxHome/whisper-slipstream"
        & wsl.exe --distribution $Distribution --exec bash "$linuxSource/scripts/setup-slipstream-wsl.sh" $linuxSource $workspace
        if ($LASTEXITCODE -ne 0) { throw 'WSL engine setup failed. Inspect the output above.' }
        $config = @{
            schema_version = '1.0'
            runtime = @{ mode = 'wsl'; root = '/usr/lib/openfoam/openfoam2606'; version = '2606'; distribution = $Distribution }
            workspace = $workspace
            python = "$workspace/.venv/bin/python"
            port = 8765
            cores = 6
            run_timeout_seconds = 14400
        }
        $config | ConvertTo-Json -Depth 4 | Set-Content -Encoding UTF8 $configPath
        & $python -m whisper.cli slipstream doctor $configPath
        if ($LASTEXITCODE -ne 0) { throw 'OpenFOAM environment checks failed.' }
    }
    if (Test-Path $configPath) { $env:WHISPER_SLIPSTREAM_CONFIG = $configPath }
    & $python -m whisper
    if ($LASTEXITCODE -ne 0) { throw 'Whisper failed to launch.' }
}

