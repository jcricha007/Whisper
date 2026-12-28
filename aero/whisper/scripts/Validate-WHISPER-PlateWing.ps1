[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][ValidatePattern('^[0-9a-fA-F]{40}$')][string]$ExpectedHead,
    [Parameter(Mandatory=$true)][string]$PythonExe,
    [string]$Su2Executable='',
    [string]$Sources='',
    [string]$ExistingPlate='',
    [string]$ExistingWing='',
    [string]$CompareWing='',
    [ValidateSet('mesh','solve')][string]$WingMode='solve',
    [ValidateSet('medial_axis','displacement_laplacian')][string]$WingShrinker='medial_axis',
    [ValidateRange(4,6)][int]$WingSurfaceLevel=4,
    [string]$Distribution='Ubuntu-24.04',
    [string]$OpenFoamRoot='/usr/lib/openfoam/openfoam2606',
    [ValidateRange(40,10000)][int]$WingIterations=1000,
    [switch]$RunPlate,
    [switch]$RunWing,
    [switch]$RunWingMeshStudy,
    [switch]$Open
)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$false
$Root=(Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$Python=(Resolve-Path -LiteralPath $PythonExe).Path
$Actual=(& git -C $Root rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0 -or $Actual -ne $ExpectedHead) { throw "Checkout differs from the reviewed commit. Expected: $ExpectedHead; actual: $Actual. Use an isolated worktree at the reviewed commit." }
$Dirty=& git -C $Root status --porcelain -- 'aero/whisper'
if ($LASTEXITCODE -ne 0 -or $Dirty) { throw 'Validation requires a clean WHISPER checkout.' }
if ($RunPlate -and $ExistingPlate) { throw 'Choose a new plate campaign or an existing one.' }
if ($RunWing -and $ExistingWing) { throw 'Choose a new wing campaign or an existing one.' }
if ($RunWingMeshStudy) {
    if ($RunWing -or $ExistingWing -or $CompareWing) { throw 'RunWingMeshStudy acquires its own baseline and candidate; omit RunWing, ExistingWing and CompareWing.' }
    $RunWing=$true
    $WingMode='mesh'
}
if ($CompareWing -and -not ($RunWing -or $ExistingWing)) { throw 'CompareWing requires a new or existing candidate wing campaign.' }
if ($RunPlate) {
    if (-not $Su2Executable) { throw 'Supply Su2Executable for the eight-case native plate campaign.' }
    $Solver=(Resolve-Path -LiteralPath $Su2Executable).Path
}
$Package=Join-Path $Root 'aero\whisper'
$Folder=Join-Path $env:LOCALAPPDATA ('WHISPER\checks\plate-wing-'+[guid]::NewGuid().ToString('N').Substring(0,8))
New-Item -ItemType Directory -Path $Folder | Out-Null
function Assert-DesktopChecksRan([string]$ReportPath) {
    [xml]$Document=Get-Content -Raw -LiteralPath $ReportPath
    $Unavailable=@(foreach ($Case in $Document.SelectNodes('//testcase[skipped]')) {
        $Skip=$Case.SelectSingleNode('skipped')
        $Reason=$Skip.GetAttribute('message') + ' ' + $Skip.InnerText
        if ($Reason -match '(Desktop|Tk|Tkinter) display|init\.tcl|tk\.tcl') {
            "$($Case.classname)::$($Case.name)"
        }
    })
    if ($Unavailable.Count -gt 0) {
        throw ('Desktop acceptance is incomplete because Tk checks were skipped: ' + ($Unavailable -join ', ') + ". Retain $ReportPath and tk-preflight.json.")
    }
}
$Saved=@{}
$Names=@('PYTHONPATH','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','WHISPER_PLATE_SU2','WHISPER_PLATE_REPLAY','WHISPER_PLATE_LONGER','WHISPER_PLATE_SOURCES','WHISPER_PLATE_VIEWER','WHISPER_PLATE_QUALIFICATION','WHISPER_WING_REPLAY','WHISPER_WING_FLOW_REPLAY')
foreach ($Name in $Names) { $Saved[$Name]=[Environment]::GetEnvironmentVariable($Name,'Process') }
Push-Location $Package
try {
    foreach ($Name in $Names) { [Environment]::SetEnvironmentVariable($Name,'','Process') }
    $env:PYTHONPATH=Join-Path $Package 'src'
    $env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'
    & $Python -m pip install "$Package[test,cfd,qualification,viewer]" | Out-File -Encoding utf8 (Join-Path $Folder 'install.log')
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed; retain install.log.' }
    & $Python -c 'import pathlib,sys,whisper; assert pathlib.Path(whisper.__file__).resolve()==pathlib.Path(sys.argv[1]).resolve()' (Join-Path $Package 'src\whisper\__init__.py')
    if ($LASTEXITCODE -ne 0) { throw 'Source import does not match the reviewed checkout.' }
    # Probe outside pytest, without replacing native standard-stream handles.
    # Save the script as well as its result so an installed-runtime failure is reviewable.
    $TkProbe=@'
import gc, json, os, sys, traceback
from pathlib import Path
report = dict(python=sys.executable, version=sys.version, base_prefix=sys.base_prefix,
              environment={name: os.environ.get(name) for name in ('TCL_LIBRARY', 'TK_LIBRARY')},
              requested_cycles=20, completed_cycles=0, passed=False)
try:
    import tkinter as tk
    report['tkinter'] = tk.__file__
    for _ in range(report['requested_cycles']):
        root = tk.Tk()
        try:
            root.withdraw()
            root.update_idletasks()
            root.update()
            report.update(tcl_version=str(root.tk.call('info', 'patchlevel')),
                          tk_version=str(root.tk.call('package', 'provide', 'Tk')),
                          tcl_library=str(root.tk.call('info', 'library')),
                          tk_library=str(root.tk.call('set', 'tk_library')))
        finally:
            root.destroy()
        del root
        gc.collect()
        report['completed_cycles'] += 1
    report['passed'] = True
except Exception:
    report['error'] = traceback.format_exc()
finally:
    Path(sys.argv[1]).write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
if not report['passed']:
    print(report['error'], file=sys.stderr)
    raise SystemExit(1)
print('Tk startup preflight: 20/20 windows opened and closed.')
'@
    $TkProbePath=Join-Path $Folder 'tk-preflight.py'
    $TkProbe | Set-Content -LiteralPath $TkProbePath -Encoding utf8
    & $Python $TkProbePath (Join-Path $Folder 'tk-preflight.json')
    if ($LASTEXITCODE -ne 0) { throw 'Tk startup failed before pytest. Retain tk-preflight.json; the traceback identifies the installed-runtime problem.' }
    # Python-only capture leaves Tcl's native standard-stream handles intact.
    # Keep the repeated-root/worker checks and all original assertions enabled.
    & $Python -m pytest -o addopts= '--capture=sys' -q -rs tests/qualification tests/test_cli.py tests/test_supersonic.py tests/test_airframe_home.py --junitxml (Join-Path $Folder 'regression.xml')
    if ($LASTEXITCODE -ne 0) { throw 'Local regression checks failed.' }
    Assert-DesktopChecksRan (Join-Path $Folder 'regression.xml')
    if ($RunPlate) {
        $ExistingPlate=Join-Path $Folder 'plate'
        $Arguments=@('-m','whisper.cli','qualification','qualify-plate','--output',$ExistingPlate,'--executable',$Solver)
        if ($Sources) { $Arguments+=@('--sources',(Resolve-Path -LiteralPath $Sources).Path) }
        & $Python @Arguments | Out-File -Encoding utf8 (Join-Path $Folder 'plate-acquisition.json')
        if ($LASTEXITCODE -ne 0) { throw 'Plate acquisition failed; native logs are retained.' }
    }
    if ($ExistingPlate) {
        $ExistingPlate=(Resolve-Path -LiteralPath $ExistingPlate).Path
        & $Python -m whisper.cli qualification inspect-plate-qualification $ExistingPlate | Out-File -Encoding utf8 (Join-Path $Folder 'plate-replay.json')
        if ($LASTEXITCODE -ne 0) { throw 'Plate evidence replay failed.' }
        $Plate=Get-Content -Raw (Join-Path $Folder 'plate-replay.json') | ConvertFrom-Json
        Write-Host "Plate numerical verification: $($Plate.numerical_verification)"
        $Plate.gates | Format-List
        $env:WHISPER_PLATE_QUALIFICATION=$ExistingPlate
        $env:WHISPER_PLATE_REPLAY=Join-Path $ExistingPlate 'baseline'
        $env:WHISPER_PLATE_LONGER=Join-Path $ExistingPlate 'longer'
    }
    if ($RunWing) {
        $LinuxSource=(& wsl.exe -d $Distribution --exec wslpath -a -u $Package).Trim()
        if ($LASTEXITCODE -ne 0) { throw 'Ubuntu distribution unavailable. Check wsl --list --verbose.' }
        $LinuxScript=$LinuxSource+'/scripts/Validate-WHISPER-PlateWingWSL.sh'
        # Transport a fixed launcher through Python so Windows PowerShell 5.1
        # cannot strip the quotes needed around Linux paths containing spaces.
        $BootstrapCode=@'
import pathlib,subprocess,sys,tempfile
with tempfile.TemporaryDirectory(prefix="whisper-wsl-launch-") as folder:
    script=pathlib.Path(folder)/"validate.sh"
    script.write_bytes(pathlib.Path(sys.argv[1]).read_bytes().replace(b"\r\n",b"\n"))
    result=subprocess.run(["bash",str(script),*sys.argv[2:]],check=False)
    sys.exit(result.returncode)
'@
        $Encoded=[Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($BootstrapCode))
        $Cases=@(@{Destination=$Folder; Shrinker=$WingShrinker})
        if ($RunWingMeshStudy) {
            $Cases=@(
                @{Destination=(Join-Path $Folder 'baseline'); Shrinker='medial_axis'},
                @{Destination=(Join-Path $Folder 'candidate'); Shrinker='displacement_laplacian'}
            )
        }
        foreach ($Case in $Cases) {
            $Destination=$Case.Destination
            New-Item -ItemType Directory -Force -Path $Destination | Out-Null
            $LinuxFolder=(& wsl.exe -d $Distribution --exec wslpath -a -u $Destination).Trim()
            if ($LASTEXITCODE -ne 0) { throw 'Could not map the evidence folder into WSL.' }
            & wsl.exe -d $Distribution --exec python3 -c "import base64;exec(base64.b64decode('$Encoded'))" $LinuxScript $LinuxSource $LinuxFolder $OpenFoamRoot ([string]$WingIterations) $WingMode $Case.Shrinker ([string]$WingSurfaceLevel)
            if ($LASTEXITCODE -ne 0) { throw "WSL acquisition failed. Keep $Destination and the workspace named in its wsl-workspace.txt." }
            $ExistingWing=Join-Path $Destination 'wing'
        }
        if ($RunWingMeshStudy) { $CompareWing=Join-Path $Folder 'baseline\wing' }
    }
    if ($ExistingWing) {
        $ExistingWing=(Resolve-Path -LiteralPath $ExistingWing).Path
        & $Python -m whisper.cli qualification inspect-native-wing $ExistingWing | Out-File -Encoding utf8 (Join-Path $Folder 'wing-replay-windows.json')
        if ($LASTEXITCODE -ne 0) { throw 'Native wing evidence did not replay on Windows.' }
        $Wing=Get-Content -Raw (Join-Path $Folder 'wing-replay-windows.json') | ConvertFrom-Json
        Write-Host "Wing execution: $($Wing.execution); numerical qualification: $($Wing.numerical_qualification)"
        $Wing.gates | Format-List
        $env:WHISPER_WING_REPLAY=$ExistingWing
    }
    if ($CompareWing) {
        $Baseline=(Resolve-Path -LiteralPath $CompareWing).Path
        $Comparison=Join-Path $Folder 'mesh-comparison'
        & $Python -m whisper.cli qualification compare-wing-meshes $Baseline $ExistingWing --output $Comparison | Out-File -Encoding utf8 (Join-Path $Folder 'mesh-comparison.json')
        if ($LASTEXITCODE -ne 0) { throw 'Controlled wing mesh comparison failed.' }
        & $Python -m whisper.cli qualification inspect-wing-mesh-comparison $Comparison | Out-File -Encoding utf8 (Join-Path $Folder 'mesh-comparison-replay.json')
        if ($LASTEXITCODE -ne 0) { throw 'Wing mesh comparison did not replay.' }
        Write-Host "Mesh comparison (review every span bin): $Comparison"
    }
    & $Python -m pytest -o addopts= '--capture=sys' -q -rs tests/qualification/test_plate_wing_phase.py tests/qualification/test_plate_audit.py --junitxml (Join-Path $Folder 'native-replay.xml')
    if ($LASTEXITCODE -ne 0) { throw 'Native replay, corruption checks or desktop checks failed.' }
    Assert-DesktopChecksRan (Join-Path $Folder 'native-replay.xml')
    Write-Host 'Software/evidence checks passed. Review every scientific gate above; blocked does not mean qualified.'
    Write-Host "Plate folder: $ExistingPlate"
    Write-Host "Wing folder: $ExistingWing"
    if ($Open) { Start-Process -FilePath $Python -ArgumentList '-m','whisper' -WorkingDirectory $Package }
} finally {
    Pop-Location
    foreach ($Name in $Saved.Keys) { [Environment]::SetEnvironmentVariable($Name,$Saved[$Name],'Process') }
    Write-Host "Keep all evidence: $Folder"
}
