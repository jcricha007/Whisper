[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$ExpectedHead,
    [Parameter(Mandatory=$true)][string]$PythonExe,
    [string]$RepositoryRoot=(Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path,
    [string]$NativeSu2Executable='',
    [string]$MeshPath='',
    [string]$SupersonicSu2Executable='',
    [string]$SupersonicMeshPath='',
    [string]$VulcanStepPath='',
    [switch]$Open
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version 2
if ([bool]$NativeSu2Executable -ne [bool]$MeshPath) { throw 'Supply native SU2 and the pinned mesh together.' }
if ([bool]$SupersonicSu2Executable -ne [bool]$SupersonicMeshPath) { throw 'Supply supersonic SU2 and a metre 3D SU2 mesh together.' }
$Root=(Resolve-Path -LiteralPath $RepositoryRoot).Path
$Python=(Resolve-Path -LiteralPath $PythonExe).Path
$Head=(& git -C $Root rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0 -or $Head -ne $ExpectedHead) { throw 'Expected source commit does not match this checkout.' }
$Dirty=& git -C $Root status --porcelain -- aero/whisper
if ($LASTEXITCODE -ne 0 -or $Dirty) { throw 'WHISPER source must be clean before validation.' }
$Source=Join-Path $Root 'aero\whisper\src'
$LogRoot=Join-Path $env:LOCALAPPDATA ('Temp\wnd-'+[guid]::NewGuid().ToString('N').Substring(0,12))
New-Item -ItemType Directory $LogRoot | Out-Null
$Child=@{PYTHONPATH=$Source;TEMP=$LogRoot;TMP=$LogRoot;WHISPER_WEDGE_SU2_EXECUTABLE='';WHISPER_WEDGE_MESH='';WHISPER_SUPERSONIC_SU2='';WHISPER_SUPERSONIC_MESH='';WHISPER_VULCAN_STEP='';OMP_NUM_THREADS='2'}
if ($NativeSu2Executable) {
    $Child.WHISPER_WEDGE_SU2_EXECUTABLE=(Resolve-Path -LiteralPath $NativeSu2Executable).Path
    $Child.WHISPER_WEDGE_MESH=(Resolve-Path -LiteralPath $MeshPath).Path
}
if ($SupersonicSu2Executable) {
    $Child.WHISPER_SUPERSONIC_SU2=(Resolve-Path -LiteralPath $SupersonicSu2Executable).Path
    $Child.WHISPER_SUPERSONIC_MESH=(Resolve-Path -LiteralPath $SupersonicMeshPath).Path
}
if ($VulcanStepPath) { $Child.WHISPER_VULCAN_STEP=(Resolve-Path -LiteralPath $VulcanStepPath).Path }
function Quote-Argument([string]$Value) {
    if ($Value -ne '' -and $Value -notmatch '[\s"]') { return $Value }
    return '"'+($Value -replace '(\\*)"','$1$1\"' -replace '(\\+)$','$1$1')+'"'
}
function Invoke-Check([string[]]$Arguments,[string]$Name) {
    $Info=New-Object Diagnostics.ProcessStartInfo
    $Info.FileName=$Python
    $Info.Arguments=(($Arguments | ForEach-Object { Quote-Argument $_ }) -join ' ')
    $Info.WorkingDirectory=$Root
    $Info.UseShellExecute=$false
    $Info.CreateNoWindow=$true
    $Info.RedirectStandardOutput=$true
    $Info.RedirectStandardError=$true
    foreach ($Key in $Child.Keys) { $Info.EnvironmentVariables[$Key]=[string]$Child[$Key] }
    $Process=New-Object Diagnostics.Process
    $Process.StartInfo=$Info
    try {
        if (-not $Process.Start()) { throw "Could not start $Name" }
        $Out=$Process.StandardOutput.ReadToEndAsync()
        $Err=$Process.StandardError.ReadToEndAsync()
        $Process.WaitForExit()
        $Stdout=$Out.Result; $Stderr=$Err.Result; $Code=$Process.ExitCode
        $Stdout | Set-Content -LiteralPath (Join-Path $LogRoot ($Name+'.out.log'))
        $Stderr | Set-Content -LiteralPath (Join-Path $LogRoot ($Name+'.err.log'))
        [pscustomobject]@{ExitCode=$Code;Stdout=$Stdout;Stderr=$Stderr}
    } finally { $Process.Dispose() }
}
try {
    $Zero=Invoke-Check @('-c','raise SystemExit(0)') 'zero'
    $Five=Invoke-Check @('-c','raise SystemExit(5)') 'five'
    if ($Zero.ExitCode -ne 0 -or $Five.ExitCode -ne 5) { throw 'Process exit-code regression failed.' }
    $Identity=Invoke-Check @('-c','import json,os,sys,whisper;print(json.dumps({"cwd":os.getcwd(),"module":whisper.__file__,"python":sys.executable}))') 'identity'
    if ($Identity.ExitCode -ne 0) { throw 'Source import failed.' }
    $Actual=$Identity.Stdout | ConvertFrom-Json
    if ((Resolve-Path -LiteralPath $Actual.cwd).Path -ne $Root -or
        (Resolve-Path -LiteralPath $Actual.module).Path -ne (Join-Path $Source 'whisper\__init__.py') -or
        (Resolve-Path -LiteralPath $Actual.python).Path -ne $Python) { throw 'Source/Python identity mismatch.' }
    $Tests=Invoke-Check @('-m','pytest','-o','addopts=','-q','-rs',
        'aero/whisper/tests/test_wedge.py','aero/whisper/tests/test_wedge_workspace.py',
        'aero/whisper/tests/test_supersonic.py','aero/whisper/tests/test_execution_campaign.py',
        'aero/whisper/tests/test_vulcan_mesh.py',
        'aero/whisper/tests/qualification/test_desktop.py','aero/whisper/tests/qualification/test_desktop_session.py',
        'aero/whisper/tests/qualification/test_workspace.py',
        '--basetemp',(Join-Path $LogRoot 'pt'),'--junitxml',(Join-Path $LogRoot 'tests.xml')) 'tests'
    Write-Host $Tests.Stdout
    if ($Tests.Stderr) { Write-Host $Tests.Stderr }
    if ($Tests.ExitCode -ne 0) { throw "Tests failed with exit $($Tests.ExitCode)." }
    $Receipt=[pscustomobject]@{status='passed';head=$Head;python=$Python;logs=$LogRoot;
        native_requested=[bool]$NativeSu2Executable;supersonic_native_requested=[bool]$SupersonicSu2Executable;vulcan_step_requested=[bool]$VulcanStepPath;vulcan_mesh_requested=[bool]$VulcanStepPath;physical_validation='not_assessed'}
    $Receipt | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $LogRoot 'validation.json')
    $Receipt | ConvertTo-Json
    if ($Open) {
        # The application starts from the same checked source, without changing caller environment.
        $Info=New-Object Diagnostics.ProcessStartInfo
        $Info.FileName=$Python; $Info.Arguments='-m whisper'; $Info.WorkingDirectory=$Root
        $Info.UseShellExecute=$false
        $Info.EnvironmentVariables['PYTHONPATH']=$Source
        $Info.EnvironmentVariables['OMP_NUM_THREADS']='2'
        $App=[Diagnostics.Process]::Start($Info)
        $App.Dispose()
    }
} finally { Write-Host "Keep all logs: $LogRoot" }
