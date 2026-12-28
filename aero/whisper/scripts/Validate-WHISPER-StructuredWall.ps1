[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$ExpectedHead,
    [Parameter(Mandatory=$true)][string]$PythonExe,
    [string]$RepositoryRoot=(Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
)
$ErrorActionPreference='Stop'; Set-StrictMode -Version 2

function Quote([string]$Value) {
    if($Value -notmatch '[\s"]'){return $Value}
    return '"'+($Value -replace '(\\*)"','$1$1\"' -replace '(\\+)$','$1$1')+'"'
}
function Run([string]$Exe,[string[]]$ArgumentList,[string]$Name,[hashtable]$Env=@{},[int]$Seconds=900) {
    $out=Join-Path $script:Logs ($Name+'.stdout.log');$err=Join-Path $script:Logs ($Name+'.stderr.log')
    $i=New-Object Diagnostics.ProcessStartInfo
    $i.FileName=$Exe;$i.Arguments=(($ArgumentList|ForEach-Object{Quote $_}) -join ' ')
    $i.WorkingDirectory=$script:Root;$i.UseShellExecute=$false;$i.CreateNoWindow=$true
    $i.RedirectStandardOutput=$true;$i.RedirectStandardError=$true
    foreach($key in $Env.Keys){$i.EnvironmentVariables[$key]=[string]$Env[$key]}
    $p=New-Object Diagnostics.Process;$p.StartInfo=$i
    if(-not $p.Start()){throw "Could not start $Exe"}
    $ot=$p.StandardOutput.ReadToEndAsync();$et=$p.StandardError.ReadToEndAsync()
    if(-not $p.WaitForExit($Seconds*1000)){
        try{if(-not $p.HasExited){$p.Kill()}}finally{$p.WaitForExit();$ot.Result|Set-Content -LiteralPath $out;$et.Result|Set-Content -LiteralPath $err}
        throw "$Name timed out; logs: $out $err"
    }
    $ot.Result|Set-Content -LiteralPath $out;$et.Result|Set-Content -LiteralPath $err
    return [pscustomobject]@{ExitCode=$p.ExitCode;Stdout=$out;Stderr=$err}
}

$script:Root=(Resolve-Path -LiteralPath $RepositoryRoot).Path
$python=(Resolve-Path -LiteralPath $PythonExe).Path
$script:Logs=Join-Path (Join-Path $env:LOCALAPPDATA 'Temp') ('wws-'+[DateTime]::UtcNow.ToString('yyyyMMddHHmmssfff')+'-'+$PID)
New-Item -ItemType Directory -Path $script:Logs|Out-Null
$head=(& git -C $script:Root rev-parse HEAD).Trim()
if($LASTEXITCODE -ne 0 -or $head -ne $ExpectedHead){throw "Source pin mismatch: $head"}
if(& git -C $script:Root status --porcelain -- aero/whisper){throw 'aero/whisper must be clean.'}
$zero=Run $python @('-c','raise SystemExit(0)') 'zero';$seven=Run $python @('-c','raise SystemExit(7)') 'seven'
if($zero.ExitCode -ne 0 -or $seven.ExitCode -ne 7){throw "Exit-code regression: zero=$($zero.ExitCode) seven=$($seven.ExitCode)"}
$source=Join-Path $script:Root 'aero\whisper\src'
$envChild=@{PYTHONPATH=$source;TEMP=$script:Logs;TMP=$script:Logs}
$identity=Run $python @('-c','import json,os,whisper;print(json.dumps({"cwd":os.getcwd(),"module":whisper.__file__}))') 'identity' $envChild
$id=Get-Content -LiteralPath $identity.Stdout -Raw|ConvertFrom-Json
if((Resolve-Path $id.cwd).Path -ne $script:Root -or -not (Resolve-Path $id.module).Path.StartsWith($source,[StringComparison]::OrdinalIgnoreCase)){throw 'Child escaped pinned source.'}
$tests=Run $python @('-m','pytest','aero\whisper\tests\qualification\test_structured_wall.py','aero\whisper\tests\qualification\test_capture_and_walls.py','--basetemp',(Join-Path $script:Logs 'pt'),'-q') 'tests' $envChild
if($tests.ExitCode -ne 0){throw "Tests failed: $($tests.Stdout) $($tests.Stderr)"}
[pscustomobject]@{status='passed';source_sha=$head;logs=$script:Logs;child_temp=$script:Logs}|ConvertTo-Json
