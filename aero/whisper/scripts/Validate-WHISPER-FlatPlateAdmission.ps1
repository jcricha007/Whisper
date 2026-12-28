[CmdletBinding()]
param([Parameter(Mandatory=$true)][string]$ExpectedHead,
      [Parameter(Mandatory=$true)][string]$PythonExe,
      [string]$RepositoryRoot=(Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path)
$ErrorActionPreference='Stop';Set-StrictMode -Version 2
function Q([string]$v){if($v -notmatch '[\s"]'){return $v};return '"'+($v-replace '(\\*)"','$1$1\"'-replace '(\\+)$','$1$1')+'"'}
function P([string]$exe,[string[]]$arguments,[string]$name,[hashtable]$environment=@{},[int]$seconds=900){
 $o=Join-Path $script:logs ($name+'.out.log');$e=Join-Path $script:logs ($name+'.err.log');$i=New-Object Diagnostics.ProcessStartInfo
 $i.FileName=$exe;$i.Arguments=(($arguments|ForEach-Object{Q $_})-join ' ');$i.WorkingDirectory=$script:root
 $i.UseShellExecute=$false;$i.CreateNoWindow=$true;$i.RedirectStandardOutput=$true;$i.RedirectStandardError=$true
 foreach($k in $environment.Keys){$i.EnvironmentVariables[$k]=[string]$environment[$k]}
 $p=New-Object Diagnostics.Process;$p.StartInfo=$i;if(-not $p.Start()){throw 'process start failed'}
 $ot=$p.StandardOutput.ReadToEndAsync();$et=$p.StandardError.ReadToEndAsync()
 if(-not $p.WaitForExit($seconds*1000)){try{if(-not $p.HasExited){$p.Kill()}}finally{$p.WaitForExit();$ot.Result|Set-Content $o;$et.Result|Set-Content $e};throw "$name timed out"}
 $ot.Result|Set-Content $o;$et.Result|Set-Content $e;[pscustomobject]@{ExitCode=$p.ExitCode;Out=$o;Err=$e}
}
$script:root=(Resolve-Path -LiteralPath $RepositoryRoot).Path;$python=(Resolve-Path -LiteralPath $PythonExe).Path
$script:logs=Join-Path (Join-Path $env:LOCALAPPDATA 'Temp') ('wfpa-'+[DateTime]::UtcNow.ToString('yyyyMMddHHmmssfff')+'-'+$PID);New-Item -ItemType Directory $script:logs|Out-Null
$head=(& git -C $script:root rev-parse HEAD).Trim();if($LASTEXITCODE -ne 0 -or $head -ne $ExpectedHead){throw "source pin mismatch: $head"}
$scopeStatus=& git -C $script:root status --porcelain -- aero/whisper;if($LASTEXITCODE -ne 0 -or $scopeStatus){throw 'aero/whisper must be clean'}
$zero=P $python @('-c','raise SystemExit(0)') 'zero';$nine=P $python @('-c','raise SystemExit(9)') 'nine';if($zero.ExitCode-ne 0-or$nine.ExitCode-ne 9){throw 'exit handling failed'}
$source=Join-Path $script:root 'aero\whisper\src';$child=@{PYTHONPATH=$source;TEMP=$script:logs;TMP=$script:logs}
$id=P $python @('-c','import json,os,whisper;print(json.dumps({"cwd":os.getcwd(),"module":whisper.__file__}))') 'identity' $child;$j=Get-Content $id.Out -Raw|ConvertFrom-Json
if((Resolve-Path $j.cwd).Path-ne$script:root-or-not(Resolve-Path $j.module).Path.StartsWith($source,[StringComparison]::OrdinalIgnoreCase)){throw 'source identity failed'}
$tests=P $python @('-m','pytest','aero\whisper\tests\qualification\test_capture_and_walls.py','aero\whisper\tests\qualification\test_structured_wall.py','--basetemp',(Join-Path $script:logs 'pt'),'-q') 'tests' $child
if($tests.ExitCode-ne 0){throw "tests failed: $($tests.Out) $($tests.Err)"}
[pscustomobject]@{status='passed';source_sha=$head;logs=$script:logs}|ConvertTo-Json
