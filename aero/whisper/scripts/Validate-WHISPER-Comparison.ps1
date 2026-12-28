[CmdletBinding()]
param([Parameter(Mandatory=$true)][string]$ExpectedHead,[Parameter(Mandatory=$true)][string]$PythonExe,
      [string]$RepositoryRoot=(Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path)
$ErrorActionPreference='Stop';Set-StrictMode -Version 2
function QuoteArg([string]$v){if($v -notmatch '[\s"]'){return $v};return '"'+($v-replace '(\\*)"','$1$1\"'-replace '(\\+)$','$1$1')+'"'}
function InvokeBounded([string]$exe,[string[]]$argumentList,[string]$name,[hashtable]$environment=@{},[int]$seconds=900){
 $stdout=Join-Path $script:logs ($name+'.stdout.log');$stderr=Join-Path $script:logs ($name+'.stderr.log')
 $info=New-Object Diagnostics.ProcessStartInfo;$info.FileName=$exe;$info.Arguments=(($argumentList|ForEach-Object{QuoteArg $_})-join ' ')
 $info.WorkingDirectory=$script:root;$info.UseShellExecute=$false;$info.CreateNoWindow=$true;$info.RedirectStandardOutput=$true;$info.RedirectStandardError=$true
 foreach($key in $environment.Keys){$info.EnvironmentVariables[$key]=[string]$environment[$key]}
 $process=New-Object Diagnostics.Process;$process.StartInfo=$info;if(-not $process.Start()){throw 'process start failed'}
 $outTask=$process.StandardOutput.ReadToEndAsync();$errTask=$process.StandardError.ReadToEndAsync()
 if(-not $process.WaitForExit($seconds*1000)){try{if(-not $process.HasExited){$process.Kill()}}finally{$process.WaitForExit();$outTask.Result|Set-Content $stdout;$errTask.Result|Set-Content $stderr};throw "$name timed out"}
 $outTask.Result|Set-Content $stdout;$errTask.Result|Set-Content $stderr
 [pscustomobject]@{ExitCode=$process.ExitCode;Stdout=$stdout;Stderr=$stderr}
}
$script:root=(Resolve-Path -LiteralPath $RepositoryRoot).Path;$python=(Resolve-Path -LiteralPath $PythonExe).Path
$script:logs=Join-Path (Join-Path $env:LOCALAPPDATA 'Temp') ('wcmp-'+[DateTime]::UtcNow.ToString('yyyyMMddHHmmssfff')+'-'+$PID);New-Item -ItemType Directory $script:logs|Out-Null
$head=(& git -C $script:root rev-parse HEAD).Trim();if($head -ne $ExpectedHead){throw "source pin mismatch: $head"}
if(& git -C $script:root status --porcelain -- aero/whisper){throw 'aero/whisper must be clean'}
$zero=InvokeBounded $python @('-c','raise SystemExit(0)') 'zero';$six=InvokeBounded $python @('-c','raise SystemExit(6)') 'six'
if($zero.ExitCode -ne 0 -or $six.ExitCode -ne 6){throw 'process exit handling failed'}
$source=Join-Path $script:root 'aero\whisper\src';$child=@{PYTHONPATH=$source;TEMP=$script:logs;TMP=$script:logs}
$identity=InvokeBounded $python @('-c','import json,os,whisper;print(json.dumps({"cwd":os.getcwd(),"module":whisper.__file__}))') 'identity' $child;$value=Get-Content $identity.Stdout -Raw|ConvertFrom-Json
if((Resolve-Path $value.cwd).Path -ne $script:root -or -not (Resolve-Path $value.module).Path.StartsWith($source,[StringComparison]::OrdinalIgnoreCase)){throw 'source identity failed'}
$tests=InvokeBounded $python @('-m','pytest','aero\whisper\tests\qualification\test_comparison.py','aero\whisper\tests\qualification\test_campaign.py','--basetemp',(Join-Path $script:logs 'pt'),'-q') 'tests' $child
if($tests.ExitCode -ne 0){throw "tests failed: $($tests.Stdout) $($tests.Stderr)"}
[pscustomobject]@{status='passed';source_sha=$head;logs=$script:logs}|ConvertTo-Json
