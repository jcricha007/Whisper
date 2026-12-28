[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][ValidatePattern('^[0-9a-fA-F]{40}$')][string]$ExpectedHead
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$Actual = & git -C $Root rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or "$Actual".Trim() -ne $ExpectedHead) {
    throw 'Vulcan download requires the reviewed checkout.'
}
$Dirty = & git -C $Root status --porcelain -- 'aero/whisper'
if ($LASTEXITCODE -ne 0 -or $Dirty) { throw 'Vulcan download requires a clean WHISPER checkout.' }
$Preview = Get-Content -Raw -LiteralPath (Join-Path $Root 'aero\whisper\src\whisper\resources\vulcan-preview.json') | ConvertFrom-Json
$Asset = Join-Path $Root $Preview.step_path

function Test-VulcanIdentity {
    if (-not (Test-Path -LiteralPath $Asset -PathType Leaf)) { return $false }
    if ((Get-Item -LiteralPath $Asset).Length -ne $Preview.step_bytes) { return $false }
    return (Get-FileHash -LiteralPath $Asset -Algorithm SHA256).Hash -eq $Preview.step_sha256
}

if (-not (Test-VulcanIdentity)) {
    if (Test-Path -LiteralPath $Asset) {
        # Never replace locally edited CAD to repair a missing LFS download.
        $Stream = [IO.File]::OpenRead($Asset)
        try {
            $Buffer = New-Object byte[] 128
            $Count = $Stream.Read($Buffer, 0, $Buffer.Length)
            $Pointer = [Text.Encoding]::ASCII.GetString($Buffer, 0, $Count).StartsWith('version https://git-lfs.github.com/spec/')
        } finally { $Stream.Dispose() }
        if (-not $Pointer) { throw "Vulcan STEP differs from the pinned sample. Existing CAD was preserved: $Asset" }
    }
    & git -C $Root ls-files --error-unmatch -- $Preview.step_path | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'The reviewed checkout does not track the Vulcan STEP.' }
    & git lfs version | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'Git LFS is required to download the Vulcan STEP.' }
    Write-Host "Downloading Vulcan CAD into the reviewed checkout: $Root"
    & git -C $Root lfs pull ("--include=" + $Preview.step_path) '--exclude=' origin | Out-Host
    if ($LASTEXITCODE -ne 0) { throw 'Vulcan Git LFS download failed. Check the GitHub connection and retry.' }
    if (-not (Test-VulcanIdentity)) { throw 'Downloaded Vulcan STEP failed its pinned size/SHA256 check.' }
}
Write-Host 'Vulcan STEP verified: pinned size and SHA256 match.'
return $Asset
