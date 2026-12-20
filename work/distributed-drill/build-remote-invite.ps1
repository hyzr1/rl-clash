param([Parameter(Mandatory)][string]$Address)
$ErrorActionPreference='Stop'
if($Address -notmatch '^https://[a-z0-9-]+\.trycloudflare\.com$'){throw 'Expected a temporary Cloudflare HTTPS address.'}
$q=$PSScriptRoot
$archive=Join-Path $q 'runtime-pack.zip'
$deadline=(Get-Date).AddMinutes(10)
while(!(Test-Path -LiteralPath $archive)){
    if((Get-Date) -ge $deadline){throw 'Runtime packing did not complete.'}
    Start-Sleep -Seconds 3
}
$bytes=(Get-Item -LiteralPath $archive).Length
$hash=(Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
$invite=(Get-Content -LiteralPath (Join-Path $q 'invite-token.txt') -Raw).Trim()
if($invite -notmatch '^[A-Za-z0-9_-]{32,}$'){throw 'Invalid invite token.'}
$headers=@{Authorization="Bearer $invite";Range="bytes=0-255"}
$probe=Invoke-WebRequest "$Address/runtime" -Headers $headers
if($probe.StatusCode -ne 206 -or $probe.RawContentLength -ne 256){throw 'Could not verify the package through HTTPS.'}
$source=Join-Path $env:TEMP ("DrillInvite-"+[guid]::NewGuid()+".cs")
try{
    "internal static class Invite { internal const string Url = `"$Address`"; internal const string Token = `"$invite`"; internal const long RuntimeBytes = ${bytes}L; internal const string RuntimeHash = `"$hash`"; }" | Set-Content -LiteralPath $source -Encoding ascii
    $csc="$env:windir/Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    & $csc /nologo /target:exe /reference:System.IO.Compression.FileSystem.dll "/out:$q\AQ Drill Invite.exe" "$q\RemoteHelper.cs" $source
    if($LASTEXITCODE){throw 'Helper compilation failed'}
}finally{
    Remove-Item -LiteralPath $source -ErrorAction SilentlyContinue
}
"Built AQ Drill Invite.exe, HTTPS byte-range probe passed, runtime bytes $bytes."
