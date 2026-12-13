$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$releases = 'https://github.com/hyzr1/rl-clash/releases/download'
$desktop = "$releases/desktop-training-2026-12-13"
$cache = Join-Path $root 'appdata/local-model'
$runtime = Join-Path $cache 'runtime-vendor'
$helpers = Join-Path $root 'core/build/winport/x86_64'
$base = Join-Path $root 'training/free-finetune/launcher-models'
$checkpoints = Join-Path $root 'training/free-finetune/crforge-timing-rl'
$model = (Get-Content -LiteralPath (Join-Path $root 'core/free.json') -Raw | ConvertFrom-Json).local[0]
New-Item -ItemType Directory -Force $cache,$helpers,$base,$checkpoints,(Join-Path $cache 'model') | Out-Null

function Install-Asset([string]$Url, [string]$Path, [string]$Sha256 = '') {
    if ((Test-Path -LiteralPath $Path) -and (!$Sha256 -or (Get-FileHash -LiteralPath $Path).Hash -eq $Sha256)) {
        return
    }
    $temporary = "$Path.partial"
    & curl.exe --fail --location --retry 3 --output $temporary $Url
    if ($LASTEXITCODE -ne 0) { throw "Download failed: $Url" }
    if ($Sha256 -and (Get-FileHash -LiteralPath $temporary).Hash -ne $Sha256) {
        throw "SHA-256 mismatch for $Url"
    }
    Move-Item -LiteralPath $temporary -Destination $Path -Force
}

Install-Asset $model.url (Join-Path $cache "model/$($model.sha256.Substring(0,24)).bin") $model.sha256
if (!(Test-Path -LiteralPath (Join-Path $runtime 'python.exe'))) {
    $archive = Join-Path $cache 'windows-runtime.zip'
    Install-Asset $model.runtime.win.url $archive $model.runtime.win.sha256
    Expand-Archive -LiteralPath $archive -DestinationPath $runtime -Force
}
if (!(Test-Path -LiteralPath (Join-Path $runtime 'python.exe'))) { throw 'Could not locate the Hyper Python runtime.' }
$toolsZip = Join-Path $helpers 'hyper-mumu-tools.zip'
Install-Asset "$releases/checkpoints-v2/hyper-mumu-tools.zip" $toolsZip
Expand-Archive -LiteralPath $toolsZip -DestinationPath $helpers -Force
foreach ($name in 'free-full-000040806.pt','free-full-000135523.pt') {
    Install-Asset "$releases/checkpoints-v1/$name" (Join-Path $base $name)
}
foreach ($name in 'kaggle_g3.pt','crforge-00001344.pt','bait-league-3904.pt') {
    Install-Asset "$releases/checkpoints-v1/$name" (Join-Path $checkpoints $name)
}
foreach ($name in 'mirror-8128.pt','mirror-10048.pt','mirror-14144.pt','bait-league-16960.pt') {
    Install-Asset "$releases/checkpoints-v2/$name" (Join-Path $checkpoints $name)
}
$manifestPath = Join-Path $cache 'desktop-checkpoint-manifest.json'
Install-Asset "$desktop/checkpoint-manifest.json" $manifestPath
$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
Install-Asset "$desktop/uc-fp32-14592.pt" (Join-Path $checkpoints 'uc-fp32-14592.pt') $manifest.new_assets.'uc-fp32-14592.pt'.sha256
$exe = Join-Path $root 'free-launcher/Hyper.exe'
Install-Asset "$desktop/Hyper.exe" $exe $manifest.new_assets.'Hyper.exe'.sha256
$shell = New-Object -ComObject WScript.Shell
$link = $shell.CreateShortcut((Join-Path $root 'Hyper.lnk'))
$link.TargetPath = $exe
$link.WorkingDirectory = Split-Path $exe
$link.Save()
Write-Host "Open $root\Hyper.lnk once MuMu and the compatible game client are installed."
