param([switch]$SkipPython)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$release = 'https://github.com/hyzr1/rl-clash/releases/download'
$training = Join-Path $root 'training/free-finetune'
$base = Join-Path $training 'launcher-models'
$rl = Join-Path $training 'crforge-timing-rl'
$runtime = Join-Path $root 'appdata/local-model/runtime-hyper'
$toolsPath = Join-Path $root 'core/build/winport/x86_64'
$launcher = Join-Path $root 'free-launcher'
New-Item -ItemType Directory -Force $base,$rl,$toolsPath | Out-Null

function Get-ReleaseFile($tag, $name, $destination) {
    $target = Join-Path $destination $name
    if (Test-Path -LiteralPath $target) { return }
    Write-Host "Downloading $name"
    $partial = "$target.partial"
    & curl.exe --fail --location --retry 3 --output $partial "$release/$tag/$name"
    if ($LASTEXITCODE -ne 0) { throw "Download failed for $name" }
    Move-Item -LiteralPath $partial -Destination $target
}

if (-not $SkipPython) {
    if (-not (Test-Path -LiteralPath "$runtime/Scripts/python.exe")) {
        & py -3.11 -m venv $runtime
        if ($LASTEXITCODE -ne 0) { throw 'Install 64-bit Python 3.11 with the Windows Python launcher first.' }
    }
    $python = Join-Path $runtime 'Scripts/python.exe'
    & $python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed.' }
    & $python -m pip install numpy
    if ($LASTEXITCODE -ne 0) { throw 'NumPy installation failed.' }
}

foreach ($name in 'free-full-000040806.pt','free-full-000135523.pt') {
    Get-ReleaseFile 'checkpoints-v1' $name $base
}
foreach ($name in 'kaggle_g3.pt','crforge-00001344.pt') {
    Get-ReleaseFile 'checkpoints-v1' $name $rl
}
foreach ($name in 'bait-league-13760.pt','bait-league-14592.pt','bait-league-16000.pt','bait-league-16960.pt','mirror-8128.pt','mirror-10048.pt') {
    Get-ReleaseFile 'checkpoints-v2' $name $rl
}
Get-ReleaseFile 'checkpoints-v2' 'hyper-mumu-tools.zip' $toolsPath
Expand-Archive -LiteralPath (Join-Path $toolsPath 'hyper-mumu-tools.zip') -DestinationPath $toolsPath -Force
Get-ReleaseFile 'checkpoints-v2' 'Hyper.exe' $launcher
Write-Host "Ready. Start $launcher/Hyper.exe"
