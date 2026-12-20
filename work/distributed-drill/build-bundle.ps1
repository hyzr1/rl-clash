param([string]$Destination = "$PSScriptRoot/Drill Worker Bundle")
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$target = [IO.Path]::GetFullPath($Destination)
if (Test-Path -LiteralPath $target) { throw "Use a new destination folder." }
$python = Join-Path $root '.train/Scripts/python.exe'
$base = & $python -c "import sys; print(sys.base_prefix)"
$jdk = Get-ChildItem 'C:/Program Files/Eclipse Adoptium' -Directory -Filter 'jdk-21*' | Select-Object -First 1
if (!$jdk) { throw "Could not find JDK 21." }

function Copy-WorkerDirectory([string]$Source,[string]$Relative,[string[]]$Extra) {
    $to = Join-Path $target $Relative
    robocopy $Source $to /E /XJ /R:1 /W:1 /NFL /NDL /NJH /NJS /NP @Extra
    if ($LASTEXITCODE -ge 8) { throw "Copy failed for $Source" }
}

Copy-WorkerDirectory $base 'runtime' @('/XD','site-packages','__pycache__')
Copy-WorkerDirectory "$root/.train/Lib/site-packages" 'runtime/Lib/site-packages' @('/XD','__pycache__')
Copy-WorkerDirectory $jdk.FullName 'jdk'
Copy-WorkerDirectory "$root/work/mirror/local-model" 'work/mirror/local-model' @('/XD','__pycache__')
Copy-WorkerDirectory "$root/work/mirror/tables" 'work/mirror/tables'
Copy-WorkerDirectory "$root/work/mirror/crforge/python" 'work/mirror/crforge/python' @('/XD','__pycache__')
Copy-WorkerDirectory "$root/work/mirror/crforge/env/build/install/env" 'work/mirror/crforge/env/build/install/env'
$source = Join-Path $target 'work/mirror/training/free-finetune'
New-Item -ItemType Directory $source | Out-Null
Copy-Item "$root/work/mirror/training/free-finetune/*.py" $source
New-Item -ItemType Directory "$target/work/distributed-drill" | Out-Null
Copy-Item "$PSScriptRoot/pool.py" "$target/work/distributed-drill"
Copy-Item "$PSScriptRoot/Drill Worker.exe","$PSScriptRoot/README.md" $target
& "$target/runtime/python.exe" -c "import torch,numpy,jpype;print(torch.__version__)"
if ($LASTEXITCODE) { throw "Bundled Python runtime failed its import test." }
Write-Output $target
