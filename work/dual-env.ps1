Set-Location (Split-Path $PSScriptRoot -Parent)
$env:JAVA_HOME=(Get-ChildItem 'C:\Program Files\Eclipse Adoptium' -Directory -Filter 'jdk-21*' | Select-Object -First 1).FullName
$env:PYTHONPATH=(Resolve-Path work/mirror/crforge/python).Path
$py=(Resolve-Path .train/Scripts/python.exe).Path
$src='work/mirror/training/free-finetune'
$common=@('--base','work/runs/uc-fp32-promoting/crforge-00060288.pt','--install','work/mirror/crforge/env/build/install/env','--tables','work/mirror/tables','--full-finetune','--device','cuda','--torch-threads','2','--threads','12','--lr','0.000001','--profile-stages','--packed-rollout','--packed-input','--host-index')
