param([Parameter(Mandatory)][string]$RunName,[int]$Pairs=32,[int]$Games=64,[int]$Prep=1,[int]$SimThreads=8,[switch]$Tf32,[switch]$Amp,[switch]$HostIndex,[int]$MaxTicks=6400,[int]$SnapshotSeconds=1200,[string]$StopFile,[switch]$PoolChampion,[switch]$SparseCells,[int]$PpoMinibatch=256,[double]$Promote=0)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot "../..")
$env:JAVA_HOME=(Get-ChildItem 'C:\Program Files\Eclipse Adoptium' -Directory -Filter 'jdk-21*' | Select-Object -First 1).FullName
$env:PYTHONPATH=(Resolve-Path work/mirror/crforge/python).Path
$python=(Resolve-Path work/train-venv/Scripts/python.exe).Path
$opts=@()
if($Tf32){$opts+='--tf32'}
if($Amp){$opts+='--cuda-amp'}
if($HostIndex){$opts+='--host-index'}; $opts+=@('--max-ticks',"$MaxTicks")
if($StopFile){$opts += @('--stop-after-batch-file',$StopFile)}
$opts += @('--snapshot-seconds',"$SnapshotSeconds")
if($Promote -gt 0){$opts += @('--promote-winrate',"$Promote")}
if($PoolChampion){$opts += '--pool-champion'}
if($SparseCells){$opts += '--sparse-cells'}
$argList=@('-u','work/mirror/training/free-finetune/crforge_timing_rl.py','--base','work/checkpoints/bait-league-16960.pt','--install','work/mirror/crforge/env/build/install/env','--tables','work/mirror/tables','--out',"work/runs/$RunName",'--full-finetune','--device','cuda','--lr','0.000001','--torch-threads','2','--threads',"$SimThreads",'--prep-threads',"$Prep",'--pairs',"$Pairs",'--ranked-opponents','training/windows/uc-3d-public.json','--ranked-pool-size','29','--packed-rollout','--packed-input','--profile-stages','--ppo-minibatch',"$PpoMinibatch")
if ($Games -gt 0) { $opts += @('--games', "$Games") }
& $python @argList @opts
exit $LASTEXITCODE
