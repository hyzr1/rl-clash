# Windows training handoff

Use the main branch for training and the hyper-classic branch for the single Hyper launcher. The Windows trainer uses strict FP32 by default. The local league uses 25% exact Log Bait mirrors and 75% seat-swapped matches on the 29 verified decks from the three-day Ultimate Champion snapshot. Promotion requires over 60% in both groups in a fresh 400-game evaluation.

## Restore the training runtime

1. Install Python 3.11 and Temurin JDK 21. Create a virtual environment at work/train-venv and install CUDA PyTorch plus jpype1, gymnasium and pettingzoo.
2. Download Hyper.Mirror.16000.Kaggle.Setup.zip from checkpoints-v2 and extract it into work/mirror. This supplies the matching CRForge Java binaries and simulator tables.
3. Copy training/kaggle-mirror-16000/package/training/free-finetune/crforge_timing_rl.py and training/free-finetune/crforge_free_adapter.py over the corresponding files in work/mirror/training/free-finetune.
4. Overlay the main checkout's local-model files onto work/mirror/local-model to pick up the extended card vocabulary and optimized model code.
5. Put bait-league-16960.pt and mirror-14144.pt from checkpoints-v2 in work/checkpoints. For a resume, put latest.pt, the matching gen-*.pt, deck-pool.json and progress.jsonl into the intended work/runs directory before starting.

Run the resumed league from PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File training/windows/run-uc-perf.ps1 -RunName uc-fp32-promoting -Pairs 96 -Games 0 -SimThreads 12 -HostIndex -Promote 0.60
```

The trainer commits latest.pt after each batch, including optimizer state, and writes numbered snapshots near 20-minute batch boundaries. See results for the simulator logs and direct head-to-head evidence. Live match history is a separate local file.
