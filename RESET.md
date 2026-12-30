# Hyper CR reset recovery

Install Git, 64-bit Python 3.11 with the Windows Python launcher, and MuMu. Use an empty folder.

    git clone --single-branch --branch hyper-reset https://github.com/hyzr1/rl-clash.git "hyper cr"
    cd "hyper cr"
    py -3.11 Restore-Hyper.py
    powershell -ExecutionPolicy Bypass -File Setup-Hyper.ps1

The restore script checks SHA-256 and refuses to overwrite different files. Setup installs the launcher Python environment and downloads legacy dependencies. For the five-deck launcher, use PowerShell in the root folder.

    & ".\classic-launcher\Hyper Decks.exe" --device 0

Use 1, 2 or 3 for the other devices. Install and configure MuMu and sign into the game separately. Desktop shortcuts and personal settings are local. Miner and Drill checkpoints are saved with stop markers. The Miner champion is 53,248 and the 56,320 trial is a training snapshot. Simulator training requires a separate CUDA Python environment in .train and JDK 21 as used in work/dual-env.ps1.
To recreate the four desktop shortcuts after restoring, run

    powershell -ExecutionPolicy Bypass -File Restore-Shortcuts.ps1

For training, install JDK 21 from Eclipse Adoptium and create the separate environment from the project root.

    py -3.11 -m venv .train
    .\.train\Scripts\python.exe -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
    .\.train\Scripts\python.exe -m pip install gymnasium==1.4.0 jpype1==1.8.1 numpy==2.4.6
    . .\work\dual-env.ps1

Keep STOP and STOP-TRAIN until you intend to resume. Trainer entry points are work/runs/miner-wb/supervisor.py and work/runs/drill3/uc/supervisor.py. Remove only that run’s STOP-TRAIN when ready to resume.
