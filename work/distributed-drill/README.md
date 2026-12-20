# AQ Drill Pool

Run simulator evaluations on multiple Windows PCs through a shared job folder. The current version distributes evaluations. PPO updates and rollout collection still run locally in the existing trainer.

1. On the host, create a job under a folder shared with the people you invited. Run from the hyper cr folder.

   ```powershell
   .train/Scripts/python.exe work/distributed-drill/pool.py create 'D:/Shared/Drill/first-job' --shards 12 --pairs 8
   ```

2. Give each participant the entire Drill Worker Bundle. They open Drill Worker.exe, enter the shared job folder, choose CUDA or CPU and the simulator thread count. The default waits for three minutes of inactivity. When input returns, the worker stops its current shard and makes it available again. The same executable can join from the host.
3. The host can view validated results and throughput with this command.

   ```powershell
   .train/Scripts/python.exe work/distributed-drill/pool.py status 'D:/Shared/Drill/first-job'
   ```

Workers need access to the same folder over a trusted private network or VPN. Each job folder contains the model weights. Give access only to people you intend to share the weights with. Workers run the bundled evaluator using a fixed command, and each completed shard is checked for unique seeds, matching decks across both seats, and simulator faults.

Set --candidate and --opponent when creating a job to change the checkpoints. To compare a challenger and the incumbent, create two jobs with the same opponent, seed, shard count, and pair count. Result files come from trusted participants. Benchmark combined wall-clock throughput before committing to a larger run. The first benchmark includes model load and file transfer overhead.

build-bundle.ps1 assembles a portable Windows runtime from this workspace. CUDA mode needs a compatible NVIDIA driver. CPU mode is supported for an evaluator benchmark. Keep the entire extracted bundle together.
