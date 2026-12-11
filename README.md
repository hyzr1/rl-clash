# Hyper / rl-clash

Hyper is a Windows launcher and an offline reinforcement learning project for studying Log Bait and other Clash Royale decks. CRForge supplies the simulated matches. The Kaggle notebooks run PPO and save checkpoints that can be evaluated separately from training. This repository documents the experiments and provides the source and notebooks. The [checkpoint release](https://github.com/hyzr1/rl-clash/releases/tag/checkpoints-v1) contains model files and the current Kaggle bundles.

## Project timeline

| Phase | What changed | What we observed |
|---|---|---|
| Standard Free baseline | Started from the existing Standard Free architecture and weights. Built a launcher around the model. | This supplied the starting policy and model architecture used by the later fine-tunes. |
| Replay imitation learning | Fine-tuned all 25.99M parameters on replay timelines. Built a Log Bait specialist and a ranked generalist using November Ultimate Champion data, ranked Vanguard games, and the Cochon corpus. | In one held-out generalist test, checkpoint 70,280 achieved 49.1% same-card accuracy versus 34.2% for Standard Free. Same-card and exact-tile accuracy was 6.7% versus 3.3%. These measure replay agreement. |
| Log Bait League v2 | Started PPO from specialist 40806. Trained against a frozen policy on mirrors and meta decks, with a 56% gate in each group. | The 1,040-game G3 snapshot beat the earlier G1 snapshot 13–3 in a small simulator screen and performed well in the user's live tests. |
| 100-deck generalist | Started from generalist 135523 and randomized both decks across 100 supported Ultimate Champion variants. | The downloaded resume checkpoint reached 10,816 games and generation 14. Earlier exports used a stale base label. |
| Adaptive Log Bait league | Started from G3. Kept the learner on Log Bait, increased practice against difficult UC decks, sampled earlier frozen generations, and added an independent champion challenge. | 2496 beat 1472 9–7 and 1920 11–5. 3904 beat 2496 23–17 across two tests. 5312 beat 3904 11–5, with a 4–4 mirror split and 7–1 against selected UC decks. |
| Brutal handicap | Continued from 5952 with 1.5× opponent regeneration, half learner starting tower HP, and double opponent tower HP. Expanded the pool to 100 and raised both promotion thresholds to 60%. | Recent training windows showed zero wins under the full handicap. Under normal rules, 7424 beat 5952 13–3 and tied 5312 8–8 in mirrors. An equal-budget fair-training control has yet to isolate the effect of the handicap. |
| Adjustable handicap | Added a lighter default of 110% opponent regeneration, 67% learner starting tower HP, and 100% opponent tower HP. The trainer can read new settings between batches. | The adjustable package compiled and its notebook syntax was checked. Live adjustment and cloud throughput have yet to be verified. |

## Training and evaluation

The training path is in [training/free-finetune](training/free-finetune). The [Adjustable League notebook](training/free-finetune/G3%20Adjustable%20League%20Kaggle.ipynb) pairs with its matching setup ZIP. The [100-deck notebook](training/free-finetune/UC%20Self-Play%20Kaggle.ipynb) pairs with the CPU-Tuned setup ZIP. The notebooks expect Kaggle GPU T4 x2. On the adjustable run, use the generated handicap settings script from the Kaggle terminal to change the next batch.

The benchmark runs frozen checkpoints in CRForge. A seed is played twice with arena seats swapped. Mirror tests use the same deck on both sides. Mixed tests keep the candidate on Log Bait and give the opposing policy a sampled UC deck in some games. Results in the timeline came from small samples and measure performance under those simulator settings. Live ladder performance and simulator performance have differed in practice.

PPO uses a 15-tick decision interval, two update passes, and full precision in the packaged Kaggle configuration. The recurrent evaluation path differs from training rollout, and the trainer does not model hero ability actions. A PPO probability-consistency check stopped one earlier run at game 3904. The latest saved weights and optimizer survived the failure.

Throughput measured about 0.31–0.35 full games/s in earlier fair runs and about 0.53–0.56 games/s in the brutal run on Kaggle. One 64-game brutal batch spent roughly 49 seconds preparing observations, 25 seconds on inference, and 37 seconds on PPO. More CPU capacity and faster observation preparation are the first things to benchmark on rented hardware.

## Checkpoints and launcher

- **40806** and **135523** are the replay-trained specialist and generalist.
- **G3**, **1472**, **2496**, **3904**, and **5312** are Log Bait RL snapshots.
- **1344** and **10816** come from the 100-deck generalist experiments.
- **5952** is the pre-handicap reference. **7424** is the brutal continuation. The resume bundle preserves optimizer state and the four frozen generations needed for the adjustable run.

The [launcher source](free-launcher/Hyper.cs) is included. The Windows setup below installs the runtime and downloads the menu checkpoints. GitHub Releases holds the larger training and setup files.

GitHub may download the setup archives with periods in place of spaces. Before uploading to Kaggle, rename them to the filenames the notebooks expect:

- G3 Adjustable League Kaggle Setup.zip
- UC Self-Play Kaggle CPU-Tuned Setup.zip

Kaggle can also mount the extracted setup directory. Attach Moderate League Resume.zip as an additional input for the adjustable run if you want to continue from 7424.

## Setting up Hyper on another Windows PC

Install 64-bit Python 3.11 with the Windows Python launcher and install MuMu. Use the compatible x86_64 game client (build 172612006) and set its display to 900 × 2000. From a clone of this repo, then run:

```powershell
powershell -ExecutionPolicy Bypass -File .\Setup-Hyper.ps1
```

The setup script installs a CPU inference runtime, downloads all ten menu checkpoints and the MuMu helpers, and places the launcher at `free-launcher/Hyper.exe`. The stock launcher options use the released checkpoints directly. Normal launcher settings are recreated on the new machine.

Press **3** for Mirror 10,048, **0** for Mirror 8,128, or **9** for Bait League 16,960. The ability-enabled mirror training notebook and its input ZIP are in the [second checkpoint release](https://github.com/hyzr1/rl-clash/releases/tag/checkpoints-v2). The notebook starts with the 16,000 checkpoint and uses the updated CRForge tables. The first release contains the earlier Kaggle setups and historical checkpoints.

For local training, use a CUDA-enabled PyTorch environment with JDK 21. The launcher runtime is separate from that training environment. With one GPU, the learner and frozen opponent share it.
