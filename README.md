# Hyper / rl-clash

Hyper is a Windows launcher and an offline reinforcement learning project for studying Log Bait and other Clash Royale decks. CRForge supplies the simulated matches. The Kaggle notebooks run PPO and save checkpoints that can be evaluated separately from training. This repository documents the experiments and provides the source and notebooks. The [checkpoint release](https://github.com/hyzr1/rl-clash/releases/tag/checkpoints-v1) contains model files and the current Kaggle bundles.

## Start here on a new PC

Use this README as the project handoff. Start on `main` for training and the standard launcher. Use the [hyper-classic branch](https://github.com/hyzr1/rl-clash/tree/hyper-classic) in a separate checkout for the live launcher comparison. The historical working copy on the laptop was the Desktop `hyper cr` folder. The recovered source directory was a reference, and the Classic worktree was based on commit `7a285c5`.

- For training, start with [the ability-enabled Kaggle mirror notebook](training/kaggle-mirror-16000/Hyper%20Mirror%2016000%20Kaggle.ipynb) and the matching input ZIP in [checkpoints-v2](https://github.com/hyzr1/rl-clash/releases/tag/checkpoints-v2). The older mixed league and handicap notebooks are in [training/free-finetune](training/free-finetune).
- For live play, follow the Windows setup below. Bait League **16,960 on Classic** is the practical live reference from the last tests. Mirror **14,144** is a later mirror checkpoint available in checkpoints-v2. The checkpoint numbering is local to each run and numbers from different runs do not indicate relative strength.
- For benchmarking, reuse existing simulator logic, record the checkpoint identities and game rules, and keep fixed comparators across runs. The repository includes benchmark `progress.jsonl` files under [training](training).
- The new desktop has an i7-13700K, RTX 4070, and 32 GB RAM. No end-to-end training rate has been measured on it in this handoff. Multi-PC Ray training is a proposed next step and requires implementation.

## Project timeline

| Phase | What changed | What we observed |
|---|---|---|
| Standard Free baseline | Started from the existing Standard Free architecture and weights. Built a launcher around the model. | This supplied the starting policy and model architecture used by the later fine-tunes. |
| Replay imitation learning | Fine-tuned all 25.99M parameters on replay timelines. Built a Log Bait specialist and a ranked generalist using November Ultimate Champion data, ranked Vanguard games, and the Cochon corpus. | In one held-out generalist test, checkpoint 70,280 achieved 49.1% same-card accuracy versus 34.2% for Standard Free. Same-card and exact-tile accuracy was 6.7% versus 3.3%. These measure replay agreement. |
| Log Bait League v2 | Started PPO from specialist 40806. Trained against a frozen policy on mirrors and meta decks, with a 56% gate in each group. | The 1,040-game G3 snapshot beat the earlier G1 snapshot 13–3 in a small simulator screen and performed well in the user's live tests. |
| 100-deck generalist | Started from generalist 135523 and randomized both decks across 100 supported Ultimate Champion variants. | The downloaded resume checkpoint reached 10,816 games and generation 14. Earlier exports used a stale base label. |
| Adaptive Log Bait league | Started from G3. Kept the learner on Log Bait, increased practice against difficult UC decks, sampled earlier frozen generations, and added an independent champion challenge. | 2496 beat 1472 9–7 and 1920 11–5. 3904 beat 2496 23–17 across two tests. 5312 beat 3904 11–5, with a 4–4 mirror split and 7–1 against selected UC decks. |
| Brutal handicap | Continued from 5952 with 1.5× opponent regeneration, half learner starting tower HP, and double opponent tower HP. Expanded the pool to 100 and raised both promotion thresholds to 60%. | Recent training windows showed zero wins under the full handicap. Under normal rules, 7424 beat 5952 13–3 and tied 5312 8–8 in mirrors. An equal-budget fair-training control has yet to isolate the effect of the handicap. |
| Adjustable handicap | Added a lighter default of 110% opponent regeneration, 67% learner starting tower HP, and 100% opponent tower HP. The trainer can read new settings between batches. | The adjustable package compiled and its notebook syntax was checked. Subsequent Kaggle logs confirmed the active settings and periodic evaluation. Settings changes entered into a busy notebook console did not immediately show confirmation. |

## Training and evaluation

The training path is in [training/free-finetune](training/free-finetune). The [Adjustable League notebook](training/free-finetune/G3%20Adjustable%20League%20Kaggle.ipynb) pairs with its matching setup ZIP. The [100-deck notebook](training/free-finetune/UC%20Self-Play%20Kaggle.ipynb) pairs with the CPU-Tuned setup ZIP. The notebooks expect Kaggle GPU T4 x2. On the adjustable run, use the generated handicap settings script from the Kaggle terminal to change the next batch.

The benchmark runs frozen checkpoints in CRForge. A seed is played twice with arena seats swapped. Mirror tests use the same deck on both sides. Mixed tests keep the candidate on Log Bait and give the opposing policy a sampled UC deck in some games. Results in the timeline came from small samples and measure performance under those simulator settings. Live ladder performance and simulator performance have differed in practice.

PPO uses a 15-tick decision interval, two update passes, and full precision in the packaged Kaggle configuration. Older trainers had a history mismatch between single-observation rollout and recurrent evaluation and omitted hero ability actions. Use the mirror package for the later ability-enabled path. A PPO probability-consistency check stopped one earlier run at game 3904. The latest saved weights and optimizer survived the failure.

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

## Full experiment notes

### Replay data and imitation learning

The initial question was how to get the model to choose the same card within one tile of a strong human move. Replay training first improved card agreement, with a much smaller absolute gain on placement. The fixed held-out test contained 5,130 decisions. Standard Free scored 34.2% same card, 9.9% exact tile given the human card, 3.3% joint exact, and 6.3% joint within one tile. Checkpoint 70,280 scored 49.1%, 13.2%, 6.7%, and 12.7% respectively. Nearby checkpoints 60,045 and 73,832 were close. The later 135,523 generalist was listed in the launcher at 49.3% replay card agreement. Different viable actions can produce a good outcome from the same board, so use these numbers alongside actual matches.

The corpus preparation used a ranked split with about 148k November training battles in one displayed source, approximately 7.8k November validation battles, and additional sources. The discussion of 400k+ replays referred to the broader replay collection; that count does not establish how many were usable for any specific run. Cochon was a leaderboard-source specialization idea using the winner's perspective when both players were leaderboard players. The generalist was the proposed starting point for that fine-tune. Check the available dataset and manifests before assuming a winner-only job completed. The full private replay corpus is not bundled here.

### Early RL and simulator work

We explored situational defense RL from replay states, including a laptop CPU run with requested 20-minute saves. That line raised questions about actual elixir spent, how accurately a replay snapshot can be reconstructed, and whether a defense learned under CRForge transfers to live play. It did not establish a production recipe. CRForge was the practical training engine. The headless Null Royale experiment was reported below 0.05 games/s in our test. Exact engine parity was a goal, not a verified result. Aaron reported roughly 5–10 games/s depending on rented compute and instance count, emphasized rewards and simulator accuracy, and asked about Frida. His exact engine bridge, reward formula, and training pipeline were not disclosed.

The older generalist self-play sampled both decks from a 100-variant Ultimate Champion pool. The Log Bait league instead locked the learner deck and varied the opponent deck. Both used frozen policies as opponents and saved promoted generations. **G3 is ambiguous** unless the run name is included. The original 1,040-game Log Bait G3 is the checkpoint that felt unusually strong in play and seeded the adaptive league. Later runs also produced their own `gen-0003.pt` files. Promotions can improve performance against the current opponent without establishing improvement against earlier models or unfamiliar decks.

### Adaptive league, handicaps, and plateaus

The adaptive league used mirrors plus up to 50 ranked opponent variants, tracked each group separately, and periodically ran a champion evaluation against a frozen reference. There was a PPO consistency failure after game 3,904 with a rollout/update log-probability discrepancy of 0.08637. The Kaggle inactivity prompt and new-kernel missing variables were separate issues. Preserve the original output directory or a private resume input before experimenting with a different notebook or run.

The brutal continuation used 150% opponent regeneration, 50% learner starting tower health, and 200% opponent starting tower health while leaving card health alone. The adjustable continuation moved to 110/67/100 and later experiments used 110/100/100 or fair rules. A promotion requirement of 60% in both groups was intended as a high bar; it was never a guarantee of improvement. A rollout last-100 window and a 400-match champion evaluation can use different opponents, policies, and sampling settings. Compare them only after checking the actual rules and reference checkpoint. In one adjustable evaluation the challenger won 177/400, with 43% in mirror and 45.5% in the UC pool. Nearby training windows were often in the teens or twenties.

The key outcome from the later fair league was that more games did not reliably beat the 16k–17k snapshots. Save multiple candidates and select on a common test. Checkpoint aliases such as `latest (8).pt` are Windows download names. Identify a file by its source run, saved game count, generation, and ideally its hash before comparing or resuming.

### Ability-enabled mirror run

The next controlled experiment started at Bait League 16,000 and ran fair Log Bait mirrors with a frozen opponent, a 60% promotion threshold, and periodic checkpoints. Both seats could use hero/champion ability actions in the updated package. The goal was to make both sides use a deck the policy knows, so a static generic pilot of a random UC deck would not cap opponent quality. Released mirror snapshots include 8,128, 10,048, and 14,144. In live testing the mirror policy could feel extremely strong against Log Bait and still drop challenge matches against other archetypes. Mirror and cross-deck results should be tracked separately.

Ability **legality**, **policy selection**, and **successful activation** are separate checks. Count actual activations in simulation and verify live touch separately. The presence of a hero/champion or evolution in a deck table is not evidence that every mechanic works end to end. Card and unit naming updates included Barbarian King reports and the evolved Archer Queen entity/projectile IDs. A complete card-by-card and evolution-by-evolution parity audit is still open.

### Launcher regression and Hyper Classic

Reported live symptoms included giving up near the last ten seconds, spending elixir late, unknown unit IDs, repeated card taps, and occasional auto-repeat navigation trouble. The timer input clamp, elixir anticipation, and tap retries were separate experiments. The later confirmation logs showed first touches around 111–113 ms and accepted cards around 700–850 ms after the first attempt, often following a retry. The logs demonstrate the delay in the action path but do not establish whether the first command was rejected or acknowledgement was delayed.

We restored an older placement path in a separate **Hyper Classic** launcher. The user reported an immediate 12–0 challenge with the restored path after the newer launcher struggled. This is a useful regression signal from live play, with no controlled repeated comparison yet. Classic then received the ability-specific changes and saved settings. Its Discord webhook is stored with Windows user encryption. Keep the branches separate when diagnosing placement and compare the same checkpoint, deck, reaction setting, and client build. The [release](https://github.com/hyzr1/rl-clash/releases/tag/checkpoints-v2) has the executable and Mirror 14,144. Use the matching Classic source tree and make the runtime, client helpers, and model files available there; the executable is a launcher, not a self-contained game or model bundle.

## Operations and performance

- **Kaggle setup**. Match the notebook with its named release ZIP. Use private Kaggle input for resume artifacts. A fresh kernel loses Python variables such as `TRANSFER_MODE`; run setup and calibration before the final training cell. For scratch directories use an existing writable directory or create the parent first. The missing `/kaggle/temp` parent caused one calibration failure.
- **Recovery**. Download `latest.pt`, the relevant `gen-*.pt` snapshots, `champion.pt`, and the progress/evaluation logs before resetting anything. `latest.pt` can carry optimizer state, which lets PPO recover its update history with compatible code. The numbered model files and independent champion are separate artifacts. Use saved metadata to decide which file represents the exact resume point. A JVM `hs_err_pid*.log` indicates a native/runtime failure and is worth keeping with the relevant notebook config.
- **Throughput**. Calibration chose 64 parallel matches with packed input/rollout and one observation prep worker on one Kaggle setup. Around 2.8 short episodes/s measured the calibration, and about 0.31–0.35 games/s measured full training in the fair run. A displayed batch of 64 could take about three minutes. Observation prep, GPU inference, PPO, and periodic evaluation all matter to wall-clock throughput. Keep decision cadence and precision fixed while testing performance changes. Compare full games/s over several complete updates.
- **Benchmarks**. Swap seats on the same seeds, report mirror and UC results separately, retain the per-game JSONL, and increase samples for close comparisons. Use fair rules for deployment selection. Log outcomes together with ability activations, elixir use, and terminal behavior when those are under investigation. Small screens like 8 games are for triage. The launcher has a ten-model cap by user preference, with stronger verified candidates replacing weaker ones.

## Next work for the desktop

1. Reproduce the Windows launcher and run a fixed-seed offline smoke benchmark on the 13700K/4070. Measure the same model on Classic versus modern launcher for first-attempt placements and ability activation in a controlled match if diagnosing live behavior.
2. Establish a fair reference suite with mirror, representative UC archetypes, and held-out decks. For diversity, consider opponents that are themselves competent at the deck they pilot. A shared counter-policy trained against Log Bait or a few representative specialist opponents were discussed. Neither is an established result.
3. Evaluate situational RL against a fixed batch of reconstructable replay states before scaling it. Use legal actions, preserve information available to the live policy, and compare outcomes against the base policy. Lookahead and higher parameter counts were discussed as separate experiments. Neither has an implemented result here.
4. Profile the desktop before renting compute or distributing the job. The proposed Ray Core design puts self-contained CRForge and inference workers on each PC and keeps PPO and checkpointing on one learner. Tag rollouts by policy version, avoid mixing stale data into PPO, and benchmark two similar 4070 PCs before adding a possible 4090 learner. RAM and VRAM stay per machine. There is no Ray cluster implementation in the published runs.
