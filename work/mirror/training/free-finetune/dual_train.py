"""Fast vectorized PPO self-play in CRForge using bait40806 (SFNet) against itself."""

from __future__ import annotations

import argparse
from dual_league import League, auxiliary
import math
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import copy
import json
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_INSTALL = HERE / "crforge" / "env" / "build" / "install" / "env"
DEFAULT_TABLES = Path.home() / ".crforge" / "tables" / "17.456.261209"
DEFAULT_BASE = HERE / "launcher-models" / "free-full-000040806.pt"
DEFAULT_JDK = HERE / "jdk21" / "jdk-21.0.13.1+2"

# Ensure bundled deps (jpype, numpy) and crforge_env are importable regardless of caller PYTHONPATH.
for extra in (HERE / "deps", HERE / "crforge" / "python", HERE):
    text = str(extra)
    if extra.exists() and text not in sys.path:
        sys.path.insert(0, text)

if "JAVA_HOME" not in os.environ and DEFAULT_JDK.exists():
    os.environ["JAVA_HOME"] = str(DEFAULT_JDK)

from crforge_env import LadderConfig, VectorBattle
from crforge_free_adapter import Adapter, ConversionError
from probe_trainability import sf_worker
from model_core.nn.sf_net import StepEncoder

# Log Bait deck matching native_logbait_mirror.py / native_timing_rl.py
KEYS = "goblin-barrel-ev1 valkyrie-hero dart-goblin princess skeleton-army-ev1 cannon ice-spirit wall-breakers".split()
CRFORGE_DECK = ["GoblinBarrel", "Valkyrie", "BlowdartGoblin", "Princess", "SkeletonArmy", "Cannon", "IceSpirits", "Wallbreakers"]
FORMS = [1, 2, 0, 0, 1, 0, 0, 0]

TOWER_FIELDS = (
    "own_king_hp", "own_king_max_hp",
    "own_left_hp", "own_left_max_hp",
    "own_right_hp", "own_right_max_hp",
    "enemy_king_hp", "enemy_king_max_hp",
    "enemy_left_hp", "enemy_left_max_hp",
    "enemy_right_hp", "enemy_right_max_hp",
)


def _stack_tokens(tok_list: list[dict], device: torch.device, dtype: torch.dtype,
                  *, packed: bool = False, host_index: bool = False, sparse_cells: bool = False) -> tuple[dict, torch.Tensor]:
    groups = {}
    batch = len(tok_list)
    for gname in tok_list[0]["groups"]:
        groups[gname] = {}
        for k in tok_list[0]["groups"][gname]:
            arrays = [np.ascontiguousarray(t["groups"][gname][k]) for t in tok_list]
            if arrays[0].ndim >= 2:
                lengths = [a.shape[1] for a in arrays]
                max_l = max(lengths)
                if min(lengths) != max_l:
                    out_arr = np.zeros((batch, max_l, *arrays[0].shape[2:]), dtype=arrays[0].dtype)
                    for idx_b, (a, l) in enumerate(zip(arrays, lengths)):
                        if l > 0:
                            out_arr[idx_b, :l] = a[0]
                    arr = out_arr
                else:
                    arr = np.concatenate(arrays, axis=0)
            else:
                arr = np.concatenate(arrays, axis=0)
            groups[gname][k] = arr
    row = {k: np.concatenate([t["row"][k] for t in tok_list], axis=0)
           for k in ("slot_legal", "ability_ready", "cell_mask_id", "pos")}
    rollout_slots = None
    if sparse_cells:
        legal = row["slot_legal"].astype(bool, copy=False)
        active = np.flatnonzero(legal.any(axis=1))
        local, slots = np.nonzero(legal[active])
        rollout_slots = tuple(torch.as_tensor(arr, device=device) for arr in (active, local, slots))
    step_index = None
    if host_index:
        step_index = StepEncoder.host_index({name: torch.from_numpy(group["valid"]) for name, group in groups.items()})
        step_index["pslots"] = step_index["pslots"].to(device, non_blocking=True)
        step_index["fi"] = {name: value.to(device, non_blocking=True) for name, value in step_index["fi"].items()}
    if packed:
        fields = [(group, key, array) for group in (*groups.values(), row)
                  for key, array in group.items()]
        _transfer_packed(fields, device, dtype)
    else:
        for group in (*groups.values(), row):
            for key, array in group.items():
                ten = torch.from_numpy(array)
                group[key] = ten.to(device=device, dtype=dtype if array.dtype.kind == "f" else ten.dtype,
                                    non_blocking=device.type == "cuda")
    pos = row.pop("pos").to(dtype=dtype)
    tokens = {"groups": groups, "row": row}
    if step_index is not None:
        tokens["step_index"] = step_index
    if rollout_slots is not None:
        tokens["rollout_slots"] = rollout_slots
    return tokens, pos


def _transfer_packed(fields, device, float_dtype):
    # Groups contain many small fields. Transfer one contiguous block per dtype,
    # then restore each tensor as a view with its original shape.
    buckets = {}
    for group, key, array in fields:
        buckets.setdefault(array.dtype, []).append((group, key, array))
    for dtype, bucket in buckets.items():
        flat = np.concatenate([array.reshape(-1) for _, _, array in bucket])
        source = torch.from_numpy(flat)
        block = source.to(device=device, dtype=float_dtype if dtype.kind == "f" else source.dtype,
                          non_blocking=device.type == "cuda")
        offset = 0
        for group, key, array in bucket:
            group[key] = block[offset:offset + array.size].view(array.shape)
            offset += array.size


def margins(obs, seats, indices):
    view = obs[np.arange(len(seats)),seats]
    tower = view[:,indices].astype(np.float64)
    ratios = tower[:,::2] / np.maximum(tower[:,1::2],1)
    return ratios[:,:3].sum(1)-ratios[:,3:].sum(1)


def _single_row_batch(tokens, pos, threats):
    size = pos.numel()
    row = {key: value.unsqueeze(1) for key, value in tokens["row"].items()}
    row["row_valid"] = torch.ones((size, 1), dtype=torch.bool, device=pos.device)
    row["pos"] = pos.reshape(size, 1)
    row["tq"] = torch.round(pos.double() * sf_worker.EA.S.TQ_STEP).long().reshape(size, 1)
    batch = {"groups": {name: {key: value.unsqueeze(1) for key, value in group.items()}
                        for name, group in tokens["groups"].items()},
             "row": row, "labels": {"threat": threats.reshape(size, 1)}}
    if "step_index" in tokens:
        indices = torch.arange(size, device=pos.device)
        batch["host_index"] = {"rv": indices, "ridx": indices, "step": tokens["step_index"]}
        if "rollout_slots" in tokens:
            active, local, slots = tokens["rollout_slots"]
            batch["host_index"].update(ridx=active, rollout_slots=(local, slots))
    return batch


def _single_row_policy(model, tokens, pos, threats):
    batch = _single_row_batch(tokens, pos, threats)
    out = model(batch, cell_rows=batch["row"]["row_valid"], all_slots=True, with_aux=False)
    out["cells"] = out["cells_all"]
    return out


@torch.inference_mode()
def _rollout_policy(model, tokens, pos, threats, amp):
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        return _single_row_policy(model, tokens, pos, threats)


@torch.inference_mode()
def _packed_rollout(model, rows, threats, seats, device, dtype, amp, packed_input=False, host_index=False, sparse_cells=False):
    indices = [i for i, side in enumerate(seats) if (i, side) in rows]
    shapes = {"family": (3,), "slot": (4,), "cells": (4, 576), "value": (),
              "ability": (sf_worker.EA.S.ABILITY_POINTER,)}
    restored = {key: np.zeros((len(seats), *shape), dtype=np.float32)
                for key, shape in shapes.items()}
    if not indices:
        return restored
    keys = [(i, seats[i]) for i in indices]
    tokens, pos = _stack_tokens([rows[key]["tokens"] for key in keys], device, dtype,
                                packed=packed_input, host_index=host_index, sparse_cells=sparse_cells)
    out = _rollout_policy(model, tokens, pos, torch.tensor([threats[k] for k in keys], device=device), amp)
    fields = [out[key].reshape(len(indices), -1).float() for key in shapes]
    packed = torch.cat(fields, dim=1).cpu().numpy()
    column = 0
    for key, field in zip(shapes, fields):
        width = field.shape[1]
        restored[key][indices] = packed[:, column:column+width].reshape(len(indices), *shapes[key])
        column += width
    return restored


def _build_sfnet_batch(steps: list[dict], device: torch.device, dtype: torch.dtype,
                       *, packed: bool = False, host_index: bool = False) -> tuple[dict, torch.Tensor, torch.Tensor]:
    toks = [s["tok"] for s in steps]
    tt, pos = _stack_tokens(toks, device, dtype, packed=packed, host_index=host_index)
    b = len(steps)
    threats = torch.tensor([s["threat"] for s in steps], device=device)
    batch = _single_row_batch(tt, pos, threats)
    play_mask = torch.tensor([s["act_play"] > 0.5 for s in steps], dtype=torch.bool, device=device).view(b, 1)
    play_slot = torch.tensor([s["act_slot"] if s["act_play"] > 0.5 else -1 for s in steps], dtype=torch.long, device=device).view(b, 1)
    if host_index:
        played = torch.tensor([i for i, step in enumerate(steps) if step["act_play"] > 0.5],
                              dtype=torch.long, device=device)
        batch["host_index"].update(ridx=played, pidx=played,
                                   pidx_local=torch.arange(played.numel(), device=device))
    return batch, play_mask, play_slot


def _family_distribution(logits, legal, dt_scale):
    rates = torch.exp((logits[:, 1:].float() - logits[:, :1].float()).clamp(-20, 6)) * legal
    total = rates.sum(dim=1, keepdim=True)
    act = -torch.expm1(-total * dt_scale)
    probabilities = torch.cat((1 - act, act * rates / total.clamp_min(1e-12)), dim=1)
    return torch.distributions.Categorical(probs=probabilities)


def _ppo_update_full(
    learner_model: nn.Module,
    frozen_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    trajectories: list[list[dict]],
    dt_scale: float = 1.5,
    gamma: float = 0.995,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    epochs: int = 2,
    minibatch_size: int = 64,
    amp: bool = False,
    packed_input: bool = False,
    host_index: bool = False,
    aux_head=None, card_count=0,
) -> dict[str, float]:
    steps, adv_list, ret_list = [], [], []
    for traj in trajectories:
        if not traj:
            continue
        T = len(traj)
        rewards = np.array([s["reward"] for s in traj], dtype=np.float32)
        values = np.array([s["value"] for s in traj], dtype=np.float32)
        adv = np.zeros(T, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(T)):
            next_v = 0.0 if t == T - 1 else values[t + 1]
            delta = rewards[t] + gamma * next_v - values[t]
            last_gae = delta + gamma * gae_lambda * last_gae
            adv[t] = last_gae
        ret = adv + values
        for t, s in enumerate(traj):
            steps.append(s)
            adv_list.append(adv[t])
            ret_list.append(ret[t])

    if not steps:
        return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

    p_param = next(learner_model.parameters())
    device, dtype = p_param.device, p_param.dtype
    if device.type == "cuda" and minibatch_size < 256:
        minibatch_size = 256
    adv_t = torch.tensor(adv_list, dtype=torch.float32, device=device)
    ret_t = torch.tensor(ret_list, dtype=torch.float32, device=device)
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std(unbiased=False) + 1e-6)

    labels = torch.tensor([step["label"] for step in steps],device=device,dtype=torch.float32)
    n = len(steps)
    learner_model.eval()
    tot_pi = tot_v = tot_ent = 0.0
    updates = 0
    perm = torch.randperm(n).tolist()
    cached_batches = []
    for start in range(0, n, minibatch_size):
        idx = perm[start:start + minibatch_size]
        mb_steps = [steps[j] for j in idx]
        idx_t = torch.tensor(idx, dtype=torch.long, device=device)
        batch, cell_rows, play_slot = _build_sfnet_batch(
            mb_steps, device, dtype, packed=packed_input, host_index=host_index)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            ref = frozen_model(batch, cell_rows=cell_rows, play_slot=play_slot, with_aux=False)
        act_slot_t = torch.tensor([s["act_slot"] for s in mb_steps], dtype=torch.long, device=device)
        slot_legal_t = torch.from_numpy(np.stack([s["slot_legal"] for s in mb_steps])).to(device)
        old_lp_t = torch.tensor([s["logp"] for s in mb_steps], dtype=torch.float32, device=device)
        plays = [i for i, step in enumerate(mb_steps) if step["act_play"] > 0.5]
        playing = torch.tensor(plays, dtype=torch.long, device=device)
        using_ability = torch.tensor([i for i, step in enumerate(mb_steps) if step["family"] == 2],
                                     dtype=torch.long, device=device)
        c_mask = c_act = None
        if plays:
            c_mask = torch.from_numpy(np.stack([mb_steps[k]["legal_cells"] for k in plays])).to(device)
            c_act = torch.tensor([mb_steps[k]["act_cell"] for k in plays], dtype=torch.long, device=device)
        families = torch.tensor([s["family"] for s in mb_steps], device=device)
        pointers = torch.tensor(np.stack([s["ability_ptrs"] for s in mb_steps]), device=device)
        ability_slots = torch.tensor([s["ability_slot"] for s in mb_steps], device=device)
        family_legal = torch.stack((slot_legal_t.any(dim=1), (pointers >= 0).any(dim=1)), dim=1)
        cached_batches.append((batch, cell_rows, play_slot, ref, idx_t, families, act_slot_t,
                               slot_legal_t, old_lp_t, playing, c_mask, c_act,
                               pointers, ability_slots, family_legal, using_ability))

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    totals = torch.zeros(3, dtype=torch.float64, device=device)
    for _ in range(epochs):
        for (batch, cell_rows, play_slot, ref, idx_t, families, act_slot_t, slot_legal_t,
             old_lp_t, playing, c_mask, c_act, pointers, ability_slots, family_legal, using_ability) in cached_batches:
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp):
                out = learner_model(batch, cell_rows=cell_rows, play_slot=play_slot, with_aux=False)

                family_dist = _family_distribution(out["family"], family_legal, dt_scale)
                ref_dist = _family_distribution(ref["family"], family_legal, dt_scale)
                lp = family_dist.log_prob(families)
                ent = family_dist.entropy()
                kl = torch.distributions.kl_divergence(family_dist, ref_dist)

                selected = pointers[using_ability]
                if selected.numel():
                    indices = selected.clamp_min(0)
                    ability_dist = torch.distributions.Categorical(
                        logits=out["ability"][using_ability].float().gather(1, indices).masked_fill(selected < 0, -1e9))
                    ref_ability = torch.distributions.Categorical(
                        logits=ref["ability"][using_ability].float().gather(1, indices).masked_fill(selected < 0, -1e9))
                    lp[using_ability] += ability_dist.log_prob(ability_slots[using_ability])
                    ent[using_ability] += 0.25 * ability_dist.entropy()
                    kl[using_ability] += torch.distributions.kl_divergence(ability_dist, ref_ability)

                if playing.numel():
                    s_logits = out["slot"][playing].float().masked_fill(~slot_legal_t[playing], -1e9)
                    r_s_logits = ref["slot"][playing].float().masked_fill(~slot_legal_t[playing], -1e9)
                    s_dist = torch.distributions.Categorical(logits=s_logits)
                    r_s_dist = torch.distributions.Categorical(logits=r_s_logits)
                    lp = lp.clone()
                    lp[playing] = lp[playing] + s_dist.log_prob(act_slot_t[playing])
                    ent = ent.clone()
                    ent[playing] = ent[playing] + 0.25 * s_dist.entropy()
                    kl = kl.clone()
                    kl[playing] = kl[playing] + torch.distributions.kl_divergence(s_dist, r_s_dist)

                    if "cells" in out and c_mask is not None:
                        c_logits = out["cells"].float().masked_fill(~c_mask, -1e9)
                        r_c_logits = ref["cells"].float().masked_fill(~c_mask, -1e9)
                        c_dist = torch.distributions.Categorical(logits=c_logits)
                        r_c_dist = torch.distributions.Categorical(logits=r_c_logits)
                        lp[playing] = lp[playing] + c_dist.log_prob(c_act)
                        ent = ent.clone()
                        ent[playing] = ent[playing] + 0.10 * c_dist.entropy()
                        kl = kl.clone()
                        kl[playing] = kl[playing] + 0.50 * torch.distributions.kl_divergence(c_dist, r_c_dist)

                if updates == 0:
                    error = float((lp.detach() - old_lp_t).abs().max())
                    if error > 0.02 or not math.isfinite(error):
                        raise RuntimeError(f"PPO rollout/update log probability mismatch: {error:.5f}")
                    print(f"PPO probability check max error {error:.5f}", flush=True)
                ratio = torch.exp(lp - old_lp_t)
                mb_adv = adv_t[idx_t]
                s1 = ratio * mb_adv
                s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * mb_adv
                pi_loss = -torch.min(s1, s2).mean()
                v_loss = F.mse_loss(out["value"].float(), ret_t[idx_t])
                loss = pi_loss + 0.5 * v_loss - 0.01 * ent.mean() + 0.12 * kl.mean()
                loss = loss + auxiliary(aux_head,out["z"],labels[idx_t],card_count)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 1.0,error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()

            totals += torch.stack((pi_loss.detach(), v_loss.detach(), ent.detach().mean()))
            updates += 1
    tot_pi, tot_v, tot_ent = totals.tolist()

    learner_model.eval()
    return {
        "policy_loss": round(tot_pi / max(1, updates), 4),
        "value_loss": round(tot_v / max(1, updates), 4),
        "entropy": round(tot_ent / max(1, updates), 4),
    }


def load_ranked_pool(path, worker, vector, limit=100):
    entries = worker.tables.cards.entries
    names = json.loads((ROOT / "local-model/engine_names.json").read_text(encoding="utf-8"))["names"]
    vocab = {entry["card_key"] for entry in entries if entry.get("card_key")}
    base_rows = {entry["card_key"]: names.get(str(entry["native_gid"])) for entry in entries
                 if entry.get("card_key") and entry.get("native_gid") and entry.get("form") == 0}
    pool = []
    for source in json.loads(path.read_text(encoding="utf-8"))["decks"]:
        keys = source["cards"]
        if set(keys) == set(KEYS):
            continue
        if any(key not in vocab for key in keys):
            continue
        rows = [base_rows.get(key.removesuffix("-ev1").removesuffix("-hero")) for key in keys]
        if not all(rows) or len(set(rows)) != 8:
            continue
        flags = [1 if key.endswith("-ev1") else 2 if key.endswith("-hero") else 0 for key in keys]
        try:
            vector.reset([source["rank"]] * vector.count, rows, rows, flags, flags)
            if vector.dones.any():
                continue
            cards = worker.deck_cards(keys, 11)
        except (ValueError, KeyError):
            continue
        pool.append(dict(source, rows=rows, flags=flags, cards=cards))
        if len(pool) == limit:
            break
    if len(pool) != limit:
        raise ValueError(f"Expected {limit} supported ranked variants, found {len(pool)}")
    return pool


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "crforge-timing-rl")
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--install", type=Path, default=DEFAULT_INSTALL)
    parser.add_argument("--tables", type=Path, default=DEFAULT_TABLES)
    parser.add_argument("--pairs", type=int, default=16, help="Paired games in flight (2*pairs parallel CRForge envs)")
    parser.add_argument("--threads", type=int, default=8, help="JVM worker threads for CRForge")
    parser.add_argument("--torch-threads", type=int, default=8, help="PyTorch CPU threads")
    parser.add_argument("--decision-ticks", type=int, default=15, help="Ticks per decision step (15 = 0.75s)")
    parser.add_argument("--max-ticks", type=int, default=6400)
    parser.add_argument("--update-games", type=int, default=16, help="Completed games per PPO update")
    parser.add_argument("--no-quantize", action="store_true", help="Disable dynamic int8 quantization on SFNet linear layers")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"), help="Torch device for SFNet and PPO")
    parser.add_argument("--meta-pool", action="store_true", help="Mix 50%% meta decks into opponent matchups (from meta_decks.json)")
    parser.add_argument("--ranked-decks", type=Path, help="Sample both decks from the most-used CRForge-compatible ranked variants")
    parser.add_argument("--ranked-opponents", type=Path, help="Keep learner on Log Bait against mirrors and ranked decks")
    parser.add_argument("--ranked-pool-size", type=int, default=50)
    parser.add_argument("--pool-champion", action="store_true",
                        help="Track a champion for the validated pool without promoting the training opponent")
    parser.add_argument("--league-eval-games", type=int, default=400,
                        help="Independent seat-swapped games per ranked league promotion evaluation")
    parser.add_argument("--eval-seed", type=int, default=830170)
    parser.add_argument("--frozen-checkpoint", type=Path, help="Evaluation opponent weights")
    parser.add_argument("--preflight-decks", action="store_true", help="Validate the ranked pool without playing")
    parser.add_argument("--full-finetune", action="store_true", help="Fine-tune all 26M SFNet parameters (timing + card + 576-tile placement + value)")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--promote-winrate", type=float, default=0.0,
                        help="If > 0 (e.g. 0.58), snapshot & promote actor when recent 100-game winrate exceeds threshold")
    parser.add_argument("--evaluate-checkpoint", type=Path, help="Run frozen full-model matches without updates")
    parser.add_argument("--save-replays", action="store_true", help="Save each evaluation match as a CRForge replay")
    parser.add_argument("--games", type=int, help="Optional limit for a smoke test")
    parser.add_argument("--profile-stages", action="store_true", help="Report observation, inference, PPO and remaining wall times")
    parser.add_argument("--host-index", action="store_true", help="Build token indices on the CPU to avoid CUDA synchronizations")
    parser.add_argument("--sparse-cells", action="store_true", help="Decode placement logits only for legal hand slots")
    parser.add_argument("--snapshot-seconds", type=int, default=1200)
    parser.add_argument("--stop-after-batch-file", type=Path,
                        help="Stop after the next checkpoint if this file exists")
    parser.add_argument("--tf32", action="store_true", help="Allow TF32 CUDA matrix multiplies")
    parser.add_argument("--cuda-amp", action="store_true", help="Use FP16 for CUDA rollout and PPO forwards")
    parser.add_argument("--prep-threads", type=int, default=0, help="Reuse this many CPU observation workers")
    parser.add_argument("--packed-rollout", action="store_true", help="Batch only active seats and collect one output buffer per policy")
    parser.add_argument("--packed-input", action="store_true", help="Combine GPU transfers by dtype for rollout and PPO")
    parser.add_argument("--ppo-epochs", type=int, choices=(1, 2), default=2,
                        help="Full-model update passes over each batch of trajectories")
    parser.add_argument("--ppo-minibatch", type=int, default=64,
                        help="Full-model PPO observations per optimizer step (CUDA minimum: 256)")
    args = parser.parse_args()
    if args.snapshot_seconds < 1:
        parser.error("--snapshot-seconds must be positive")
    if args.sparse_cells and not args.host_index:
        parser.error("--sparse-cells requires --host-index")
    if args.host_index and (not args.packed_rollout or args.evaluate_checkpoint):
        parser.error("--host-index requires packed training rollouts")
    if args.packed_input and not args.packed_rollout:
        parser.error("--packed-input requires --packed-rollout")
    if args.ppo_minibatch < 1:
        parser.error("--ppo-minibatch must be positive")
    if args.ranked_decks and (args.meta_pool or not args.full_finetune):
        parser.error("--ranked-decks requires --full-finetune and its own matchmaking mode")
    if args.ranked_opponents and (args.meta_pool or args.ranked_decks or not args.full_finetune):
        parser.error("--ranked-opponents requires --full-finetune and its own matchmaking mode")
    if args.lr is None:
        args.lr = 1e-5 if args.full_finetune else 3e-4

    args.out.mkdir(parents=True, exist_ok=True)
    if args.save_replays:
        if not args.evaluate_checkpoint:
            parser.error("--save-replays requires --evaluate-checkpoint")
        replay_dir = args.out / "replays"
        replay_dir.mkdir(exist_ok=True)
    torch.set_num_threads(args.torch_threads)
    torch.manual_seed(40806)

    use_device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")
    if args.tf32:
        if use_device.type != "cuda":
            parser.error("--tf32 requires CUDA")
        torch.set_float32_matmul_precision("high")
    else:
        torch.set_float32_matmul_precision("highest")
    if use_device.type == "cuda":
        precision = "FP16 autocast" if args.cuda_amp else "TF32" if args.tf32 else "strict FP32"
        print(f"CUDA precision: {precision}", flush=True)
    if args.cuda_amp and (use_device.type != "cuda" or not args.full_finetune):
        parser.error("--cuda-amp requires CUDA full-model training")

    if not args.full_finetune:
        parser.error("This mirror trainer requires --full-finetune")
    if args.meta_pool or args.ranked_decks:
        parser.error("This trainer keeps the learner on Log Bait")
    if args.ranked_opponents and args.pairs % 4:
        parser.error("The ranked league needs a multiple of four pairs for the 25/75 mix")
    if args.ranked_pool_size < 1:
        parser.error("The ranked deck pool size must be positive")
    if args.frozen_checkpoint and not args.evaluate_checkpoint:
        parser.error("--frozen-checkpoint requires --evaluate-checkpoint")
    if args.pool_champion and (not args.ranked_opponents or args.promote_winrate or args.evaluate_checkpoint
                               or args.league_eval_games < 400 or args.league_eval_games % 8):
        parser.error("--pool-champion requires ranked training and at least 400 evaluation games in multiples of eight")
    if args.preflight_decks and not args.ranked_opponents:
        parser.error("--preflight-decks requires --ranked-opponents")
    if args.ranked_opponents and args.promote_winrate and (
        args.league_eval_games < 400 or args.league_eval_games % 8
    ):
        parser.error("Promotable ranked runs need an evaluation of at least 400 games in multiples of eight")

    # Load frozen seed policy once in memory
    worker = sf_worker.Worker()
    worker.load(str(args.base))
    model = worker.model.to(use_device)
    model.eval()
    if use_device.type == "cpu" and not args.no_quantize and not args.full_finetune:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            model = torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
        model.eval()
    tables = worker.tables
    deck_cards = worker.deck_cards(KEYS, 11)
    opp_pool = [{"name": "Log Bait Mirror", "rows": CRFORGE_DECK, "flags": FORMS, "cards": deck_cards}]
    if args.meta_pool:
        for candidate in (HERE / "meta_decks.json", ROOT / "log" / "training" / "goblin-barrel" / "meta_decks.json"):
            if candidate.is_file():
                meta = json.loads(candidate.read_text(encoding="utf-8"))
                for opp in meta.get("opponents", []):
                    try:
                        opp_pool.append({
                            "name": opp["name"],
                            "rows": opp["rows"],
                            "flags": opp["flags"],
                            "cards": worker.deck_cards(opp["keys"], 11),
                        })
                    except Exception:
                        pass
                break
    pop = tables.tok.population_id(1) if hasattr(tables.tok, "population_id") else 1
    p_param = next(model.parameters())
    device, dtype = p_param.device, p_param.dtype

    opp_device = torch.device("cuda:1") if (args.full_finetune and device.type == "cuda" and torch.cuda.device_count() > 1) else device
    if args.full_finetune:
        learner_model = copy.deepcopy(model).to(device)
        learner_model.eval()
        opp_model = copy.deepcopy(model).to(opp_device)
        opp_model.eval()
    if not args.full_finetune or not args.ranked_opponents or not args.packed_rollout or args.evaluate_checkpoint:
        parser.error("Dual training requires packed full PPO with a ranked pool")
    if device != opp_device:
        opp_model = opp_model.to(device)
        opp_device = device
    games = wins = losses = draws = generation = 0
    n_envs = args.pairs * 2
    vector = VectorBattle(
        n_envs,
        args.threads,
        install=args.install,
        tables=args.tables,
        config=LadderConfig(
            decision_ticks=args.decision_ticks,
            level=11,
            tower_level=11,
            max_ticks=args.max_ticks,
            mask_version=1,
            arena="Arena1" if args.save_replays else None,
        ),
        fields=False,
    )
    adapter = Adapter(vector.metadata)
    ranked_pool = load_ranked_pool(args.ranked_decks, worker, vector) if args.ranked_decks else []
    if args.ranked_opponents:
        opp_pool.extend(load_ranked_pool(args.ranked_opponents, worker, vector, limit=args.ranked_pool_size))
    league = League(args,[learner_model,opp_model],vector,opp_pool,adapter)
    games,wins,losses,draws = (league.saved[k] for k in ("games","wins","losses","draws"))
    logged_pool = opp_pool[1:] if args.ranked_opponents else ranked_pool
    if logged_pool:
        pool_path = args.out / "deck-pool.json"
        pool_data = [{k: v for k, v in deck.items() if k != "cards"} for deck in logged_pool]
        if games and (not pool_path.exists() or json.loads(pool_path.read_text(encoding="utf-8")) != pool_data):
            raise ValueError("Resume requires the original validated deck pool")
        pool_path.write_text(json.dumps(pool_data, indent=2), encoding="utf-8")
        print(f"Loaded {len(logged_pool)} ranked deck variants", flush=True)
    if args.preflight_decks:
        return
    idx_map = {k: vector.schema.header[k][0] for k in set(TOWER_FIELDS) | {"tick", "elixir", "crowns", "crowns_enemy", "overtime"}}
    recent_rewards: deque[int] = deque(maxlen=100)
    progress_path = args.out / "progress.jsonl"
    promotion_windows = {False: deque(maxlen=50), True: deque(maxlen=50)}
    if progress_path.exists():
        committed = {}
        for line in progress_path.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row["game"] <= games:
                committed[row["game"]] = line
        tmp = progress_path.with_suffix(".tmp")
        tmp.write_text("".join(line+"\n" for line in committed.values()))
        tmp.replace(progress_path)
    end_games = None if args.games is None else games + args.games
    seed_base = args.eval_seed if args.evaluate_checkpoint else 40806
    rng = np.random.default_rng(seed_base + games)
    eval_rank_order = []
    if args.ranked_opponents and args.evaluate_checkpoint:
        deck_rng = np.random.default_rng(seed_base)
        needed = (args.games or n_envs) * 3 // 8
        while len(eval_rank_order) < needed:
            eval_rank_order.extend(deck_rng.permutation(np.arange(1, len(opp_pool))).tolist())

    with ExitStack() as stack:
        stack.callback(vector.close)
        prep_workers = (stack.enter_context(ThreadPoolExecutor(max_workers=args.prep_threads))
                        if args.prep_threads > 1 else None)
        gpu_workers = (stack.enter_context(ThreadPoolExecutor(max_workers=2))
                       if args.full_finetune and opp_device != device else None)
        progress = stack.enter_context(progress_path.open("a", encoding="utf-8"))
        try:
            while end_games is None or games < end_games:
                ability_counts = {True: 0, False: 0}
                batch_t0 = time.perf_counter()
                if args.profile_stages and device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                prep_seconds = inference_seconds = 0.0
                pair_idx = games // 2
                seeds = [seed_base + pair_idx + p for p in range(args.pairs) for _ in (0, 1)]
                learner_seats = [i % 2 for i in range(n_envs)]
                (learner_model,opp_model),opp_choices=league.begin(seeds)
                rng = np.random.default_rng(seed_base+games)
                torch.manual_seed(seed_base+games)
                counter_traj=[[] for _ in range(n_envs)]
                decks0 = [CRFORGE_DECK if learner_seats[i] == 0 else opp_choices[i]["rows"] for i in range(n_envs)]
                decks1 = [CRFORGE_DECK if learner_seats[i] == 1 else opp_choices[i]["rows"] for i in range(n_envs)]
                flags0 = [FORMS if learner_seats[i] == 0 else opp_choices[i]["flags"] for i in range(n_envs)]
                flags1 = [FORMS if learner_seats[i] == 1 else opp_choices[i]["flags"] for i in range(n_envs)]

                if ranked_pool:
                    match_rng = np.random.default_rng(seed_base + games)
                    sampled = match_rng.choice(len(ranked_pool), (args.pairs, 2),
                                               p=np.asarray([d["uses"] for d in ranked_pool], dtype=float) /
                                               sum(d["uses"] for d in ranked_pool))
                    ranked_choices = [[ranked_pool[pair[side]] for pair in sampled for _ in range(2)]
                                      for side in (0, 1)]
                    decks0, decks1 = [[deck["rows"] for deck in side] for side in ranked_choices]
                    flags0, flags1 = [[deck["flags"] for deck in side] for side in ranked_choices]
                vector.set_autoreset(False)
                vector.reset(seeds, decks0, decks1, flags0, flags1)
                if logged_pool and vector.dones.any():
                    raise RuntimeError("A validated ranked matchup failed to initialize")

                # Advance to first playable tick (100)
                warmup_steps = max(0, 100 // args.decision_ticks)
                for _ in range(warmup_steps):
                    vector.step(np.zeros((n_envs, 2), dtype=np.int32))

                # Initialize SeatAdapters for all (env, seat)
                seat_adapters: list[list[sf_worker.EA.SeatAdapter]] = []
                for i in range(n_envs):
                    row_adapters = []
                    for s in (0, 1):
                        s_cards = deck_cards if s == learner_seats[i] else opp_choices[i]["cards"]
                        if ranked_pool:
                            s_cards = ranked_choices[s][i]["cards"]
                        raw0, towers0 = adapter.raw_board(vector.observations[i, s])
                        sa = sf_worker.EA.SeatAdapter(
                            s, s_cards, tables, population=pop, level=11,
                            variant="emu", seed=seeds[i], name=f"e{i}s{s}", client_rules={},
                        )
                        sa.start(raw0, towers0)
                        row_adapters.append(sa)
                    seat_adapters.append(row_adapters)

                if args.full_finetune and args.evaluate_checkpoint:
                    state_l = learner_model.initial_state(n_envs, device=device, dtype=dtype)
                    state_o = opp_model.initial_state(n_envs, device=opp_device, dtype=dtype)
                elif not args.full_finetune:
                    state = model.initial_state(n_envs * 2, device=device, dtype=dtype)
                trajectories: list[list[dict]] = [[] for _ in range(n_envs)]
                hp_fields = [idx_map[k] for k in TOWER_FIELDS]
                seat_indices = np.array(learner_seats)
                prev_hp = margins(vector.observations,seat_indices,hp_fields)
                prev_crowns = np.zeros(n_envs)
                active = list(range(n_envs))
                batch_ticks = 0

                while active:
                    league.before(vector,active,prev_hp)
                    # 1. Build tokens for all active (env, seat) pairs, skipping make_row when no card is legal
                    tok_list = []
                    threats = []
                    threat_map: dict[tuple[int, int], int] = {}
                    row_cache: dict[tuple[int, int], dict] = {}
                    slot_idx_map = []
                    cur_tick = 0
                    any_legal = False

                    legal = vector.masks[:,:,1:].any(axis=2)
                    buttons = vector.masks[:,:,vector.schema.first_ability:].astype(bool)
                    def _prep_env(i: int):
                        env_res = []
                        for s in (0,1):
                            ability_mask = buttons[i,s]
                            has_legal = legal[i,s]
                            try:
                                raw, _ = adapter.raw_board(vector.observations[i, s])
                            except ConversionError:
                                raw = None
                            t_val = int(vector.observations[i, s, idx_map["tick"]])
                            sa = seat_adapters[i][s]
                            if raw is not None:
                                sa.observe(t_val, raw)
                            if i in league.replaying or not has_legal or raw is None:
                                env_res.append((s, t_val, None, 0, False))
                                continue
                            threat = bool(sf_worker.EA.WS.threat(raw, s, tables.card_cast)) if raw is not None else False
                            r = sa.make_row(
                                kind=sf_worker.EA.FAMILY_WAIT,
                                stratum=sf_worker.EA.S.STRATUM_THREAT if threat else sf_worker.EA.S.STRATUM_BASE,
                                weight=sf_worker.EA.WS.WEIGHT["threat" if threat else "base"],
                                threat=threat,
                            )
                            sa.rows.clear()
                            token_row = r["tokens"]["row"]
                            units = adapter.field(vector.observations[i, s], "ability_unit")
                            ability_ready = np.zeros_like(token_row["ability_ready"])
                            token_ids = token_row["ent_uid"][0, :ability_ready.shape[1]]
                            pointers = np.full(len(ability_mask), -1, dtype=np.int64)
                            # Explicitly bind the engine button to its own caster token.
                            for button, unit in enumerate(units):
                                if unit < 0:
                                    continue
                                indices = np.flatnonzero(token_ids == unit + 5000000)
                                if not indices.size:
                                    continue
                                pointer = int(indices[0])
                                features = r["tokens"]["groups"]["ENTITY"]["feat"]
                                entity = sf_worker.EA.S.ENTITY
                                features[0, pointer, entity.column("ability_capable")] = 1
                                features[0, pointer, entity.column("ability_ready")] = ability_mask[button]
                                if ability_mask[button]:
                                    pointers[button] = pointer
                                    ability_ready[0, pointer] = True
                            token_row["ability_ready"] = ability_ready
                            r["ability_ptrs"] = pointers
                            env_res.append((s, t_val, r, int(threat), True))
                        return i, env_res

                    prep_start = time.perf_counter()
                    if args.prep_threads == 1:
                        prep_results = [_prep_env(i) for i in active]
                    elif prep_workers is not None:
                        prep_results = list(prep_workers.map(_prep_env, active))
                    else:
                        with ThreadPoolExecutor(max_workers=min(4, max(1, len(active)))) as prep_pool:
                            prep_results = list(prep_pool.map(_prep_env, active))
                    prep_seconds += time.perf_counter() - prep_start

                    for i, env_res in prep_results:
                        for s, t_val, r, t_int, has_legal in env_res:
                            cur_tick = t_val
                            if has_legal and r is not None:
                                any_legal = True
                                tok_list.append(r["tokens"])
                                threats.append(t_int)
                                threat_map[(i, s)] = t_int
                                row_cache[(i, s)] = r
                                slot_idx_map.append((i, s))

                    actions = np.zeros((n_envs,2),dtype=np.int32)
                    if any_legal:
                        inference_start = time.perf_counter()
                        def infer(player,seats):
                            return _packed_rollout(player,row_cache,threat_map,seats,device,dtype,
                                False,True,True,args.sparse_cells)
                        out_l=infer(learner_model,learner_seats)
                        out_o=infer(opp_model,1-seat_indices)
                        l_fam_np,l_slot_np,l_cells_np=(out_l[k] for k in ("family","slot","cells"))
                        o_fam_np,o_slot_np,o_cells_np=(out_o[k] for k in ("family","slot","cells"))
                        inference_seconds += time.perf_counter() - inference_start

                        for i in active:
                            ls = learner_seats[i]
                            for s in (0, 1):
                                is_learner = (s == ls)
                                if (i, s) not in row_cache:
                                    continue
                                mask = vector.masks[i, s]
                                play_masks = mask[1:vector.schema.first_ability].reshape(4, 576).astype(bool)
                                slot_legal = play_masks.any(axis=1) & row_cache[(i, s)]["tokens"]["row"]["slot_legal"][0].astype(bool)
                                fam_logits = l_fam_np[i] if is_learner else o_fam_np[i]
                                slot_logits = l_slot_np[i] if is_learner else o_slot_np[i]
                                cell_row = l_cells_np[i] if is_learner else o_cells_np[i]
                                pointers = row_cache[(i, s)]["ability_ptrs"]
                                can_play, can_use = slot_legal.any(), (pointers >= 0).any()
                                if not (can_play or can_use):
                                    continue
                                rates = np.exp(np.clip(fam_logits[1:] - fam_logits[0], -20, 6))
                                rates *= (can_play, can_use)
                                total_rate = float(rates.sum())
                                act_prob = -math.expm1(-total_rate * (args.decision_ticks / 10.0))
                                act_rates = rates.astype(np.float64) / total_rate
                                probs_family = np.r_[1.0 - act_prob, act_prob * act_rates]
                                probs_family /= probs_family.sum()
                                family = int(rng.choice(3, p=probs_family))
                                p_act = family == 1
                                lp = math.log(max(float(probs_family[family]), 1e-7))
                                s_act = cell = ability_slot = 0
                                legal_cells = None
                                if family == 2:
                                    logits = (out_l if is_learner else out_o)["ability"][i]
                                    legal_logits = np.where(pointers >= 0, logits[pointers.clip(min=0)], -1e9)
                                    probabilities = np.exp(legal_logits - legal_logits.max(), dtype=np.float64)
                                    probabilities /= probabilities.sum()
                                    ability_slot = int(rng.choice(len(pointers), p=probabilities))
                                    lp += math.log(max(float(probabilities[ability_slot]), 1e-7))
                                    actions[i, s] = vector.schema.first_ability + ability_slot
                                    ability_counts[s == ls] += 1
                                else:
                                    if p_act:
                                        masked_s = np.where(slot_legal, slot_logits, -1e9)
                                        masked_s = masked_s - np.max(masked_s)
                                        probs_s = np.exp(masked_s)
                                        probs_s /= probs_s.sum()
                                        s_act = int(np.argmax(probs_s)) if args.evaluate_checkpoint else int(rng.choice(4, p=probs_s))
                                        lp += float(np.log(probs_s[s_act] + 1e-8))
                                        legal_cells = play_masks[s_act]
                                        if not args.evaluate_checkpoint:
                                            masked_c = np.where(legal_cells, cell_row[s_act], -1e9)
                                            masked_c = masked_c - np.max(masked_c)
                                            probs_c = np.exp(masked_c)
                                            probs_c /= probs_c.sum()
                                            cell = int(rng.choice(576, p=probs_c))
                                            lp += float(np.log(probs_c[cell] + 1e-8))
                                        else:
                                            cell = int(np.argmax(np.where(legal_cells, cell_row[s_act], -1e9)))
                                        actions[i, s] = vector.schema.play(s_act, cell % 18, cell // 18)
                                        deck_idx = int(row_cache[(i, s)]["row"]["hand_deck"][0][s_act])
                                        seat_adapters[i][s].on_own_scheduled({
                                            "owner": s, "kind": "play", "tap": cur_tick, "D": cur_tick + 20,
                                            "source_index": len(seat_adapters[i][s].own_cmds),
                                            "deck_index": deck_idx, "x": (cell % 18) * 1000 + 500, "y": (cell // 18) * 1000 + 500,
                                        })
                                    else:
                                        s_act = cell = 0
                                        legal_cells = None

                                role = int(not is_learner)
                                priv = league.observe(i,s,vector.observations[i],family,s_act,cur_tick,role)
                                if league.train[role]:
                                    (trajectories if is_learner else counter_traj)[i].append({
                                        "priv": priv,
                                        "tok": row_cache[(i, s)]["tokens"],
                                        "threat": threat_map[(i,s)],
                                        "family": family,
                                        "ability_ptrs": pointers,
                                        "ability_slot": ability_slot,
                                        "tick": cur_tick,
                                        "slot_legal": slot_legal.astype(bool),
                                        "legal_cells": legal_cells if legal_cells is not None else np.zeros(576, dtype=bool),
                                        "act_play": float(p_act),
                                        "act_slot": s_act,
                                        "act_cell": cell,
                                        "logp": lp,
                                        "value": float((out_l if is_learner else out_o)["value"][i]),
                                        "reward": 0.0,
                                    })
                    for i in league.replaying:
                        action = league.prefix[i//2]["actions"][len(league.traces)][i%2]
                        for side,code in enumerate(action):
                            if 0 < code < vector.schema.first_ability:
                                slot,cell = divmod(code-1,576)
                                sa = seat_adapters[i][side]
                                hand = adapter.field(vector.observations[i,side],"hand_card")
                                deck = adapter.field(vector.observations[i,side],"deck")
                                sa.on_own_scheduled(dict(owner=side,kind="play",tap=cur_tick,D=cur_tick+20,
                                    source_index=len(sa.own_cmds),deck_index=deck.index(hand[slot]),
                                    x=(cell%18)*1000+500,y=(cell//18)*1000+500))
                        actions[i] = action
                    league.actions(actions)
                    vector.step(actions)
                    batch_ticks += args.decision_ticks

                    next_active = []
                    hp = margins(vector.observations,seat_indices,hp_fields)
                    views = vector.observations[np.arange(n_envs),seat_indices]
                    crowns = views[:,idx_map['crowns']] - views[:,idx_map['crowns_enemy']]
                    shaped = .15*(hp-prev_hp)+.30*(crowns-prev_crowns)
                    prev_hp,prev_crowns = hp,crowns
                    for i in active:
                        ls=learner_seats[i]
                        shaping=float(shaped[i])
                        if trajectories[i]:
                            trajectories[i][-1]["reward"] += shaping
                        if counter_traj[i]:
                            counter_traj[i][-1]["reward"] -= shaping

                        if vector.dones[i]:
                            info = vector.seat_info(i, ls)
                            winner = info["winner"]
                            if info["fault"] != "none":
                                terminal = 0.0
                                outcome = 0
                            elif winner in (vector.schema.winner_draw, vector.schema.winner_none):
                                terminal = 0.0
                                outcome = 0
                            elif winner == ls:
                                terminal = 1.0
                                outcome = 1
                            else:
                                terminal = -1.0
                                outcome = -1
                            if trajectories[i]:
                                trajectories[i][-1]["reward"] += terminal
                            if counter_traj[i]:
                                counter_traj[i][-1]["reward"] -= terminal
                            league.finish(i,outcome,info,[trajectories,counter_traj])
                            games += 1
                            wins += int(outcome > 0)
                            losses += int(outcome < 0)
                            draws += int(outcome == 0)
                            promotion_eligible = info["fault"] == "none" and winner != vector.schema.winner_none
                            if promotion_eligible:
                                recent_rewards.append(outcome)
                            elif info["fault"] != "none":
                                trajectories[i].clear()
                            if not args.ranked_opponents or promotion_eligible:
                                promotion_windows[opp_choices[i] is not opp_pool[0]].append(outcome)
                            rec = {
                                "game": games, "mode": league.mode, "old": league.old,
                                "seed": seeds[i],
                                "learner_seat": ls,
                                "crowns": [info["crowns"], info["crowns_enemy"]] if ls == 0 else [info["crowns_enemy"], info["crowns"]],
                                "reward": outcome,
                                "tick": info["tick"],
                                "fault": info["fault"],
                                "promotion_eligible": promotion_eligible,
                                "wins": wins,
                                "losses": losses,
                                "draws": draws,
                                "generation": generation,
                                "decision_ticks": args.decision_ticks,
                                "ppo_epochs": args.ppo_epochs,
                            }
                            if args.ranked_opponents:
                                rec.update(opponent_rank=opp_choices[i].get("rank"), promotion_eligible=promotion_eligible)
                            if ranked_pool:
                                rec["deck_ranks"] = [ranked_choices[s][i]["rank"] for s in (0, 1)]
                            if args.save_replays:
                                replay = replay_dir / f"game-{games:02d}-seed-{seeds[i]}-learner-seat-{ls}.json"
                                replay.write_text(vector.replay_json(i), encoding="utf-8")
                            progress.write(json.dumps(rec) + "\n")
                            progress.flush()
                            vector.reset_env(i, seeds[i])
                        else:
                            next_active.append(i)
                    active = next_active

                ppo_start=time.perf_counter()
                for role,rollouts in enumerate((trajectories,counter_traj)):
                    if league.train[role]:
                        print("Training",("Hyper","Counter")[role],sum(map(len,rollouts)),"decisions",flush=True)
                        ppo_stats=_ppo_update_full(league.models[role],model,league.optim[role],rollouts,
                            dt_scale=args.decision_ticks/10,epochs=args.ppo_epochs,
                            minibatch_size=args.ppo_minibatch,packed_input=True,host_index=True,
                            aux_head=league.heads[role],card_count=league.cards)
                        league.optim[role].zero_grad(set_to_none=True)
                elapsed = time.perf_counter() - batch_t0
                if args.profile_stages:
                    ppo_seconds = time.perf_counter() - ppo_start
                    print(f"Stages | observations={prep_seconds:.2f}s inference={inference_seconds:.2f}s "
                          f"ppo={ppo_seconds:.2f}s other={elapsed-prep_seconds-inference_seconds-ppo_seconds:.2f}s "
                          f"total={elapsed:.2f}s", flush=True)
                gps = n_envs / max(1e-6, elapsed)
                tps = (n_envs * batch_ticks) / max(1e-6, elapsed)
                print(f"Ability taps | learner={ability_counts[True]} Counter={ability_counts[False]}", flush=True)
                wr = wins / max(1, games)
                recent_wr = sum(r > 0 for r in recent_rewards) / max(1, len(recent_rewards))

                league.commit(games,wins,losses,draws)
                print(f"games={games} | W/L/D={wins}/{losses}/{draws} | {gps:.3f} games/s",flush=True)
                if games//10000 > (games-n_envs)//10000:
                    break
                if args.stop_after_batch_file and args.stop_after_batch_file.is_file():
                    print("Stop requested. Latest checkpoint committed.", flush=True)
                    break
        except KeyboardInterrupt:
            print("Stopped cleanly after last saved batch.", flush=True)


if __name__ == "__main__":
    main()
