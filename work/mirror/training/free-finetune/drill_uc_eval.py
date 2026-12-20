"""Fast vectorized PPO self-play in CRForge using bait40806 (SFNet) against itself."""

from __future__ import annotations

import argparse
import math
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import copy
import json
import os
import sim_card_events as events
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


class ResidualPolicyNet(nn.Module):
    """Lightweight PPO Actor-Critic on top of SFNet latent z + scalar battle features."""

    def __init__(self, d_model: int, extra_dim: int = 18, hidden: int = 192) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.LayerNorm(d_model + extra_dim),
            nn.Linear(d_model + extra_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.play_delta = nn.Linear(hidden, 1)
        self.slot_delta = nn.Linear(hidden, 4)
        self.value_head = nn.Linear(hidden, 1)
        # Zero-init residual heads so step 0 starts at exact parity with frozen 40806.
        nn.init.zeros_(self.play_delta.weight)
        nn.init.zeros_(self.play_delta.bias)
        nn.init.zeros_(self.slot_delta.weight)
        nn.init.zeros_(self.slot_delta.bias)
        nn.init.zeros_(self.value_head.weight)
        nn.init.zeros_(self.value_head.bias)

    def forward(self, z: torch.Tensor, extra: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(torch.cat([z, extra], dim=-1))
        return self.play_delta(h).squeeze(-1), self.slot_delta(h), self.value_head(h).squeeze(-1)


def _checkpoint(path: Path, actor: nn.Module, optimizer: torch.optim.Optimizer,
                games: int, wins: int, losses: int, draws: int, generation: int,
                *, full_finetune: bool = False, include_optimizer: bool = True,
                base_name: str = DEFAULT_BASE.name) -> None:
    tmp = path.with_suffix(".tmp")
    payload = {
        "base": base_name,
        "games": games,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "generation": generation,
        "full_finetune": full_finetune,
    }
    if include_optimizer:
        payload["optimizer"] = optimizer.state_dict()
    if full_finetune:
        payload["model_ema"] = actor.state_dict()
        payload["model_config"] = actor.cfg.__dict__ if hasattr(actor, "cfg") else None
        payload["vocab_extension"] = sf_worker.VOCAB_EXTENSION
    else:
        payload["residual_actor"] = actor.state_dict()
    torch.save(payload, tmp)
    tmp.replace(path)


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


def _own_tower_metrics(row, indices):
    if not globals().get("report_own_tower_damage", False):
        return {}
    return {"own_tower_damage": sum(
        1.0 - float(np.clip(row[indices[f"own_{tower}_hp"]] /
                           max(1, row[indices[f"own_{tower}_max_hp"]]), 0, 1))
        for tower in ("king", "left", "right")
    )}


def _tower_margin(obs_row: np.ndarray, idx_map: dict[str, int]) -> tuple[float, float, float]:
    own_ratio = sum(
        float(obs_row[idx_map[f"own_{t}_hp"]]) / max(1.0, float(obs_row[idx_map[f"own_{t}_max_hp"]]))
        for t in ("king", "left", "right")
    )
    enemy_ratio = sum(
        float(obs_row[idx_map[f"enemy_{t}_hp"]]) / max(1.0, float(obs_row[idx_map[f"enemy_{t}_max_hp"]]))
        for t in ("king", "left", "right")
    )
    crowns_diff = float(obs_row[idx_map["crowns"]] - obs_row[idx_map["crowns_enemy"]])
    return own_ratio - enemy_ratio, crowns_diff, own_ratio


def _extract_extra_features(
    obs_row: np.ndarray,
    idx_map: dict[str, int],
    family_logits: np.ndarray,
    slot_logits: np.ndarray,
    base_value: float,
    max_ticks: int,
) -> np.ndarray:
    elixir = float(obs_row[idx_map["elixir"]]) / 100000.0
    tick_frac = float(obs_row[idx_map["tick"]]) / float(max_ticks)
    overtime = float(obs_row[idx_map["overtime"]] > 0)
    crowns_own = float(obs_row[idx_map["crowns"]]) / 3.0
    crowns_enemy = float(obs_row[idx_map["crowns_enemy"]]) / 3.0
    hp_ratios = [
        float(obs_row[idx_map[f"{side}_{t}_hp"]]) / max(1.0, float(obs_row[idx_map[f"{side}_{t}_max_hp"]]))
        for side in ("own", "enemy")
        for t in ("king", "left", "right")
    ]
    play_adv = float(family_logits[1] - family_logits[0])
    ab_adv = float(family_logits[2] - family_logits[0])
    slot_norm = np.clip(slot_logits - np.max(slot_logits), -10.0, 0.0) / 10.0
    return np.array(
        [elixir, tick_frac, overtime, crowns_own, crowns_enemy, *hp_ratios, play_adv, ab_adv, float(base_value), *slot_norm.tolist()],
        dtype=np.float32,
    )


def _hazard_prob_torch(logits: torch.Tensor, dt_scale: float) -> torch.Tensor:
    rate = torch.exp(logits.clamp(-20.0, 6.0)) * float(dt_scale)
    return (1.0 - torch.exp(-rate)).clamp(1e-6, 1.0 - 1e-6)


def _ppo_update(
    actor: ResidualPolicyNet,
    optimizer: torch.optim.Optimizer,
    trajectories: list[list[dict]],
    dt_scale: float = 1.5,
    gamma: float = 0.995,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    epochs: int = 4,
    minibatch_size: int = 512,
) -> dict[str, float]:
    all_z, all_extra, all_base_play, all_base_slot = [], [], [], []
    all_slot_legal, all_act_play, all_act_slot, all_old_lp = [], [], [], []
    all_adv, all_ret = [], []

    for traj in trajectories:
        if not traj:
            continue
        T = len(traj)
        rewards = np.array([step["reward"] for step in traj], dtype=np.float32)
        values = np.array([step["value"] for step in traj], dtype=np.float32)
        adv = np.zeros(T, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(T)):
            next_v = 0.0 if t == T - 1 else values[t + 1]
            delta = rewards[t] + gamma * next_v - values[t]
            last_gae = delta + gamma * gae_lambda * last_gae
            adv[t] = last_gae
        ret = adv + values
        for t, step in enumerate(traj):
            all_z.append(step["z"])
            all_extra.append(step["extra"])
            all_base_play.append(step["base_play"])
            all_base_slot.append(step["base_slot"])
            all_slot_legal.append(step["slot_legal"])
            all_act_play.append(step["act_play"])
            all_act_slot.append(step["act_slot"])
            all_old_lp.append(step["logp"])
            all_adv.append(adv[t])
            all_ret.append(ret[t])

    if not all_adv:
        return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

    device = next(actor.parameters()).device
    z_t = torch.from_numpy(np.stack(all_z)).to(device)
    extra_t = torch.from_numpy(np.stack(all_extra)).to(device)
    base_play_t = torch.tensor(all_base_play, dtype=torch.float32, device=device)
    base_slot_t = torch.from_numpy(np.stack(all_base_slot)).to(device)
    slot_legal_t = torch.from_numpy(np.stack(all_slot_legal)).to(device)
    act_play_t = torch.tensor(all_act_play, dtype=torch.float32, device=device)
    act_slot_t = torch.tensor(all_act_slot, dtype=torch.long, device=device)
    old_lp_t = torch.tensor(all_old_lp, dtype=torch.float32, device=device)
    adv_t = torch.tensor(all_adv, dtype=torch.float32, device=device)
    ret_t = torch.tensor(all_ret, dtype=torch.float32, device=device)
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std(unbiased=False) + 1e-6)

    n = len(all_adv)
    actor.train()
    tot_pi = tot_v = tot_ent = 0.0
    updates = 0
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, minibatch_size):
            idx = perm[start:start + minibatch_size]
            p_delta, s_delta, val = actor(z_t[idx], extra_t[idx])
            play_logits = base_play_t[idx] + p_delta
            play_dist = torch.distributions.Bernoulli(probs=_hazard_prob_torch(play_logits, dt_scale))
            base_play_dist = torch.distributions.Bernoulli(probs=_hazard_prob_torch(base_play_t[idx], dt_scale))
            lp = play_dist.log_prob(act_play_t[idx])
            ent = play_dist.entropy()
            kl = torch.distributions.kl_divergence(play_dist, base_play_dist)

            playing = act_play_t[idx] > 0.5
            if playing.any():
                s_logits = (base_slot_t[idx][playing] + s_delta[playing]).masked_fill(~slot_legal_t[idx][playing], -1e9)
                b_s_logits = base_slot_t[idx][playing].masked_fill(~slot_legal_t[idx][playing], -1e9)
                s_dist = torch.distributions.Categorical(logits=s_logits)
                b_s_dist = torch.distributions.Categorical(logits=b_s_logits)
                lp = lp.clone()
                lp[playing] = lp[playing] + s_dist.log_prob(act_slot_t[idx][playing])
                ent = ent.clone()
                ent[playing] = ent[playing] + 0.25 * s_dist.entropy()
                kl = kl.clone()
                kl[playing] = kl[playing] + torch.distributions.kl_divergence(s_dist, b_s_dist)

            ratio = torch.exp(lp - old_lp_t[idx])
            s1 = ratio * adv_t[idx]
            s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t[idx]
            pi_loss = -torch.min(s1, s2).mean()
            v_loss = F.mse_loss(val, ret_t[idx])
            loss = pi_loss + 0.5 * v_loss - 0.01 * ent.mean() + 0.12 * kl.mean()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            optimizer.step()

            tot_pi += float(pi_loss.detach())
            tot_v += float(v_loss.detach())
            tot_ent += float(ent.mean().detach())
            updates += 1

    actor.eval()
    return {
        "policy_loss": round(tot_pi / max(1, updates), 4),
        "value_loss": round(tot_v / max(1, updates), 4),
        "entropy": round(tot_ent / max(1, updates), 4),
    }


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

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(learner_model.parameters(), 1.0)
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
        actor: nn.Module = learner_model
        opponent_actor = None
        optimizer = torch.optim.AdamW(learner_model.parameters(), lr=args.lr, weight_decay=1e-4,
                                      fused=device.type == "cuda")
    else:
        learner_model = model
        opp_model = model
        actor = ResidualPolicyNet(model.cfg.d_model).to(device)
        actor.eval()
        opponent_actor: ResidualPolicyNet | None = None
        optimizer = torch.optim.Adam(actor.parameters(), lr=args.lr)

    games = wins = losses = draws = generation = 0
    latest = args.out / "latest.pt"
    if latest.exists():
        prev = torch.load(latest, map_location="cpu", weights_only=True)
        if args.full_finetune and "model_ema" in prev:
            learner_model.load_state_dict(prev["model_ema"])
            sf_worker.warm_start_vocab(learner_model, prev, tables)
        elif not args.full_finetune and "residual_actor" in prev:
            actor.load_state_dict(prev["residual_actor"])
        if "optimizer" in prev:
            optimizer.load_state_dict(prev["optimizer"])
            if args.full_finetune:
                for group in optimizer.param_groups:
                    group["fused"] = device.type == "cuda"
        games = int(prev.get("games", 0))
        wins = int(prev.get("wins", 0))
        losses = int(prev.get("losses", 0))
        draws = int(prev.get("draws", 0))
        generation = int(prev.get("generation", 0))
        if args.promote_winrate > 0 and generation > 0:
            if args.full_finetune:
                promoted = args.out / f"gen-{generation:04d}.pt"
                if not promoted.exists():
                    raise FileNotFoundError(f"Resume requires the frozen league opponent: {promoted}")
                frozen = torch.load(promoted, map_location="cpu", weights_only=True)
                opp_model.load_state_dict(frozen["model_ema"])
                sf_worker.warm_start_vocab(opp_model, frozen, tables)
                opp_model.eval()
                print(f"Frozen opponent: {promoted.name}, checkpoint games={frozen.get('games')}", flush=True)
            else:
                opponent_actor = ResidualPolicyNet(model.cfg.d_model).to(device)
                opponent_actor.load_state_dict(actor.state_dict())
                opponent_actor.eval()

    if args.evaluate_checkpoint:
        if not args.full_finetune or latest.exists():
            parser.error("Evaluation requires --full-finetune and a fresh output directory")
        candidate = torch.load(args.evaluate_checkpoint, map_location="cpu", weights_only=True)
        learner_model.load_state_dict(candidate["model_ema"])
        sf_worker.warm_start_vocab(learner_model, candidate, tables)
        if args.frozen_checkpoint:
            frozen = torch.load(args.frozen_checkpoint, map_location="cpu", weights_only=True)
            opp_model.load_state_dict(frozen["model_ema"])
            sf_worker.warm_start_vocab(opp_model, frozen, tables)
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
    if games and progress_path.exists():
        saved_results = {}
        with progress_path.open(encoding="utf-8") as previous_log:
            for line in previous_log:
                try:
                    match = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if match["game"] <= games and match["generation"] == generation and match.get("promotion_eligible", False):
                    saved_results[match["game"]] = match
        recent_rewards.extend(saved_results[number]["reward"] for number in sorted(saved_results)
                              if saved_results[number]["fault"] == "none"
                              and saved_results[number]["tick"] < args.max_ticks
                              and saved_results[number].get("decision_ticks", 15) == args.decision_ticks
                              and saved_results[number].get("ppo_epochs", 2) == args.ppo_epochs)
        if args.ranked_opponents:
            for number in sorted(saved_results):
                match = saved_results[number]
                if match.get("promotion_eligible") and "opponent_rank" in match:
                    promotion_windows[match["opponent_rank"] is not None].append(match["reward"])
    save_at = time.monotonic() + args.snapshot_seconds
    pool_champion = args.out / "pool-champion.pt"
    if args.pool_champion:
        print("Validated-pool champion check: above 60% in both groups on 400+ fresh games; "
              "training opponent stays frozen", flush=True)
    end_games = None if args.games is None else games + args.games
    seed_base = args.eval_seed if args.evaluate_checkpoint else 40806
    rng = np.random.default_rng(seed_base + games)
    eval_rank_order = []
    if args.ranked_opponents and args.evaluate_checkpoint:
        deck_rng = np.random.default_rng(seed_base)
        needed = (args.games or n_envs) // 2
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
                # Each group of four seat-swapped pairs has one mirror and three ranked pairs.
                opp_choices = []
                if args.ranked_opponents:
                    opponent_rng = np.random.default_rng(seed_base + games)
                for p in range(args.pairs):
                    if len(opp_pool) > 1 :
                        if eval_rank_order:
                            pair = pair_idx + p
                            index = eval_rank_order[pair % len(eval_rank_order)]
                        else:
                            index = int(opponent_rng.integers(1, len(opp_pool)))
                        opp_entry = opp_pool[index]
                    else:
                        opp_entry = opp_pool[0]
                    opp_choices.extend([opp_entry, opp_entry])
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
                prev_margin = [
                    _tower_margin(vector.observations[i, learner_seats[i]], idx_map)
                    for i in range(n_envs)
                ]
                active = list(range(n_envs))
                batch_ticks = 0

                while active:
                    # 1. Build tokens for all active (env, seat) pairs, skipping make_row when no card is legal
                    tok_list = []
                    threats = []
                    threat_map: dict[tuple[int, int], int] = {}
                    row_cache: dict[tuple[int, int], dict] = {}
                    slot_idx_map = []
                    cur_tick = 0
                    any_legal = False

                    def _prep_env(i: int):
                        events.settle(seat_adapters[i],vector.observations[i],adapter)
                        env_res = []
                        for s in (0, 1):
                            play_masks = vector.masks[i, s, 1:vector.schema.first_ability]
                            ability_mask = vector.masks[i, s, vector.schema.first_ability:].astype(bool)
                            has_legal = bool(play_masks.any() or ability_mask.any())
                            try:
                                raw, _ = adapter.raw_board(vector.observations[i, s])
                            except ConversionError:
                                raw = None
                            t_val = int(vector.observations[i, s, idx_map["tick"]])
                            sa = seat_adapters[i][s]
                            if raw is not None:
                                sa.observe(t_val, raw)
                            if not has_legal or raw is None:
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

                    if not any_legal:
                        vector.step(np.zeros((n_envs, 2), dtype=np.int32))
                        batch_ticks += args.decision_ticks
                        next_active = []
                        for i in active:
                            ls = learner_seats[i]
                            cur_hp_diff, cur_crown_diff, _ = _tower_margin(vector.observations[i, ls], idx_map)
                            prev_hp_diff, prev_crown_diff, _ = prev_margin[i]
                            shaping = 0.15 * (cur_hp_diff - prev_hp_diff) + 0.30 * (cur_crown_diff - prev_crown_diff)
                            prev_margin[i] = (cur_hp_diff, cur_crown_diff, 0.0)
                            if trajectories[i]:
                                trajectories[i][-1]["reward"] += shaping
                            if vector.dones[i]:
                                info = vector.seat_info(i, ls)
                                winner = info["winner"]
                                outcome = 0 if (info["fault"] != "none" or winner in
                                                (vector.schema.winner_draw, vector.schema.winner_none)) else (1 if winner == ls else -1)
                                if trajectories[i]:
                                    trajectories[i][-1]["reward"] += float(outcome)
                                games += 1
                                wins += int(outcome > 0)
                                losses += int(outcome < 0)
                                draws += int(outcome == 0)
                                promotion_eligible = info["fault"] == "none" and winner != vector.schema.winner_none
                                if not logged_pool or promotion_eligible:
                                    recent_rewards.append(outcome)
                                elif info["fault"] != "none":
                                    trajectories[i].clear()
                                if not args.ranked_opponents or promotion_eligible:
                                    promotion_windows[opp_choices[i] is not opp_pool[0]].append(outcome)
                                progress.write(json.dumps({
                                    **_own_tower_metrics(vector.observations[i, ls], idx_map),
                                    "game": games, "seed": seeds[i], "learner_seat": ls,
                                    "crowns": [info["crowns"], info["crowns_enemy"]] if ls == 0 else [info["crowns_enemy"], info["crowns"]],
                                    "reward": outcome, "tick": info["tick"], "fault": info["fault"],
                                    "wins": wins, "losses": losses, "draws": draws, "generation": generation,
                                    "decision_ticks": args.decision_ticks, "ppo_epochs": args.ppo_epochs,
                                    **({"opponent_rank": opp_choices[i].get("rank"),
                                        "promotion_eligible": promotion_eligible} if args.ranked_opponents else {}),
                                }) + "\n")
                                progress.flush()
                                vector.reset_env(i, seeds[i])
                            else:
                                next_active.append(i)
                        active = next_active
                        continue

                    if args.full_finetune:
                        inference_start = time.perf_counter()
                        packed = args.packed_rollout and not args.evaluate_checkpoint
                        l_threats = [threat_map.get((i, learner_seats[i]), 0) for i in range(n_envs)]
                        if not packed:
                            l_toks = [row_cache[(i, learner_seats[i])]["tokens"] if (i, learner_seats[i]) in row_cache else tok_list[0] for i in range(n_envs)]
                            o_toks = [row_cache[(i, 1 - learner_seats[i])]["tokens"] if (i, 1 - learner_seats[i]) in row_cache else tok_list[0] for i in range(n_envs)]
                            o_threats = [threat_map.get((i, 1 - learner_seats[i]), 0) for i in range(n_envs)]
                            tt_l, pos_l = _stack_tokens(l_toks, device, dtype)
                            tt_o, pos_o = _stack_tokens(o_toks, opp_device, dtype)
                            tt_l["row"]["threat"] = torch.tensor(l_threats, device=device)
                            tt_o["row"]["threat"] = torch.tensor(o_threats, device=opp_device)
                            ticks_l = torch.full((n_envs,), cur_tick, device=device)
                            ticks_o = torch.full((n_envs,), cur_tick, device=opp_device)

                        with torch.inference_mode():
                            if packed:
                                l_args = (learner_model, row_cache, threat_map, learner_seats, device, dtype,
                                          args.cuda_amp, args.packed_input, args.host_index, args.sparse_cells)
                                o_args = (opp_model, row_cache, threat_map, [1-s for s in learner_seats], opp_device, dtype,
                                          args.cuda_amp, args.packed_input, args.host_index, args.sparse_cells)
                                if gpu_workers is None:
                                    out_l, out_o = _packed_rollout(*l_args), _packed_rollout(*o_args)
                                else:
                                    left = gpu_workers.submit(_packed_rollout, *l_args)
                                    right = gpu_workers.submit(_packed_rollout, *o_args)
                                    out_l, out_o = left.result(), right.result()
                            elif not args.evaluate_checkpoint:
                                l_args = (learner_model, tt_l, pos_l, tt_l["row"].pop("threat"), args.cuda_amp)
                                o_args = (opp_model, tt_o, pos_o, tt_o["row"].pop("threat"), args.cuda_amp)
                                if gpu_workers is None:
                                    out_l, out_o = _rollout_policy(*l_args), _rollout_policy(*o_args)
                                else:
                                    left = gpu_workers.submit(_rollout_policy, *l_args)
                                    right = gpu_workers.submit(_rollout_policy, *o_args)
                                    out_l, out_o = left.result(), right.result()
                            elif opp_device != device:
                                with ThreadPoolExecutor(max_workers=2) as pool:
                                    f_l = pool.submit(learner_model.peek, tt_l, pos_l, state_l, ticks=ticks_l)
                                    f_o = pool.submit(opp_model.peek, tt_o, pos_o, state_o, ticks=ticks_o)
                                    out_l, out_o = f_l.result(), f_o.result()
                            else:
                                out_l = learner_model.peek(tt_l, pos_l, state_l, ticks=ticks_l)
                                out_o = opp_model.peek(tt_o, pos_o, state_o, ticks=ticks_o)
                            if not packed:
                                out_l = {key: out_l[key].float().cpu().numpy() for key in ("family", "slot", "cells", "value", "ability")}
                                out_o = {key: out_o[key].float().cpu().numpy() for key in ("family", "slot", "cells", "ability")}
                            l_fam_np, l_slot_np, l_cells_np, l_val_np = (out_l[k] for k in ("family", "slot", "cells", "value"))
                            o_fam_np, o_slot_np, o_cells_np = (out_o[k] for k in ("family", "slot", "cells"))
                        inference_seconds += time.perf_counter() - inference_start

                        actions = np.zeros((n_envs, 2), dtype=np.int32)
                        if args.evaluate_checkpoint:
                            committed_l = torch.zeros(n_envs, dtype=torch.bool, device=device)
                            committed_o = torch.zeros(n_envs, dtype=torch.bool, device=opp_device)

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
                                    if events.enabled():
                                        sa=seat_adapters[i][s]
                                        rec=events.ability(vector.observations[i,s],adapter,s,cur_tick,ability_slot)
                                        events.schedule(sa,dict(rec,source_index=len(sa.own_cmds)))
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
                                        events.schedule(seat_adapters[i][s],{
                                            "owner": s, "kind": "play", "tap": cur_tick, "D": cur_tick + 20,
                                            "source_index": len(seat_adapters[i][s].own_cmds),
                                            "deck_index": deck_idx, "x": (cell % 18) * 1000 + 500, "y": (cell // 18) * 1000 + 500,
                                        })
                                    else:
                                        s_act = cell = 0
                                        legal_cells = None

                                if is_learner and not args.evaluate_checkpoint:
                                    trajectories[i].append({
                                        "tok": row_cache[(i, s)]["tokens"],
                                        "threat": l_threats[i],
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
                                        "value": float(l_val_np[i]),
                                        "reward": 0.0,
                                    })
                                c_flag = bool(family or (rng.random() < 0.15))
                                if args.evaluate_checkpoint:
                                    (committed_l if is_learner else committed_o)[i] = c_flag

                        if args.evaluate_checkpoint:
                            learner_model.commit(state_l, committed_l)
                            opp_model.commit(state_o, committed_o)
                    else:
                        # 2. One batched SFNet.peek() across all active seats
                        full_tokens = [None] * (n_envs * 2)
                        full_threats = [0] * (n_envs * 2)
                        full_ticks = [cur_tick] * (n_envs * 2)
                        for idx_k, (i, s) in enumerate(slot_idx_map):
                            flat_i = i * 2 + s
                            full_tokens[flat_i] = tok_list[idx_k]
                            full_threats[flat_i] = threats[idx_k]
                        sample_tok = tok_list[0]
                        for flat_i in range(n_envs * 2):
                            if full_tokens[flat_i] is None:
                                full_tokens[flat_i] = sample_tok

                        tt, pos = _stack_tokens(full_tokens, device, dtype)
                        tt["row"]["threat"] = torch.tensor(full_threats, device=device)
                        ticks_t = torch.tensor(full_ticks, device=device)

                        with torch.inference_mode():
                            out = model.peek(tt, pos, state, ticks=ticks_t)
                            z_np = out["z"].cpu().numpy()
                            fam_np = out["family"].cpu().numpy()
                            slot_np = out["slot"].cpu().numpy()
                            cells_np = out["cells"].cpu().numpy()
                            val_np = out["value"].cpu().numpy()

                            # Extract scalar features for learner & (optional promoted) opponent seats
                            active_extras = {}
                            for i in active:
                                for s in (0, 1):
                                    flat_i = i * 2 + s
                                    active_extras[(i, s)] = _extract_extra_features(
                                        vector.observations[i, s], idx_map,
                                        fam_np[flat_i], slot_np[flat_i], float(val_np[flat_i]), args.max_ticks,
                                    )

                            # Run ResidualPolicyNet in batch for learner seats
                            l_flats = [i * 2 + learner_seats[i] for i in active]
                            l_z = out["z"][l_flats]
                            l_ex = torch.from_numpy(np.stack([active_extras[(i, learner_seats[i])] for i in active])).to(device)
                            l_p_delta, l_s_delta, l_val = actor(l_z, l_ex)
                            l_p_delta_np = l_p_delta.cpu().numpy()
                            l_s_delta_np = l_s_delta.cpu().numpy()
                            l_val_np = l_val.cpu().numpy()

                            if opponent_actor is not None:
                                o_flats = [i * 2 + (1 - learner_seats[i]) for i in active]
                                o_z = out["z"][o_flats]
                                o_ex = torch.from_numpy(np.stack([active_extras[(i, 1 - learner_seats[i])] for i in active])).to(device)
                                o_p_delta, o_s_delta, _ = opponent_actor(o_z, o_ex)
                                o_p_delta_np = o_p_delta.cpu().numpy()
                                o_s_delta_np = o_s_delta.cpu().numpy()

                        # 3. Choose actions for both seats and commit SFNet state
                        actions = np.zeros((n_envs, 2), dtype=np.int32)
                        committed = torch.zeros(n_envs * 2, dtype=torch.bool, device=device)

                        for pos_i, i in enumerate(active):
                            ls = learner_seats[i]
                            for s in (0, 1):
                                if (i, s) not in row_cache:
                                    continue
                                flat_i = i * 2 + s
                                mask = vector.masks[i, s]
                                play_masks = mask[1:vector.schema.first_ability].reshape(4, 576).astype(bool)
                                slot_legal_sim = play_masks.any(axis=1)
                                slot_legal_tok = row_cache[(i, s)]["tokens"]["row"]["slot_legal"][0].astype(bool)
                                slot_legal = slot_legal_sim & slot_legal_tok

                                fam_logits = fam_np[flat_i]
                                base_play_logit = float(fam_logits[1] - fam_logits[0])
                                base_slot_logits = slot_np[flat_i].astype(np.float32)

                                is_learner = (s == ls)
                                if is_learner:
                                    p_logit = base_play_logit + float(l_p_delta_np[pos_i])
                                    s_logits = base_slot_logits + l_s_delta_np[pos_i]
                                elif opponent_actor is not None:
                                    p_logit = base_play_logit + float(o_p_delta_np[pos_i])
                                    s_logits = base_slot_logits + o_s_delta_np[pos_i]
                                else:
                                    p_logit = base_play_logit
                                    s_logits = base_slot_logits

                                if not slot_legal.any():
                                    p_act = 0
                                    s_act = 0
                                    lp = 0.0
                                else:
                                    # Bernoulli play-vs-wait using SFNet's dt-scaled hazard rate
                                    rate = np.exp(np.clip(p_logit, -20.0, 6.0)) * (float(args.decision_ticks) / 10.0)
                                    p_prob = float(1.0 - np.exp(-rate))
                                    p_act = int(rng.random() < p_prob)
                                    lp = float(np.log(p_prob + 1e-8) if p_act else np.log(1.0 - p_prob + 1e-8))
                                    if p_act:
                                        masked_s = np.where(slot_legal, s_logits, -1e9)
                                        masked_s = masked_s - np.max(masked_s)
                                        probs_s = np.exp(masked_s)
                                        probs_s /= probs_s.sum()
                                        s_act = int(np.argmax(probs_s)) if args.evaluate_checkpoint else int(rng.choice(4, p=probs_s))
                                        lp += float(np.log(probs_s[s_act] + 1e-8))
                                        # Pick best legal cell from SFNet's cell decoder
                                        legal_cells = play_masks[s_act]
                                        cell_scores = np.where(legal_cells, cells_np[flat_i, s_act], -1e9)
                                        cell = int(np.argmax(cell_scores))
                                        actions[i, s] = vector.schema.play(s_act, cell % 18, cell // 18)
                                        deck_idx = int(row_cache[(i, s)]["row"]["hand_deck"][0][s_act])
                                        seat_adapters[i][s].on_own_scheduled({
                                            "owner": s, "kind": "play", "tap": cur_tick, "D": cur_tick + 20,
                                            "source_index": len(seat_adapters[i][s].own_cmds),
                                            "deck_index": deck_idx, "x": (cell % 18) * 1000 + 500, "y": (cell // 18) * 1000 + 500,
                                        })
                                    else:
                                        s_act = 0

                                if is_learner and slot_legal.any() and not args.evaluate_checkpoint:
                                    trajectories[i].append({
                                        "z": z_np[flat_i].astype(np.float32),
                                        "extra": active_extras[(i, s)],
                                        "base_play": base_play_logit,
                                        "base_slot": base_slot_logits,
                                        "slot_legal": slot_legal.astype(bool),
                                        "act_play": float(p_act),
                                        "act_slot": s_act,
                                        "logp": lp,
                                        "value": float(l_val_np[pos_i]),
                                        "reward": 0.0,
                                    })
                                committed[flat_i] = bool(p_act or (rng.random() < 0.15))

                        model.commit(state, committed)

                    # 4. Step all CRForge battles in one JVM call
                    vector.step(actions)
                    batch_ticks += args.decision_ticks

                    next_active = []
                    for i in active:
                        ls = learner_seats[i]
                        cur_hp_diff, cur_crown_diff, _ = _tower_margin(vector.observations[i, ls], idx_map)
                        prev_hp_diff, prev_crown_diff, _ = prev_margin[i]
                        shaping = 0.15 * (cur_hp_diff - prev_hp_diff) + 0.30 * (cur_crown_diff - prev_crown_diff)
                        prev_margin[i] = (cur_hp_diff, cur_crown_diff, 0.0)
                        if trajectories[i]:
                            trajectories[i][-1]["reward"] += shaping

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
                                "game": games,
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
                            rec.update(_own_tower_metrics(vector.observations[i, ls], idx_map))
                            if args.save_replays:
                                replay = replay_dir / f"game-{games:02d}-seed-{seeds[i]}-learner-seat-{ls}.json"
                                replay.write_text(vector.replay_json(i), encoding="utf-8")
                            progress.write(json.dumps(rec) + "\n")
                            progress.flush()
                            vector.reset_env(i, seeds[i])
                        else:
                            next_active.append(i)
                    active = next_active

                if args.evaluate_checkpoint:
                    events.report(seat_adapters)
                    print(f"Evaluated {games} matches | {wins} W / {losses} L / {draws} D", flush=True)
                    continue
                dt_scale = float(args.decision_ticks) / 10.0
                ppo_start = time.perf_counter()
                if args.full_finetune:
                    ppo_stats = _ppo_update_full(learner_model, model, optimizer, trajectories,
                                                 dt_scale=dt_scale, epochs=args.ppo_epochs, amp=args.cuda_amp,
                                                 minibatch_size=args.ppo_minibatch, packed_input=args.packed_input,
                                                 host_index=args.host_index)
                else:
                    ppo_stats = _ppo_update(actor, optimizer, trajectories, dt_scale=dt_scale)
                elapsed = time.perf_counter() - batch_t0
                if args.profile_stages:
                    ppo_seconds = time.perf_counter() - ppo_start
                    print(f"Stages | observations={prep_seconds:.2f}s inference={inference_seconds:.2f}s "
                          f"ppo={ppo_seconds:.2f}s other={elapsed-prep_seconds-inference_seconds-ppo_seconds:.2f}s "
                          f"total={elapsed:.2f}s", flush=True)
                gps = n_envs / max(1e-6, elapsed)
                tps = (n_envs * batch_ticks) / max(1e-6, elapsed)
                print(f"Ability taps | learner={ability_counts[True]} frozen={ability_counts[False]}", flush=True)
                wr = wins / max(1, games)
                recent_wr = sum(r > 0 for r in recent_rewards) / max(1, len(recent_rewards))

                promotion_ready = len(recent_rewards) >= 100 and recent_wr >= args.promote_winrate
                if args.ranked_opponents:
                    threshold = 0.60 if args.pool_champion else args.promote_winrate
                    promotion_ready = all(len(window) == 50 and sum(r > 0 for r in window) / 50 > threshold
                                          for window in promotion_windows.values())
                    if (args.promote_winrate > 0 or args.pool_champion) and promotion_ready:
                        eval_dir = Path(tempfile.mkdtemp(
                            prefix=f"promotion-{generation:04d}-{games:09d}-", dir=args.out))
                        candidate_path = eval_dir / "candidate.pt"
                        _checkpoint(candidate_path, actor, optimizer, games, wins, losses, draws,
                                    generation, full_finetune=True, include_optimizer=False, base_name=args.base.name)
                        if args.pool_champion:
                            frozen_path = pool_champion if pool_champion.is_file() else args.base
                            # A failed or interrupted evaluation must not lose the completed update.
                            _checkpoint(latest, actor, optimizer, games, wins, losses, draws,
                                        generation, full_finetune=True, base_name=args.base.name)
                        else:
                            frozen_path = args.out / f"gen-{generation:04d}.pt" if generation else args.base
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        eval_pair_count = args.league_eval_games // 2
                        eval_pairs = max(pairs for pairs in range(4, args.pairs + 1, 4)
                                         if eval_pair_count % pairs == 0)
                        cmd = [
                            sys.executable, "-u", str(Path(__file__).resolve()),
                            "--base", str(args.base), "--install", str(args.install), "--tables", str(args.tables),
                            "--out", str(eval_dir / "matches"), "--full-finetune", "--device", device.type,
                            "--threads", str(args.threads), "--torch-threads", str(args.torch_threads),
                            "--decision-ticks", str(args.decision_ticks), "--max-ticks", str(args.max_ticks),
                            "--prep-threads", str(args.prep_threads), "--pairs", str(eval_pairs),
                            "--games", str(args.league_eval_games), "--eval-seed", str(1000000000 + games),
                            "--ranked-opponents", str(args.ranked_opponents), "--ranked-pool-size", str(args.ranked_pool_size),
                            "--evaluate-checkpoint", str(candidate_path), "--frozen-checkpoint", str(frozen_path),
                        ]
                        print(f"Evaluating promotion candidate at game {games}", flush=True)
                        result = subprocess.run(cmd, check=False)
                        promotion_ready = False
                        if result.returncode == 0:
                            rows = [json.loads(line) for line in (eval_dir / "matches/progress.jsonl").read_text(
                                encoding="utf-8").splitlines()]
                            groups = [[row for row in rows if (row["opponent_rank"] is not None) == ranked]
                                      for ranked in (False, True)]
                            rates = [sum(row["reward"] > 0 for row in group) / len(group) if group else 0
                                     for group in groups]
                            promotion_ready = (len(rows) == args.league_eval_games
                                               and all(row["promotion_eligible"] for row in rows)
                                               and all(rate > threshold for rate in rates))
                            print(f"Promotion evaluation | mirror={rates[0]:.1%} UC={rates[1]:.1%}", flush=True)
                        else:
                            print(f"Promotion evaluation failed with exit code {result.returncode}", flush=True)
                        if args.pool_champion and promotion_ready:
                            _checkpoint(pool_champion, actor, optimizer, games, wins, losses, draws,
                                        generation, full_finetune=True, include_optimizer=False,
                                        base_name=args.base.name)
                            print(f"[POOL CHAMPION] accepted at game {games}", flush=True)
                        for window in promotion_windows.values():
                            window.clear()
                if args.promote_winrate > 0 and promotion_ready:
                    generation += 1
                    _checkpoint(args.out / f"gen-{generation:04d}.pt", actor, optimizer, games, wins, losses, draws,
                                generation, full_finetune=args.full_finetune, include_optimizer=not logged_pool, base_name=args.base.name)
                    if args.full_finetune:
                        opp_model = copy.deepcopy(learner_model).to(opp_device)
                        opp_model.eval()
                    else:
                        opponent_actor = ResidualPolicyNet(model.cfg.d_model).to(device)
                        opponent_actor.load_state_dict(actor.state_dict())
                        opponent_actor.eval()
                    recent_rewards.clear()
                    for window in promotion_windows.values():
                        window.clear()
                    print(f"[PROMOTED] generation={generation} at games={games} (recent_wr={recent_wr:.1%})", flush=True)

                if time.monotonic() >= save_at:
                    _checkpoint(args.out / f"crforge-{games:08d}.pt", actor, optimizer, games, wins, losses, draws,
                                generation, full_finetune=args.full_finetune, base_name=args.base.name)
                    save_at += args.snapshot_seconds
                    while save_at <= time.monotonic():
                        save_at += args.snapshot_seconds
                _checkpoint(latest, actor, optimizer, games, wins, losses, draws, generation, full_finetune=args.full_finetune, base_name=args.base.name)
                if args.profile_stages:
                    wall = time.perf_counter() - batch_t0
                    memory = (f" | peak CUDA reserved={torch.cuda.max_memory_reserved(device) / 2**30:.2f} GiB"
                              if device.type == "cuda" else "")
                    print(f"Committed batch | {n_envs / wall:.2f} games/s including saves and evaluations{memory}",
                          flush=True)

                if args.promote_winrate > 0:
                    for pattern, keep in (("crforge-*.pt", 16), ("gen-*.pt", 6)):
                        snapshots = sorted(args.out.glob(pattern))
                        for expired in snapshots[:-keep]:
                            expired.unlink()
                if args.ranked_opponents:
                    for is_meta, window in promotion_windows.items():
                        label = "UC pool" if is_meta else "Mirror"
                        print(f"{label}: {sum(r > 0 for r in window)}/{len(window)} wins in promotion window", flush=True)

                print(
                    f"games={games:6d} | W/L/D={wins}/{losses}/{draws} ({wr:.1%}, last100={recent_wr:.1%}) "
                    f"| {gps:.2f} games/s | {tps:.0f} ticks/s | pi={ppo_stats['policy_loss']:.4f} v={ppo_stats['value_loss']:.4f}",
                    flush=True,
                )
                if args.stop_after_batch_file and args.stop_after_batch_file.is_file():
                    print("Stop requested. Latest checkpoint committed.", flush=True)
                    break
        except KeyboardInterrupt:
            print("Stopped cleanly after last saved batch.", flush=True)


if __name__ == "__main__":
    main()

