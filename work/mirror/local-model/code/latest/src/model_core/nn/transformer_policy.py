from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn.functional as F
from torch import nn
from .config import ModelConfig
from .embedding import TokenEmbedding
from .heads import AbilityHead, AuxHeads, CellHead, GateHead, PrivilegedValueHead, SlotHead, ValueHead, fp32_region, masked_ability_logits, masked_cell_logits
from .token_schema import ABILITY_ACTION_OFFSET, ABILITY_SLOTS, ACTION_ABILITY, ACTION_PLAY, ACTION_WAIT, GROUP_ORDER, GROUP_SPECS, HAND_SLOTS, N_CELLS, PRIVILEGED_RAW_DIM, TICKS_PER_DECISION, validate_step_inputs
MASK_FILL = -1000000000.0

class RotaryEmbedding(nn.Module):

    def __init__(self, head_dim: int, base: float=10000.0) -> None:
        super().__init__()
        if head_dim % 2:
            raise ValueError('rotary head_dim must be even')
        inv_freq = 1.0 / base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        self.register_buffer('inv_freq', inv_freq, persistent=False)

    def forward(self, positions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        angles = positions.float().unsqueeze(-1) * self.inv_freq
        return (torch.cos(angles).unsqueeze(-3), torch.sin(angles).unsqueeze(-3))

def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = (x[..., :half].float(), x[..., half:].float())
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.to(x.dtype)

class SelfAttention(nn.Module):

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

    def project(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n, t, d = x.shape
        qkv = self.qkv(x).view(n, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        return (qkv[0], qkv[1], qkv[2])

    def attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        drop = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=drop)
        n, h, t, hd = y.shape
        return self.proj(y.transpose(1, 2).reshape(n, t, h * hd))

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor], rope: Optional[Tuple[torch.Tensor, torch.Tensor]]=None) -> torch.Tensor:
        q, k, v = self.project(x)
        if rope is not None:
            q, k = (apply_rotary(q, *rope), apply_rotary(k, *rope))
        return self.attend(q, k, v, mask)

class PreLNBlock(nn.Module):

    def __init__(self, d_model: int, n_heads: int, ffn_mult: int, dropout: float) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = SelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, ffn_mult * d_model), nn.GELU(), nn.Linear(ffn_mult * d_model, d_model))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor], rope: Optional[Tuple[torch.Tensor, torch.Tensor]]=None) -> torch.Tensor:
        x = x + self.drop(self.attn(self.ln1(x), mask, rope))
        return x + self.drop(self.ffn(self.ln2(x)))

    def step(self, x: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, cache_valid: torch.Tensor, rope: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q, k, v = self.attn.project(self.ln1(x))
        q, k = (apply_rotary(q, *rope), apply_rotary(k, *rope))
        keys = torch.cat([k_cache.to(k.dtype), k], dim=2)
        values = torch.cat([v_cache.to(v.dtype), v], dim=2)
        ones = torch.ones_like(cache_valid[:, :1])
        mask = torch.cat([cache_valid, ones], dim=1)[:, None, None, :]
        x = x + self.drop(self.attn.attend(q, keys, values, mask))
        x = x + self.drop(self.ffn(self.ln2(x)))
        return (x, k, v)

class StepEncoder(nn.Module):

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        self.embed = TokenEmbedding(d, object_vocab_size=cfg.object_vocab_size)
        self.blocks = nn.ModuleList((PreLNBlock(d, cfg.n_heads, cfg.ffn_mult, cfg.dropout) for _ in range(cfg.n_step_layers)))
        self.ln_out = nn.LayerNorm(d)
        self.pool = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))
        self.pool_ln = nn.LayerNorm(d)
        if GROUP_ORDER[0] != 'GLOBAL':
            raise ValueError('GLOBAL must be the first token group')

    def forward(self, step_feats: Dict[str, torch.Tensor], step_cards: Dict[str, torch.Tensor], step_valid: Dict[str, torch.Tensor], step_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, k = step_mask.shape
        flat = step_mask.reshape(-1).nonzero(as_tuple=True)[0]
        d = self.cfg.d_model
        out = step_feats['GLOBAL'].new_zeros(b * k, d, dtype=torch.float32)
        hand_out = step_feats['GLOBAL'].new_zeros(b * k, HAND_SLOTS, d, dtype=torch.float32)
        entity_out = step_feats['GLOBAL'].new_zeros(b * k, ABILITY_SLOTS, d, dtype=torch.float32)
        if flat.numel() == 0:
            return (out.view(b, k, d), hand_out.view(b, k, HAND_SLOTS, d), entity_out.view(b, k, ABILITY_SLOTS, d))
        feats: Dict[str, torch.Tensor] = {}
        cards: Dict[str, torch.Tensor] = {}
        valid: Dict[str, torch.Tensor] = {}
        for name in GROUP_ORDER:
            spec = GROUP_SPECS[name]
            v = step_valid[name].reshape(b * k, spec.n_tokens).index_select(0, flat)
            if name == 'GLOBAL':
                v = torch.ones_like(v)
            elif self.training and self.cfg.group_drop_p > 0 and (name in self.cfg.group_drop_groups):
                keep = torch.rand(v.shape[0], 1, device=v.device) >= self.cfg.group_drop_p
                v = v & keep
            if name != 'GLOBAL' and (not bool(v.any())):
                continue
            f = step_feats[name].reshape(b * k, spec.n_tokens, spec.n_features).index_select(0, flat).float()
            c = step_cards[name].reshape(b * k, spec.n_tokens).index_select(0, flat).long()
            if name == 'DECK_OPP':
                v = v & (f[..., spec.column('revealed')] > 0.5)
                f = f * v.unsqueeze(-1)
                c = c.masked_fill(~v, 0)
            feats[name], cards[name] = (f, c)
            valid[name] = v.bool()
        names = list(feats)
        emb = self.embed(feats, cards, valid, groups=names)
        x = torch.cat([emb[n] for n in names], dim=1)
        mask = torch.cat([valid[n] for n in names], dim=1)
        attn_mask = mask[:, None, None, :]
        for block in self.blocks:
            x = block(x, attn_mask)
        x = self.ln_out(x)
        weights = mask.unsqueeze(-1).to(x.dtype)
        mean = (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        z = self.pool_ln(self.pool(torch.cat([x[:, 0], mean], dim=-1)))
        out = out.index_put((flat,), z.float())
        if 'HAND' in names:
            off = sum((GROUP_SPECS[n].n_tokens for n in names[:names.index('HAND')]))
            hand_out = hand_out.index_put((flat,), x[:, off:off + HAND_SLOTS].float())
        if 'ENTITY' in names:
            off = sum((GROUP_SPECS[n].n_tokens for n in names[:names.index('ENTITY')]))
            entity_out = entity_out.index_put((flat,), x[:, off:off + ABILITY_SLOTS].float())
        return (out.view(b, k, d), hand_out.view(b, k, HAND_SLOTS, d), entity_out.view(b, k, ABILITY_SLOTS, d))

class TemporalEncoder(nn.Module):

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.window = cfg.window_K
        self.blocks = nn.ModuleList((PreLNBlock(cfg.d_model, cfg.n_heads, cfg.ffn_mult, cfg.dropout) for _ in range(cfg.n_temporal_layers)))
        self.ln_out = nn.LayerNorm(cfg.d_model)
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.rope_base)

    def band_mask(self, step_mask: torch.Tensor) -> torch.Tensor:
        t = step_mask.shape[1]
        idx = torch.arange(t, device=step_mask.device)
        diff = idx[:, None] - idx[None, :]
        band = (diff >= 0) & (diff < self.window)
        eye = diff == 0
        allowed = band[None] & (step_mask[:, None, :] | eye[None])
        return allowed[:, None]

    def positions_to_rope(self, positions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.rope(positions.float() / self.cfg.rope_time_unit_ticks)

    def forward(self, z_step: torch.Tensor, positions: torch.Tensor, step_mask: torch.Tensor) -> torch.Tensor:
        mask = self.band_mask(step_mask)
        rope = self.positions_to_rope(positions)
        x = z_step
        for block in self.blocks:
            x = block(x, mask, rope)
        return self.ln_out(x)

@dataclass
class PolicyState:
    step_repr: torch.Tensor
    kv_cache: List[Tuple[torch.Tensor, torch.Tensor]]
    cache_valid: torch.Tensor
    write_ptr: int = 0
    steps: Optional[torch.Tensor] = None
    hist: Optional[Any] = None
    extras: Dict[str, Any] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.cache_valid.shape[0])

    def reset(self, rows: Optional[torch.Tensor]=None) -> 'PolicyState':
        if rows is None:
            self.cache_valid.zero_()
            self.step_repr.zero_()
            if self.steps is not None:
                self.steps.zero_()
            return self
        rows = torch.as_tensor(rows, dtype=torch.long, device=self.cache_valid.device)
        self.cache_valid[rows] = False
        self.step_repr[rows] = 0.0
        if self.steps is not None:
            self.steps[rows] = 0
        return self

@dataclass
class PolicyOutput:
    action_logits: torch.Tensor
    slot_logits: torch.Tensor
    cell_logits: Optional[torch.Tensor]
    ability_logits: torch.Tensor
    value: torch.Tensor
    value_priv: Optional[torch.Tensor]
    aux_opp_card: torch.Tensor
    aux_result: torch.Tensor
    step_repr: torch.Tensor
    z_t: torch.Tensor
    step_mask: torch.Tensor
    hand_repr: torch.Tensor
    entity_repr: torch.Tensor

class CRTokenPolicy(nn.Module):

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.step_encoder = StepEncoder(cfg)
        self.temporal = TemporalEncoder(cfg)
        self.gate_head = GateHead(d)
        self.slot_head = SlotHead(d)
        self.ability_head = AbilityHead(d)
        self.cell_head = CellHead(d, self.step_encoder.embed.card_embedding)
        self.value_head = ValueHead(d)
        self.value_priv_head = PrivilegedValueHead(d, cfg.priv_embed_dim)
        self.aux_heads = AuxHeads(d)
        for name in GROUP_ORDER:
            emb = self.step_encoder.embed.groups[name]
            spec = GROUP_SPECS[name]
            if emb.pos_embedding.shape != (spec.n_tokens, d):
                raise ValueError(f'embedding for {name} does not match the token schema')

    def encode(self, step_feats: Dict[str, torch.Tensor], step_cards: Dict[str, torch.Tensor], step_valid: Dict[str, torch.Tensor], positions: Optional[torch.Tensor]=None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, k = validate_step_inputs(step_feats, step_cards, step_valid)
        step_mask = step_valid['GLOBAL'][..., 0].bool()
        if positions is None:
            positions = (torch.arange(k, device=step_mask.device, dtype=torch.float32) * TICKS_PER_DECISION).expand(b, k)
        elif tuple(positions.shape) != (b, k):
            raise ValueError(f'positions shape {tuple(positions.shape)} != {(b, k)}')
        z_step, hand_repr, entity_repr = self.step_encoder(step_feats, step_cards, step_valid, step_mask)
        z_t = self.temporal(z_step, positions, step_mask)
        return (z_step, z_t, step_mask, hand_repr, entity_repr)

    def heads(self, z_t: torch.Tensor, hand_repr: torch.Tensor, entity_repr: torch.Tensor, hand_cards: Optional[torch.Tensor], cell_mask: Optional[torch.Tensor], ability_mask: Optional[torch.Tensor], privileged: Optional[torch.Tensor]) -> Dict[str, Optional[torch.Tensor]]:
        action = self.gate_head(z_t).float()
        slot = self.slot_head(z_t, hand_repr).float()
        ability = masked_ability_logits(self.ability_head(z_t, entity_repr), ability_mask)
        value = self.value_head(z_t)
        aux_card, aux_result = self.aux_heads(z_t)
        cells = None
        if hand_cards is not None:
            z_rep = z_t.unsqueeze(-2).expand(*z_t.shape[:-1], HAND_SLOTS, z_t.shape[-1])
            cells = masked_cell_logits(self.cell_head(z_rep, hand_cards.long()), cell_mask)
        if cell_mask is not None:
            play_legal = cell_mask.bool().any(dim=(-1, -2))
            action_mask = torch.zeros_like(action, dtype=torch.bool)
            action_mask[..., ACTION_PLAY] = ~play_legal
            slot = slot.masked_fill(~cell_mask.bool().any(dim=-1), MASK_FILL)
            action = action.masked_fill(action_mask, MASK_FILL)
        if ability_mask is not None:
            action_mask = torch.zeros_like(action, dtype=torch.bool)
            action_mask[..., ACTION_ABILITY] = ~ability_mask.bool().any(dim=-1)
            action = action.masked_fill(action_mask, MASK_FILL)
        value_priv = None
        if privileged is not None:
            if privileged.shape[:-1] != z_t.shape[:-1] or privileged.shape[-1] != PRIVILEGED_RAW_DIM:
                raise ValueError(f'privileged shape {tuple(privileged.shape)} incompatible with {tuple(z_t.shape[:-1])} x {PRIVILEGED_RAW_DIM}')
            value_priv = self.value_priv_head(z_t, privileged)
        return {'action': action, 'slot': slot, 'cells': cells, 'ability': ability, 'value': value, 'value_priv': value_priv, 'aux_card': aux_card, 'aux_result': aux_result}

    def forward(self, step_feats: Dict[str, torch.Tensor], step_cards: Dict[str, torch.Tensor], step_valid: Dict[str, torch.Tensor], cell_mask: Optional[torch.Tensor]=None, ability_mask: Optional[torch.Tensor]=None, privileged: Optional[torch.Tensor]=None, positions: Optional[torch.Tensor]=None, compute_hand_cells: bool=True) -> PolicyOutput:
        z_step, z_t, step_mask, hand_repr, entity_repr = self.encode(step_feats, step_cards, step_valid, positions)
        if cell_mask is not None and tuple(cell_mask.shape) != tuple(z_t.shape[:2]) + (HAND_SLOTS, N_CELLS):
            raise ValueError(f'cell_mask shape {tuple(cell_mask.shape)} != {tuple(z_t.shape[:2]) + (HAND_SLOTS, N_CELLS)}')
        if ability_mask is None:
            ability_index = GROUP_SPECS['ENTITY'].column('ability_ready')
            ability_mask = step_valid['ENTITY'].bool() & (step_feats['ENTITY'][..., ability_index] > 0.5)
        if tuple(ability_mask.shape) != tuple(z_t.shape[:2]) + (ABILITY_SLOTS,):
            raise ValueError(f'ability_mask shape {tuple(ability_mask.shape)} != {tuple(z_t.shape[:2]) + (ABILITY_SLOTS,)}')
        hand_cards = step_cards['HAND'] if compute_hand_cells else None
        h = self.heads(z_t, hand_repr, entity_repr, hand_cards, cell_mask, ability_mask, privileged)
        return PolicyOutput(action_logits=h['action'], slot_logits=h['slot'], cell_logits=h['cells'], ability_logits=h['ability'], value=h['value'], value_priv=h['value_priv'], aux_opp_card=h['aux_card'], aux_result=h['aux_result'], step_repr=z_step, z_t=z_t, step_mask=step_mask, hand_repr=hand_repr, entity_repr=entity_repr)

    def cell_logits_for_cards(self, z_t: torch.Tensor, card_ids: torch.Tensor, cell_mask: Optional[torch.Tensor]=None) -> torch.Tensor:
        return masked_cell_logits(self.cell_head(z_t, card_ids.long()), cell_mask)

    def init_state(self, n: int, device: Optional[torch.device]=None) -> PolicyState:
        device = device or next(self.parameters()).device
        cfg = self.cfg
        m = max(cfg.window_K - 1, 0)
        kv = [(torch.zeros(n, cfg.n_heads, m, cfg.head_dim, device=device), torch.zeros(n, cfg.n_heads, m, cfg.head_dim, device=device)) for _ in range(cfg.n_temporal_layers)]
        return PolicyState(step_repr=torch.zeros(n, cfg.window_K, cfg.d_model, device=device), kv_cache=kv, cache_valid=torch.zeros(n, m, dtype=torch.bool, device=device), write_ptr=0, steps=torch.zeros(n, dtype=torch.long, device=device))

    def temporal_step(self, z_step: torch.Tensor, positions: torch.Tensor, state: PolicyState) -> torch.Tensor:
        n = z_step.shape[0]
        if state.n != n:
            raise ValueError(f'state has {state.n} rows, batch has {n}')
        cos, sin = self.temporal.positions_to_rope(positions.view(n, 1))
        x = z_step.view(n, 1, -1)
        m = state.cache_valid.shape[1]
        new_kv: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for block, (k_cache, v_cache) in zip(self.temporal.blocks, state.kv_cache):
            x, k, v = block.step(x, k_cache, v_cache, state.cache_valid, (cos, sin))
            new_kv.append((k, v))
        z_t = self.temporal.ln_out(x).view(n, -1)
        if m > 0:
            ptr = state.write_ptr
            for (k_cache, v_cache), (k, v) in zip(state.kv_cache, new_kv):
                k_cache[:, :, ptr] = k[:, :, 0].to(k_cache.dtype)
                v_cache[:, :, ptr] = v[:, :, 0].to(v_cache.dtype)
            state.cache_valid[:, ptr] = True
            state.write_ptr = (ptr + 1) % m
        state.step_repr = torch.roll(state.step_repr, shifts=-1, dims=1)
        state.step_repr[:, -1] = z_step.detach().float()
        if state.steps is not None:
            state.steps += 1
        return z_t

def _unsqueeze_step(mapping: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: v.unsqueeze(1) for k, v in mapping.items()}

def legal_structure(cell_mask: torch.Tensor, ability_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    slot_legal = cell_mask.bool().any(dim=-1)
    return (slot_legal, slot_legal.any(dim=-1), ability_mask.bool().any(dim=-1))

def factored_log_prob(action_logits: torch.Tensor, slot_logits: torch.Tensor, hand_cell_logits: torch.Tensor, ability_logits: torch.Tensor, cell_mask: torch.Tensor, ability_mask: torch.Tensor, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    slot_legal, play_legal, ability_legal = legal_structure(cell_mask, ability_mask)
    family = action_logits.float().clone()
    family[..., ACTION_PLAY] = family[..., ACTION_PLAY].masked_fill(~play_legal, MASK_FILL)
    family[..., ACTION_ABILITY] = family[..., ACTION_ABILITY].masked_fill(~ability_legal, MASK_FILL)
    slot = slot_logits.float().masked_fill(~slot_legal, MASK_FILL)
    cells = hand_cell_logits.float().masked_fill(~cell_mask.bool(), MASK_FILL)
    abilities = ability_logits.float().masked_fill(~ability_mask.bool(), MASK_FILL)
    lt = F.log_softmax(family, dim=-1)
    ls = F.log_softmax(slot, dim=-1)
    lc = F.log_softmax(cells, dim=-1)
    la = F.log_softmax(abilities, dim=-1)
    actions = actions.long()
    if bool(((actions < 0) | (actions >= ABILITY_ACTION_OFFSET + ABILITY_SLOTS)).any()):
        raise ValueError('action id is outside the policy action space')
    is_play = (actions > 0) & (actions < ABILITY_ACTION_OFFSET)
    is_ability = actions >= ABILITY_ACTION_OFFSET
    flat = (actions - 1).clamp_min(0)
    s_idx = torch.div(flat, N_CELLS, rounding_mode='floor').clamp(0, HAND_SLOTS - 1)
    c_idx = flat % N_CELLS
    a_idx = (actions - ABILITY_ACTION_OFFSET).clamp(0, ABILITY_SLOTS - 1)
    type_idx = torch.where(is_play, ACTION_PLAY, torch.where(is_ability, ACTION_ABILITY, ACTION_WAIT))
    lp_type = lt.gather(-1, type_idx.unsqueeze(-1)).squeeze(-1)
    lp_slot = ls.gather(-1, s_idx.unsqueeze(-1)).squeeze(-1)
    lp_cell = lc.gather(-2, s_idx[..., None, None].expand(*s_idx.shape, 1, N_CELLS)).squeeze(-2).gather(-1, c_idx.unsqueeze(-1)).squeeze(-1)
    lp_ability = la.gather(-1, a_idx.unsqueeze(-1)).squeeze(-1)
    log_prob = lp_type + torch.where(is_play, lp_slot + lp_cell, torch.zeros_like(lp_type)) + torch.where(is_ability, lp_ability, torch.zeros_like(lp_type))
    pt, ps, pc, pa = (lt.exp(), ls.exp(), lc.exp(), la.exp())
    h_type = -(pt * lt).sum(-1)
    h_slot = -(ps * ls).sum(-1)
    h_cell = -(pc * lc).sum(-1)
    h_ability = -(pa * la).sum(-1)
    entropy = h_type + pt[..., ACTION_PLAY] * (h_slot + (ps * h_cell).sum(-1)) + pt[..., ACTION_ABILITY] * h_ability
    return (log_prob, entropy)

@torch.no_grad()
def act(policy: CRTokenPolicy, tokens: Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]], valid: Dict[str, torch.Tensor], cell_mask: torch.Tensor, state: PolicyState, *, ability_mask: Optional[torch.Tensor]=None, positions: Optional[torch.Tensor]=None, greedy: bool=False, generator: Optional[torch.Generator]=None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, PolicyState]:
    step_feats, step_cards = tokens
    feats, cards, vmask = (_unsqueeze_step(step_feats), _unsqueeze_step(step_cards), _unsqueeze_step(valid))
    n, _ = validate_step_inputs(feats, cards, vmask)
    if tuple(cell_mask.shape) != (n, HAND_SLOTS, N_CELLS):
        raise ValueError(f'cell_mask shape {tuple(cell_mask.shape)} != {(n, HAND_SLOTS, N_CELLS)}')
    if ability_mask is None:
        ready_col = GROUP_SPECS['ENTITY'].column('ability_ready')
        ability_mask = valid['ENTITY'].bool() & (step_feats['ENTITY'][..., ready_col] > 0.5)
    if tuple(ability_mask.shape) != (n, ABILITY_SLOTS):
        raise ValueError(f'ability_mask shape {tuple(ability_mask.shape)} != {(n, ABILITY_SLOTS)}')
    step_mask = vmask['GLOBAL'][..., 0].bool()
    if not bool(step_mask.all()):
        raise ValueError('act() requires GLOBAL valid for every row')
    if positions is None:
        assert state.steps is not None
        positions = state.steps.float() * TICKS_PER_DECISION
    z_step, hand_repr, entity_repr = policy.step_encoder(feats, cards, vmask, step_mask)
    z_t = policy.temporal_step(z_step.view(n, -1), positions.float(), state)
    h = policy.heads(z_t, hand_repr.view(n, HAND_SLOTS, -1), entity_repr.view(n, ABILITY_SLOTS, -1), step_cards['HAND'], None, ability_mask, None)
    with fp32_region(z_t):
        slot_legal, play_legal, ability_legal = legal_structure(cell_mask, ability_mask)
        family = h['action'].float().clone()
        family[:, ACTION_PLAY] = family[:, ACTION_PLAY].masked_fill(~play_legal, MASK_FILL)
        family[:, ACTION_ABILITY] = family[:, ACTION_ABILITY].masked_fill(~ability_legal, MASK_FILL)
        slot = h['slot'].float().masked_fill(~slot_legal, MASK_FILL)
        cells = h['cells'].float().masked_fill(~cell_mask.bool(), MASK_FILL)
        abilities = h['ability'].float().masked_fill(~ability_mask.bool(), MASK_FILL)
        if greedy:
            kind = family.argmax(-1)
            s = slot.argmax(-1)
            a = abilities.argmax(-1)
        else:
            kind = torch.multinomial(F.softmax(family, -1), 1, generator=generator).squeeze(-1)
            s = torch.multinomial(F.softmax(slot, -1), 1, generator=generator).squeeze(-1)
            a = torch.multinomial(F.softmax(abilities, -1), 1, generator=generator).squeeze(-1)
        chosen = cells.gather(1, s.view(n, 1, 1).expand(n, 1, N_CELLS)).squeeze(1)
        if greedy:
            c = chosen.argmax(-1)
        else:
            c = torch.multinomial(F.softmax(chosen, -1), 1, generator=generator).squeeze(-1)
        play = kind == ACTION_PLAY
        use_ability = kind == ACTION_ABILITY
        action = torch.where(play, 1 + s * N_CELLS + c, torch.zeros_like(c))
        action = torch.where(use_ability, ABILITY_ACTION_OFFSET + a, action)
        logp, _ = factored_log_prob(h['action'], h['slot'], h['cells'], h['ability'], cell_mask, ability_mask, action)
        value = h['value'].float()
    return (action, logp, value, state)
__all__ = ['CRTokenPolicy', 'PolicyOutput', 'PolicyState', 'PreLNBlock', 'RotaryEmbedding', 'StepEncoder', 'TemporalEncoder', 'act', 'apply_rotary', 'factored_log_prob', 'legal_structure']
