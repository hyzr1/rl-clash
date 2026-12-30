from __future__ import annotations
from typing import Any, Dict, Mapping, Optional, Sequence
import numpy as np
ELIXIR_UNIT = 10000
HAND_SLOTS = 4
MINIMUM_PLAY_COST_KEYS = frozenset({'spiritempress', 'mergemaiden', 'mergemaidenmounted'})
MINIMUM_PLAY_COST = 3

def pending_costs(pending: Sequence[Any]) -> np.ndarray:
    return np.asarray([int(getattr(e, 'cost', e)) for e in pending], dtype=np.int64)

def pending_sum(pending: Sequence[Any]) -> int:
    c = pending_costs(pending)
    return int(np.maximum(c, 0).sum()) if c.size else 0

def client_affordable(elixir_fixed: Any, hand_cost: Any, pending_elixir: Any=0, hand_deck: Any=None) -> np.ndarray:
    hc = np.asarray(hand_cost, dtype=np.int64)
    avail = np.asarray(elixir_fixed, dtype=np.int64) - np.asarray(pending_elixir, dtype=np.int64) * ELIXIR_UNIT
    ok = (hc >= 0) & (avail[..., None] >= hc * ELIXIR_UNIT)
    if hand_deck is not None:
        ok &= np.asarray(hand_deck, dtype=np.int64) >= 0
    return ok

def play_costs(hand_deck: Any, hand_cost: Any, deck_keys: Optional[Sequence[Optional[str]]]=None) -> np.ndarray:
    hc = np.asarray(hand_cost, dtype=np.int64).copy()
    if deck_keys is not None:
        for i, d in enumerate(np.asarray(hand_deck, dtype=np.int64).reshape(-1)):
            if 0 <= d < len(deck_keys) and deck_keys[d] in MINIMUM_PLAY_COST_KEYS and (hc.reshape(-1)[i] >= 0):
                hc.reshape(-1)[i] = min(int(hc.reshape(-1)[i]), MINIMUM_PLAY_COST)
    return hc

def affordable_from_row(row: Any, pending: Sequence[Any]=(), deck_keys: Optional[Sequence[Optional[str]]]=None) -> np.ndarray:
    r = row[0] if getattr(row, 'shape', ()) == (1,) else row
    deck = np.asarray(r['hand_deck'])
    return client_affordable(int(r['elixir']), play_costs(deck, r['hand_cost'], deck_keys), pending_sum(pending), deck)

def affordable_from_state(obs: Mapping[str, Any], hist: Any, ctx: Any, t: Optional[int]=None) -> np.ndarray:
    from model_core.v7 import features as F
    t = int(obs['tick'] if t is None else t)
    me = obs['self']
    elixir = int(me['elixir_fixed'])
    hand = list(me.get('hand', []))[:HAND_SLOTS]
    deck = np.full(HAND_SLOTS, -1, np.int64)
    cost = np.full(HAND_SLOTS, -1, np.int64)
    for i, h in enumerate(hand):
        d = h.get('deck_index')
        if d is None or not 0 <= int(d) < len(ctx.deck):
            continue
        deck[i] = int(d)
        card = ctx.deck[int(d)]
        c = F.hand_cost(card, elixir, hist, t)
        cost[i] = F.minimum_play_cost(card, c) if c >= 0 else c
    return client_affordable(elixir, cost, pending_sum(hist.own_pending(t)), deck)

def apply_slot_mask(out: Mapping[str, Any], ok: Any) -> Dict[str, Any]:
    import torch
    from model_core.nn.sf_net import MASK_FILL
    slot = out['slot']
    m = torch.as_tensor(np.asarray(ok, dtype=bool) if not isinstance(ok, torch.Tensor) else ok, device=slot.device).bool()
    if m.dim() == 1:
        m = m.reshape(1, -1).expand_as(slot)
    if tuple(m.shape) != tuple(slot.shape):
        raise ValueError(f'client mask {tuple(m.shape)} does not match the slot logits {tuple(slot.shape)}')
    if bool(m.all()):
        return out if isinstance(out, dict) else dict(out)
    res = dict(out)
    res['slot'] = torch.where(m, slot, torch.full_like(slot, MASK_FILL))
    return res

def ability_tap_ok(elixir_fixed: Any, cost: Any, pending_elixir: Any=0) -> np.ndarray:
    c = np.asarray(-1 if cost is None else cost, dtype=np.int64)
    avail = np.asarray(elixir_fixed, dtype=np.int64) - np.asarray(pending_elixir, dtype=np.int64) * ELIXIR_UNIT
    return (c >= 0) & (avail >= c * ELIXIR_UNIT)

def ability_ok_from_state(ent: Any, obs: Mapping[str, Any], hist: Any, ctx: Any, t: Optional[int]=None) -> np.ndarray:
    from model_core.nn import schema_sfnet_v1 as S
    from model_core.v7 import features as F
    ok = np.ones(S.ABILITY_POINTER, dtype=bool)
    e = np.asarray(ent)[:S.ABILITY_POINTER]
    if e.size == 0:
        return ok
    ab = e['ab'].astype(np.int64)
    armed = np.nonzero((e['is_self'] > 0) & (ab & S.AB_READY != 0) & (ab & S.AB_LEGAL != 0))[0]
    if armed.size == 0:
        return ok
    t = int(obs['tick'] if t is None else t)
    elixir = int(obs['self']['elixir_fixed'])
    pend = pending_sum(hist.own_pending(t))
    names = {int(u['id']): u.get('name') or F.unit_name(u, ctx) for u in obs.get('units', [])}
    for i in armed:
        name = names.get(int(e['uid'][i]))
        cost = ctx.ability_costs.get(str(name)) if name else None
        ok[i] = bool(ability_tap_ok(elixir, cost, pend))
    return ok

def apply_ability_mask(out: Mapping[str, Any], ok: Any) -> Dict[str, Any]:
    import torch
    from model_core.nn.sf_net import MASK_FILL
    ab = out['ability']
    m = torch.as_tensor(np.asarray(ok, dtype=bool) if not isinstance(ok, torch.Tensor) else ok, device=ab.device).bool()
    if m.dim() == 1:
        m = m.reshape(1, -1).expand_as(ab)
    if tuple(m.shape) != tuple(ab.shape):
        raise ValueError(f'ability mask {tuple(m.shape)} does not match the ability logits {tuple(ab.shape)}')
    legal = ab > MASK_FILL / 2
    if not bool((legal & ~m).any()):
        return out if isinstance(out, dict) else dict(out)
    res = dict(out)
    res['ability'] = torch.where(m, ab, torch.full_like(ab, MASK_FILL))
    avail = torch.as_tensor(out['ability_avail'], device=ab.device).bool()
    res['ability_avail'] = avail & (legal & m).any(-1).reshape(avail.shape)
    return res

def apply_ability_tap_rule(out: Mapping[str, Any], ent: Any, obs: Mapping[str, Any], hist: Any, ctx: Any, t: Optional[int]=None) -> Dict[str, Any]:
    return apply_ability_mask(out, ability_ok_from_state(ent, obs, hist, ctx, t))
__all__ = ['ELIXIR_UNIT', 'HAND_SLOTS', 'MINIMUM_PLAY_COST_KEYS', 'pending_costs', 'pending_sum', 'client_affordable', 'play_costs', 'affordable_from_row', 'affordable_from_state', 'apply_slot_mask', 'ability_tap_ok', 'ability_ok_from_state', 'apply_ability_mask', 'apply_ability_tap_rule']
