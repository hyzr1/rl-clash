from __future__ import annotations
import math
from typing import Any, Dict, Mapping, Optional, Union
import torch
from model_core.nn import schema_sfnet_v1 as S
from model_core.nn.sf_net import MASK_FILL
LOG_ZERO = -1e+30
LEGAL_THRESHOLD = MASK_FILL / 2
SERIES_RATE = 0.0001
T_MIN = 0.001
WAIT, PLAY, ABILITY = (S.FAMILY_WAIT, S.FAMILY_PLAY, S.FAMILY_ABILITY)
Out = Mapping[str, torch.Tensor]
Action = Mapping[str, Any]

def legal(logits: torch.Tensor) -> torch.Tensor:
    return logits.detach() > LEGAL_THRESHOLD

def legal_masks(out: Out) -> Dict[str, torch.Tensor]:
    slot_legal = legal(out['slot'])
    ready = legal(out['ability'])
    avail = torch.as_tensor(out['ability_avail'], device=slot_legal.device).bool().reshape(-1)
    legal_any = slot_legal.any(-1)
    return {'slot_legal': slot_legal, 'legal_any': legal_any, 'n_slots': slot_legal.sum(-1), 'ability_ready': ready, 'ability_avail': avail, 'n_ready': ready.sum(-1), 'forced': ~legal_any & ~avail}

def forced_mask(out: Out) -> torch.Tensor:
    return legal_masks(out)['forced']

def _dt64(dt: Union[torch.Tensor, float], like: torch.Tensor) -> torch.Tensor:
    t = torch.as_tensor(dt, dtype=torch.float64, device=like.device)
    return t.expand(like.shape[0]) if t.dim() == 0 else t.reshape(-1)

def family_log_probs(family_logits: torch.Tensor, ability_avail: torch.Tensor, legal_any: torch.Tensor, dt: Union[torch.Tensor, float], u_ticks: float=S.U_TICKS) -> torch.Tensor:
    lf = family_logits.double()
    avail = ability_avail.to(lf.device).bool().reshape(-1)
    la_ok = legal_any.to(lf.device).bool().reshape(-1)
    d_p = lf[:, PLAY] - lf[:, WAIT]
    d_a = torch.where(avail, lf[:, ABILITY] - lf[:, WAIT], torch.full_like(d_p, LOG_ZERO))
    log_tot = torch.logsumexp(torch.stack([d_p, d_a], -1), -1)
    dt64 = _dt64(dt, lf)
    act_ok = dt64 > 0
    rate = torch.exp(log_tot) * dt64.clamp(min=0) / float(u_ticks)
    log_none = -rate
    small = rate < SERIES_RATE
    one, zero = (torch.ones_like(rate), torch.zeros_like(rate))
    log_act_big = torch.log(-torch.expm1(-torch.where(small, one, rate)))
    r_s = torch.where(small, rate, zero)
    log_rate = log_tot + torch.log(torch.where(act_ok, dt64, one) / float(u_ticks))
    log_act_small = log_rate - r_s / 2 + r_s * r_s / 24
    log_act = torch.where(act_ok, torch.where(small, log_act_small, log_act_big), torch.full_like(rate, LOG_ZERO))
    log_play = log_act + d_p - log_tot
    log_ab = torch.where(avail & act_ok, log_act + d_a - log_tot, torch.full_like(rate, LOG_ZERO))
    log_wait_exec = torch.where(la_ok, log_none, torch.logaddexp(log_none, log_play))
    log_play_exec = torch.where(la_ok & act_ok, log_play, torch.full_like(rate, LOG_ZERO))
    return torch.stack([log_wait_exec, log_play_exec, log_ab], -1)

def family_possible(ability_avail: torch.Tensor, legal_any: torch.Tensor, dt: Union[torch.Tensor, float], family_logits: torch.Tensor) -> torch.Tensor:
    pos = _dt64(dt, family_logits) > 0
    avail = ability_avail.to(pos.device).bool().reshape(-1)
    return torch.stack([torch.ones_like(pos), legal_any.to(pos.device).bool().reshape(-1) & pos, avail & pos], -1)

def scatter_cells(cells: Optional[torch.Tensor], cell_play_index: torch.Tensor, n: int, *, n_cells: int=S.N_CELLS, dtype: Optional[torch.dtype]=None) -> torch.Tensor:
    idx = torch.as_tensor(cell_play_index).long().reshape(-1)
    if cells is None:
        if idx.numel():
            raise ValueError("cell_play_index names play rows but out['cells'] is missing")
        return torch.full((n, n_cells), MASK_FILL, dtype=dtype or torch.float32, device=idx.device)
    if cells.dim() != 2 or cells.shape[0] != idx.numel():
        raise ValueError(f'cells {tuple(cells.shape)} do not match cell_play_index ({idx.numel()} rows)')
    full = torch.full((n, cells.shape[-1]), MASK_FILL, dtype=cells.dtype, device=cells.device)
    return full.index_put((idx.to(cells.device),), cells)

def row_cells(out: Out) -> Optional[torch.Tensor]:
    n = out['family'].shape[0]
    cells = out.get('cells')
    idx = out.get('cell_play_index')
    n_idx = torch.as_tensor(idx).numel() if idx is not None else -1
    if idx is not None and (cells is None or (cells.dim() == 2 and cells.shape[0] == n_idx)):
        dtype = cells.dtype if cells is not None else out['slot'].dtype
        return scatter_cells(cells, idx, n, dtype=dtype)
    if cells is None:
        return None
    if cells.dim() not in (2, 3) or cells.shape[0] != n:
        raise ValueError(f"cells {tuple(cells.shape)} are not row-aligned with {n} rows (raw forward cells need out['cell_play_index'])")
    return cells

def _log_softmax64(logits: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(logits.double(), -1)

def head_log_probs(out: Out, dt: Union[torch.Tensor, float], *, u_ticks: float=S.U_TICKS) -> Dict[str, torch.Tensor]:
    m = legal_masks(out)
    fam = out['family']
    lp = {'family': family_log_probs(fam, m['ability_avail'], m['legal_any'], dt, u_ticks), 'family_possible': family_possible(m['ability_avail'], m['legal_any'], dt, fam), 'slot': _log_softmax64(out['slot']), 'ability': _log_softmax64(out['ability'])}
    cells = row_cells(out)
    if cells is not None:
        lp['cells'] = _log_softmax64(cells)
        lp['cell_legal'] = legal(cells)
    lp.update(m)
    return lp

def _idx(action: Action, key: str, n: int, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(action[key], device=device).long().reshape(n)

def executed_family(out: Out, action: Action) -> torch.Tensor:
    legal_any = legal(out['slot']).any(-1)
    n = legal_any.shape[0]
    fam = _idx(action, 'family', n, legal_any.device)
    blocked = (fam == PLAY) & ~legal_any
    if 'play_blocked' in action and action['play_blocked'] is not None:
        blocked = blocked | torch.as_tensor(action['play_blocked'], device=fam.device).bool().reshape(n)
    return torch.where(blocked, torch.full_like(fam, WAIT), fam)

def _executed_cells(cells: torch.Tensor, slot: torch.Tensor) -> torch.Tensor:
    if cells.dim() == 3:
        return cells[torch.arange(cells.shape[0], device=cells.device), slot]
    return cells

def executed_logp_terms(out: Out, dt: Union[torch.Tensor, float], action: Action, *, u_ticks: float=S.U_TICKS, lp: Optional[Dict[str, torch.Tensor]]=None) -> Dict[str, torch.Tensor]:
    fam = executed_family(out, action)
    if lp is None:
        m = legal_masks(out)
        f_lp = family_log_probs(out['family'], m['ability_avail'], m['legal_any'], dt, u_ticks)
        poss = family_possible(m['ability_avail'], m['legal_any'], dt, out['family'])
        s_lp, a_lp = (_log_softmax64(out['slot']), _log_softmax64(out['ability']))
        cells = row_cells(out)
    else:
        m, f_lp, poss, s_lp, a_lp = (lp, lp['family'], lp['family_possible'], lp['slot'], lp['ability'])
        cells = None
    n = fam.shape[0]
    dev = f_lp.device
    fam = fam.to(dev)
    slot_raw, ab_raw = (_idx(action, 'slot', n, dev), _idx(action, 'ability', n, dev))
    n_slot, n_ab = (s_lp.shape[-1], a_lp.shape[-1])
    slot, ab = (slot_raw.clamp(0, n_slot - 1), ab_raw.clamp(0, n_ab - 1))
    is_play, is_ab = (fam == PLAY, fam == ABILITY)
    zero = torch.zeros(n, dtype=torch.float64, device=dev)
    fam_ok = (fam >= 0) & (fam <= 2)
    t_fam = f_lp.gather(-1, fam.clamp(0, 2).unsqueeze(-1)).squeeze(-1)
    t_slot = torch.where(is_play, s_lp.gather(-1, slot.unsqueeze(-1)).squeeze(-1), zero)
    t_ab = torch.where(is_ab, a_lp.gather(-1, ab.unsqueeze(-1)).squeeze(-1), zero)
    has_cells = cells is not None if lp is None else 'cells' in lp
    if bool(is_play.any()) and (not has_cells):
        raise KeyError("executed play rows need out['cells']")
    play_ok = (slot_raw >= 0) & (slot_raw < n_slot) & m['slot_legal'].gather(-1, slot.unsqueeze(-1)).squeeze(-1)
    if has_cells:
        if lp is None:
            raw = _executed_cells(cells, slot)
            cl, c_ok = (_log_softmax64(raw), legal(raw))
        else:
            cl, c_ok = (_executed_cells(lp['cells'], slot), _executed_cells(lp['cell_legal'], slot))
        cell_raw = _idx(action, 'cell', n, dev)
        cell = cell_raw.clamp(0, cl.shape[-1] - 1)
        t_cell = torch.where(is_play, cl.gather(-1, cell.unsqueeze(-1)).squeeze(-1), zero)
        play_ok = play_ok & (cell_raw >= 0) & (cell_raw < cl.shape[-1]) & c_ok.gather(-1, cell.unsqueeze(-1)).squeeze(-1)
    else:
        t_cell = zero
    ab_ok = (ab_raw >= 0) & (ab_raw < n_ab) & m['ability_ready'].gather(-1, ab.unsqueeze(-1)).squeeze(-1)
    valid = fam_ok & poss.gather(-1, fam.clamp(0, 2).unsqueeze(-1)).squeeze(-1) & (~is_play | play_ok) & (~is_ab | ab_ok)
    total = torch.where(valid, t_fam + t_slot + t_cell + t_ab, torch.full_like(zero, LOG_ZERO))
    return {'family': t_fam, 'slot': t_slot, 'cell': t_cell, 'ability': t_ab, 'total': total, 'executed_family': fam, 'valid': valid}

def executed_logp(out: Out, dt: Union[torch.Tensor, float], action: Action, *, u_ticks: float=S.U_TICKS) -> torch.Tensor:
    return executed_logp_terms(out, dt, action, u_ticks=u_ticks)['total']

def _cat_entropy(logp: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
    p = torch.exp(logp)
    return -torch.where(ok, p * logp, torch.zeros_like(logp)).sum(-1)

def _cat_kl(logp: torch.Tensor, logq: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
    p = torch.exp(logp)
    return torch.where(ok, p * (logp - logq), torch.zeros_like(logp)).sum(-1)

def _row_masks(lp: Dict[str, torch.Tensor], fam: torch.Tensor) -> Dict[str, torch.Tensor]:
    is_play, is_ab = (fam == PLAY, fam == ABILITY)
    return {'mask_family': ~lp['forced'], 'mask_slot': is_play & (lp['n_slots'] >= 2), 'mask_cell': is_play, 'mask_ability': is_ab & (lp['n_ready'] >= 2)}

def head_entropy(out: Out, dt: Union[torch.Tensor, float], action: Action, *, u_ticks: float=S.U_TICKS) -> Dict[str, torch.Tensor]:
    lp = head_log_probs(out, dt, u_ticks=u_ticks)
    fam = executed_family(out, action).to(lp['family'].device)
    n = fam.shape[0]
    slot = _idx(action, 'slot', n, fam.device).clamp(0, lp['slot'].shape[-1] - 1)
    res = {'ent_family': _cat_entropy(lp['family'], lp['family_possible']), 'ent_slot': _cat_entropy(lp['slot'], lp['slot_legal']), 'ent_ability': _cat_entropy(lp['ability'], lp['ability_ready'])}
    if 'cells' in lp:
        res['ent_cell'] = _cat_entropy(_executed_cells(lp['cells'], slot), _executed_cells(lp['cell_legal'], slot))
        if lp['cells'].dim() == 3:
            pf = torch.exp(lp['family'])
            h_cells = _cat_entropy(lp['cells'], lp['cell_legal'])
            ps = torch.where(lp['slot_legal'], torch.exp(lp['slot']), torch.zeros_like(lp['slot']))
            res['ent_joint'] = res['ent_family'] + pf[:, PLAY] * (res['ent_slot'] + (ps * h_cells).sum(-1)) + pf[:, ABILITY] * res['ent_ability']
    res.update(_row_masks(lp, fam))
    return res

def head_kl(out: Out, ref_out: Out, dt: Union[torch.Tensor, float], action: Action, *, u_ticks: float=S.U_TICKS) -> Dict[str, torch.Tensor]:
    lp = head_log_probs(out, dt, u_ticks=u_ticks)
    lq = head_log_probs(ref_out, dt, u_ticks=u_ticks)
    fam = executed_family(out, action).to(lp['family'].device)
    n = fam.shape[0]
    slot = _idx(action, 'slot', n, fam.device).clamp(0, lp['slot'].shape[-1] - 1)
    res = {'kl_family': _cat_kl(lp['family'], lq['family'], lp['family_possible']), 'kl_slot': _cat_kl(lp['slot'], lq['slot'], lp['slot_legal']), 'kl_ability': _cat_kl(lp['ability'], lq['ability'], lp['ability_ready'])}
    if 'cells' in lp and 'cells' in lq:
        res['kl_cell'] = _cat_kl(_executed_cells(lp['cells'], slot), _executed_cells(lq['cells'], slot), _executed_cells(lp['cell_legal'], slot))
        if lp['cells'].dim() == 3 and lq['cells'].dim() == 3:
            pf = torch.exp(lp['family'])
            kl_cells = _cat_kl(lp['cells'], lq['cells'], lp['cell_legal'])
            ps = torch.where(lp['slot_legal'], torch.exp(lp['slot']), torch.zeros_like(lp['slot']))
            res['kl_joint'] = res['kl_family'] + pf[:, PLAY] * (res['kl_slot'] + (ps * kl_cells).sum(-1)) + pf[:, ABILITY] * res['kl_ability']
    res.update(_row_masks(lp, fam))
    return res

def _check_t(name: str, t: float) -> float:
    t = float(t)
    if not (math.isfinite(t) and t >= T_MIN):
        raise ValueError(f'{name} must be a finite temperature >= {T_MIN}, got {t}')
    return t

def apply_temperature(out: Out, t_slot: float=1.0, t_cell: float=1.0, t_ability: float=1.0) -> Dict[str, torch.Tensor]:
    res = dict(out)
    for key, name, t in (('slot', 't_slot', t_slot), ('cells', 't_cell', t_cell), ('ability', 't_ability', t_ability)):
        t = _check_t(name, t)
        if t == 1.0 or key not in out:
            continue
        x = out[key]
        ok = legal(x)
        y = torch.where(ok, x / t, x)
        yd = y.detach()
        if not (torch.equal(yd > LEGAL_THRESHOLD, ok) and bool(torch.isfinite(yd[ok]).all())):
            raise ValueError(f'{name}={t} pushes legal {key} logits out of range (legality would change)')
        res[key] = y
    return res
__all__ = ['LOG_ZERO', 'LEGAL_THRESHOLD', 'SERIES_RATE', 'T_MIN', 'scatter_cells', 'row_cells', 'legal', 'legal_masks', 'forced_mask', 'family_log_probs', 'family_possible', 'head_log_probs', 'executed_family', 'executed_logp_terms', 'executed_logp', 'head_entropy', 'head_kl', 'apply_temperature']
