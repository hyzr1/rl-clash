from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
PHASE_KEYS = ('ev_first_third', 'ev_middle_third', 'ev_last_third')

def _finite(x: Any) -> Optional[float]:
    if x is None or isinstance(x, bool):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None

def grad_clip_raise(cfg: Any, clipped_frac_history: Sequence[float], already_raised: bool) -> Optional[float]:
    p = cfg.policy
    if already_raised:
        return None
    n = int(p.grad_clip_raise_after_updates)
    win = list(clipped_frac_history)[-n:]
    if len(win) < n:
        return None
    if all((_finite(x) is not None and float(x) > p.grad_clip_raise_clipped_frac for x in win)):
        return float(p.grad_clip_raised)
    return None

@dataclass(frozen=True)
class CellBonus:
    coef: Dict[str, float]
    cards: Tuple[str, ...]
    unchecked: Tuple[str, ...] = ()

def cell_entropy_bonus(cfg: Any, min_cell_entropy: Mapping[str, float], il_min_cell_entropy: Mapping[str, float], already_on: Sequence[str]=()) -> CellBonus:
    e = cfg.entropy
    frac = float(e.cell_trigger_frac_of_il)
    on = list(dict.fromkeys((str(c) for c in already_on)))
    unchecked = []
    for card in sorted(min_cell_entropy, key=str):
        h, ref = (_finite(min_cell_entropy[card]), _finite(il_min_cell_entropy.get(card)))
        if ref is None or ref <= 0.0 or h is None:
            unchecked.append(str(card))
            continue
        if h < frac * ref and str(card) not in on:
            on.append(str(card))
    coef = {str(k): float(v) for k, v in dict(e.coef).items()}
    if on:
        coef['cells'] = max(coef.get('cells', 0.0), float(e.cell_bonus))
    return CellBonus(coef=coef, cards=tuple(on), unchecked=tuple(unchecked))

@dataclass(frozen=True)
class WarmupStatus:
    stop: bool
    reason: str
    passed: Optional[bool]
    updates: int
    ev_overall: Optional[float]
    ev_last_third: Optional[float]
    ev_warmup_end: Optional[float]
    failures: Tuple[str, ...] = ()

def critic_warmup_status(cfg: Any, ev_history: Sequence[Mapping[str, Any]]) -> WarmupStatus:
    w = cfg.critic.warmup
    n = len(ev_history)
    last = ev_history[-1] if n else {}
    evo, evl = (_finite(last.get('ev_overall')), _finite(last.get('ev_last_third')))
    k = int(w.stop_trend_updates)
    reason = ''
    if n >= int(w.max_updates):
        reason = f'reached {int(w.max_updates)} warm-up updates'
    elif n > k:
        before, recent = (ev_history[:n - k], ev_history[n - k:])
        rose = []
        for key in PHASE_KEYS:
            best = max((v for v in (_finite(r.get(key)) for r in before) if v is not None), default=None)
            vals = [v for v in (_finite(r.get(key)) for r in recent) if v is not None]
            if vals and (best is None or max(vals) > best):
                rose.append(key)
        if not rose:
            reason = f'no per-phase EV rose over the last {k} updates'
    if not reason:
        return WarmupStatus(False, 'continue', None, n, evo, evl, None)
    fails = []
    if evo is None or evo < w.pass_ev_overall:
        fails.append(f'overall EV {evo} < {w.pass_ev_overall}')
    if evl is None or evl < w.pass_ev_last_third:
        fails.append(f'last-third EV {evl} < {w.pass_ev_last_third}')
    return WarmupStatus(True, reason, not fails, n, evo, evl, evo, tuple(fails))

def critic_warmup_early_status(cfg: Any, ev_history: Sequence[Mapping[str, Any]], *, why: str, min_updates: int=1) -> Optional[WarmupStatus]:
    w = cfg.critic.warmup
    n = len(ev_history)
    if n < max(1, int(min_updates)):
        return None
    last = ev_history[-1]
    evo, evl = (_finite(last.get('ev_overall')), _finite(last.get('ev_last_third')))
    if evo is None or evl is None or evo < w.pass_ev_overall or (evl < w.pass_ev_last_third):
        return None
    return WarmupStatus(True, f'early stop after {n} updates ({why}); pass lines met, the pinned stop rule had not fired', True, n, evo, evl, evo, ())

def critic_warmup_plateau_status(cfg: Any, ev_history: Sequence[Mapping[str, Any]]) -> Optional[WarmupStatus]:
    w = cfg.critic.warmup
    g = getattr(w, 'plateau_gain', None)
    if g is None:
        return None
    k = int(getattr(w, 'plateau_window', 3))
    n = len(ev_history)
    if n <= k:
        return None
    last = ev_history[-1]
    evo, evl = (_finite(last.get('ev_overall')), _finite(last.get('ev_last_third')))
    if evo is None or evl is None or evo < w.pass_ev_overall or (evl < w.pass_ev_last_third):
        return None
    vals = [_finite(r.get('ev_overall')) for r in ev_history]
    before = [v for v in vals[:n - k] if v is not None]
    recent = [v for v in vals[n - k:] if v is not None]
    if not before or not recent:
        return None
    gain = max(recent) - max(before)
    if gain >= float(g):
        return None
    return WarmupStatus(True, f'plateau after {n} updates: the best overall EV of the last {k} updates is {gain:+.4f} against the best before them (critic.warmup.plateau_gain = {float(g)}); pass lines met', True, n, evo, evl, evo, ())

@dataclass(frozen=True)
class PilotResult:
    passed: bool
    failures: Tuple[str, ...]
    retry: Optional[Dict[str, Any]]
    stop: bool
    detail: Dict[str, Any] = field(default_factory=dict)

def _median(xs: Sequence[float]) -> float:
    s = sorted(xs)
    m = len(s) // 2
    return s[m] if len(s) % 2 else 0.5 * (s[m - 1] + s[m])

def pilot_pass(cfg: Any, *, stop_rule_fired: bool, joint_kl_per_update: Sequence[float], plays_per_min_ratio: float, core_card_ratio: Mapping[str, float], g1_delta: float, g1_upper: float, ev_overall_end: float, ev_warmup_end: float, attempt: int=1, kl_flat: bool=False) -> PilotResult:
    m, g = (cfg.monitor, cfg.gates)
    fails: List[str] = []
    if stop_rule_fired:
        fails.append('a stop rule fired')
    kls = [float(x) for x in joint_kl_per_update if _finite(x) is not None]
    med = _median(kls) if kls else None
    if med is None or med > g.pilot_joint_kl_median_max:
        fails.append(f'median joint approx-KL {med} > {g.pilot_joint_kl_median_max}')
    lo, hi = m.plays_per_min_band
    pr = _finite(plays_per_min_ratio)
    if pr is None or not lo <= pr <= hi:
        fails.append(f'plays/min {pr}x IL outside [{lo}, {hi}]')
    for card in m.core_cards:
        r = _finite(core_card_ratio.get(card))
        if r is None or r < m.pilot_core_card_min_frac:
            fails.append(f'core card {card} {r}x IL < {m.pilot_core_card_min_frac}')
    d, up = (_finite(g1_delta), _finite(g1_upper))
    critic_bad = False
    if d is None or up is None or d < g.pilot_min_delta_pp / 100.0 - 1e-12 or (up < 0.0):
        fails.append(f'G1 at the pilot end clearly worse (delta {d}, upper {up}; need >= {g.pilot_min_delta_pp / 100.0:+.2f} and upper >= 0)')
    eo, ew = (_finite(ev_overall_end), _finite(ev_warmup_end))
    if eo is None or ew is None or eo < ew - m.value_ev_drop_from_warmup - 1e-12:
        fails.append(f'critic EV {eo} dropped more than {m.value_ev_drop_from_warmup} from the warm-up end {ew}')
        critic_bad = True
    detail = {'median_joint_kl': med, 'plays_per_min_ratio': pr, 'g1_delta': d, 'g1_upper': up, 'ev_overall_end': eo, 'ev_warmup_end': ew, 'attempt': int(attempt)}
    if not fails:
        return PilotResult(True, (), None, False, detail)
    if int(attempt) >= 2:
        return PilotResult(False, tuple(fails), None, True, detail)
    if critic_bad:
        retry = {'cause': 'critic', 'gae.lambda_tick': float(cfg.gae.lambda_tick_f1)}
    elif kl_flat:
        retry = {'cause': 'kl_flat', 'kl.beta': max(float(cfg.kl.beta) * float(m.kl_stall_beta_mult), float(cfg.kl.beta_min))}
    else:
        retry = {'cause': 'default', 'policy.lr': float(cfg.policy.lr) * float(m.temp_lr_mult)}
    return PilotResult(False, tuple(fails), retry, False, detail)

def p6_entry(cfg: Any, *, had_promotion: bool, plateau_after_promotion: bool, g2_score: Optional[float]=None, g2_ci_low: Optional[float]=None) -> Tuple[bool, str]:
    if had_promotion and plateau_after_promotion:
        return (True, 'plateau after a promotion')
    s, lo = (_finite(g2_score), _finite(g2_ci_low))
    if s is not None and lo is not None and (s >= cfg.gates.p6_entry_g2_min_score - 1e-12) and (lo > 0.5):
        return (True, f'cumulative G2 {s:.3f} >= {cfg.gates.p6_entry_g2_min_score} with CI low {lo:.3f} > 0.5')
    return (False, 'stay in P5')

def restart_rebase(cfg: Any, *, score: float, ci_low: float) -> Tuple[bool, str]:
    s, lo = (_finite(score), _finite(ci_low))
    if s is None or lo is None:
        return (False, 'no valid gate result')
    if s >= cfg.gates.restart_swap_min_score - 1e-12:
        return (True, f'score {s:.3f} >= {cfg.gates.restart_swap_min_score}')
    if lo > 0.5:
        return (True, f'CI low {lo:.3f} > 0.5')
    return (False, f'score {s:.3f}, CI low {lo:.3f}: keep the current reference')

def block_must_end(cfg: Any, *, elapsed_s: float, update_cycle_s: float) -> bool:
    rem = float(cfg.chain.block_timeout_s) - float(elapsed_s)
    cyc = _finite(update_cycle_s)
    if cyc is None or cyc <= 0.0:
        raise ValueError(f'update_cycle_s must be a positive number, got {update_cycle_s!r}')
    return rem < cyc
