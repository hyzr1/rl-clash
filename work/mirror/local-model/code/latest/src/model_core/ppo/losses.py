from __future__ import annotations
from dataclasses import dataclass, field
import math
from typing import Dict, Mapping, Optional, Sequence, Tuple, Union
import torch
CLIP_EPS = 0.2
DUAL_CLIP = 3.0
KL_BETA = 0.01
BC_COEF = 0.0
ENTROPY_COEF = 0.0
LOG_RATIO_CLAMP = 20.0
DENOM_RTOL = 0.001
TINY_LOG_RATIO = -13.8
EARLY_STOP = {'joint_k3': 0.015, 'play_k3': 0.08, 'gate_kl': 0.002}
HEADS = ('family', 'slot', 'cells', 'ability')
HEAD_ALIASES = {'family': 'family', 'gate': 'family', 'kl_family': 'family', 'ent_family': 'family', 'slot': 'slot', 'kl_slot': 'slot', 'ent_slot': 'slot', 'cells': 'cells', 'cell': 'cells', 'kl_cell': 'cells', 'kl_cells': 'cells', 'ent_cell': 'cells', 'ability': 'ability', 'kl_ability': 'ability', 'ent_ability': 'ability'}
IDENTITY_RATIO_TOL = 0.0001
IDENTITY_KL_TOL = 1e-06
ROW_WAIT, ROW_PLAY, ROW_ABILITY = (0, 1, 2)
ROW_TYPE_NAMES = {ROW_WAIT: 'wait', ROW_PLAY: 'play', ROW_ABILITY: 'ability'}
Tensor = torch.Tensor
HeadRows = Tuple[Tensor, Tensor]

def _up(x: Tensor) -> Tensor:
    return x if x.dtype == torch.float64 else x.float()

def _check_same_shape(**ts: Tensor) -> None:
    shapes = {k: tuple(v.shape) for k, v in ts.items()}
    if len(set(shapes.values())) > 1:
        raise ValueError(f'per-row tensors must share one shape, got {shapes}')

def canonical_head(name: str) -> str:
    return HEAD_ALIASES.get(name, name)

def _canonical_keys(d: Mapping[str, object], what: str) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for k, v in d.items():
        c = canonical_head(k)
        if c in out:
            raise ValueError(f'{what}: two keys map to head {c!r} ({list(d)})')
        out[c] = v
    return out

def _coef_for(coef: Union[float, Mapping[str, float]], head: str, what: str) -> float:
    if not isinstance(coef, Mapping):
        return float(coef)
    cm = _canonical_keys(coef, what)
    if head not in cm:
        raise KeyError(f'{what}: no coefficient for head {head!r} (have {sorted(cm)})')
    return float(cm[head])

def _live(weight: Tensor) -> Tensor:
    return weight != 0

def _dead_to(x: Tensor, live: Tensor, fill: Union[float, Tensor]=0.0) -> Tensor:
    f = fill if torch.is_tensor(fill) else torch.full_like(x, fill)
    return torch.where(live, x, f)

def surrogate_denominator(weight: Tensor) -> Tensor:
    return _up(weight).sum()

def _resolve_denom(weight: Tensor, denom: Optional[Union[Tensor, float]]) -> Tuple[Tensor, bool]:
    w = _up(weight)
    if denom is None:
        return (w.sum(), False)
    d = torch.as_tensor(denom.detach() if torch.is_tensor(denom) else denom, dtype=w.dtype, device=w.device)
    if d.dim() != 0:
        raise ValueError('denom must be a scalar')
    return (d, True)

def _safe_div(num: Tensor, den: Tensor) -> Tensor:
    return torch.where(den > 0, num / torch.where(den > 0, den, torch.ones_like(den)), torch.zeros_like(num))

def _normalise(num: Tensor, w_sum: Tensor, d: Tensor, check: bool) -> Tensor:
    out = _safe_div(num, d)
    if check:
        bad = d < w_sum.to(d.dtype) * (1.0 - DENOM_RTOL)
        out = torch.where(bad, torch.full_like(out, float('nan')), out)
    return out

def weighted_mean(x: Tensor, weight: Tensor) -> Tensor:
    x = _up(x)
    w = _up(weight).to(x.dtype)
    x = _dead_to(x, _live(w))
    return _safe_div((w * x).sum(), w.sum())

def clipped_objective(ratio: Tensor, advantage: Tensor, *, eps: float=CLIP_EPS, dual_clip: Optional[float]=DUAL_CLIP) -> Tensor:
    if dual_clip is not None and (not dual_clip > 1.0 + eps):
        raise ValueError(f'dual_clip c must exceed 1 + eps, got c={dual_clip}, eps={eps}')
    a = advantage.to(ratio.dtype)
    obj = torch.min(ratio * a, torch.clamp(ratio, 1.0 - eps, 1.0 + eps) * a)
    if dual_clip is not None:
        obj = torch.where(a < 0, torch.max(obj, dual_clip * a), obj)
    return obj

def clipped_surrogate(logp_new: Tensor, logp_prox: Tensor, advantage: Tensor, weight: Tensor, *, denom: Optional[Union[Tensor, float]]=None, eps: float=CLIP_EPS, dual_clip: Optional[float]=DUAL_CLIP, is_weight: Optional[Tensor]=None) -> Tensor:
    _check_same_shape(logp_new=logp_new, logp_prox=logp_prox, advantage=advantage, weight=weight)
    lp_new = _up(logp_new)
    w = _up(weight).detach().to(lp_new.dtype)
    live = _live(w)
    log_ratio = _dead_to(lp_new - _up(logp_prox).detach().to(lp_new.dtype), live)
    if dual_clip is not None and math.log(dual_clip) < LOG_RATIO_CLAMP:
        hi = LOG_RATIO_CLAMP
    else:
        hi = math.log(torch.finfo(lp_new.dtype).max) - 1.0
    ratio = torch.exp(log_ratio.clamp(-LOG_RATIO_CLAMP, hi))
    a = _dead_to(_up(advantage).detach().to(ratio.dtype), live)
    obj = clipped_objective(ratio, a, eps=eps, dual_clip=dual_clip)
    if is_weight is not None:
        _check_same_shape(is_weight=is_weight, weight=weight)
        obj = obj * _dead_to(_up(is_weight).detach().to(obj.dtype), live)
    d, check = _resolve_denom(w, denom)
    return -_normalise((w * obj).sum(), w.sum(), d.to(obj.dtype), check)

@dataclass
class KLPenalty:
    loss: Tensor
    terms: Dict[str, Tensor]
    own_row_mean: Dict[str, Tensor]
    own_weight_sum: Dict[str, Tensor]
    denom: Tensor
    beta: Dict[str, float] = field(default_factory=dict)

    def log(self, prefix: str='kl') -> Dict[str, float]:
        out: Dict[str, float] = {}
        for h in self.terms:
            out[f'{prefix}/{h}'] = float(self.own_row_mean[h])
            out[f'{prefix}_term/{h}'] = float(self.terms[h].detach())
            out[f'{prefix}_weight_sum/{h}'] = float(self.own_weight_sum[h])
        return out

def _head_sums(head_rows: Mapping[str, HeadRows], denom: Union[Tensor, float], coef: Union[float, Mapping[str, float]], what: str):
    if not head_rows:
        raise ValueError(f'{what} needs at least one head')
    rows = _canonical_keys(head_rows, what)
    out = {}
    for h, (x, w) in rows.items():
        _check_same_shape(x=x, w=w)
        b = _coef_for(coef, h, what)
        x_u = _up(x)
        w_u = _up(w).detach().to(x_u.dtype)
        x_u = _dead_to(x_u, _live(w_u))
        d, _ = _resolve_denom(w_u, denom)
        w_sum = w_u.sum()
        term = b * _normalise((w_u * x_u).sum(), w_sum, d, True)
        out[h] = (term, _safe_div((w_u * x_u.detach()).sum(), w_sum), w_sum, d)
    return out

def kl_penalty(head_kl: Mapping[str, HeadRows], denom: Union[Tensor, float], *, beta: Union[float, Mapping[str, float]]=KL_BETA) -> KLPenalty:
    parts = _head_sums(head_kl, denom, beta, 'kl_penalty')
    terms = {h: p[0] for h, p in parts.items()}
    total: Optional[Tensor] = None
    for t in terms.values():
        total = t if total is None else total + t.to(total.dtype)
    d = next(iter(parts.values()))[3]
    used = {h: _coef_for(beta, h, 'kl_penalty') for h in parts}
    return KLPenalty(loss=total, terms=terms, own_row_mean={h: p[1] for h, p in parts.items()}, own_weight_sum={h: p[2] for h, p in parts.items()}, denom=d.detach(), beta=used)

def entropy_bonus(head_ent: Mapping[str, HeadRows], denom: Union[Tensor, float], *, coef: Union[float, Mapping[str, float]]=ENTROPY_COEF) -> Tensor:
    if not isinstance(coef, Mapping) and float(coef) == 0.0:
        if not head_ent:
            raise ValueError('entropy_bonus needs at least one head')
        x0 = _up(next(iter(head_ent.values()))[0])
        return torch.zeros((), dtype=x0.dtype, device=x0.device)
    parts = _head_sums(head_ent, denom, coef, 'entropy_bonus')
    total: Optional[Tensor] = None
    for term, *_ in parts.values():
        total = term if total is None else total + term.to(total.dtype)
    return -total

def grad_norm(loss: Tensor, params: Sequence[Tensor]) -> float:
    ps = [p for p in params if p.requires_grad]
    if not ps or not loss.requires_grad:
        return 0.0
    gs = torch.autograd.grad(loss, ps, retain_graph=True, allow_unused=True)
    sq = sum((float(g.detach().double().pow(2).sum()) for g in gs if g is not None))
    return math.sqrt(sq)

def kl_grad_ratio(kl_terms: Mapping[str, Tensor], surrogate: Tensor, params: Sequence[Tensor]) -> Dict[str, float]:
    g_s = grad_norm(surrogate, params)
    out: Dict[str, float] = {}
    for h, t in kl_terms.items():
        g_h = grad_norm(t, params)
        out[h] = g_h / g_s if g_s > 0 else math.inf if g_h > 0 else 0.0
    return out

def value_loss(value: Tensor, target: Tensor, weight: Tensor, *, denom: Optional[Union[Tensor, float]]=None) -> Tensor:
    _check_same_shape(value=value, target=target, weight=weight)
    v = _up(value)
    w = _up(weight).detach().to(v.dtype)
    live = _live(w)
    v = _dead_to(v, live)
    g = _dead_to(_up(target).detach().to(v.dtype), live)
    err = (v - g).pow(2)
    d, check = _resolve_denom(w, denom)
    return _normalise((w * err).sum(), w.sum(), d.to(v.dtype), check)

def bc_loss(logp_human: Tensor, weight: Tensor, denom: Union[Tensor, float], *, coef: float=BC_COEF) -> Tensor:
    _check_same_shape(logp_human=logp_human, weight=weight)
    lp = _up(logp_human)
    if coef == 0.0:
        return torch.zeros((), dtype=lp.dtype, device=lp.device)
    w = _up(weight).detach().to(lp.dtype)
    lp = _dead_to(lp, _live(w))
    d, _ = _resolve_denom(w, denom)
    return coef * _safe_div(-(w * lp).sum(), d.to(lp.dtype))

def k3(log_ratio: Tensor) -> Tensor:
    x = _up(log_ratio).detach()
    val = (torch.expm1(x) - x).clamp_min(0.0)
    return torch.where(torch.isinf(x), torch.full_like(val, float('inf')), val)

def _q(x: Tensor, q: float) -> float:
    return float(torch.quantile(x.double(), q)) if x.numel() else float('nan')

def update_metrics(logp_new: Tensor, logp_prox: Tensor, weight: Tensor, play: Tensor, *, advantage: Optional[Tensor]=None, gate_kl: Optional[Tensor]=None, entropy: Optional[Mapping[str, HeadRows]]=None, eps: float=CLIP_EPS, dual_clip: Optional[float]=DUAL_CLIP) -> Dict[str, float]:
    _check_same_shape(logp_new=logp_new, logp_prox=logp_prox, weight=weight, play=play)
    with torch.no_grad():
        lp_new = _up(logp_new).detach()
        w = _up(weight).detach().to(lp_new.dtype)
        live = _live(w)
        lr = _dead_to(lp_new - _up(logp_prox).detach().to(lp_new.dtype), live)
        r = torch.exp(lr)
        pm = play.bool()
        wp = torch.where(pm, w, torch.zeros_like(w))
        kk = k3(lr)
        clipped = ((r - 1.0).abs() > eps).to(r.dtype)
        rl = r[w > 0]
        out: Dict[str, float] = {'joint_k3': float(weighted_mean(kk, w)), 'play_k3': float(weighted_mean(kk, wp)), 'clip_frac': float(weighted_mean(clipped, w)), 'play_clip_frac': float(weighted_mean(clipped, wp)), 'ratio_mean': float(weighted_mean(r, w)), 'ratio_min': float(rl.min()) if rl.numel() else float('nan'), 'ratio_max': float(rl.max()) if rl.numel() else float('nan'), 'ratio_p01': _q(rl, 0.01), 'ratio_p99': _q(rl, 0.99), 'weight_sum': float(w.sum()), 'play_weight_sum': float(wp.sum())}
        if advantage is not None:
            _check_same_shape(advantage=advantage, weight=weight)
            if dual_clip is None:
                out['dual_clip_frac'] = 0.0
            else:
                a = _dead_to(_up(advantage).detach().to(r.dtype), live)
                hit = ((a < 0) & (r > dual_clip)).to(r.dtype)
                out['dual_clip_frac'] = float(weighted_mean(hit, w))
        if gate_kl is not None:
            _check_same_shape(gate_kl=gate_kl, weight=weight)
            out['gate_kl'] = float(weighted_mean(_up(gate_kl).detach().to(r.dtype), w))
        for h, (ent, we) in _canonical_keys(entropy or {}, 'update_metrics entropy').items():
            _check_same_shape(ent=ent, w=we)
            we_u = _up(we).detach()
            ws = float(we_u.sum())
            out[f'entropy/{h}'] = float(weighted_mean(_up(ent).detach(), we_u)) if ws > 0 else float('nan')
            out[f'entropy_weight_sum/{h}'] = ws
    return out

def tiny_ratio_shares(logp_new: Tensor, logp_prox: Tensor, weight: Tensor, row_type: Tensor, *, cut: float=TINY_LOG_RATIO) -> Dict[str, float]:
    _check_same_shape(logp_new=logp_new, logp_prox=logp_prox, weight=weight, row_type=row_type)
    out: Dict[str, float] = {}
    with torch.no_grad():
        lp = _up(logp_new).detach()
        w = _up(weight).detach().to(lp.dtype)
        live = _live(w)
        lr = _dead_to(lp - _up(logp_prox).detach().to(lp.dtype), live)
        tiny = live & (lr < float(cut))
        rt = torch.as_tensor(row_type, device=lp.device).long()
        for code, name in ROW_TYPE_NAMES.items():
            sel = live & (rt == code)
            n = int(sel.sum())
            k = int((tiny & sel).sum())
            ws = float(w[sel].sum())
            out[f'tiny_ratio_share/{name}'] = k / n if n else float('nan')
            out[f'tiny_ratio_wshare/{name}'] = float(w[tiny & sel].sum()) / ws if ws > 0 else float('nan')
            out[f'tiny_ratio_rows/{name}'] = float(n)
    return out

def early_stop(metrics: Mapping[str, float], thresholds: Optional[Mapping[str, Optional[float]]]=None, *, strict: bool=True) -> Tuple[str, ...]:
    th = {**EARLY_STOP, **(thresholds or {})}
    tripped = []
    for k, lim in th.items():
        if lim is None:
            continue
        if k not in metrics:
            if strict:
                raise KeyError(f'early_stop: metric {k!r} missing (pass it, set thresholds={{{k!r}: None}} to drop the limit, or strict=False)')
            continue
        v = float(metrics[k])
        if not math.isfinite(v) or v > lim:
            tripped.append(k)
    return tuple(tripped)

@dataclass
class IdentityReport:
    max_abs_ratio_dev: Dict[str, float]
    rows: Dict[str, int]
    max_ref_kl: Dict[str, float]
    ratio_tol: float = IDENTITY_RATIO_TOL
    kl_tol: float = IDENTITY_KL_TOL
    failures: Tuple[str, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return not self.failures

def identity_check(logp_new: Tensor, logp_prox: Tensor, row_type: Tensor, ref_kl: Optional[Mapping[str, Union[Tensor, float]]]=None, *, mask: Optional[Tensor]=None, ratio_tol: float=IDENTITY_RATIO_TOL, kl_tol: float=IDENTITY_KL_TOL) -> IdentityReport:
    _check_same_shape(logp_new=logp_new, logp_prox=logp_prox, row_type=row_type)
    with torch.no_grad():
        dev = (torch.exp(_up(logp_new).detach().double() - _up(logp_prox).detach().double()) - 1.0).abs()
        keep = torch.ones_like(dev, dtype=torch.bool) if mask is None else mask.bool()
        rt = row_type.long()
        unknown = set((int(x) for x in torch.unique(rt[keep]).tolist())) - set(ROW_TYPE_NAMES)
        if unknown:
            raise ValueError(f'unknown row types {sorted(unknown)} (expected {sorted(ROW_TYPE_NAMES)})')
        mx: Dict[str, float] = {}
        cnt: Dict[str, int] = {}
        fails = []
        for code, name in ROW_TYPE_NAMES.items():
            sel = keep & (rt == code)
            d = dev[sel]
            cnt[name] = int(sel.sum())
            mx[name] = float(d.max()) if d.numel() else 0.0
            if not math.isfinite(mx[name]) or (d.numel() and (not bool(torch.isfinite(d).all()))) or (not mx[name] < ratio_tol):
                fails.append(f'ratio/{name}')
        kls: Dict[str, float] = {}
        for h, v in (ref_kl or {}).items():
            t = torch.as_tensor(v).detach().double()
            kls[h] = float(t.max()) if t.numel() else 0.0
            if not math.isfinite(kls[h]) or (t.numel() and (not bool(torch.isfinite(t).all()))) or (not kls[h] < kl_tol):
                fails.append(f'kl/{h}')
    return IdentityReport(max_abs_ratio_dev=mx, rows=cnt, max_ref_kl=kls, ratio_tol=ratio_tol, kl_tol=kl_tol, failures=tuple(fails))

def assert_identity(*args, **kwargs) -> IdentityReport:
    rep = identity_check(*args, **kwargs)
    if not rep.ok:
        raise AssertionError(f"PPO update-0 identity failed: {', '.join(rep.failures)}; max|r-1| by row type {rep.max_abs_ratio_dev} (tol {rep.ratio_tol}), max KL(theta0||ref) {rep.max_ref_kl} (tol {rep.kl_tol})")
    return rep
__all__ = ['CLIP_EPS', 'DUAL_CLIP', 'KL_BETA', 'BC_COEF', 'ENTROPY_COEF', 'LOG_RATIO_CLAMP', 'DENOM_RTOL', 'EARLY_STOP', 'IDENTITY_RATIO_TOL', 'IDENTITY_KL_TOL', 'ROW_WAIT', 'ROW_PLAY', 'ROW_ABILITY', 'ROW_TYPE_NAMES', 'HEADS', 'HEAD_ALIASES', 'canonical_head', 'surrogate_denominator', 'weighted_mean', 'clipped_objective', 'clipped_surrogate', 'KLPenalty', 'kl_penalty', 'entropy_bonus', 'grad_norm', 'kl_grad_ratio', 'value_loss', 'bc_loss', 'k3', 'update_metrics', 'early_stop', 'IdentityReport', 'identity_check', 'assert_identity', 'TINY_LOG_RATIO', 'tiny_ratio_shares']
