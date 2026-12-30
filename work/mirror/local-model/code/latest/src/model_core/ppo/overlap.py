from __future__ import annotations
import math
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple
import numpy as np
OVERLAP_SCHEMA = 'ppo-v7-overlap.1'
TRUNC_ALARM = 0.05
TRUNC_ALARM_BY_TYPE: Dict[str, float] = {'ability': 0.1}
TRUNC_STOP = 0.2
ESS_ALARM = 0.8
MIN_TYPE_ROWS = 200
IS_LOG_CLAMP = 20.0
TRACE_WINDOW = 25
STOP_NAME = 'overlap_is_truncation'
ARM_SPECIFIC_STOPS: Tuple[str, ...] = (STOP_NAME,)
ROW_TYPES: Tuple[str, ...] = ('wait', 'play', 'ability')
RULE_TYPES: Tuple[str, ...] = ('play', 'ability')
HEAD_NAMES: Tuple[str, ...] = ('family', 'slot', 'cell', 'ability')
IS_PREFIX = 'is/'

class LagError(ValueError):
    pass

def lag_of(data_digest: str, own: str, prev_start: Optional[str], prev_end: Optional[str]) -> int:
    d = str(data_digest)
    if d == str(own):
        return 0
    if prev_start is not None and prev_end is not None and (d == str(prev_start)) and (str(own) == str(prev_end)):
        return 1
    why = 'no previous update recorded (the first update of a block, a resume or a rollback is a fill)' if prev_start is None else f'previous update {str(prev_start)[:12]} -> {str(prev_end)[:12]}' + (" but the learner's weights changed since" if d == str(prev_start) else '')
    raise LagError(f'O1: shards played by policy {d[:12]}; the learner holds {str(own)[:12]} ({why}); only lag 0 or lag 1 data may be learned')

def lag_of_chain(data_digest: str, own: str, chain: Sequence[Tuple[Optional[str], Optional[str]]]) -> int:
    d = str(data_digest)
    if d == str(own):
        return 0
    end = str(own)
    for k, (start, stop) in enumerate(chain, 1):
        if start is None or stop is None or str(stop) != end:
            break
        if d == str(start):
            return k
        end = str(start)
    if not chain or chain[0][0] is None:
        why = 'no previous update recorded (the first update of a block, a resume or a rollback is a fill)'
    else:
        why = 'previous updates ' + ', '.join((f'{str(a)[:12]} -> {str(b)[:12]}' for a, b in chain))
    raise LagError(f'O1: shards played by policy {d[:12]}; the learner holds {str(own)[:12]} ({why}); only data of lag 0 to {max(1, len(chain))} may be learned')

class VtraceResult(NamedTuple):
    advantages: np.ndarray
    targets: np.ndarray
    u: np.ndarray

def vtrace_scan(rewards: Any, values: Any, discounts: Any, lambdas: Any, traces: Any, dones: Any) -> VtraceResult:
    r, v, g, lam, c, d = (np.asarray(x, dtype=np.float64) for x in (rewards, values, discounts, lambdas, traces, dones))
    if not r.shape == v.shape == g.shape == lam.shape == c.shape == d.shape or r.ndim not in (1, 2) or r.shape[-1] == 0:
        raise ValueError(f'shape mismatch or empty: {r.shape} {v.shape} {g.shape} {lam.shape} {c.shape} {d.shape}')
    for name, x in (('rewards', r), ('values', v), ('discounts', g), ('lambdas', lam), ('traces', c)):
        if not np.all(np.isfinite(x)):
            raise ValueError(f'{name} must be finite')
    if np.any(c < 0.0):
        raise ValueError('traces must be >= 0')
    if not np.all((d == 0.0) | (d == 1.0)):
        raise ValueError('dones must be 0/1')
    if np.any(d[..., -1] != 1.0):
        raise ValueError('the last row must be terminal (truncated episodes are dropped,)')
    nd = 1.0 - d
    adv = np.zeros_like(r)
    uu = np.zeros_like(r)
    nxt_v = np.zeros(r.shape[:-1])
    nxt_u = np.zeros(r.shape[:-1])
    for k in range(r.shape[-1] - 1, -1, -1):
        delta = r[..., k] + g[..., k] * nxt_v * nd[..., k] - v[..., k]
        a = delta + g[..., k] * lam[..., k] * nd[..., k] * nxt_u
        u = c[..., k] * delta + g[..., k] * lam[..., k] * c[..., k] * nd[..., k] * nxt_u
        adv[..., k] = a
        uu[..., k] = u
        nxt_v, nxt_u = (v[..., k], u)
    return VtraceResult(adv, uu + v, uu)

def gae_vtrace_ragged(rewards: Any, values: Any, ticks: Any, lengths: Any, traces: Any, *, gamma_tick: float, lambda_tick: float) -> VtraceResult:
    from model_core.ppo import gae as G
    n = G._int_lengths(lengths)
    r = np.asarray(rewards, dtype=np.float64)
    if n.ndim != 1 or n.size == 0 or np.any(n < 1) or (int(n.sum()) != r.shape[0]):
        raise ValueError('lengths must be positive and sum to the number of rows')
    rows = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)
    ep = np.repeat(np.arange(n.size), n)
    k = int(n.max())
    pad = lambda x: G._scatter(np.asarray(x, dtype=np.float64), ep, rows, n.size, k)
    rp, vp, tp = (pad(r), pad(values), pad(ticks))
    cp = np.ones((n.size, k))
    cp[ep, rows] = np.asarray(traces, dtype=np.float64)
    G._check_factor('gamma_tick', gamma_tick)
    G._check_factor('lambda_tick', lambda_tick)
    valid = np.arange(k)[None, :] < n[:, None]
    dt = np.zeros_like(tp)
    for b in range(n.size):
        dt[b, :n[b]] = G.tick_intervals(tp[b, :n[b]])
    d = np.zeros_like(rp)
    d[np.arange(n.size), n - 1] = 1.0
    d[~valid] = 1.0
    out = vtrace_scan(np.where(valid, rp, 0.0), np.where(valid, vp, 0.0), float(gamma_tick) ** dt, float(lambda_tick) ** dt, cp, d)
    adv = np.where(valid, out.advantages, 0.0)
    tgt = np.where(valid, out.targets, 0.0)
    uu = np.where(valid, out.u, 0.0)
    return VtraceResult(adv[ep, rows], tgt[ep, rows], uu[ep, rows])

def is_weights(logp_prox: Any, mu: Any, forced: Any, *, rho_bar: float, c_bar: float, clamp: float=IS_LOG_CLAMP, neutral: Any=None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    lp = np.asarray(logp_prox, dtype=np.float64)
    m = np.asarray(mu, dtype=np.float64)
    f = np.asarray(forced, dtype=bool)
    if not lp.shape == m.shape == f.shape or lp.ndim != 1:
        raise ValueError(f'shape mismatch: {lp.shape} {m.shape} {f.shape}')
    if not (float(rho_bar) >= 1.0 and 0.0 < float(c_bar) <= float(rho_bar)):
        raise ValueError(f'need rho_bar >= 1 and 0 < c_bar <= rho_bar, got {rho_bar}, {c_bar}')
    one = f.copy()
    if neutral is not None:
        one |= np.asarray(neutral, dtype=bool)
    x = np.where(one, 0.0, lp - m)
    if not np.all(np.isfinite(x)):
        raise ValueError('non-finite log(pi_prox / mu) on a scored row')
    w = np.exp(np.clip(x, -float(clamp), float(clamp)))
    w[one] = 1.0
    return (w, np.minimum(float(rho_bar), w), np.minimum(float(c_bar), w))

def _wmean(x: np.ndarray, w: np.ndarray) -> float:
    s = float(w.sum())
    return float((w * x).sum() / s) if s > 0 else float('nan')

def _q(x: np.ndarray, q: float) -> float:
    return float(np.quantile(x, q)) if x.size else float('nan')

def _ess_norm(w: np.ndarray, rho: np.ndarray) -> float:
    if not float(w.sum()) > 0:
        return float('nan')
    wr = w * rho
    den = float((wr * wr).sum())
    base = float(w.sum()) ** 2 / float((w * w).sum())
    return float(wr.sum()) ** 2 / den / base if den > 0 else float('nan')

def k3_np(x: np.ndarray) -> np.ndarray:
    return np.clip(np.expm1(x) - x, 0.0, None)

def trace_prod(c: np.ndarray, lengths: Sequence[int], window: int=TRACE_WINDOW) -> float:
    lc = np.log(np.maximum(np.asarray(c, dtype=np.float64), 1e-300))
    vals: List[np.ndarray] = []
    off = 0
    for n in lengths:
        n = int(n)
        if n >= window:
            cs = np.concatenate([[0.0], np.cumsum(lc[off:off + n])])
            vals.append(np.exp(cs[window:] - cs[:-window]))
        off += n
    return float(np.concatenate(vals).mean()) if vals else float('nan')

def is_metrics(*, w: np.ndarray, rho: np.ndarray, c: np.ndarray, weight: np.ndarray, value_weight: np.ndarray, row_type: np.ndarray, valid: np.ndarray, logp_prox: np.ndarray, mu: np.ndarray, dt: np.ndarray, lengths: Sequence[int], lambda_tick: float, rho_bar: float, c_bar: float, adv_vt: np.ndarray, adv_plain: np.ndarray, tgt_vt: np.ndarray, tgt_plain: np.ndarray, head_prox: Optional[np.ndarray]=None, head_mu: Optional[np.ndarray]=None) -> Dict[str, Any]:
    W = np.asarray(weight, dtype=np.float64)
    Wv = np.asarray(value_weight, dtype=np.float64)
    rt = np.asarray(row_type)
    ok = np.asarray(valid, dtype=bool)
    live = W > 0
    x = np.where(ok, np.asarray(logp_prox, np.float64) - np.asarray(mu, np.float64), 0.0)
    xc = np.clip(x, -IS_LOG_CLAMP, IS_LOG_CLAMP)
    out: Dict[str, Any] = {}
    wl = w[live]
    out['is/ratio_mean'] = _wmean(w, W)
    out['is/ratio_p01'], out['is/ratio_p50'], out['is/ratio_p99'] = (_q(wl, 0.01), _q(wl, 0.5), _q(wl, 0.99))
    out['is/ratio_min'] = float(wl.min()) if wl.size else float('nan')
    out['is/ratio_max'] = float(wl.max()) if wl.size else float('nan')
    trunc = (w > float(rho_bar)).astype(np.float64)
    cut = (w < float(c_bar)).astype(np.float64)
    out['is/trunc_share'] = _wmean(trunc, W)
    out['is/trunc_n'] = int(live.sum())
    k3 = k3_np(xc)
    out['is/first_step_kl'] = _wmean(k3, W)
    out['is/ess_norm'] = _ess_norm(W, rho)
    for code, name in enumerate(ROW_TYPES):
        sel = rt == code
        Wt = np.where(sel, W, 0.0)
        out[f'is/trunc_share/{name}'] = _wmean(trunc, Wt)
        out[f'is/trunc_n/{name}'] = int((live & sel).sum())
        out[f'is/ess_norm/{name}'] = _ess_norm(W[sel], rho[sel])
        out[f'is/first_step_kl/{name}'] = _wmean(k3, Wt)
        d = np.abs(x[sel & ok])
        out[f'is/prox_dlogp_max/{name}'] = float(d.max()) if d.size else 0.0
    out['is/trace_cut_share'] = _wmean(cut, W)
    logc = np.log(np.maximum(c, 1e-300))
    out['is/log_c_mean'] = _wmean(logc, W)
    swdt = float((W * dt).sum())
    out['is/lambda_tick_eff'] = float(lambda_tick) * math.exp(float((W * logc).sum()) / swdt) if swdt > 0 else float('nan')
    out['is/rho_mean'] = _wmean(rho, W)
    out['is/c_mean'] = _wmean(c, W)
    out['is/trace_prod_25'] = trace_prod(c, lengths)
    out['is/w_max'] = float((W * rho).max()) if W.size else float('nan')
    wr = W * rho
    out['is/joint_k3_isw_start'] = _wmean(k3, wr)
    if head_prox is not None and head_mu is not None:
        hp, hm = (np.asarray(head_prox, np.float64), np.asarray(head_mu, np.float64))
        use = {'family': live, 'slot': live & (rt == 1), 'cell': live & (rt == 1), 'ability': live & (rt == 2)}
        for j, h in enumerate(HEAD_NAMES):
            s = use[h] & ok
            hx = np.clip(hp[s, j] - hm[s, j], -IS_LOG_CLAMP, IS_LOG_CLAMP)
            out[f'is/head_ratio_p99/{h}'] = _q(np.exp(hx), 0.99)
    sd = math.sqrt(max(_wmean((adv_plain - _wmean(adv_plain, W)) ** 2, W), 0.0)) if float(W.sum()) > 0 else 0.0
    out['is/adv_shift'] = _wmean(adv_vt - adv_plain, W) / sd if sd > 0 else float('nan')
    sdt = math.sqrt(max(_wmean((tgt_plain - _wmean(tgt_plain, Wv)) ** 2, Wv), 0.0)) if float(Wv.sum()) > 0 else 0.0
    out['is/target_shift'] = _wmean(tgt_vt - tgt_plain, Wv) / sdt if sdt > 0 else float('nan')
    wd = np.abs(x[live & (rt == 0)])
    out['is/wait_dlogp_committed_mean'] = float(wd.mean()) if wd.size else 0.0
    out['is/wait_dlogp_committed_p99'] = _q(wd, 0.99) if wd.size else 0.0
    return out

def _scoped(metrics: Mapping[str, Any], key: str) -> List[Tuple[str, float]]:
    out = [('overall', float(metrics.get(key, float('nan'))))]
    for t in RULE_TYPES:
        if int(metrics.get(f'is/trunc_n/{t}', 0) or 0) >= MIN_TYPE_ROWS:
            out.append((t, float(metrics.get(f'{key}/{t}', float('nan')))))
    return out

def trunc_alarm_of(scope: str) -> float:
    return float(TRUNC_ALARM_BY_TYPE.get(scope, TRUNC_ALARM))

def check_learner(metrics: Mapping[str, Any]) -> Tuple[List[str], Optional[str]]:
    alarms: List[str] = []
    stop: Optional[str] = None
    tr = _scoped(metrics, 'is/trunc_share')
    bad = [s for s, v in tr if not math.isfinite(v)]
    if bad:
        alarms.append(f"O3: truncation share not finite ({', '.join(bad)})")
    fin = [(s, v) for s, v in tr if math.isfinite(v)]
    if fin:
        s, v = max(fin, key=lambda t: t[1])
        if v > TRUNC_STOP:
            stop = f'O3: IS truncation share {v:.4f} ({s}) > {TRUNC_STOP:g} (w > rho_bar on too many rows)'
            alarms.append(stop)
        else:
            over = [(s, v) for s, v in fin if v > trunc_alarm_of(s)]
            if over:
                s, v = max(over, key=lambda t: t[1] / trunc_alarm_of(t[0]))
                alarms.append(f'O3: IS truncation share {v:.4f} ({s}) > {trunc_alarm_of(s):g}')
    es = _scoped(metrics, 'is/ess_norm')
    bad = [s for s, v in es if not math.isfinite(v)]
    if bad:
        alarms.append(f"O4: effective sample not finite ({', '.join(bad)})")
    fin = [(s, v) for s, v in es if math.isfinite(v)]
    if fin:
        s, v = min(fin, key=lambda t: t[1])
        if v < ESS_ALARM:
            alarms.append(f'O4: normalised effective sample {v:.4f} ({s}) < {ESS_ALARM:g}')
    return (alarms, stop)
