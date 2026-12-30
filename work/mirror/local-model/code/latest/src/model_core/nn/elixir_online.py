from __future__ import annotations
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union
import numpy as np
ELIXIR_ONLINE_SCHEMA = 'cr-elixir-online.v1'

@dataclass(frozen=True)
class ElixirOnlineParams:
    start: float = 6.0
    cap: float = 10.0
    knots: Tuple[float, ...] = (2400.0, 4800.0)
    rates: Tuple[float, ...] = (1000.0 / 56.0, 1000.0 / 28.0, 1000.0 / 18.6)
    model: str = 'capped_recursion'
    boost: float = 0.0
    boost_floor: float = 5.0

    def __post_init__(self) -> None:
        if len(self.rates) != len(self.knots) + 1:
            raise ValueError('need len(rates) == len(knots) + 1')
        if any((b <= a for a, b in zip(self.knots, self.knots[1:]))):
            raise ValueError('knots must be strictly ascending')
        if any((r < 0 for r in self.rates)):
            raise ValueError('rates must be non-negative')
        if self.model not in ('capped_recursion', 'uncapped_integral'):
            raise ValueError(f'unknown elixir model {self.model!r}')
        if self.boost < 0 or self.boost_floor <= 0:
            raise ValueError('boost must be >= 0 and boost_floor > 0')

    def generated(self, ticks: Union[float, np.ndarray]) -> np.ndarray:
        t = np.asarray(ticks, dtype=np.float64)
        g = np.zeros_like(t)
        edges = (0.0,) + tuple(self.knots) + (np.inf,)
        for i, rate in enumerate(self.rates):
            lo, hi = (edges[i], edges[i + 1])
            g = g + np.clip(np.minimum(t, hi) - lo, 0.0, None) * (rate / 1000.0)
        return g

    def phase(self, ticks: Union[float, np.ndarray]) -> np.ndarray:
        t = np.asarray(ticks, dtype=np.float64)
        return np.searchsorted(np.asarray(self.knots), t, side='right').astype(np.int64)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d['knots'] = list(self.knots)
        d['rates'] = list(self.rates)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ElixirOnlineParams':
        return cls(start=float(data['start']), cap=float(data['cap']), knots=tuple((float(x) for x in data['knots'])), rates=tuple((float(x) for x in data['rates'])), model=str(data.get('model', 'capped_recursion')), boost=float(data.get('boost', 0.0)), boost_floor=float(data.get('boost_floor', 5.0)))

def estimate_between(e_after_last: np.ndarray, t_last: np.ndarray, t_now: np.ndarray, params: ElixirOnlineParams, mult: Union[float, np.ndarray]=1.0) -> np.ndarray:
    gain = (params.generated(t_now) - params.generated(t_last)) * np.asarray(mult, np.float64)
    if params.model == 'capped_recursion':
        return np.minimum(params.cap, np.asarray(e_after_last, dtype=np.float64) + gain)
    return np.clip(np.asarray(e_after_last, dtype=np.float64) + gain, 0.0, params.cap)

def recursion(ticks: np.ndarray, costs: np.ndarray, valid: np.ndarray, params: ElixirOnlineParams, *, correct: bool=True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ticks = np.asarray(ticks, dtype=np.float64)
    costs = np.asarray(costs, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    g_rows, length = ticks.shape
    gen = params.generated(np.where(valid, ticks, 0.0))
    e_pre = np.zeros((g_rows, length))
    e_after = np.zeros((g_rows, length))
    mult_after = np.ones((g_rows, length))
    if params.model == 'capped_recursion':
        state = np.full(g_rows, params.start)
        g_last = np.zeros(g_rows)
        deficit = np.zeros(g_rows)
        mult = np.ones(g_rows)
        for k in range(length):
            e_k = np.minimum(params.cap, state + mult * (gen[:, k] - g_last))
            short = np.maximum(0.0, costs[:, k] - e_k) if correct else np.zeros(g_rows)
            after = e_k + short - costs[:, k]
            v = valid[:, k]
            deficit = np.where(v, deficit + short, deficit)
            mult = np.where(v, 1.0 + params.boost * deficit / np.maximum(gen[:, k], params.boost_floor), mult)
            e_pre[:, k] = e_k
            e_after[:, k] = after
            mult_after[:, k] = mult
            state = np.where(v, after, state)
            g_last = np.where(v, gen[:, k], g_last)
    else:
        spent = np.zeros(g_rows)
        deficit = np.zeros(g_rows)
        for k in range(length):
            e_k = np.clip(params.start + gen[:, k] - spent + deficit, 0.0, params.cap)
            shortfall = np.maximum(0.0, costs[:, k] - e_k) if correct else 0.0
            e_pre[:, k] = e_k
            e_after[:, k] = e_k + shortfall - costs[:, k]
            spent = np.where(valid[:, k], spent + costs[:, k], spent)
            deficit = np.where(valid[:, k], deficit + shortfall, deficit)
    return (e_pre, e_after, mult_after)

class OnlineElixirTracker:

    def __init__(self, params: ElixirOnlineParams, start_tick: float=0.0) -> None:
        self.params = params
        self.reset(start_tick)

    def reset(self, start_tick: float=0.0) -> None:
        self.e_after = float(self.params.start)
        self.t_last = float(start_tick)
        self.deficit = 0.0
        self.mult = 1.0
        self.n_plays = 0

    def estimate(self, tick: float) -> float:
        return float(estimate_between(np.asarray(self.e_after), np.asarray(self.t_last), np.asarray(float(tick)), self.params, self.mult))

    def observe_play(self, tick: float, cost: float) -> None:
        e_now = self.estimate(tick)
        short = max(0.0, float(cost) - e_now)
        self.e_after = e_now + short - float(cost)
        self.deficit += short
        generated = float(self.params.generated(float(tick)))
        self.mult = 1.0 + self.params.boost * self.deficit / max(generated, self.params.boost_floor)
        self.t_last = float(tick)
        self.n_plays += 1

def load_params(path: Union[str, Path]) -> Tuple[ElixirOnlineParams, Dict[str, Any]]:
    doc = json.loads(Path(path).read_text(encoding='utf-8'))
    if doc.get('schema') != ELIXIR_ONLINE_SCHEMA:
        raise ValueError(f"{path}: schema {doc.get('schema')!r} != {ELIXIR_ONLINE_SCHEMA!r}")
    knots = [float(k['tick']) for k in doc['knots'][1:]]
    rates = [float(k['rate_per_1000']) for k in doc['knots']]
    params = ElixirOnlineParams(start=float(doc['start']), cap=float(doc['cap']), knots=tuple(knots), rates=tuple(rates), model=str(doc.get('model', 'capped_recursion')), boost=float(doc.get('boost', 0.0)), boost_floor=float(doc.get('boost_floor', 5.0)))
    return (params, doc)

def params_document(params: ElixirOnlineParams, **extra: Any) -> Dict[str, Any]:
    knots: List[Dict[str, float]] = [{'tick': 0.0, 'rate_per_1000': float(params.rates[0])}]
    for tick, rate in zip(params.knots, params.rates[1:]):
        knots.append({'tick': float(tick), 'rate_per_1000': float(rate)})
    doc: Dict[str, Any] = {'schema': ELIXIR_ONLINE_SCHEMA, 'model': params.model, 'start': float(params.start), 'cap': float(params.cap), 'knots': knots, 'boost': float(params.boost), 'boost_floor': float(params.boost_floor)}
    doc.update(extra)
    return doc

def coverage(e_pre: np.ndarray, costs: np.ndarray, mask: np.ndarray, cap: float=10.0) -> Dict[str, float]:
    m = np.asarray(mask, dtype=bool)
    ok = (e_pre + 1e-06 >= costs) & m
    n = int(m.sum())
    covered = int(ok.sum())
    slack = (e_pre - costs)[ok]
    return {'n': n, 'covered': covered, 'rate': covered / n if n else 0.0, 'mean_slack': float(slack.mean()) if slack.size else 0.0, 'saturated_rate': float((e_pre[m] >= cap - 1e-09).mean()) if n else 0.0, 'mean_estimate': float(e_pre[m].mean()) if n else 0.0}
__all__ = ['ELIXIR_ONLINE_SCHEMA', 'ElixirOnlineParams', 'OnlineElixirTracker', 'coverage', 'estimate_between', 'load_params', 'params_document', 'recursion']
