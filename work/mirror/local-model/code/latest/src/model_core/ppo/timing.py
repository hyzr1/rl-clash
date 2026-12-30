from __future__ import annotations
import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union
from model_core.ppo import config as C
DISPATCH = C.DISPATCH_LEAD
LANDING_KINDS = C.LANDING_KINDS
Pmf = Tuple[Tuple[int, float], ...]

class TimingError(ValueError):
    pass

def pmf_pairs(pmf: Union[Mapping[Any, float], Sequence[Sequence[Any]]], name: str='pmf') -> Pmf:
    items = pmf.items() if isinstance(pmf, Mapping) else pmf
    pairs = sorted(((int(k), float(v)) for k, v in items))
    vals = [k for k, _ in pairs]
    if not pairs or len(set(vals)) != len(vals) or (not all((math.isfinite(p) and p > 0 for _, p in pairs))):
        raise TimingError(f'{name} {pmf!r} invalid (distinct values, finite p > 0)')
    return tuple(pairs)

def sample_pmf(rng: random.Random, pmf: Pmf) -> int:
    u = rng.random() * math.fsum((p for _, p in pmf))
    acc = 0.0
    for v, p in pmf:
        acc += p
        if u < acc:
            return int(v)
    return int(pmf[-1][0])

def normalised(pmf: Pmf) -> Dict[int, float]:
    tot = math.fsum((p for _, p in pmf))
    return {int(v): p / tot for v, p in pmf}

@dataclass(frozen=True)
class StampRule:
    blocked_mod10: Tuple[int, ...] = C.G12A_STAMP_BLOCKED_MOD10
    push_to_mod10: int = C.G12A_STAMP_PUSH_TO_MOD10
    enabled: bool = True

    def __post_init__(self) -> None:
        b = tuple((int(x) for x in self.blocked_mod10))
        object.__setattr__(self, 'blocked_mod10', b)
        if any((not 0 <= x <= 9 for x in b)) or len(set(b)) != len(b) or (not 0 <= int(self.push_to_mod10) <= 9) or (int(self.push_to_mod10) in b):
            raise TimingError(f'stamp rule {b} -> {self.push_to_mod10} invalid (phases 0..9, distinct, target not blocked)')

    def __call__(self, tick: int) -> int:
        if not self.enabled:
            return int(tick)
        return C.apply_stamp_rule(int(tick), self.blocked_mod10, int(self.push_to_mod10))

    def max_push(self) -> int:
        if not self.enabled or not self.blocked_mod10:
            return 0
        return max(((int(self.push_to_mod10) - r) % 10 or 10 for r in self.blocked_mod10))

    @classmethod
    def from_config(cls, cfg: Any) -> 'StampRule':
        sr = cfg.rollout.stamp_rule
        return cls(tuple(sr.blocked_mod10), int(sr.push_to_mod10), bool(sr.enabled))

    @classmethod
    def from_dict(cls, d: Optional[Mapping[str, Any]]) -> Optional['StampRule']:
        if d is None:
            return None
        return cls(tuple(d['blocked_mod10']), int(d['push_to_mod10']), bool(d.get('enabled', True)))

    def to_dict(self) -> Dict[str, Any]:
        return {'blocked_mod10': list(self.blocked_mod10), 'push_to_mod10': int(self.push_to_mod10), 'enabled': bool(self.enabled)}

def stamp_or_identity(rule: Optional[StampRule], tick: int) -> int:
    return int(tick) if rule is None else rule(int(tick))

@dataclass
class DecisionDelay:
    play: Any
    ability: Any
    rule: Optional[StampRule] = None
    seed: int = 0

    def __post_init__(self) -> None:
        self.play = pmf_pairs(self.play, 'play pmf')
        self.ability = pmf_pairs(self.ability, 'ability pmf')
        if min((v for v, _ in self.play + self.ability)) < 0:
            raise TimingError('decision-to-stamp delays must be >= 0')
        self.rng = random.Random(int(self.seed))

    def pmf(self, kind: str) -> Pmf:
        if kind not in LANDING_KINDS:
            raise TimingError(f'kind must be one of {LANDING_KINDS}, not {kind!r}')
        return self.play if kind == 'play' else self.ability

    def draw(self, kind: str) -> int:
        return sample_pmf(self.rng, self.pmf(kind))

    def stamp(self, decision: int, g: int) -> int:
        return stamp_or_identity(self.rule, int(decision) + int(g))

    def sample(self, kind: str, decision: int) -> int:
        return self.stamp(decision, self.draw(kind))

    def stamped_pmf(self, kind: str, decision: int) -> Dict[int, float]:
        out: Dict[int, float] = {}
        for g, p in normalised(self.pmf(kind)).items():
            e = self.stamp(decision, g) - int(decision)
            out[e] = out.get(e, 0.0) + p
        return dict(sorted(out.items()))

    def max_stamped(self, kind: Optional[str]=None) -> int:
        kinds = LANDING_KINDS if kind is None else (kind,)
        return max((max(self.stamped_pmf(k, 10 + ph)) for k in kinds for ph in range(10)))

    @classmethod
    def from_config(cls, cfg: Any, seed: int=0) -> 'DecisionDelay':
        rule = StampRule.from_config(cfg)
        return cls(play=cfg.landing_delay_pmf('play'), ability=cfg.landing_delay_pmf('ability'), rule=rule if rule.enabled else None, seed=seed)

def may_act(tick: int, min_tap_tick: Optional[int]=C.G12A_MIN_TAP_TICK) -> bool:
    return min_tap_tick is None or int(tick) >= int(min_tap_tick)

def removal_tick(stamp: int, dispatch: int=DISPATCH) -> int:
    return int(stamp) + int(dispatch) + 1

@dataclass(frozen=True)
class BatchedArrival:
    j_pmf: Pmf = tuple(C.G12A_J_PMF.items())
    period: int = C.ARRIVAL_PERIOD

    def __post_init__(self) -> None:
        pmf = pmf_pairs(self.j_pmf, 'j pmf')
        object.__setattr__(self, 'j_pmf', pmf)
        if int(self.period) < 1 or min((j for j, _ in pmf)) < 1 or max((j for j, _ in pmf)) > int(self.period):
            raise TimingError(f'batched arrival: 1 <= j <= period required, got j {[j for j, _ in pmf]} period {self.period}')
        if int(self.period) + max((j for j, _ in pmf)) >= DISPATCH:
            raise TimingError('batched arrival: the first sighting must come before D = stamp + 20')

    def draw_j(self, rng: random.Random) -> int:
        return sample_pmf(rng, self.j_pmf)

    def first_seen(self, stamp: int, j: int) -> int:
        return C.batched_first_seen(int(stamp), int(j), int(self.period))

    def delta(self, stamp: int, j: int) -> int:
        return self.first_seen(stamp, j) - int(stamp)

    def visible(self, stamp: int, j: int, t: int) -> bool:
        return self.first_seen(stamp, j) <= int(t) < removal_tick(stamp)

    def delta_pmf(self, stamp: int) -> Dict[int, float]:
        out: Dict[int, float] = {}
        for j, p in normalised(self.j_pmf).items():
            d = self.delta(stamp, j)
            out[d] = out.get(d, 0.0) + p
        return dict(sorted(out.items()))

    @classmethod
    def from_config(cls, cfg: Any) -> Optional['BatchedArrival']:
        ar = cfg.rollout.arrival
        if ar.model != 'batched':
            return None
        return cls(j_pmf=tuple(cfg.arrival_j_pmf().items()), period=int(ar.period))

    @classmethod
    def from_dict(cls, d: Optional[Mapping[str, Any]]) -> Optional['BatchedArrival']:
        if d is None:
            return None
        if d.get('model', 'batched') != 'batched':
            raise TimingError(f"arrival model {d.get('model')!r}: only 'batched' has a settings form")
        return cls(j_pmf=pmf_pairs(d['j_pmf'], 'j pmf'), period=int(d.get('period', C.ARRIVAL_PERIOD)))

    def to_dict(self) -> Dict[str, Any]:
        return {'model': 'batched', 'period': int(self.period), 'j_pmf': [[int(j), float(p)] for j, p in self.j_pmf]}

def own_first_seen(stamp: int, j: int, period: int=C.ARRIVAL_PERIOD) -> int:
    f = getattr(C, 'own_first_seen', None) or C.batched_first_seen
    return int(f(int(stamp), int(j), int(period)))

def own_sighting_delays(arrival: 'BatchedArrival', rule: Optional[StampRule]=None) -> Tuple[int, int]:
    period = int(arrival.period)
    blocked = set(rule.blocked_mod10) if rule is not None and rule.enabled else set()
    ds = [own_first_seen(st, j, period) - st for st in range(10 * period) if st % 10 not in blocked for j, _ in arrival.j_pmf]
    if not ds:
        raise TimingError('own sighting: the stamp rule blocks every phase')
    return (min(ds), max(ds))

def own_sighting_max(arrival: 'BatchedArrival', rule: Optional[StampRule]=None) -> int:
    return own_sighting_delays(arrival, rule)[1]

@dataclass
class ArrivalDraw:
    model: BatchedArrival
    seed: int
    j: int = field(init=False)

    def __post_init__(self) -> None:
        self.j = self.model.draw_j(random.Random(int(self.seed)))

    def delta(self, stamp: int) -> int:
        return self.model.delta(stamp, self.j)
__all__ = ['DISPATCH', 'TimingError', 'pmf_pairs', 'sample_pmf', 'normalised', 'StampRule', 'stamp_or_identity', 'DecisionDelay', 'may_act', 'removal_tick', 'BatchedArrival', 'ArrivalDraw', 'own_first_seen', 'own_sighting_delays', 'own_sighting_max']
