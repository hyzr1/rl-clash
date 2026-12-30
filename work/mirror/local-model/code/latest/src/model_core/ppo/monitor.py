from __future__ import annotations
from collections import deque
from dataclasses import asdict, dataclass, field
import json
import math
import numbers
import os
from pathlib import Path
import time
from typing import Any, Callable, Deque, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
import warnings
ACTION_KINDS: Tuple[str, ...] = ('log', 'alarm', 'rollback', 'stop', 'lr_scale', 'beta_scale', 'reduce_slots', 'skip_minibatch', 'enter_f1', 'stall_step', 'propose_ab')
_SEVERITY = {k: i for i, k in enumerate(('stop', 'rollback', 'enter_f1', 'stall_step', 'lr_scale', 'beta_scale', 'reduce_slots', 'skip_minibatch', 'propose_ab', 'alarm', 'log'))}
STOP_MARKER = 'PPO_STOPPED'
ROW_TYPES = ('wait', 'play', 'ability')
IDENTITY_HEADS: Tuple[str, ...] = ('family', 'slot', 'cells', 'ability')
HEAD_ALIASES: Mapping[str, str] = {'family': 'family', 'gate': 'family', 'kl_family': 'family', 'ent_family': 'family', 'slot': 'slot', 'kl_slot': 'slot', 'ent_slot': 'slot', 'cells': 'cells', 'cell': 'cells', 'kl_cell': 'cells', 'kl_cells': 'cells', 'ent_cell': 'cells', 'ability': 'ability', 'kl_ability': 'ability', 'ent_ability': 'ability'}
TEMP_LR_FLOOR = 0.25
STALL_GAMES_PER_UPDATE = 2048
STALL_LADDER: Tuple[Mapping[str, Any], ...] = ({'step': 1, 'name': 'kl_step', 'do': 'beta x0.5 (floor); at the floor an equal-games A/B fork proposal (arm B lr x1.5), never an automatic lr change (peer 13)'}, {'step': 2, 'name': 'games_per_update', 'do': 'more games per update (Thresholds.stall_games_per_update)', 'games_per_update': STALL_GAMES_PER_UPDATE}, {'step': 3, 'name': 'f1', 'do': 'F1 critic remedy: lambda_tick 0.999, short tower head, more critic epochs'}, {'step': 4, 'name': 'frozen_encoder_control', 'do': 'control arm with the single-step encoder frozen'}, {'step': 5, 'name': 'p7_opponents', 'do': 'P7: harder opponent decks, exploiter from latest IL'}, {'step': 6, 'name': 'restart_latest_il', 'do': 'restart from the latest IL'})

def canonical_head(name: str) -> str:
    return HEAD_ALIASES.get(name, name)

class MetricsMissingError(ValueError):

    def __init__(self, update: int, keys: Sequence[str]):
        self.update = update
        self.keys = list(keys)
        super().__init__(f"update {update}: expected metrics absent or non-finite: {', '.join(self.keys)}")
ALWAYS_NUMERIC_KEYS: Tuple[str, ...] = ('refusals_code19', 'drop_rate', 'clip_frac', 'play_clip_frac', 'kl_ref_total', 'ev_overall', 'ev_last_third')
FLAG_KEYS: Tuple[str, ...] = ('early_stopped', 'drift_alarm')
KEY_ALIASES: Mapping[str, str] = {'clip_frac_play': 'play_clip_frac'}

@dataclass(frozen=True)
class MonitorSpec:
    name: str
    metric: str
    condition: str
    window: str
    action: str
    plan: str
MONITORS: Tuple[MonitorSpec, ...] = (MonitorSpec('update0_identity', 'identity report', 'max |dlogp| per row type >= tol (fp32 1e-4; bf16 per row type), |r-1| >= 1e-4, KL(theta0||ref) >= 1e-6 for any of the 4 heads (a missing head fails), or 5-game bitwise replay fails; absolute values are compared', 'update 0', 'stop', ' row 1'), MonitorSpec('actor_learner_mismatch', 'mu_dlogp_max/<row type>, learner_invalid_rows (N6 learner guard)', '>= update-0 tol for any row type; > 0 invalid rows', 'every update', 'stop', ' lag 0, row 1'), MonitorSpec('approx_kl_early_stop', 'early_stopped (bool or losses.early_stop tuple; truthy = stopped)', 'more than half of the last 10 updates early-stopped (6 of 10)', '10 updates (window cleared after firing)', 'lr_scale 0.5 temporary (one active halving for this cause)', ' row 2,'), MonitorSpec('clip_fraction', 'clip_frac, play_clip_frac (alias clip_frac_play)', 'joint clip fraction > 0.3, or play-row clip fraction > 0.3 (separate streaks)', '3 consecutive updates', 'lr_scale 0.5 temporary (one active halving for this cause)', ' row 3'), MonitorSpec('kl_flat_stall', 'kl_ref_total', "every value of the window within +-10% of its first value AND >= 2 consecutive G1 without promotion; once per promotion-free stretch (it is also ladder step 1's KL step)", '10 updates', 'beta_scale 0.5 (floor 0.003); at the floor propose_ab (equal-games A/B fork from the backup point, arm B lr x1.5; no automatic lr change, peer 13)', ' row 4'), MonitorSpec('kl_step_skip', 'kl_ref_total after a beta KL step, the next G1 delta_hat', 'mean KL after the step >= 1.25x the window mean before it AND the next G1 not promoted and moved < 2 pp from the last G1 before the step', 'the stretch up to the next G1', 'log; later KL steps are skipped and ladder step 1 goes straight to step 2 (peer 14)', ' step 1'), MonitorSpec('tiny_ratio', 'tiny_ratio_share/play, tiny_ratio_share/wait (learner)', 'share of rows with log(pi_theta / pi_prox) < -13.8 above the P4 threshold (null: logged only)', '1 update', 'alarm', ' (peer 4)'), MonitorSpec('gate_trend', 'gate_trend/act_rate[_behind]/<kind|all>, gate_trend/adv_gap[_behind]/<kind|all>', 'two-sided: |relative act-rate drift| or |advantage-gap drift| over the window (OLS slope x (window - 1)) above the P4 threshold (null: logged only)', '5 updates', 'alarm', ' (peers 5, 6)'), MonitorSpec('entropy_vs_reference', 'entropy_vs_ref/<head>, cell_entropy_vs_ref/<card>, entropy_vs_il/<head>, cell_entropy_vs_il/<card> (learner)', '< 0.5x the KL reference on the same rows (or IL v4 on the fixed probe rows), or above the P4 upper ratio (null: none)', '1 update', 'alarm', ' (peer 21)'), MonitorSpec('argmax_flip', 'probe_flip/slot, probe_flip/cell (learner, fixed probe rows)', 'flip rate above the P4 threshold (null: logged only)', '1 update', 'alarm', ' (peer 22)'), MonitorSpec('effective_values', "learner read-back of the optimiser lr and the KL term's beta", 'differs from the planned value (config x monitor factors x action factors)', 'every update', 'stop', ' (peer 2)'), MonitorSpec('kl_grad_ratio', 'kl_grad_ratio/total (learner, first minibatch)', 'beta > 0, theta != reference and ratio <= 1e-12', 'every update', 'stop', ' (peer 2)'), MonitorSpec('entropy', 'entropy/<head> (or entropy[head])', '< 0.5x IL', '1 update', 'alarm', ' row 5'), MonitorSpec('plays_per_min', 'plays_per_min, abilities_per_min', 'outside [0.75, 1.5]x IL', '1 update', 'alarm', ' row 5'), MonitorSpec('card_rate', 'card_rate[card]', 'outside [0.5, 2]x IL', '1 update', 'alarm', ' row 5'), MonitorSpec('core_card_collapse', 'card_rate[core card]', 'one core card < 0.33x IL (per-card streak)', '3 consecutive updates', 'rollback (+ lr 0.5 temporary) and flag; second occurrence -> stop', ' row 6,'), MonitorSpec('mask_illegal_cell', 'refusals_code19', '> 0', '1 update', 'stop (ppo2: an alarm below monitor.code19_stop_per_update / code19_stop_consecutive; defaults 1, 1 = stop)', ' row 7'), MonitorSpec('mask_legal_refused', 'masked_legal_refused_rate', '> 2x IL (IL 0: any rate > 0)', '1 update', 'stop', ' row 7'), MonitorSpec('mask_recompute', 'mask_recompute_mismatch', '> 0 (audit every 5 updates)', '1 audit', 'stop', ' row 7'), MonitorSpec('forced_fraction', 'forced_fraction', '|change| > 10 pp vs IL', '1 update', 'alarm', ' row 7'), MonitorSpec('drop_rate', 'drop_rate', '> 0.5% alarm; > 2% stop', '1 update', 'alarm | stop', ' row 8'), MonitorSpec('opponent_passive', 'opp_il_nonwait_per_game', '< 0.5x P3', '1 update', 'alarm', ' row 9'), MonitorSpec('critic_ev', 'ev_overall, ev_last_third', 'overall < 0.15, or last third < 0.30, or overall < warm-up end - 0.1', '3 consecutive updates', 'enter_f1 (once)', ' row 10,'), MonitorSpec('drift', 'drift_alarm', 'drift evaluator flagged (every 5 updates)', '1 check', 'alarm', ' row 11,'), MonitorSpec('throughput', 'games_per_hour', '< 0.7x M2', '1 update', 'alarm', ' system'), MonitorSpec('free_memory', 'mem_free_gb', '< 2 GB', '1 sample', 'reduce_slots (pause new games)', ' system'), MonitorSpec('swap_growth', 'swap_used_gb (t_sec = wall clock, time.time())', 'growth > 0.5 GB within 30 min', '30 min', 'reduce_slots 2', ' system'), MonitorSpec('nonfinite', 'minibatch finite', 'NaN/inf', '1 minibatch; 3 consecutive -> stop', 'skip_minibatch | stop', ' system'), MonitorSpec('baseline_missing', 'Baselines', 'a reference the rules need is missing or non-positive', 'first update of the monitor', 'alarm (rules listed; also in every dashboard record)', ' (no rule silently off)'), MonitorSpec('metrics_missing', 'Monitor.expected_update_keys(update)', 'an expected key (active rules, audit / drift cadence, present baselines) is absent or non-finite', 'every update', 'alarm (keys listed; also in the dashboard record); strict=True raises', ' (no rule silently off)'), MonitorSpec('gate_rollback', 'screen / G1 delta_hat', '<= -3 pp (an invalid gate is ignored: it is replayed)', '2 consecutive valid gates', 'rollback + lr 0.5 temporary; 2 rollbacks within 20 updates -> beta x2 temporary', ''), MonitorSpec('clean_g1_restore', 'G1 delta_hat', '>= 0', '1 G1', 'lr_scale / beta_scale restoring the temporary factors', ''), MonitorSpec('stall_ladder', 'G1 without promotion', '>= 3 consecutive; one step per non-promoting G1, each step >= 20 updates', 'G1 count', 'stall_step (+ kl step at 1 unless kl_flat_stall already took it or KL steps are skipped, then step 2 at once; enter_f1 at 3)', ''), MonitorSpec('stall_final_stop', 'G1 without promotion', '>= 6 consecutive', 'G1 count', 'stop (F2 decision)', ''))

@dataclass(frozen=True)
class Action:
    kind: str
    monitor: str
    reason: str
    update: Optional[int] = None
    value: Optional[float] = None
    temporary: bool = False
    detail: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in ACTION_KINDS:
            raise ValueError(f'unknown action kind {self.kind!r}')

    def to_json(self) -> Dict[str, Any]:
        d = asdict(self)
        d['detail'] = dict(self.detail)
        return _jsonable(d)

def most_severe(actions: Sequence[Action]) -> Optional[Action]:
    return min(actions, key=lambda a: _SEVERITY[a.kind]) if actions else None

class _FrozenMap(dict):

    def _ro(self, *a: Any, **k: Any) -> None:
        raise TypeError('read-only mapping (build a new Thresholds / Baselines instead)')
    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = _ro

    def __hash__(self) -> int:
        return hash(tuple(sorted(self.items(), key=lambda kv: str(kv[0]))))

    def __reduce__(self) -> Any:
        return (self.__class__, (dict(self),))
RUNTIME_THRESHOLD_FIELDS: Tuple[str, ...] = ('early_stop_window', 'early_stop_frac', 'tiny_share_max', 'trend_act_rel_max', 'trend_adv_gap_max', 'entropy_ref_max_ratio', 'flip_max')

def _check_runtime_thresholds(th: 'Thresholds') -> None:
    w = th.early_stop_window
    if isinstance(w, bool) or not isinstance(w, int) or w < 1:
        raise ValueError(f'early_stop_window must be an int >= 1, got {w!r}')
    f = th.early_stop_frac
    if isinstance(f, bool) or not isinstance(f, numbers.Real) or (not 0.0 <= float(f) <= 1.0):
        raise ValueError(f'early_stop_frac must be in [0, 1], got {f!r}')
    for name in ('tiny_share_max', 'trend_act_rel_max', 'trend_adv_gap_max', 'entropy_ref_max_ratio', 'flip_max'):
        v = getattr(th, name)
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, numbers.Real) or (not math.isfinite(float(v))) or (float(v) <= 0.0):
            raise ValueError(f'{name} must be None or a finite number > 0, got {v!r}')

@dataclass(frozen=True)
class Thresholds:
    identity_logp_tol: Mapping[str, float] = field(default_factory=lambda: {'wait': 0.0001, 'play': 0.0001, 'ability': 0.0001})
    identity_ratio_tol: float = 0.0001
    identity_kl_tol: float = 1e-06
    early_stop_window: int = 10
    early_stop_frac: float = 0.5
    clip_max: float = 0.3
    clip_window: int = 3
    temp_lr_factor: float = 0.5
    temp_lr_floor: float = TEMP_LR_FLOOR
    kl_flat_window: int = 10
    kl_flat_tol: float = 0.1
    kl_flat_g1: int = 2
    entropy_min_ratio: float = 0.5
    plays_ratio: Tuple[float, float] = (0.75, 1.5)
    card_ratio: Tuple[float, float] = (0.5, 2.0)
    core_ratio: float = 0.33
    core_window: int = 3
    core_rollbacks_before_stop: int = 1
    masked_refusal_ratio: float = 2.0
    mask_audit_every: int = 5
    drift_every: int = 5
    forced_alarm_abs: float = 0.1
    drop_alarm: float = 0.005
    drop_stop: float = 0.02
    opp_nonwait_ratio: float = 0.5
    ev_overall_min: float = 0.15
    ev_last_min: float = 0.3
    ev_drop: float = 0.1
    ev_window: int = 3
    throughput_ratio: float = 0.7
    mem_min_gb: float = 2.0
    swap_growth_gb: float = 0.5
    swap_window_s: float = 1800.0
    reduce_slots_n: int = 2
    swap_cooldown_s: float = 0.0
    swap_mem_guard_gb: Optional[float] = None
    code19_stop_per_update: int = 1
    code19_stop_consecutive: int = 1
    nonfinite_stop: int = 3
    rollback_delta: float = -0.03
    rollback_consecutive: int = 2
    rollback_lr_factor: float = 0.5
    double_rollback_updates: int = 20
    double_rollback_beta: float = 2.0
    beta_floor: float = 0.003
    beta_cap: float = 0.05
    kl_step_beta: float = 0.5
    kl_step_lr: float = 1.5
    stall_start_g1: int = 3
    stall_min_updates: int = 20
    stall_games_per_update: int = STALL_GAMES_PER_UPDATE
    final_stop_g1: int = 6
    release_after_g1: int = 3
    kl_skip_growth: float = 1.25
    kl_skip_g1_move: float = 0.02
    kl_grad_ratio_min: float = 1e-12
    tiny_share_max: Optional[float] = None
    trend_window: int = 5
    trend_act_rel_max: Optional[float] = None
    trend_adv_gap_max: Optional[float] = None
    entropy_ref_max_ratio: Optional[float] = None
    flip_max: Optional[float] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, 'identity_logp_tol', _FrozenMap(self.identity_logp_tol))
        object.__setattr__(self, 'plays_ratio', tuple(self.plays_ratio))
        object.__setattr__(self, 'card_ratio', tuple(self.card_ratio))

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> 'Thresholds':
        names = set(cls.__dataclass_fields__)
        bad = sorted(set(m) - names)
        if bad:
            raise KeyError(f'unknown monitor thresholds: {bad}')
        kw = {k: tuple(v) if isinstance(v, list) else v for k, v in m.items()}
        return cls(**kw)

@dataclass(frozen=True)
class Baselines:
    il_entropy: Mapping[str, float] = field(default_factory=dict)
    il_plays_per_min: Optional[float] = None
    il_abilities_per_min: Optional[float] = None
    il_card_rate: Mapping[str, float] = field(default_factory=dict)
    core_cards: Tuple[str, ...] = ('giant-skeleton',)
    il_masked_legal_refused_rate: Optional[float] = None
    il_forced_fraction: Optional[float] = None
    p3_opp_nonwait_per_game: Optional[float] = None
    m2_games_per_hour: Optional[float] = None
    ev_warmup_end: Optional[float] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, 'il_entropy', _FrozenMap({canonical_head(k): v for k, v in dict(self.il_entropy).items()}))
        object.__setattr__(self, 'il_card_rate', _FrozenMap(self.il_card_rate))
        object.__setattr__(self, 'core_cards', tuple(self.core_cards))

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> 'Baselines':
        return cls(**dict(m))

    def disabled_rules(self) -> List[str]:

        def pos(x: Any) -> bool:
            v = _num(x)
            return v is not None and v > 0.0
        out = []
        ent_off = [h for h in IDENTITY_HEADS if not pos(self.il_entropy.get(h))]
        if len(ent_off) == len(IDENTITY_HEADS):
            out.append('entropy')
        else:
            out += [f'entropy[{h}]' for h in ent_off]
        if not pos(self.il_plays_per_min):
            out.append('plays_per_min')
        if not pos(self.il_abilities_per_min):
            out.append('abilities_per_min')
        if not any((pos(v) for v in self.il_card_rate.values())):
            out.append('card_rate')
        out += [f'core_card_collapse[{c}]' for c in self.core_cards if not pos(self.il_card_rate.get(c))]
        v = _num(self.il_masked_legal_refused_rate)
        if v is None or v < 0.0:
            out.append('mask_legal_refused')
        if _num(self.il_forced_fraction) is None:
            out.append('forced_fraction')
        if not pos(self.p3_opp_nonwait_per_game):
            out.append('opponent_passive')
        if not pos(self.m2_games_per_hour):
            out.append('throughput')
        if _num(self.ev_warmup_end) is None:
            out.append('critic_ev[warm-up drop]')
        return out

def _num(x: Any) -> Optional[float]:
    if x is None or isinstance(x, (bool, str, bytes)):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None
_EPS = 1e-09

def _ratio(x: Any, ref: Any) -> Optional[float]:
    v, r = (_num(x), _num(ref))
    if v is None or r is None or r <= 0.0:
        return None
    return v / r

def _flag(x: Any) -> Optional[bool]:
    if isinstance(x, bool):
        return x
    if isinstance(x, (tuple, list, Mapping)):
        return len(x) > 0
    if isinstance(x, (str, bytes, float)) or x is None:
        return None
    if isinstance(x, int):
        return bool(x) if x in (0, 1) else None
    item = getattr(x, 'item', None)
    if callable(item) and getattr(x, 'shape', None) == ():
        try:
            v = item()
        except Exception:
            return None
        if isinstance(v, bool):
            return v
        if isinstance(v, int) and v in (0, 1):
            return bool(v)
    return None

def _metric(rec: Mapping[str, Any], key: str) -> Optional[float]:
    v = _num(rec.get(key))
    if v is not None:
        return v
    for a, c in KEY_ALIASES.items():
        if c == key:
            v = _num(rec.get(a))
            if v is not None:
                return v
    return None

def _is_true(x: Any) -> bool:
    if x is True:
        return True
    item = getattr(x, 'item', None)
    if callable(item) and getattr(x, 'shape', None) == ():
        try:
            return item() is True
        except Exception:
            return False
    return False

def _utc() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())

def _opt_int(u: Any) -> Optional[int]:
    return None if u is None else int(u)

class Monitor:

    def __init__(self, baselines: Optional[Baselines]=None, thresholds: Optional[Thresholds]=None, base_lr: float=2e-05, base_beta: float=0.01, dashboard_path: Optional[os.PathLike]=None, clock: Callable[[], str]=_utc, temp_lr_floor: Optional[float]=None, strict: bool=False) -> None:
        self.base = baselines if baselines is not None else Baselines()
        self.th = thresholds if thresholds is not None else Thresholds()
        self.base_lr = float(base_lr)
        self.base_beta = float(base_beta)
        self.dashboard_path = Path(dashboard_path) if dashboard_path else None
        self.clock = clock
        self.temp_lr_floor = float(self.th.temp_lr_floor if temp_lr_floor is None else temp_lr_floor)
        self.strict = bool(strict)
        self.disabled_rules = self.base.disabled_rules()
        self.last_missing: List[str] = []
        self.lr_perm = 1.0
        self.lr_temp = 1.0
        self.beta_perm = 1.0
        self.beta_temp = 1.0
        self.temp_lr_causes: List[str] = []
        self.early: Deque[bool] = deque(maxlen=self.th.early_stop_window)
        self.clip_streak = 0
        self.clip_play_streak = 0
        self.kl_hist: Deque[float] = deque(maxlen=self.th.kl_flat_window)
        self.kl_step_done = False
        self.kl_step_update: Optional[int] = None
        self.kl_step_skipped_at: Optional[int] = None
        self.core_streaks: Dict[str, int] = {}
        self.core_events = 0
        self.ev_streak = 0
        self.in_f1 = False
        self.baseline_alarm_done = False
        self.gate_bad_streak = 0
        self.rollback_updates: List[int] = []
        self.g1_since_promo = 0
        self.had_promotion = False
        self.stall_step = 0
        self.last_stall_update: Optional[int] = None
        self.release_candidate = False
        self.nonfinite_streak = 0
        self.paused_new_games = False
        self.swap_hist: List[Tuple[float, float]] = []
        self.swap_cut_t: Optional[float] = None
        self.code19_streak = 0
        self.stopped = False
        self.stop_reason: Optional[str] = None
        self.last_update: Optional[int] = None
        self.flags: List[str] = []
        self.dashboard_errors = 0
        self.proposals: List[Dict[str, Any]] = []
        self.kl_steps_skipped = False
        self.kl_watch: Optional[Dict[str, Any]] = None
        self.kl_watch_last: Optional[Dict[str, Any]] = None
        self.last_g1_delta: Optional[float] = None
        self.scale_seq = 0
        self.scale_log: List[Dict[str, Any]] = []
        self.trend_hist: Dict[str, List[float]] = {}
        self.last_trends: Dict[str, float] = {}

    @property
    def lr_scale(self) -> float:
        return self.lr_perm * self.lr_temp

    @property
    def lr(self) -> float:
        return self.base_lr * self.lr_scale

    @property
    def beta(self) -> float:
        b = self.base_beta * self.beta_perm * self.beta_temp
        return min(max(b, self.th.beta_floor), self.th.beta_cap)

    def _stop(self, out: List[Action], monitor: str, reason: str, update: Optional[int], **detail: Any) -> None:
        out.append(Action('stop', monitor, reason, update, detail=detail))
        if not self.stopped:
            self.stopped = True
            self.stop_reason = f'{monitor}: {reason}'

    def _temp_lr(self, out: List[Action], monitor: str, reason: str, update: Optional[int], factor: float, cause: Optional[str]=None) -> None:
        if cause is not None and cause in self.temp_lr_causes:
            out.append(Action('log', monitor, f'{reason}: lr already halved for this cause until a clean G1', update, detail={'lr': self.lr}))
            return
        new = max(self.lr_temp * factor, self.temp_lr_floor)
        if new >= self.lr_temp:
            out.append(Action('log', monitor, f'{reason}: temporary lr at its floor {self.temp_lr_floor:g}', update, detail={'lr': self.lr}))
            return
        eff = new / self.lr_temp
        self.lr_temp = new
        if cause is not None:
            self.temp_lr_causes.append(cause)
        out.append(Action('lr_scale', monitor, reason, update, value=eff, temporary=True, detail={'lr': self.lr}))

    def _temp_beta(self, out: List[Action], monitor: str, reason: str, update: Optional[int], factor: float) -> None:
        before = self.beta
        self.beta_temp *= factor
        if self.base_beta * self.beta_perm * self.beta_temp > self.th.beta_cap:
            self.beta_temp = self.th.beta_cap / (self.base_beta * self.beta_perm)
        eff = self.beta / before if before > 0 else factor
        out.append(Action('beta_scale', monitor, reason, update, value=eff, temporary=True, detail={'beta': self.beta}))

    def _kl_step(self, out: List[Action], monitor: str, update: Optional[int]) -> bool:
        self.kl_step_done = True
        if self.kl_steps_skipped:
            self.kl_step_skipped_at = None if update is None else int(update)
            out.append(Action('log', 'kl_step_skip', f'{monitor}: KL step skipped (KL grew after an earlier step while G1 did not improve)', update))
            return False
        if self.base_beta * self.beta_perm > self.th.beta_floor + 1e-15:
            before = self.beta
            self.beta_perm *= self.th.kl_step_beta
            if self.base_beta * self.beta_perm < self.th.beta_floor:
                self.beta_perm = self.th.beta_floor / self.base_beta
            self.kl_step_update = update
            out.append(Action('beta_scale', monitor, 'KL step: beta x0.5 (floor)', update, value=self.beta / before, detail={'beta': self.beta}))
            kl_before = sum(self.kl_hist) / len(self.kl_hist) if self.kl_hist else None
            self.kl_watch = {'update': None if update is None else int(update), 'kl_before': kl_before, 'g1_before': self.last_g1_delta, 'kl_after': []}
            return True
        self.kl_step_update = update
        lr_b = self.lr * self.th.kl_step_lr
        prop = {'kind': 'lr_ab_fork', 'update': None if update is None else int(update), 'monitor': monitor, 'fork_from': 'the barrier checkpoint of this update (backup point)', 'equal_games': True, 'min_updates_per_arm': int(self.th.stall_min_updates), 'arms': {'A': {'lr': self.lr, 'lr_factor': 1.0}, 'B': {'lr': lr_b, 'lr_factor': self.th.kl_step_lr}}, 'beta': self.beta, 'status': 'proposed (needs a person; no automatic change at night)'}
        self.proposals.append(prop)
        self.flags.append(f'ab_proposal@{update}')
        out.append(Action('propose_ab', monitor, f'KL step: beta at the floor; propose an equal-games A/B fork (arm B lr x{self.th.kl_step_lr:g}) instead of a permanent lr change', update, value=self.th.kl_step_lr, detail=prop))
        return False

    def _kl_watch_check(self, out: List[Action], update: int, delta_hat: float, promoted: bool) -> None:
        w, self.kl_watch = (self.kl_watch, None)
        after, before = ([float(x) for x in w.get('kl_after') or []], w.get('kl_before'))
        if promoted or not after or before is None or (not float(before) > 0.0):
            return
        growth = sum(after) / len(after) / float(before)
        g0 = w.get('g1_before')
        move = None if g0 is None else delta_hat - float(g0)
        flat = move is None or move < self.th.kl_skip_g1_move - _EPS
        detail = {'kl_before': before, 'kl_after_mean': sum(after) / len(after), 'growth': growth, 'g1_before': g0, 'g1_after': delta_hat, 'g1_move': move, 'step_update': w.get('update')}
        detail['skip'] = bool(growth >= self.th.kl_skip_growth - _EPS and flat)
        self.kl_watch_last = detail
        if detail['skip']:
            self.kl_steps_skipped = True
            self.flags.append(f'kl_steps_skipped@{update}')
            out.append(Action('log', 'kl_step_skip', f'KL grew {growth:.2f}x after the KL step and G1 did not improve: later KL steps are skipped (peer 14)', update, detail=detail))

    def _reset_windows(self) -> None:
        self.early.clear()
        self.clip_streak = 0
        self.clip_play_streak = 0
        self.kl_hist.clear()
        self.core_streaks = {}
        self.ev_streak = 0
        self.trend_hist = {}
        self.last_trends = {}

    def _rollback(self, out: List[Action], monitor: str, reason: str, update: Optional[int]) -> None:
        update = _opt_int(update)
        out.append(Action('rollback', monitor, reason, update, detail={'target': 'champion'}))
        self._temp_lr(out, monitor, 'rollback: lr x0.5 until a clean G1', update, self.th.rollback_lr_factor)
        u = update if update is not None else self.last_update or 0
        if self.rollback_updates and u - self.rollback_updates[-1] <= self.th.double_rollback_updates:
            self._temp_beta(out, monitor, 'second rollback within 20 updates: beta x2 until a clean G1', update, self.th.double_rollback_beta)
        self.rollback_updates.append(int(u))
        self.gate_bad_streak = 0
        self._reset_windows()
        self.kl_watch = None

    def _record(self, kind: str, update: Optional[int], metrics: Mapping[str, Any], actions: Sequence[Action]) -> None:
        if self.dashboard_path is None:
            return
        rec = _jsonable({'ts': self.clock(), 'kind': kind, 'update': update, 'metrics': metrics, 'actions': [a.to_json() for a in actions], 'lr': self.lr, 'lr_scale': self.lr_scale, 'lr_temp': self.lr_temp, 'beta': self.beta, 'beta_temp': self.beta_temp, 'g1_since_promo': self.g1_since_promo, 'stall_step': self.stall_step, 'in_f1': self.in_f1, 'stopped': self.stopped, 'stop_reason': self.stop_reason, 'flags': list(self.flags), 'disabled_rules': list(self.disabled_rules), 'metrics_missing': list(self.last_missing) if kind == 'update' else [], 'kl_steps_skipped': self.kl_steps_skipped, 'proposals': len(self.proposals), 'trends': dict(self.last_trends) if kind == 'update' else {}})
        try:
            line = json.dumps(rec, sort_keys=True, allow_nan=False) + '\n'
            self.dashboard_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.dashboard_path, 'a', encoding='utf-8') as f:
                f.write(line)
        except (OSError, TypeError, ValueError) as e:
            self.dashboard_errors += 1
            warnings.warn(f'PPO monitor: dashboard write failed ({e!r}); actions still returned', RuntimeWarning)

    def _finish(self, kind: str, update: Optional[int], metrics: Mapping[str, Any], out: List[Action]) -> List[Action]:
        self._log_scales(out)
        self._record(kind, update, metrics, out)
        return out
    SCALE_LOG_MAX = 256

    def _log_scales(self, out: Sequence[Action]) -> None:
        for a in out:
            if a.kind in ('lr_scale', 'beta_scale'):
                self.scale_seq += 1
                self.scale_log.append({'seq': self.scale_seq, 'update': a.update, 'kind': a.kind, 'monitor': a.monitor, 'value': a.value, 'lr': self.lr, 'beta': self.beta})
        if len(self.scale_log) > self.SCALE_LOG_MAX:
            self.scale_log = self.scale_log[-self.SCALE_LOG_MAX:]

    def planned_since(self, seq: int, lr: float, beta: float) -> Optional[Tuple[float, float, List[Dict[str, Any]]]]:
        new = [e for e in self.scale_log if int(e['seq']) > int(seq)]
        if self.scale_seq > int(seq) and (not new or int(new[0]['seq']) != int(seq) + 1):
            return None
        for e in new:
            v = float(e['value'])
            if e['kind'] == 'lr_scale':
                lr *= v
            else:
                beta *= v
        return (lr, beta, new)

    def check_identity(self, report: Mapping[str, Any]) -> List[Action]:
        th, out, fails = (self.th, [], [])
        logp = report.get('logp_max_abs_diff') or {}
        for rt in ROW_TYPES:
            v = _num(logp.get(rt))
            tol = th.identity_logp_tol.get(rt, 0.0001)
            if v is None or not abs(v) < tol:
                fails.append(f'logp[{rt}]={logp.get(rt)!r} >= {tol:g}')
        rdev = report.get('ratio_max_abs_dev')
        rvals = [(f'[{rt}]', rdev.get(rt)) for rt in ROW_TYPES] if isinstance(rdev, Mapping) else [('', rdev)]
        for tag, x in rvals:
            r = _num(x)
            if r is None or not abs(r) < th.identity_ratio_tol:
                fails.append(f'|r-1|{tag}={x!r} >= {th.identity_ratio_tol:g}')
        kl_raw = report.get('kl_ref_per_head') or {}
        kl: Dict[str, Any] = {}
        for h, v in kl_raw.items():
            kl[canonical_head(str(h))] = v
        for h in IDENTITY_HEADS:
            if h not in kl:
                fails.append(f'KL[{h}] missing')
        for h, v in kl.items():
            fv = _num(v)
            if fv is None or not abs(fv) < th.identity_kl_tol:
                fails.append(f'KL[{h}]={v!r} >= {th.identity_kl_tol:g}')
        if not _is_true(report.get('replay_bitwise_ok')):
            fails.append('5-game bitwise replay not ok')
        if fails:
            hint = 'bf16 failed: retry with the fp32 backbone' if report.get('backbone') == 'bf16' else ''
            self._stop(out, 'update0_identity', '; '.join(fails), 0, hint=hint)
        else:
            out.append(Action('log', 'update0_identity', 'update-0 identity passed', 0))
        return self._finish('identity', 0, report, out)

    @staticmethod
    def _entropy(rec: Mapping[str, Any]) -> Dict[str, Any]:
        ent: Dict[str, Any] = {}
        nested = rec.get('entropy')
        if isinstance(nested, Mapping):
            for h, v in nested.items():
                ent[canonical_head(str(h))] = v
        for k, v in rec.items():
            if isinstance(k, str) and k.startswith('entropy/'):
                ent[canonical_head(k[len('entropy/'):])] = v
        return ent

    def expected_update_keys(self, update: int) -> List[str]:
        th, b, u = (self.th, self.base, int(update))
        keys = list(ALWAYS_NUMERIC_KEYS) + ['early_stopped']
        if th.mask_audit_every > 0 and u % th.mask_audit_every == 0:
            keys.append('mask_recompute_mismatch')
        if th.drift_every > 0 and u % th.drift_every == 0:
            keys.append('drift_alarm')
        v = _num(b.il_masked_legal_refused_rate)
        if v is not None and v >= 0.0:
            keys.append('masked_legal_refused_rate')
        keys += [f'entropy/{h}' for h, r in sorted(b.il_entropy.items()) if (_num(r) or 0.0) > 0.0]
        for key, ref in (('plays_per_min', b.il_plays_per_min), ('abilities_per_min', b.il_abilities_per_min)):
            if (_num(ref) or 0.0) > 0.0:
                keys.append(key)
        keys += [f'card_rate[{c}]' for c, r in sorted(b.il_card_rate.items(), key=lambda kv: str(kv[0])) if (_num(r) or 0.0) > 0.0]
        if _num(b.il_forced_fraction) is not None:
            keys.append('forced_fraction')
        if (_num(b.p3_opp_nonwait_per_game) or 0.0) > 0.0:
            keys.append('opp_il_nonwait_per_game')
        if (_num(b.m2_games_per_hour) or 0.0) > 0.0:
            keys.append('games_per_hour')
        if th.tiny_share_max is not None:
            keys += ['tiny_ratio_share/play', 'tiny_ratio_share/wait']
        if th.trend_act_rel_max is not None:
            keys.append('gate_trend/act_rate/all')
        if th.trend_adv_gap_max is not None:
            keys.append('gate_trend/adv_gap/all')
        if th.flip_max is not None:
            keys += ['probe_flip/slot', 'probe_flip/cell']
        return keys

    def missing_update_keys(self, rec: Mapping[str, Any]) -> List[str]:
        u = int(rec['update'])
        ent = self._entropy(rec)
        rates = rec.get('card_rate')
        rates = rates if isinstance(rates, Mapping) else {}
        out = []
        for k in self.expected_update_keys(u):
            if k in FLAG_KEYS:
                ok = _flag(rec.get(k)) is not None
            elif k.startswith('entropy/'):
                ok = _num(ent.get(k[len('entropy/'):])) is not None
            elif k.startswith('card_rate['):
                ok = _num(rates.get(k[len('card_rate['):-1])) is not None
            else:
                ok = _metric(rec, k) is not None
            if not ok:
                out.append(k)
        return out

    def stop(self, monitor: str, reason: str, update: Optional[int], **detail: Any) -> List[Action]:
        out: List[Action] = []
        self._stop(out, monitor, reason, update, **detail)
        return self._finish('guard', update, dict(detail), out)

    def observe_update(self, rec: Mapping[str, Any]) -> List[Action]:
        th, b, out = (self.th, self.base, [])
        u = int(rec['update'])
        if self.stopped:
            self.last_update = u
            self.last_missing = []
            return self._finish('update', u, rec, out)
        missing = self.missing_update_keys(rec)
        if missing and self.strict:
            raise MetricsMissingError(u, missing)
        self.last_update = u
        self.last_missing = missing
        if self.disabled_rules and (not self.baseline_alarm_done):
            self.baseline_alarm_done = True
            out.append(Action('alarm', 'baseline_missing', 'missing baselines switch off: ' + ', '.join(self.disabled_rules), u, detail={'rules': list(self.disabled_rules)}))
        if missing:
            out.append(Action('alarm', 'metrics_missing', 'expected metrics absent or non-finite (rules skipped this update): ' + ', '.join(missing), u, detail={'keys': list(missing)}))
        c19 = _num(rec.get('refusals_code19'))
        per, cons = (int(th.code19_stop_per_update), int(th.code19_stop_consecutive))
        if per <= 1 and cons <= 1:
            if c19 is not None and c19 > 0:
                self._stop(out, 'mask_illegal_cell', f'{int(c19)} illegal-cell refusals (code 19)', u)
        elif c19 is not None and c19 > 0:
            self.code19_streak += 1
            if c19 >= per or self.code19_streak >= cons:
                self._stop(out, 'mask_illegal_cell', f'{int(c19)} illegal-cell refusals (code 19)', u)
            else:
                out.append(Action('alarm', 'mask_illegal_cell', f'{int(c19)} illegal-cell refusals (code 19), update {self.code19_streak} in a row (stop at {per} in one update or {cons} updates in a row)', u, value=float(c19), detail={'streak': int(self.code19_streak)}))
        elif c19 is not None:
            self.code19_streak = 0
        mlr, mref = (_num(rec.get('masked_legal_refused_rate')), _num(b.il_masked_legal_refused_rate))
        if mlr is not None and mref is not None and (mref >= 0.0) and (mlr > th.masked_refusal_ratio * mref + _EPS):
            how = f'{mlr / mref:.2f}x IL' if mref > 0 else f'{mlr:.4g} with IL 0'
            self._stop(out, 'mask_legal_refused', f'masked-legal-but-refused {how} > {th.masked_refusal_ratio:g}x', u)
        mm = _num(rec.get('mask_recompute_mismatch'))
        if mm is not None and mm > 0:
            self._stop(out, 'mask_recompute', f'{int(mm)} recomputed-mask mismatches', u)
        drop = _num(rec.get('drop_rate'))
        if drop is not None:
            if drop > th.drop_stop + _EPS:
                self._stop(out, 'drop_rate', f'drop rate {drop:.4f} > {th.drop_stop}', u, by_reason=rec.get('drop_by_reason'))
            elif drop > th.drop_alarm + _EPS:
                out.append(Action('alarm', 'drop_rate', f'drop rate {drop:.4f} > {th.drop_alarm}', u, detail={'by_reason': rec.get('drop_by_reason')}))
        rolled = False
        rates = rec.get('card_rate') or {}
        for c in b.core_cards:
            r = _ratio(rates.get(c), b.il_card_rate.get(c))
            if r is None:
                continue
            self.core_streaks[c] = self.core_streaks.get(c, 0) + 1 if r < th.core_ratio - _EPS else 0
        hit = [c for c in b.core_cards if self.core_streaks.get(c, 0) >= th.core_window]
        if hit and (not self.stopped):
            self.core_events += 1
            why = ', '.join((f'{c} {_ratio(rates.get(c), b.il_card_rate.get(c)):.3f}x IL' for c in hit))
            if self.core_events > th.core_rollbacks_before_stop:
                self._stop(out, 'core_card_collapse', f'second core-card collapse ({why}); wait for review', u)
            else:
                self.flags.append(f'core_card_collapse@{u}')
                self._rollback(out, 'core_card_collapse', f'core card < 0.33x IL for 3 updates ({why})', u)
                rolled = True
            self.core_streaks = {}
        if not rolled and (not self.stopped):
            es = _flag(rec.get('early_stopped'))
            if es is not None:
                self.early.append(es)
                if len(self.early) == th.early_stop_window and sum(self.early) > th.early_stop_frac * th.early_stop_window:
                    n = sum(self.early)
                    self._temp_lr(out, 'approx_kl_early_stop', f'{n}/{th.early_stop_window} updates early-stopped', u, th.temp_lr_factor, cause='approx_kl_early_stop')
                    self.early.clear()
            cj = _num(rec.get('clip_frac'))
            cp = _metric(rec, 'play_clip_frac')
            fired = []
            if cj is not None:
                self.clip_streak = self.clip_streak + 1 if cj > th.clip_max + _EPS else 0
                if self.clip_streak >= th.clip_window:
                    fired.append('joint')
            if cp is not None:
                self.clip_play_streak = self.clip_play_streak + 1 if cp > th.clip_max + _EPS else 0
                if self.clip_play_streak >= th.clip_window:
                    fired.append('play-row')
            if fired:
                self._temp_lr(out, 'clip_fraction', f"{' and '.join(fired)} clip fraction > {th.clip_max} for {th.clip_window} updates", u, th.temp_lr_factor, cause='clip_fraction')
                self.clip_streak = 0
                self.clip_play_streak = 0
            kl = _num(rec.get('kl_ref_total'))
            if kl is not None:
                if self.kl_watch is not None and (self.kl_watch['update'] is None or u > self.kl_watch['update']):
                    self.kl_watch['kl_after'].append(kl)
                self.kl_hist.append(kl)
                if len(self.kl_hist) == th.kl_flat_window and (not self.kl_step_done) and (self.g1_since_promo >= th.kl_flat_g1) and self._kl_flat():
                    self._kl_step(out, 'kl_flat_stall', u)
        self._alarms(out, rec, u)
        self._diagnostics(out, rec, u)
        evo, evl = (_num(rec.get('ev_overall')), _num(rec.get('ev_last_third')))
        if evo is not None or evl is not None:
            bad = evo is not None and evo < th.ev_overall_min or (evl is not None and evl < th.ev_last_min) or (evo is not None and _num(b.ev_warmup_end) is not None and (evo < float(b.ev_warmup_end) - th.ev_drop - _EPS))
            self.ev_streak = self.ev_streak + 1 if bad else 0
            if self.ev_streak >= th.ev_window and (not self.in_f1) and (not self.stopped):
                self.in_f1 = True
                out.append(Action('enter_f1', 'critic_ev', f'critic EV low for {th.ev_window} updates (overall {evo}, last third {evl})', u, detail={'by_opponent': rec.get('ev_by_opponent')}))
        return self._finish('update', u, rec, out)

    def _kl_flat(self) -> bool:
        x0 = self.kl_hist[0]
        tol = self.th.kl_flat_tol * abs(x0)
        return all((abs(x - x0) <= tol + _EPS * max(abs(x0), 1e-12) for x in self.kl_hist))

    def _alarms(self, out: List[Action], rec: Mapping[str, Any], u: int) -> None:
        th, b = (self.th, self.base)
        for head, v in self._entropy(rec).items():
            r = _ratio(v, b.il_entropy.get(head))
            if r is not None and r < th.entropy_min_ratio - _EPS:
                out.append(Action('alarm', 'entropy', f'entropy[{head}] {r:.3f}x IL < 0.5x', u))
        lo, hi = th.plays_ratio
        for key, ref in (('plays_per_min', b.il_plays_per_min), ('abilities_per_min', b.il_abilities_per_min)):
            r = _ratio(rec.get(key), ref)
            if r is not None and (not lo - _EPS <= r <= hi + _EPS):
                out.append(Action('alarm', 'plays_per_min', f'{key} {r:.3f}x IL outside [{lo}, {hi}]', u))
        lo, hi = th.card_ratio
        for card, v in (rec.get('card_rate') or {}).items():
            r = _ratio(v, b.il_card_rate.get(card))
            if r is not None and (not lo - _EPS <= r <= hi + _EPS):
                out.append(Action('alarm', 'card_rate', f'card {card} {r:.3f}x IL outside [{lo}, {hi}]', u))
        ff, fref = (_num(rec.get('forced_fraction')), _num(b.il_forced_fraction))
        if ff is not None and fref is not None and (abs(ff - fref) > th.forced_alarm_abs + _EPS):
            out.append(Action('alarm', 'forced_fraction', f'forced-row fraction {ff:.3f} vs IL {fref:.3f}', u))
        r = _ratio(rec.get('opp_il_nonwait_per_game'), b.p3_opp_nonwait_per_game)
        if r is not None and r < th.opp_nonwait_ratio - _EPS:
            out.append(Action('alarm', 'opponent_passive', f'IL opponent non-wait actions {r:.3f}x P3 < 0.5x', u))
        if _flag(rec.get('drift_alarm')):
            out.append(Action('alarm', 'drift', 'human-consistency drift flagged', u, detail={'drift': rec.get('drift_alarm')}))
        r = _ratio(rec.get('games_per_hour'), b.m2_games_per_hour)
        if r is not None and r < th.throughput_ratio - _EPS:
            out.append(Action('alarm', 'throughput', f'throughput {r:.3f}x M2 < 0.7x', u))
    TREND_PREFIXES: Tuple[str, ...] = ('gate_trend/act_rate/', 'gate_trend/act_rate_behind/', 'gate_trend/adv_gap/', 'gate_trend/adv_gap_behind/')
    ENTROPY_RATIO_PREFIXES: Tuple[str, ...] = ('entropy_vs_ref/', 'cell_entropy_vs_ref/', 'entropy_vs_il/', 'cell_entropy_vs_il/')

    @staticmethod
    def window_drift(values: Sequence[float]) -> float:
        n = len(values)
        if n < 2:
            return float('nan')
        xm, ym = ((n - 1) / 2.0, sum(values) / n)
        sxx = sum(((i - xm) ** 2 for i in range(n)))
        return sum(((i - xm) * (v - ym) for i, v in enumerate(values))) / sxx * (n - 1)

    def _diagnostics(self, out: List[Action], rec: Mapping[str, Any], u: int) -> None:
        th = self.th
        if th.tiny_share_max is not None:
            for rt in ('play', 'wait'):
                v = _num(rec.get(f'tiny_ratio_share/{rt}'))
                if v is not None and v > th.tiny_share_max + _EPS:
                    out.append(Action('alarm', 'tiny_ratio', f'{rt} rows with log ratio < cut: share {v:.4g} > {th.tiny_share_max:g}', u))
        trends: Dict[str, float] = {}
        for k in sorted((str(x) for x in rec)):
            if not k.startswith(self.TREND_PREFIXES) or '_se/' in k or '_games/' in k:
                continue
            v = _num(rec.get(k))
            if v is None:
                continue
            h = (self.trend_hist.get(k) or []) + [v]
            self.trend_hist[k] = h[-int(th.trend_window):]
            if len(self.trend_hist[k]) < int(th.trend_window):
                continue
            d = self.window_drift(self.trend_hist[k])
            rate = k.startswith('gate_trend/act_rate')
            if rate:
                mean = sum(self.trend_hist[k]) / len(self.trend_hist[k])
                d = d / mean if mean > 0 else float('nan')
            if not math.isfinite(d):
                continue
            trends[k] = d
            lim = th.trend_act_rel_max if rate else th.trend_adv_gap_max
            if lim is not None and abs(d) > lim + _EPS:
                way = 'up' if d > 0 else 'down'
                out.append(Action('alarm', 'gate_trend', f'{k} drifted {way} {d:+.4g} over {th.trend_window} updates (|.| > {lim:g})', u, detail={'window': list(self.trend_hist[k])}))
        self.last_trends = trends
        for k in sorted((str(x) for x in rec)):
            if not k.startswith(self.ENTROPY_RATIO_PREFIXES):
                continue
            r = _num(rec.get(k))
            if r is None:
                continue
            base = 'IL' if '_vs_il/' in k else 'the reference'
            if r < th.entropy_min_ratio - _EPS:
                out.append(Action('alarm', 'entropy_vs_reference', f'{k} {r:.3f}x {base} < {th.entropy_min_ratio:g}x', u))
            elif th.entropy_ref_max_ratio is not None and r > th.entropy_ref_max_ratio + _EPS:
                out.append(Action('alarm', 'entropy_vs_reference', f'{k} {r:.3f}x {base} > {th.entropy_ref_max_ratio:g}x', u))
        if th.flip_max is not None:
            for h in ('slot', 'cell'):
                v = _num(rec.get(f'probe_flip/{h}'))
                if v is not None and v > th.flip_max + _EPS:
                    out.append(Action('alarm', 'argmax_flip', f'{h} argmax flip rate {v:.4g} > {th.flip_max:g}', u))

    def observe_minibatch(self, update: int, finite: bool) -> List[Action]:
        update = int(update)
        out: List[Action] = []
        if self.stopped:
            return out
        if finite:
            self.nonfinite_streak = 0
            return out
        self.nonfinite_streak += 1
        out.append(Action('skip_minibatch', 'nonfinite', 'NaN/inf in minibatch', update, detail={'consecutive': self.nonfinite_streak}))
        if self.nonfinite_streak >= self.th.nonfinite_stop:
            self._stop(out, 'nonfinite', f'{self.nonfinite_streak} consecutive non-finite minibatches', update)
        return self._finish('minibatch', update, {'finite': finite}, out)

    def observe_system(self, t_sec: float, mem_free_gb: Optional[float]=None, swap_used_gb: Optional[float]=None, update: Optional[int]=None) -> List[Action]:
        th, out = (self.th, [])
        update = _opt_int(update)
        if self.stopped:
            return out
        mem = _num(mem_free_gb)
        if mem is not None:
            if mem < th.mem_min_gb - _EPS:
                out.append(Action('reduce_slots', 'free_memory', f'free memory {mem:.2f} GB < {th.mem_min_gb} GB', update, value=0.0, detail={'pause_new_games': True}))
                self.paused_new_games = True
            elif self.paused_new_games:
                out.append(Action('log', 'free_memory', f'free memory {mem:.2f} GB: resume opening games', update, detail={'pause_new_games': False}))
                self.paused_new_games = False
        sw = _num(swap_used_gb)
        if sw is not None:
            t = float(t_sec)
            if any((ts > t for ts, _ in self.swap_hist)):
                self.swap_hist = []
            self.swap_hist = [(ts, v) for ts, v in self.swap_hist if ts >= t - th.swap_window_s]
            cut_t = self.swap_cut_t
            if cut_t is not None and cut_t > t:
                cut_t = self.swap_cut_t = None
            if cut_t is not None and th.swap_cooldown_s > 0 and (t - cut_t < th.swap_cooldown_s):
                self.swap_hist = [(t, sw)]
                base = None
            else:
                base = min((v for _, v in self.swap_hist), default=None)
                self.swap_hist.append((t, sw))
            guard = th.swap_mem_guard_gb
            short = guard is None or (mem is not None and mem < float(guard))
            if base is not None and sw - base > th.swap_growth_gb + _EPS and (not short):
                self.swap_hist = [(t, sw)]
                base = None
            if base is not None and sw - base > th.swap_growth_gb + _EPS:
                self.swap_cut_t = t
                out.append(Action('reduce_slots', 'swap_growth', f'swap grew {sw - base:.2f} GB within {th.swap_window_s / 60:.0f} min', update, value=float(th.reduce_slots_n)))
                self.swap_hist = [(t, sw)]
        if not out:
            return out
        return self._finish('system', update, {'t_sec': t_sec, 'mem_free_gb': mem_free_gb, 'swap_used_gb': swap_used_gb}, out)

    def observe_gate(self, kind: str, update: int, delta_hat: float, promoted: bool=False, valid: bool=True) -> List[Action]:
        if kind not in ('screen', 'g1'):
            raise ValueError(f"gate kind must be 'screen' or 'g1', got {kind!r}")
        update = int(update)
        promoted, valid = (bool(promoted), bool(valid))
        th, out = (self.th, [])
        metrics = {'gate': kind, 'delta_hat': delta_hat, 'promoted': promoted, 'valid': valid}
        self.last_update = update
        if self.stopped:
            return self._finish('gate', update, metrics, out)
        if not valid:
            out.append(Action('log', 'gate_rollback', f'{kind} invalid (completion < 98%): ignored, replay it', update))
            return self._finish('gate', update, metrics, out)
        d = float(delta_hat)
        if not math.isfinite(d):
            raise ValueError('delta_hat must be finite')
        if promoted and kind != 'g1':
            raise ValueError('only a G1 promotes')
        if d <= th.rollback_delta + _EPS:
            self.gate_bad_streak += 1
        else:
            self.gate_bad_streak = 0
        if self.gate_bad_streak >= th.rollback_consecutive:
            self._rollback(out, 'gate_rollback', f'{th.rollback_consecutive} consecutive gates delta_hat <= {th.rollback_delta * 100:.0f} pp (last {d * 100:.2f} pp)', update)
        if kind == 'g1':
            if self.kl_watch is not None and (self.kl_watch['update'] is None or update > self.kl_watch['update']):
                self._kl_watch_check(out, update, d, promoted)
            if d >= 0.0 and (self.lr_temp != 1.0 or self.beta_temp != 1.0 or self.temp_lr_causes):
                if self.lr_temp != 1.0:
                    f = 1.0 / self.lr_temp
                    self.lr_temp = 1.0
                    out.append(Action('lr_scale', 'clean_g1_restore', 'clean G1: temporary lr restored', update, value=f, detail={'restore': True, 'lr': self.lr}))
                if self.beta_temp != 1.0:
                    before = self.beta
                    self.beta_temp = 1.0
                    out.append(Action('beta_scale', 'clean_g1_restore', 'clean G1: temporary beta restored', update, value=self.beta / before, detail={'restore': True, 'beta': self.beta}))
                self.temp_lr_causes = []
            if promoted:
                self.g1_since_promo = 0
                self.had_promotion = True
                self.stall_step = 0
                self.last_stall_update = None
                self.kl_step_done = False
                self.kl_step_update = None
                self.kl_step_skipped_at = None
                self.release_candidate = False
                self.gate_bad_streak = 0
                out.append(Action('log', 'stall_ladder', 'promotion: ladder and stall counters reset', update))
            else:
                self.g1_since_promo += 1
                self.last_g1_delta = d
                self._stall(out, update)
            self.last_g1_delta = d
        return self._finish('gate', update, metrics, out)

    def _stall(self, out: List[Action], update: int) -> None:
        th, n = (self.th, self.g1_since_promo)
        if self.had_promotion and n >= th.release_after_g1 and (not self.release_candidate):
            self.release_candidate = True
            self.flags.append(f'release_candidate@{update}')
            out.append(Action('log', 'stall_ladder', f'{n} G1 without a new promotion after a promotion: the last champion is the release candidate', update, detail={'release_candidate': True}))
        if n >= th.final_stop_g1:
            self._stop(out, 'stall_final_stop', f'{n} consecutive G1 without promotion: stop', update, stall_step=self.stall_step)
            return
        if n < th.stall_start_g1 or self.stall_step >= len(STALL_LADDER):
            return
        if self.last_stall_update is not None and update - self.last_stall_update < th.stall_min_updates:
            return
        self.stall_step += 1
        self.last_stall_update = update
        step = dict(STALL_LADDER[self.stall_step - 1])
        if step['name'] == 'kl_step' and self.kl_steps_skipped:
            step['skipped'] = 'KL steps skipped (KL grew after a KL step while G1 did not improve)'
            if self.kl_step_done:
                self._kl_step_record(step)
            out.append(Action('stall_step', 'stall_ladder', f'{n} G1 without promotion: step 1 (kl_step) skipped', update, value=1.0, detail=step))
            self.stall_step += 1
            step = dict(STALL_LADDER[self.stall_step - 1])
        if step['name'] == 'games_per_update':
            step['games_per_update'] = int(th.stall_games_per_update)
            step['do'] = f'{int(th.stall_games_per_update):,} games per update'
        if step['name'] == 'kl_step' and self.kl_step_done:
            self._kl_step_record(step)
        out.append(Action('stall_step', 'stall_ladder', f"{n} G1 without promotion: step {self.stall_step} ({step['name']})", update, value=float(self.stall_step), detail=step))
        if step['name'] == 'kl_step':
            if not self.kl_step_done:
                self._kl_step(out, 'stall_ladder', update)
        elif step['name'] == 'f1' and (not self.in_f1):
            self.in_f1 = True
            out.append(Action('enter_f1', 'stall_ladder', 'stall ladder step 3', update))

    def _kl_step_record(self, step: Dict[str, Any]) -> None:
        if self.kl_step_update is not None:
            step['kl_step_already_applied_at'] = self.kl_step_update
        elif self.kl_step_skipped_at is not None:
            step['kl_step_skipped_at'] = self.kl_step_skipped_at

    def apply_thresholds(self, new: 'Thresholds', update: Optional[int]=None, reason: str='') -> Dict[str, List[Any]]:
        if not isinstance(new, Thresholds):
            raise TypeError(f'apply_thresholds needs a Thresholds, got {type(new).__name__}')
        old_d, new_d = (asdict(self.th), asdict(new))
        changed = {k: [_jsonable(old_d[k]), _jsonable(new_d[k])] for k in old_d if old_d[k] != new_d[k]}
        bad = sorted((k for k in changed if k not in RUNTIME_THRESHOLD_FIELDS))
        if bad:
            raise ValueError(f'monitor thresholds {bad} may not change mid-run (allowed: {list(RUNTIME_THRESHOLD_FIELDS)}); start a new run instead')
        if not changed:
            return {}
        _check_runtime_thresholds(new)
        early = self.early
        if early.maxlen != new.early_stop_window:
            early = deque(list(early)[-new.early_stop_window:], maxlen=new.early_stop_window)
        self.th, self.early = (new, early)
        self._record('thresholds', update, {'changed': changed, 'reason': str(reason)}, [])
        return changed
    _STATE_KEYS = ('lr_perm', 'lr_temp', 'beta_perm', 'beta_temp', 'temp_lr_causes', 'clip_streak', 'clip_play_streak', 'kl_step_done', 'kl_step_update', 'kl_step_skipped_at', 'core_streaks', 'core_events', 'ev_streak', 'in_f1', 'baseline_alarm_done', 'gate_bad_streak', 'rollback_updates', 'g1_since_promo', 'had_promotion', 'stall_step', 'last_stall_update', 'release_candidate', 'nonfinite_streak', 'paused_new_games', 'swap_hist', 'swap_cut_t', 'code19_streak', 'stopped', 'stop_reason', 'last_update', 'flags', 'strict', 'proposals', 'kl_steps_skipped', 'kl_watch', 'kl_watch_last', 'last_g1_delta', 'scale_seq', 'scale_log', 'trend_hist', 'last_trends')

    def state_dict(self) -> Dict[str, Any]:
        d = {k: getattr(self, k) for k in self._STATE_KEYS}
        if not d.get('code19_streak'):
            d.pop('code19_streak', None)
        if d.get('swap_cut_t') is None:
            d.pop('swap_cut_t', None)
        d['swap_hist'] = [list(x) for x in self.swap_hist]
        d['rollback_updates'] = list(self.rollback_updates)
        d['flags'] = list(self.flags)
        d['temp_lr_causes'] = list(self.temp_lr_causes)
        d['core_streaks'] = dict(self.core_streaks)
        d['early'] = list(self.early)
        d['kl_hist'] = list(self.kl_hist)
        d['base_lr'], d['base_beta'] = (self.base_lr, self.base_beta)
        return _jsonable(d)

    def load_state_dict(self, d: Mapping[str, Any]) -> None:
        for k in self._STATE_KEYS:
            if k in d:
                setattr(self, k, d[k])
        self.swap_hist = [(float(a), float(b)) for a, b in d.get('swap_hist', [])]
        self.swap_cut_t = None if d.get('swap_cut_t') is None else float(d['swap_cut_t'])
        self.code19_streak = int(d.get('code19_streak') or 0)
        self.rollback_updates = [int(x) for x in d.get('rollback_updates', [])]
        self.flags = list(d.get('flags', []))
        self.temp_lr_causes = list(d.get('temp_lr_causes', []))
        self.core_streaks = {str(k): int(v) for k, v in dict(d.get('core_streaks', {})).items()}
        self.early = deque((bool(x) for x in d.get('early', [])), maxlen=self.th.early_stop_window)
        self.kl_hist = deque((float(x) for x in d.get('kl_hist', [])), maxlen=self.th.kl_flat_window)
        self.proposals = [dict(x) for x in d.get('proposals', [])]
        self.kl_watch = None if d.get('kl_watch') is None else dict(d['kl_watch'])
        self.kl_watch_last = None if d.get('kl_watch_last') is None else dict(d['kl_watch_last'])
        self.scale_seq = int(d.get('scale_seq', 0))
        self.scale_log = [dict(x) for x in d.get('scale_log', [])]
        self.trend_hist = {str(k): [float(x) for x in v] for k, v in dict(d.get('trend_hist', {})).items()}
        self.last_trends = {str(k): float(v) for k, v in dict(d.get('last_trends', {})).items()}

    @classmethod
    def from_state(cls, d: Mapping[str, Any], baselines: Optional[Baselines]=None, thresholds: Optional[Thresholds]=None, **kw: Any) -> 'Monitor':
        kw.setdefault('base_lr', d.get('base_lr', 2e-05))
        kw.setdefault('base_beta', d.get('base_beta', 0.01))
        kw.setdefault('strict', bool(d.get('strict', False)))
        m = cls(baselines, thresholds, **kw)
        d = {k: v for k, v in d.items() if k != 'strict'}
        m.load_state_dict(d)
        return m

    def save(self, path: os.PathLike) -> None:
        p = Path(path)
        tmp = p.with_name(p.name + '.tmp')
        tmp.write_text(json.dumps(self.state_dict(), sort_keys=True, indent=1, allow_nan=False), encoding='utf-8')
        os.replace(tmp, p)

def write_stop_marker(run_dir: os.PathLike, reason: str, update: Optional[int]=None, actions: Iterable[Action]=()) -> Path:
    p = Path(run_dir) / STOP_MARKER
    p.parent.mkdir(parents=True, exist_ok=True)
    body = _jsonable({'ts': _utc(), 'reason': reason, 'update': update, 'actions': [a.to_json() for a in actions]})
    p.write_text(json.dumps(body, sort_keys=True, indent=1, allow_nan=False) + '\n', encoding='utf-8')
    return p

def read_dashboard(path: os.PathLike) -> List[Dict[str, Any]]:
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]

def _jsonable(x: Any) -> Any:
    if isinstance(x, Mapping):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, deque)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (set, frozenset)):
        return [_jsonable(v) for v in sorted(x, key=str)]
    if x is None or isinstance(x, (bool, str)):
        return x
    if isinstance(x, int):
        return int(x)
    if isinstance(x, float):
        return x if math.isfinite(x) else str(x)
    tolist = getattr(x, 'tolist', None)
    if callable(tolist):
        try:
            y = tolist()
        except Exception:
            y = x
        if y is not x and (not callable(getattr(y, 'tolist', None))):
            return _jsonable(y)
    if isinstance(x, numbers.Integral):
        return int(x)
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    return v if math.isfinite(v) else str(v)
