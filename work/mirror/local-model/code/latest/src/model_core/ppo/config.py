from __future__ import annotations
import functools
import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union, get_args, get_origin, get_type_hints
from model_core.v7 import sampling as SMP
CONFIG_SCHEMA = 'ppo-v7-config.v3'
READINESS_STAGES = ('rollout', 'policy')
PHASES = ('pilot', 'main')
CODE_ROOT = Path(__file__).resolve().parents[3]
OBJECT_VOCAB = 'data/object_vocab_v7.json'
HAZARD_DT_MODES = ('block', 'interval')
POPULATIONS = ('NULL', 'ranked', 'ladder', 'challenge_eventdeck', 'tournament', 'friendly', 'other')
POPULATION_L11_CHOICES = ('NULL', 'tournament', 'challenge_eventdeck')
LEVELS = (16, 11)
OPPONENT_KINDS = ('self_seat', 'mirror', 'il_v4_t1', 'il_v4_tstar', 'il_v3_t1', 'snapshot')
IL_KINDS = ('il_v4_t1', 'il_v4_tstar', 'il_v3_t1')
SELFPLAY_KINDS = ('self_seat', 'mirror', 'snapshot')
FROZEN_TEMPERATURE_KINDS = ('il_v4_t1', 'il_v4_tstar', 'il_v3_t1', 'snapshot', 'il_v2_heldout')
CHECKPOINT_KINDS = ('il_v4', 'il_v3', 'il_v2_heldout')
GATE_BIAS_MODELS = ('il_v4', 'il_v3', 'il_v2_heldout')
OLD_TREE_MODELS = ('il_v3', 'il_v2_heldout')
MODEL_OF_KIND = {'il_v4_t1': 'il_v4', 'il_v4_tstar': 'il_v4', 'il_v3_t1': 'il_v3', 'snapshot': 'snapshot', 'il_v2_heldout': 'il_v2_heldout'}
MODEL_ROLES: Dict[str, str] = {'il_v4': 'base IL model (v5 raw): theta init, KL reference until the first promotion, training IL opponent at T = 1 (il_v4_t1) and at T*_IL (il_v4_tstar)', 'il_v3': 'old-IL slot: unused (il_v3_t1 share 0 in both mixes)', 'il_v2_heldout': 'held-out IL gate opponent (v4 raw, $V7/v3/models/v4/best.pt, sha256 8b537e03...): never trained against, no gate bias, T = 1'}
RUN_CODE_TREE = 'run'
N_FAMILIES = 3
TOWER_TROOP_GIDS: Dict[int, str] = {159000000: 'tower-princess', 159000001: 'cannoneer', 159000002: 'dagger-duchess', 159000004: 'royal-chef'}
PRINCESS_TOWER_GID = 159000000
CRTAP_PLAY_PMF: Dict[int, float] = {0: 2.0, 1: 5.0, 2: 6.0, 3: 1.0, 4: 2.0}
ABILITY_PMF: Dict[int, float] = {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}
MAX_LANDING_DELAY = 19
LANDING_KINDS = ('play', 'ability')
G12A_PLAY_BASE_PMF: Dict[int, float] = {0: 4.0, 1: 15.0, 2: 25.0, 3: 1.0}
G12A_PLAY_BASE_N, G12A_PLAY_PUSHED_N = (45, 10)
G12A_UNIFORM_MIX, G12A_UNIFORM_MAX = (0.0, 3)
G12A_STAMP_BLOCKED_MOD10: Tuple[int, ...] = (9, 0)
G12A_STAMP_PUSH_TO_MOD10 = 1
G12A_MIN_TAP_TICK = 90
ARRIVAL_MODELS = ('batched', 'table')
ARRIVAL_PERIOD = 10
G12A_SUMMARY = 'workspace/notes/2026-11-08-g12a/g12a_summary.json'
G12A_SUMMARY_SHA256 = '15c354d668d2e66725b96359fa0ca79bb578c8bf2806e3a7d1705e14dfad530f'
G12A_J_BY_BATTLE: Dict[str, Dict[int, int]] = {'g12a-20261108/b01': {1: 21, 2: 15}, 'g12a-20261108/b02': {1: 9, 2: 19, 3: 3}, 'g12a-20261108/b03': {1: 3, 2: 10, 3: 3}, 'g12a-20261108/b04': {3: 12}, 'g12a-20261108/b05': {1: 1, 3: 11}, 'g12a-20261108/b06': {2: 3, 3: 4}, 'g12a-20261108/b07': {3: 7}, 'g12a-20261108/b08': {1: 5, 2: 8, 3: 4}, 'g12a-20261108/b09': {1: 6, 2: 1, 3: 10}}
CLIENT_SEAT_ROLES = ('train', 'opponent', 'gate')
CLIENT_SEAT_ROLE_DOC: Dict[str, str] = {'train': 'every theta_k seat of a training game (self_seat and mirror: both seats)', 'opponent': 'every frozen seat of a training game (base IL at T = 1 / T*_IL, snapshots, old-IL slot)', 'gate': 'BOTH seats of every scored gate game (candidate and gate opponent: champion, held-out v4, base IL) and both seats of every canary game (gates.canaries), so a gate never compares a seat held to the client rules with one that is not'}
OWN_SIGHTING_BATCHED = 'batched_same_j'
OWN_SIGHTING_R0_RANGE = 'r0_range'
OWN_SIGHTING_MODEL_OF_ARRIVAL: Dict[str, str] = {'batched': OWN_SIGHTING_BATCHED, 'table': OWN_SIGHTING_R0_RANGE}
OWN_SIGHTING_R0: Tuple[int, int] = (3, 13)
G12A_OWN_ARRIVAL_RANGE: Tuple[int, int] = (3, 12)
MAX_ENV_SLOTS_CEILING = 64
DELTA_LAG_G12A = 'G12a measured display lag 0 for every object family; a nonzero lag shifts born ticks and stalls seats in the self-check, so delta_lag is 0 everywhere'
DISPATCH_LEAD = 20
ENV_SCHEMA = 'ppo-v7-env.1'
ENV_TABLE_KEYS = ('arrival',)
G2_MODES = ('pooled_since_restart', 'latest')
CANARY_KINDS = ('all_wait', 'random_legal')
GENERAL_OPPONENTS = ('self', 'mix')
PANEL_SOURCES = ('deck', 'general')
ANCHOR_NAME_RE = re.compile('^[a-z0-9][a-z0-9-]{0,39}$')
ANCHOR_RESERVED = ('snap-u', 'champ-u', 'champion-u', 'cand-u')

def parse_anchor(text: Any) -> Dict[str, str]:
    parts = [x.strip() for x in str(text).split('|')]
    if len(parts) != 3:
        raise ValueError(f'{text!r}: an anchor is NAME|PATH|SHA256')
    name, path, sha = parts
    if not ANCHOR_NAME_RE.match(name) or name.startswith(ANCHOR_RESERVED):
        raise ValueError(f"{text!r}: name {name!r} (lower case letters, digits and '-', not {ANCHOR_RESERVED})")
    if not path.startswith('/') or not path.endswith('.pt'):
        raise ValueError(f'{text!r}: path must be an absolute .pt file')
    if not re.fullmatch('[0-9a-f]{64}', sha):
        raise ValueError(f'{text!r}: sha256 must be 64 hex digits (the pin of the file)')
    return {'name': name, 'path': path, 'sha256': sha}
CORE_CARD_CANDIDATES = ('giant-skeleton', 'furnace')
DECK_SLOT_SUFFIXES = {'-ev1': 'evolution', '-hero': 'hero'}
MAX_DECK_EVOLUTIONS, MAX_DECK_HEROES, MAX_DECK_SPECIAL = (2, 2, 3)
ROW_TYPES = ('wait', 'play', 'ability')
DRIFT_HEADS = ('gate', 'slot', 'cell', 'ability')
_SHA256_RE = re.compile('[0-9a-f]{64}')
KL_REFERENCE_CHOICES = ('champion', 'il')
H1_READING_CHOICES = ('crn_then_seatswap', 'crn_only')
OPPONENT_DESIGN_CHOICES = ('selfplay_il30', 'il_only')
SHAPING_CHOICES = ('none', 'short_head')
OPP_SCORE_KEYS = ('opp_score_alarm', 'opp_score_kind', 'opp_score_window', 'opp_score_min_games')
GATE_FLOWS = ('crn', 'h2h')
TRAIN_SCOPE_CHOICES = ('full', 'freeze_step_encoder')
BACKBONE_DTYPES = ('bf16', 'fp32', 'fp16')
ENV_PATHS = ('engine',)
GREEDY = 0.0
T_MIN = 0.001
YAML_SUBSET = 'model_core.train.il_v7.load_yaml (no PyYAML on the runtime) understands only:\n  * nested mappings by indentation; a key with nothing after \':\' opens a mapping, so null must be\n    written as \'null\' (never an empty value); a key appears once per mapping (load_config refuses repeats);\n  * scalars: null / true / false / int / float / quoted or bare strings; floats keep a dot and a\n    signed exponent (2.0e-5, not 2e-5) so that PyYAML, if present, reads the same number;\n  * bare NULL / Null / None / TRUE / FALSE / yes / no / on / off are refused by load_config (YAML 1.1 and\n    the subset read them differently): write the population "NULL" quoted;\n  * flow lists of scalars \'[a, b]\' split on \',\' (no nested lists, no commas inside items);\n  * whole-line comments and inline comments after \' #\' (so no \' #\' inside values).\n  No block lists (\'- x\'), no flow mappings except \'{}\', no anchors, no multi-line strings.'
_AMBIGUOUS_SCALARS = frozenset('NULL Null None TRUE FALSE yes Yes YES no No NO on On ON off Off OFF'.split())

class ConfigError(ValueError):
    pass

def model_population_input(model_config: Mapping[str, Any]) -> bool:
    v = model_config.get('population_input', True)
    if not isinstance(v, bool):
        raise ConfigError(f'model_config population_input must be true or false, got {v!r}')
    return v

def sampling_mode(t: float) -> Tuple[bool, Optional[float]]:
    if isinstance(t, bool) or not isinstance(t, (int, float)) or (not math.isfinite(float(t))):
        raise ConfigError(f'temperature must be a finite number, got {t!r}')
    t = float(t)
    if t == GREEDY:
        return (True, None)
    if not T_MIN <= t <= 1.0:
        raise ConfigError(f'temperature must be 0.0 (greedy) or in [{T_MIN}, 1], got {t!r}')
    return (False, t)

def j_pmf_from_battles(j_by_battle: Mapping[str, Mapping[Any, int]]) -> Dict[int, float]:
    if not j_by_battle:
        raise ConfigError('j_by_battle: no battles')
    acc: Dict[int, float] = {}
    for b in sorted(j_by_battle):
        h = {int(k): int(v) for k, v in j_by_battle[b].items()}
        n = sum(h.values())
        if n <= 0 or any((v < 0 for v in h.values())):
            raise ConfigError(f'j_by_battle[{b!r}]: counts must be >= 0 with a positive total, got {h}')
        for j in sorted(h):
            acc[j] = acc.get(j, 0.0) + h[j] / n
    return {j: acc[j] / len(j_by_battle) for j in sorted(acc) if acc[j] > 0.0}
G12A_J_PMF: Dict[int, float] = j_pmf_from_battles(G12A_J_BY_BATTLE)

def apply_stamp_rule(tick: int, blocked_mod10: Sequence[int]=G12A_STAMP_BLOCKED_MOD10, push_to_mod10: int=G12A_STAMP_PUSH_TO_MOD10) -> int:
    if isinstance(tick, bool) or not isinstance(tick, int):
        raise ConfigError(f'stamp tick must be an int, got {tick!r}')
    if tick % 10 not in tuple(blocked_mod10):
        return tick
    return tick + ((push_to_mod10 - tick) % 10 or 10)

def batched_first_seen(stamp: int, j: int, period: int=ARRIVAL_PERIOD) -> int:
    if any((isinstance(x, bool) or not isinstance(x, int) for x in (stamp, j, period))) or period < 1:
        raise ConfigError(f'batched_first_seen: ints with period >= 1 required, got {(stamp, j, period)!r}')
    return period * (stamp // period + 1) + j

def own_first_seen(stamp: int, j: int, period: int=ARRIVAL_PERIOD) -> int:
    return batched_first_seen(stamp, j, period)

def model_tables_digest(tables: Optional[Mapping[str, str]]) -> Optional[str]:
    if tables is None:
        return None
    tab = {str(k): v for k, v in dict(tables).items() if str(k) not in ENV_TABLE_KEYS}
    return hashlib.sha256(json.dumps(tab, sort_keys=True).encode()).hexdigest()

def env_tables(tables: Optional[Mapping[str, str]]) -> Optional[Dict[str, str]]:
    if tables is None:
        return None
    return {str(k): v for k, v in sorted(dict(tables).items()) if str(k) in ENV_TABLE_KEYS}

@dataclass(frozen=True)
class UserConfig:
    deck: Optional[List[str]] = None
    tower_troop: Optional[int] = PRINCESS_TOWER_GID
    kl_reference_after_promotion: str = 'champion'
    h1_reading: str = 'crn_then_seatswap'
    bc_enabled: bool = False
    opponent_design: str = 'selfplay_il30'
    d6_subset_alarm_only: bool = True

@dataclass(frozen=True)
class RolloutLandingDelayConfig:
    play_pmf: Optional[Dict[int, float]] = field(default_factory=lambda: dict(G12A_PLAY_BASE_PMF))
    ability_pmf: Optional[Dict[int, float]] = field(default_factory=lambda: dict(ABILITY_PMF))
    uniform_mix: float = G12A_UNIFORM_MIX
    uniform_max: int = G12A_UNIFORM_MAX
    uniform_kinds: List[str] = field(default_factory=lambda: ['play'])

@dataclass(frozen=True)
class StampRuleConfig:
    enabled: bool = True
    blocked_mod10: List[int] = field(default_factory=lambda: list(G12A_STAMP_BLOCKED_MOD10))
    push_to_mod10: int = G12A_STAMP_PUSH_TO_MOD10

@dataclass(frozen=True)
class ArrivalConfig:
    model: str = 'batched'
    period: int = ARRIVAL_PERIOD
    j_pmf: Dict[int, float] = field(default_factory=lambda: dict(G12A_J_PMF))
    source: str = G12A_SUMMARY
    source_sha256: Optional[str] = G12A_SUMMARY_SHA256

@dataclass(frozen=True)
class ServerConfig:
    lean: bool = False
    flush_rows: Optional[int] = None
    max_wait_ms: Optional[float] = None
    opponent_flush_rows: Optional[int] = None
    opponent_max_wait_ms: Optional[float] = None

@dataclass(frozen=True)
class RemoteActorsConfig:
    enabled: bool = False
    root: Optional[str] = None
    lease_s: int = 1800
    max_actors: int = 3
    tail_speed_margin: Optional[float] = None

@dataclass(frozen=True)
class RolloutConfig:
    games_per_update: int = 1024
    replicas_per_group: int = 1
    temperature: float = 1.0
    gate_temperature: float = 1.0
    hazard_dt: Optional[str] = None
    max_env_slots: int = 16
    games_per_worker: int = 1
    env_path: str = 'engine'
    emu_spot_check_games: int = 20
    landing_delay: RolloutLandingDelayConfig = field(default_factory=RolloutLandingDelayConfig)
    min_tap_tick: Optional[int] = G12A_MIN_TAP_TICK
    skip_forced_uncommitted: bool = False
    remote: RemoteActorsConfig = field(default_factory=RemoteActorsConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    stamp_rule: StampRuleConfig = field(default_factory=StampRuleConfig)
    arrival: ArrivalConfig = field(default_factory=ArrivalConfig)
    client_mask: bool = True
    client_rules_seats: List[str] = field(default_factory=lambda: list(CLIENT_SEAT_ROLES))

@dataclass(frozen=True)
class PolicyConfig:
    clip_eps: float = 0.2
    dual_clip: float = 3.0
    lr: float = 2e-05
    lr_schedule: str = 'constant'
    betas: Tuple[float, float] = (0.9, 0.999)
    adam_eps: float = 1e-05
    weight_decay: float = 0.0
    grad_clip: float = 0.5
    grad_clip_raised: float = 1.0
    grad_clip_raise_after_updates: int = 5
    grad_clip_raise_clipped_frac: float = 0.9
    minibatch_seat_games: int = 64
    epochs: int = 2
    dropout: float = 0.0
    train_scope: str = 'full'
    aux_heads: bool = False
    advantage_norm: str = 'per_update'
    is_ratio_cap_lag1: float = 2.0
    gae_trace_cap_lag1: float = 1.0
    rollout_lag: int = 0
    backbone_dtype: str = 'fp32'
    micro_rows: int = 1024
    max_micro_tokens: int = 196608

@dataclass(frozen=True)
class LearnerCompileConfig:
    compile_mode: str = ''
    compile_dynamic: bool = False

@dataclass(frozen=True)
class KLConfig:
    beta: float = 0.01
    beta_min: float = 0.003
    beta_max: float = 0.05
    normalisation: str = 'surrogate_denominator'

@dataclass(frozen=True)
class EarlyStopConfig:
    joint_k3: float = 0.015
    play_k3: float = 0.08
    gate_kl: float = 0.002
    lr_halve_if_stopped_frac: float = 0.5
    lr_halve_window: int = 10

@dataclass(frozen=True)
class EntropyConfig:
    coef: Dict[str, float] = field(default_factory=lambda: {'gate': 0.0, 'slot': 0.0, 'cells': 0.0, 'ability': 0.0})
    cell_bonus: float = 0.001
    cell_trigger_frac_of_il: float = 0.5

@dataclass(frozen=True)
class GAEConfig:
    gamma: float = 1.0
    lambda_tick: float = 0.998
    lambda_tick_f1: float = 0.999

@dataclass(frozen=True)
class CriticWarmupConfig:
    games_per_batch: int = 512
    max_updates: int = 25
    fixed_set_games: int = 2000
    stop_trend_updates: int = 5
    early_stop_min_updates: Optional[int] = None
    overlap: bool = False
    plateau_gain: Optional[float] = None
    plateau_window: int = 3
    pass_ev_overall: float = 0.15
    pass_ev_last_third: float = 0.3

@dataclass(frozen=True)
class CriticConfig:
    loss: str = 'mse'
    lr: float = 0.0001
    betas: Tuple[float, float] = (0.9, 0.999)
    adam_eps: float = 1e-05
    grad_clip: float = 1.0
    epochs: int = 4
    value_priv: bool = False
    warmup: CriticWarmupConfig = field(default_factory=CriticWarmupConfig)

@dataclass(frozen=True)
class RewardConfig:
    win: float = 1.0
    loss: float = -1.0
    draw: float = 0.0
    shaping: str = 'none'
    short_head_coef: float = 0.1
    short_head_gamma: float = 0.999
    short_head_decision_ticks: int = 5

@dataclass(frozen=True)
class BCConfig:
    weight: float = 0.0
    start_weight: float = 0.05
    min_rows_per_update: int = 20000

@dataclass(frozen=True)
class WeightsConfig:
    seat_ours: float = 1.0
    seat_theta_opp: float = 0.5
    seat_mirror: float = 1.0
    ht_action: float = 1.0
    ht_wait: Dict[str, float] = field(default_factory=lambda: dict(SMP.WEIGHT))
    forced: float = 0.0

@dataclass(frozen=True)
class OpponentsConfig:
    pilot_updates: int = 20
    pilot: Dict[str, float] = field(default_factory=lambda: {'self_seat': 0.5, 'mirror': 0.05, 'il_v4_t1': 0.27, 'il_v4_tstar': 0.18, 'il_v3_t1': 0.0, 'snapshot': 0.0})
    main: Dict[str, float] = field(default_factory=lambda: {'self_seat': 0.35, 'mirror': 0.05, 'il_v4_t1': 0.18, 'il_v4_tstar': 0.12, 'il_v3_t1': 0.0, 'snapshot': 0.3})
    il_floor: float = 0.3
    general_share: float = 0.0
    general_opponents: str = 'self'
    snapshot_every: int = 10
    snapshot_pool_recent: int = 3
    snapshot_anchors: List[str] = field(default_factory=list)
    matchup_share: float = 0.0
    matchup_deck: List[str] = field(default_factory=list)
    matchup_models: List[str] = field(default_factory=list)
    matchup_weights: List[float] = field(default_factory=list)
    matchup_il_share: float = 0.0
    matchup2_share: float = 0.0
    matchup2_deck: List[str] = field(default_factory=list)
    matchup2_models: List[str] = field(default_factory=list)
    matchup2_weights: List[float] = field(default_factory=list)
    matchup2_il_share: float = 0.0
    temperature: Dict[str, Optional[float]] = field(default_factory=lambda: {'il_v4_t1': 1.0, 'il_v4_tstar': None, 'il_v3_t1': 1.0, 'snapshot': 0.0, 'il_v2_heldout': 1.0})
    checkpoint: Dict[str, Optional[str]] = field(default_factory=lambda: {'il_v4': None, 'il_v3': None, 'il_v2_heldout': None})
    checkpoint_sha256: Dict[str, Optional[str]] = field(default_factory=lambda: {'il_v4': None, 'il_v3': None, 'il_v2_heldout': None})
    gate_bias: Dict[str, Dict[str, List[float]]] = field(default_factory=lambda: {m: {'base': [0.0, 0.0, 0.0], 'threat': [0.0, 0.0, 0.0]} for m in GATE_BIAS_MODELS})
    hazard_dt: Dict[str, Optional[str]] = field(default_factory=lambda: {m: None for m in OLD_TREE_MODELS})
    code_tree: Dict[str, Optional[str]] = field(default_factory=lambda: {m: None for m in OLD_TREE_MODELS})

@dataclass(frozen=True)
class LandingDelayConfig:
    play: Tuple[int, int] = (2, 6)
    ability: Tuple[int, int] = (1, 4)

@dataclass(frozen=True)
class DeltaLagConfig:
    default_ticks: int = 0
    overrides: Dict[str, int] = field(default_factory=dict)

@dataclass(frozen=True)
class Sim2RealConfig:
    enabled: bool = True
    landing_delay: LandingDelayConfig = field(default_factory=LandingDelayConfig)
    delta_lag: DeltaLagConfig = field(default_factory=DeltaLagConfig)
    delta_arr_table: str = 'data/opp_cmd_arrival_v7.json'
    threat_from_filtered_state: bool = True

@dataclass(frozen=True)
class LevelsConfig:
    mix: Dict[int, float] = field(default_factory=lambda: {16: 0.87, 11: 0.13})
    population: Dict[int, Optional[str]] = field(default_factory=lambda: {16: 'ranked', 11: None})

@dataclass(frozen=True)
class ScreenGateConfig:
    at_update_in_cycle: int = 10
    games: int = 512

@dataclass(frozen=True)
class G1Config:
    every_updates: int = 20
    games_per_side: int = 1024
    alpha_one_sided: float = 0.05
    heldout_min_delta_pp: float = -1.0

@dataclass(frozen=True)
class G1cConfig:
    pairs: int = 1024

@dataclass(frozen=True)
class G2Config:
    pairs: int = 500
    record_only: bool = True

@dataclass(frozen=True)
class ReleaseGateConfig:
    pairs: int = 1000
    mirror_games: int = 400
    transitivity_pairs: int = 200
    live_games_min: int = 20

@dataclass(frozen=True)
class GatesConfig:
    screen: ScreenGateConfig = field(default_factory=ScreenGateConfig)
    g1: G1Config = field(default_factory=G1Config)
    g1c: G1cConfig = field(default_factory=G1cConfig)
    g2: G2Config = field(default_factory=G2Config)
    release: ReleaseGateConfig = field(default_factory=ReleaseGateConfig)
    crn_panel: Dict[str, float] = field(default_factory=lambda: {'il_v2_heldout': 0.5, 'il_v4_tstar': 0.25, 'il_v4_t1': 0.25})
    min_completion: float = 0.98
    bootstrap_resamples: int = 10000
    aa_null_pairs: int = 1024
    il_temperature_sweep: List[float] = field(default_factory=lambda: [1.0, 0.5, 0.25, 0.0])
    deploy_temperature_sweep: List[float] = field(default_factory=lambda: [1.0, 0.5, 0.25, 0.1, 0.0])
    sweep_games: int = 1024
    sprt: bool = False
    sprt_h1_pp: float = 4.0
    sprt_stop_alpha: Optional[float] = None
    flow: str = 'crn'
    h2h_stop_alpha: Optional[float] = None
    h2h_h1_pp: float = 5.0
    h2h_guard_pairs: int = 256
    h2h_guard_alpha: float = 0.05
    games_per_worker: Optional[int] = None
    workers: Optional[int] = None
    canaries: List[str] = field(default_factory=lambda: list(CANARY_KINDS))
    canary_games: int = 64
    canary_alarm_lb: float = 0.25
    panel_level: Optional[int] = 16
    g2_anchor: str = ''
    g2_every_g1: int = 0
    matchup_games: int = 0
    matchup_anchor: str = ''
    matchup2_games: int = 0
    matchup2_anchor: str = ''
    panel_source: str = 'deck'
    g2_mode: str = 'pooled_since_restart'
    pilot_min_delta_pp: float = -4.0
    pilot_joint_kl_median_max: float = 0.015
    p6_entry_g2_min_score: float = 0.55
    restart_swap_min_score: float = 0.55
    rollback_delta_pp: float = -3.0
    rollback_consecutive: int = 2
    rollback_lr_mult: float = 0.5
    rollback_beta_double_window: int = 20
    rollback_beta_mult: float = 2.0
    stall_g1_without_promotion: int = 3
    stall_step_min_updates: int = 20
    stall_games_per_update: int = 2048
    stall_stop_g1: int = 6
    release_after_g1_without_new: int = 3

@dataclass(frozen=True)
class ParityMonitorConfig:
    max_abs_dlogp_fp32: float = 0.0001
    dlogp_tol_bf16: Dict[str, Optional[float]] = field(default_factory=lambda: {'wait': None, 'play': None, 'ability': None})
    dlogp_tol_fp16: Dict[str, Optional[float]] = field(default_factory=lambda: {'wait': None, 'play': None, 'ability': None})
    ratio_tol: float = 0.0001
    kl_theta0_ref_max: float = 1e-06
    replay_games: int = 5
    games: int = 20

@dataclass(frozen=True)
class MonitorConfig:
    parity: ParityMonitorConfig = field(default_factory=ParityMonitorConfig)
    clip_frac_max: float = 0.3
    clip_frac_consecutive: int = 3
    temp_lr_mult: float = 0.5
    temp_lr_floor: float = 0.25
    kl_stall_window: int = 10
    kl_stall_band: float = 0.1
    kl_stall_g1_without_promotion: int = 2
    kl_stall_beta_mult: float = 0.5
    lr_stall_mult: float = 1.5
    kl_step_skip_growth: float = 1.25
    kl_step_skip_g1_move_pp: float = 2.0
    kl_grad_ratio_min: float = 1e-12
    tiny_log_ratio: float = -13.8
    tiny_ratio_share_max: Optional[float] = None
    gate_trend_window: int = 5
    gate_trend_act_rel_max: Optional[float] = None
    gate_trend_adv_gap_max: Optional[float] = None
    entropy_max_frac_of_ref: Optional[float] = None
    flip_rate_max: Optional[float] = None
    probe_rows: int = 1024
    plays_per_min_band: Tuple[float, float] = (0.75, 1.5)
    entropy_min_frac_of_il: float = 0.5
    card_rate_band: Tuple[float, float] = (0.5, 2.0)
    core_cards: List[str] = field(default_factory=lambda: ['giant-skeleton'])
    core_card_min_frac_of_il: float = 0.33
    core_card_consecutive: int = 3
    core_rollbacks_before_stop: int = 1
    pilot_core_card_min_frac: float = 0.5
    illegal_cell_code: int = 19
    legal_refused_max_ratio_vs_il: float = 2.0
    forced_frac_alarm_abs: float = 0.1
    mask_recheck_every: int = 5
    drop_rate_warn: float = 0.005
    drop_rate_stop: float = 0.02
    opp_nonwait_min_frac: float = 0.5
    value_ev_overall_min: float = 0.15
    value_ev_last_third_min: float = 0.3
    value_ev_consecutive: int = 3
    value_ev_drop_from_warmup: float = 0.1
    drift_every: int = 5
    throughput_min_frac: float = 0.7
    min_free_mem_gb: float = 2.0
    swap_growth_gb: float = 0.5
    swap_window_s: float = 1800.0
    swap_cooldown_s: float = 0.0
    swap_mem_guard_gb: Optional[float] = None
    code19_stop_per_update: int = 1
    code19_stop_consecutive: int = 1
    opp_score_alarm: Optional[float] = None
    opp_score_kind: str = 'il_v4_tstar'
    opp_score_window: int = 5
    opp_score_min_games: int = 200
    host_memory_events: bool = False
    swap_slot_reduction: int = 2
    nan_skip_consecutive_stop: int = 3

@dataclass(frozen=True)
class DriftConfig:
    subset_games: int = 2000
    exclude_friendly: bool = True
    nll_increase_max: Dict[str, float] = field(default_factory=lambda: {'gate': 0.05, 'slot': 0.1, 'cell': 0.15, 'ability': 0.1})
    gate_auc_drop_max: float = 0.02
    calibration_ratio_band: Tuple[float, float] = (0.75, 1.5)

@dataclass(frozen=True)
class CasesConfig:
    exclude_population: List[str] = field(default_factory=lambda: ['friendly'])

@dataclass(frozen=True)
class ChainConfig:
    block_timeout_s: int = 21600
    kill_after_s: int = 900

@dataclass(frozen=True)
class StorageConfig:
    rows: str = 'committed_tokens'
    keep_updates: int = 2

@dataclass(frozen=True)
class PPOConfig:
    name: str = 'ppo_v7_main'
    user: UserConfig = field(default_factory=UserConfig)
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    learner: LearnerCompileConfig = field(default_factory=LearnerCompileConfig)
    kl: KLConfig = field(default_factory=KLConfig)
    early_stop: EarlyStopConfig = field(default_factory=EarlyStopConfig)
    entropy: EntropyConfig = field(default_factory=EntropyConfig)
    gae: GAEConfig = field(default_factory=GAEConfig)
    critic: CriticConfig = field(default_factory=CriticConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    bc: BCConfig = field(default_factory=BCConfig)
    weights: WeightsConfig = field(default_factory=WeightsConfig)
    opponents: OpponentsConfig = field(default_factory=OpponentsConfig)
    sim2real: Sim2RealConfig = field(default_factory=Sim2RealConfig)
    levels: LevelsConfig = field(default_factory=LevelsConfig)
    gates: GatesConfig = field(default_factory=GatesConfig)
    monitor: MonitorConfig = field(default_factory=MonitorConfig)
    drift: DriftConfig = field(default_factory=DriftConfig)
    chain: ChainConfig = field(default_factory=ChainConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    cases: CasesConfig = field(default_factory=CasesConfig)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _validate(self)

    def missing(self, stage: str='rollout', *, population_input: Union[bool, Mapping[str, bool]]=True) -> List[str]:
        if stage not in READINESS_STAGES:
            raise ConfigError(f'stage must be one of {READINESS_STAGES}, not {stage!r}')
        u, o = (self.user, self.opponents)
        out: List[str] = []
        if u.deck is None:
            out.append('user.deck: the 8 card keys incl. evolution / hero slots')
        if u.tower_troop is None:
            out.append("user.tower_troop: our account's tower troop, native gid for input.json 'sc'")
        if self.rollout.hazard_dt is None:
            out.append("rollout.hazard_dt: the base IL model's (v5 raw) hazard_dt mode, block | interval")
        if self.rollout.remote.enabled and self.rollout.remote.root is None:
            out.append('rollout.remote.root: the shared exchange directory of the remote actors (track B)')
        if o.checkpoint['il_v4'] is None:
            out.append('opponents.checkpoint.il_v4: the BASE IL checkpoint, v5 raw (policy init, reference, opponent)')
        out += self._sha_missing('il_v4')
        used = {k for ph in PHASES for k, v in self.effective_mix(ph).items() if v > 0}
        if 'il_v3_t1' in used:
            if o.checkpoint['il_v3'] is None:
                out.append('opponents.checkpoint.il_v3: old-IL slot opponent')
            out += self._sha_missing('il_v3')
            out += self._old_tree_missing('il_v3')
        if o.temperature['il_v4_tstar'] is None and ('il_v4_tstar' in used or stage == 'policy'):
            out.append('opponents.temperature.il_v4_tstar: T*_IL from the M6 sweep, also T_gate')
        if o.temperature['snapshot'] is None and 'snapshot' in used:
            out.append('opponents.temperature.snapshot: current estimate of T_dep for PPO snapshots')
        reads_pop = self._population_read(stage, used, population_input)
        for lvl in LEVELS:
            if reads_pop and self.levels.mix[lvl] > 0 and (self.levels.population[lvl] is None):
                out.append(f'levels.population.{lvl}: NULL / tournament / challenge_eventdeck from M12')
        if stage == 'policy':
            if o.checkpoint['il_v2_heldout'] is None:
                out.append('opponents.checkpoint.il_v2_heldout: HELD-OUT IL gate opponent, v4 raw')
            out += self._sha_missing('il_v2_heldout')
            out += self._old_tree_missing('il_v2_heldout')
            if self.policy.backbone_dtype == 'bf16':
                for rt in ROW_TYPES:
                    if self.monitor.parity.dlogp_tol_bf16[rt] is None:
                        out.append(f'monitor.parity.dlogp_tol_bf16.{rt}: bf16 update-0 tolerance from M4, or policy.backbone_dtype=fp32')
            if self.policy.backbone_dtype == 'fp16':
                for rt in ROW_TYPES:
                    if self.monitor.parity.dlogp_tol_fp16[rt] is None:
                        out.append(f'monitor.parity.dlogp_tol_fp16.{rt}: measured fp16 update-0 tolerance (PPO3), or policy.backbone_dtype=fp32')
        return out

    def _population_read(self, stage: str, used: Any, population_input: Union[bool, Mapping[str, bool]]) -> bool:
        pi = {'il_v4': population_input} if isinstance(population_input, bool) else dict(population_input)
        bad = sorted((k for k, v in pi.items() if k not in self.opponents.checkpoint or not isinstance(v, bool)))
        if bad:
            raise ConfigError(f'population_input: keys must be {sorted(self.opponents.checkpoint)} with bool values, got {bad}')
        models = ['il_v4'] + (['il_v3'] if 'il_v3_t1' in used else [])
        models += ['il_v2_heldout'] if stage == 'policy' else []
        return any((pi.get(m, True) for m in models))

    def _sha_missing(self, model: str) -> List[str]:
        if self.opponents.checkpoint_sha256[model] is None:
            return [f'opponents.checkpoint_sha256.{model}: sha256 of the pinned {model} checkpoint file (critic-p1b minor 16; learner.verify_pin)']
        return []

    def _old_tree_missing(self, model: str) -> List[str]:
        o, out = (self.opponents, [])
        if o.hazard_dt[model] is None:
            out.append(f'opponents.hazard_dt.{model}: the hazard_dt mode {model} was trained with, block | interval')
        if o.code_tree[model] is None:
            out.append(f"opponents.code_tree.{model}: the code tree {model} runs on (v3 changed the tokenizer's legality rules, plan,)")
        return out

    def require_ready(self, stage: str='rollout', *, population_input: Union[bool, Mapping[str, bool]]=True) -> None:
        miss = self.missing(stage, population_input=population_input)
        if miss:
            raise ConfigError(f'config not ready for {stage}:\n  ' + '\n  '.join(miss))

    def effective_mix(self, phase: str) -> Dict[str, float]:
        if phase not in PHASES:
            raise ConfigError(f'phase must be one of {PHASES}, not {phase!r}')
        mix = dict(getattr(self.opponents, phase))
        if self.user.opponent_design == 'il_only':
            tot = sum((mix[k] for k in IL_KINDS))
            mix = {k: mix[k] / tot if k in IL_KINDS else 0.0 for k in OPPONENT_KINDS}
        return mix

    def general_mix(self, phase: str) -> Dict[str, float]:
        if self.opponents.general_opponents == 'self':
            return {k: 1.0 if k == 'self_seat' else 0.0 for k in OPPONENT_KINDS}
        mix = self.effective_mix(phase)
        mix['self_seat'] = mix['self_seat'] + mix['mirror']
        mix['mirror'] = 0.0
        return mix

    def phase_for_update(self, update: int) -> str:
        if update < 1:
            raise ConfigError(f'updates are numbered from 1, not {update}')
        return 'pilot' if update <= self.opponents.pilot_updates else 'main'

    def trained_seats_per_game(self, phase: str) -> float:
        mix = self.effective_mix(phase)
        return 1.0 + mix['self_seat'] + mix['mirror']

    def king_level(self, level: int) -> int:
        if isinstance(level, bool) or level not in LEVELS:
            raise ConfigError(f'level must be one of {LEVELS}, not {level!r}')
        if self.levels.mix[level] <= 0:
            raise ConfigError(f'level {level} has no share in levels.mix')
        return int(level)

    def landing_delay_pmf(self, kind: str) -> Dict[int, float]:
        if kind not in LANDING_KINDS:
            raise ConfigError(f'landing delay kind must be one of {LANDING_KINDS}, not {kind!r}')
        ld = self.rollout.landing_delay
        pmf = getattr(ld, f'{kind}_pmf')
        if pmf is None:
            lo, hi = getattr(self.sim2real.landing_delay, kind)
            pmf = {g: 1.0 for g in range(int(lo), int(hi) + 1)}
        tot = float(sum(pmf.values()))
        mix = float(ld.uniform_mix) if kind in ld.uniform_kinds else 0.0
        out: Dict[int, float] = {}
        for g, w in pmf.items():
            out[int(g)] = out.get(int(g), 0.0) + (1.0 - mix) * float(w) / tot
        if mix > 0.0:
            for g in range(int(ld.uniform_max) + 1):
                out[g] = out.get(g, 0.0) + mix / (int(ld.uniform_max) + 1)
        return {g: p for g, p in sorted(out.items()) if p > 0.0}

    def stamp_tick(self, tick: int) -> int:
        sr = self.rollout.stamp_rule
        if not sr.enabled:
            if isinstance(tick, bool) or not isinstance(tick, int):
                raise ConfigError(f'stamp tick must be an int, got {tick!r}')
            return tick
        return apply_stamp_rule(tick, tuple(sr.blocked_mod10), int(sr.push_to_mod10))

    def stamped_delay_pmf(self, kind: str, decision_tick: int) -> Dict[int, float]:
        if isinstance(decision_tick, bool) or not isinstance(decision_tick, int) or decision_tick < 0:
            raise ConfigError(f'decision_tick must be an int >= 0, got {decision_tick!r}')
        out: Dict[int, float] = {}
        for g, p in self.landing_delay_pmf(kind).items():
            e = self.stamp_tick(decision_tick + g) - decision_tick
            out[e] = out.get(e, 0.0) + p
        return dict(sorted(out.items()))

    def max_stamped_delay(self, kind: str) -> int:
        return max((max(self.stamped_delay_pmf(kind, 10 + ph)) for ph in range(10)))

    def max_stamp_push(self) -> int:
        sr = self.rollout.stamp_rule
        if not sr.enabled or not sr.blocked_mod10:
            return 0
        return max(((int(sr.push_to_mod10) - int(r)) % 10 or 10 for r in sr.blocked_mod10))

    def arrival_j_pmf(self) -> Dict[int, float]:
        ar = self.rollout.arrival
        tot = float(sum(ar.j_pmf.values()))
        return {int(j): float(w) / tot for j, w in sorted(ar.j_pmf.items()) if w > 0.0}

    def arrival_delay_pmf(self, stamp_tick: int) -> Dict[int, float]:
        ar = self.rollout.arrival
        if ar.model != 'batched':
            raise ConfigError(f"rollout.arrival.model {ar.model!r}: the arrival is the table's per-command draw")
        if isinstance(stamp_tick, bool) or not isinstance(stamp_tick, int) or stamp_tick < 0:
            raise ConfigError(f'stamp_tick must be an int >= 0, got {stamp_tick!r}')
        out: Dict[int, float] = {}
        for j, p in self.arrival_j_pmf().items():
            d = batched_first_seen(stamp_tick, j, int(ar.period)) - stamp_tick
            out[d] = out.get(d, 0.0) + p
        return dict(sorted(out.items()))

    def own_sighting_model(self) -> str:
        return OWN_SIGHTING_MODEL_OF_ARRIVAL[self.rollout.arrival.model]

    def own_sighting_stamp_phases(self) -> Tuple[int, ...]:
        sr = self.rollout.stamp_rule
        blocked = set((int(x) for x in sr.blocked_mod10)) if sr.enabled else set()
        return tuple((ph for ph in range(10) if ph not in blocked))

    def own_sighting_delay_pmf(self, stamp_tick: int) -> Dict[int, float]:
        if self.own_sighting_model() == OWN_SIGHTING_R0_RANGE:
            if isinstance(stamp_tick, bool) or not isinstance(stamp_tick, int) or stamp_tick < 0:
                raise ConfigError(f'stamp_tick must be an int >= 0, got {stamp_tick!r}')
            lo, hi = OWN_SIGHTING_R0
            return {d: 1.0 / (hi - lo + 1) for d in range(lo, hi + 1)}
        return self.arrival_delay_pmf(stamp_tick)

    def own_sighting_delay_range(self) -> Tuple[int, int]:
        if self.own_sighting_model() == OWN_SIGHTING_R0_RANGE:
            return tuple(OWN_SIGHTING_R0)
        period = int(self.rollout.arrival.period)
        phases = set(self.own_sighting_stamp_phases())
        js = [j for j, p in self.arrival_j_pmf().items() if p > 0.0]
        ds = [own_first_seen(st, j, period) - st for st in range(10 * period) if st % 10 in phases for j in js]
        return (min(ds), max(ds))

    def own_sighting_record(self) -> Dict[str, Any]:
        lo, hi = self.own_sighting_delay_range()
        if self.own_sighting_model() == OWN_SIGHTING_R0_RANGE:
            return {'model': OWN_SIGHTING_R0_RANGE, 'rule': 'first_seen = stamp + U{lo..hi}, drawn per command', 'range': [int(OWN_SIGHTING_R0[0]), int(OWN_SIGHTING_R0[1])], 'delay_range': [lo, hi], 'pending_visible_from': 'decision'}
        return {'model': OWN_SIGHTING_BATCHED, 'rule': 'first_seen = period * (stamp // period + 1) + j', 'j': 'rollout.arrival j of the observing seat (one draw per game, shared with opponent arrivals)', 'period': int(self.rollout.arrival.period), 'stamp_phases': list(self.own_sighting_stamp_phases()), 'delay_range': [lo, hi], 'pending_visible_from': 'decision'}

    def env_record(self, tables: Optional[Mapping[str, str]]=None) -> Dict[str, Any]:
        r, s2 = (self.rollout, self.sim2real)
        d = self.to_dict()
        return {'schema': ENV_SCHEMA, 'env_path': r.env_path, 'sim2real_enabled': bool(s2.enabled), 'landing_delay': d['rollout']['landing_delay'], 'legacy_landing_delay': d['sim2real']['landing_delay'], 'landing_delay_pmf': {k: {str(g): p for g, p in self.landing_delay_pmf(k).items()} for k in LANDING_KINDS}, 'stamp_rule': d['rollout']['stamp_rule'], 'arrival': d['rollout']['arrival'], 'arrival_j_pmf': {str(j): p for j, p in self.arrival_j_pmf().items()}, 'delta_arr_table': s2.delta_arr_table, 'own_sighting': self.own_sighting_record(), 'delta_lag': d['sim2real']['delta_lag'], 'min_tap_tick': r.min_tap_tick, 'client_mask': bool(r.client_mask), 'client_rules_seats': list(r.client_rules_seats), 'threat_from_filtered_state': bool(s2.threat_from_filtered_state), 'tables': env_tables(tables)}

    def env_digest(self, tables: Optional[Mapping[str, str]]=None) -> str:
        self.validate()
        blob = json.dumps(self.env_record(tables), sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False)
        return hashlib.sha256(blob.encode('ascii')).hexdigest()

    def opponent_settings(self) -> Dict[str, Dict[str, Any]]:
        o, out = (self.opponents, {})
        for kind in FROZEN_TEMPERATURE_KINDS:
            model = MODEL_OF_KIND[kind]
            if model in OLD_TREE_MODELS:
                hz, tree = (o.hazard_dt[model], o.code_tree[model])
            else:
                hz, tree = (self.rollout.hazard_dt, RUN_CODE_TREE)
            gb = [[0.0] * N_FAMILIES, [0.0] * N_FAMILIES]
            if model in GATE_BIAS_MODELS:
                gb = [[float(x) for x in o.gate_bias[model]['base']], [float(x) for x in o.gate_bias[model]['threat']]]
            out[kind] = {'name': kind, 'checkpoint': o.checkpoint.get(model), 'temperature': o.temperature[kind], 'gate_bias': gb, 'hazard_dt': hz, 'code_tree': tree}
        return out

    def checkpoint_pins(self) -> Dict[str, Dict[str, Optional[str]]]:
        o = self.opponents
        return {m: {'path': o.checkpoint[m], 'sha256': o.checkpoint_sha256[m]} for m in CHECKPOINT_KINDS}

    def opponent_pins(self) -> Dict[str, Optional[str]]:
        out: Dict[str, Optional[str]] = {}
        for kind in FROZEN_TEMPERATURE_KINDS:
            model = MODEL_OF_KIND[kind]
            out[kind] = self.opponents.checkpoint_sha256.get(model) if model in CHECKPOINT_KINDS else None
        return out

    def chain_args(self) -> List[str]:
        return ['--timeout', str(self.chain.block_timeout_s), '--kill-after', str(self.chain.kill_after_s)]

    def actor_amp(self) -> Optional[str]:
        return 'fp16' if self.policy.backbone_dtype == 'fp16' else None
    SERVER_KEYS = ('flush_rows', 'max_wait_ms', 'opponent_flush_rows', 'opponent_max_wait_ms')

    def server_settings(self) -> Optional[Dict[str, Any]]:
        sv = self.rollout.server
        d: Dict[str, Any] = {'lean': bool(sv.lean), 'amp': self.actor_amp()}
        d.update({k: getattr(sv, k) for k in self.SERVER_KEYS})
        return d if d['lean'] or d['amp'] or any((d[k] is not None for k in self.SERVER_KEYS)) else None

    def monitor_thresholds(self) -> Dict[str, Any]:
        m, g, pm = (self.monitor, self.gates, self.monitor.parity)
        if self.policy.backbone_dtype == 'fp32':
            tol = {rt: pm.max_abs_dlogp_fp32 for rt in ROW_TYPES}
        elif self.policy.backbone_dtype == 'fp16':
            unset = [rt for rt in ROW_TYPES if pm.dlogp_tol_fp16[rt] is None]
            if unset:
                raise ConfigError(f'monitor.parity.dlogp_tol_fp16: {unset} not measured yet for the fp16 backbone')
            tol = {rt: float(pm.dlogp_tol_fp16[rt]) for rt in ROW_TYPES}
        else:
            unset = [rt for rt in ROW_TYPES if pm.dlogp_tol_bf16[rt] is None]
            if unset:
                raise ConfigError(f'monitor.parity.dlogp_tol_bf16: {unset} not measured yet (M4) for the bf16 backbone')
            tol = {rt: float(pm.dlogp_tol_bf16[rt]) for rt in ROW_TYPES}
        return {'identity_logp_tol': tol, 'identity_ratio_tol': pm.ratio_tol, 'identity_kl_tol': pm.kl_theta0_ref_max, 'early_stop_window': self.early_stop.lr_halve_window, 'early_stop_frac': self.early_stop.lr_halve_if_stopped_frac, 'clip_max': m.clip_frac_max, 'clip_window': m.clip_frac_consecutive, 'temp_lr_factor': m.temp_lr_mult, 'temp_lr_floor': m.temp_lr_floor, 'kl_flat_window': m.kl_stall_window, 'kl_flat_tol': m.kl_stall_band, 'kl_flat_g1': m.kl_stall_g1_without_promotion, 'entropy_min_ratio': m.entropy_min_frac_of_il, 'plays_ratio': tuple(m.plays_per_min_band), 'card_ratio': tuple(m.card_rate_band), 'core_ratio': m.core_card_min_frac_of_il, 'core_window': m.core_card_consecutive, 'core_rollbacks_before_stop': m.core_rollbacks_before_stop, 'masked_refusal_ratio': m.legal_refused_max_ratio_vs_il, 'mask_audit_every': m.mask_recheck_every, 'drift_every': m.drift_every, 'forced_alarm_abs': m.forced_frac_alarm_abs, 'drop_alarm': m.drop_rate_warn, 'drop_stop': m.drop_rate_stop, 'opp_nonwait_ratio': m.opp_nonwait_min_frac, 'ev_overall_min': m.value_ev_overall_min, 'ev_last_min': m.value_ev_last_third_min, 'ev_drop': m.value_ev_drop_from_warmup, 'ev_window': m.value_ev_consecutive, 'throughput_ratio': m.throughput_min_frac, 'mem_min_gb': m.min_free_mem_gb, 'swap_growth_gb': m.swap_growth_gb, 'swap_window_s': m.swap_window_s, 'swap_cooldown_s': m.swap_cooldown_s, 'swap_mem_guard_gb': m.swap_mem_guard_gb, 'code19_stop_per_update': m.code19_stop_per_update, 'code19_stop_consecutive': m.code19_stop_consecutive, 'reduce_slots_n': m.swap_slot_reduction, 'nonfinite_stop': m.nan_skip_consecutive_stop, 'rollback_delta': g.rollback_delta_pp / 100.0, 'rollback_consecutive': g.rollback_consecutive, 'rollback_lr_factor': g.rollback_lr_mult, 'double_rollback_updates': g.rollback_beta_double_window, 'double_rollback_beta': g.rollback_beta_mult, 'beta_floor': self.kl.beta_min, 'beta_cap': self.kl.beta_max, 'kl_step_beta': m.kl_stall_beta_mult, 'kl_step_lr': m.lr_stall_mult, 'kl_skip_growth': m.kl_step_skip_growth, 'kl_skip_g1_move': m.kl_step_skip_g1_move_pp / 100.0, 'kl_grad_ratio_min': m.kl_grad_ratio_min, 'tiny_share_max': m.tiny_ratio_share_max, 'trend_window': m.gate_trend_window, 'trend_act_rel_max': m.gate_trend_act_rel_max, 'trend_adv_gap_max': m.gate_trend_adv_gap_max, 'entropy_ref_max_ratio': m.entropy_max_frac_of_ref, 'flip_max': m.flip_rate_max, 'stall_start_g1': g.stall_g1_without_promotion, 'stall_min_updates': g.stall_step_min_updates, 'stall_games_per_update': g.stall_games_per_update, 'final_stop_g1': g.stall_stop_g1, 'release_after_g1': g.release_after_g1_without_new}

    def to_dict(self) -> Dict[str, Any]:
        out = _canon(json.loads(json.dumps(asdict(self))))
        if out.get('rollout', {}).get('games_per_worker') == 1:
            out['rollout'].pop('games_per_worker', None)
        if not out.get('monitor', {}).get('swap_cooldown_s'):
            out.get('monitor', {}).pop('swap_cooldown_s', None)
        if out.get('monitor', {}).get('swap_mem_guard_gb') is None:
            out.get('monitor', {}).pop('swap_mem_guard_gb', None)
        if out.get('monitor', {}).get('host_memory_events') is False:
            out.get('monitor', {}).pop('host_memory_events', None)
        for key in ('code19_stop_per_update', 'code19_stop_consecutive'):
            if out.get('monitor', {}).get(key) == 1:
                out['monitor'].pop(key, None)
        if out.get('gates', {}).get('sprt_stop_alpha') is None:
            out.get('gates', {}).pop('sprt_stop_alpha', None)
        if out.get('monitor', {}).get('opp_score_alarm') is None:
            for key in OPP_SCORE_KEYS:
                out.get('monitor', {}).pop(key, None)
        gh = out.get('gates')
        if gh is not None and gh.get('flow') == 'crn':
            for key in ('flow', 'h2h_stop_alpha', 'h2h_h1_pp', 'h2h_guard_pairs', 'h2h_guard_alpha'):
                gh.pop(key, None)
        sv = out.get('rollout', {}).get('server')
        if sv is not None and (not sv.get('lean')) and all((sv.get(k) is None for k in self.SERVER_KEYS)):
            out['rollout'].pop('server', None)
        par = out.get('monitor', {}).get('parity')
        if par is not None and all((v is None for v in (par.get('dlogp_tol_fp16') or {}).values())):
            par.pop('dlogp_tol_fp16', None)
        gt = out.get('gates')
        if gt is not None:
            for key in ('games_per_worker', 'workers'):
                if gt.get(key) is None:
                    gt.pop(key, None)
        rem = out.get('rollout', {}).get('remote')
        if rem is not None and rem.get('tail_speed_margin') is None:
            rem.pop('tail_speed_margin', None)
        ops = out.get('opponents')
        if ops is not None and (not ops.get('general_share')):
            ops.pop('general_share', None)
        if ops is not None and ops.get('general_opponents') == 'self':
            ops.pop('general_opponents', None)
        gp = out.get('gates')
        if gp is not None and gp.get('panel_source') == 'deck':
            gp.pop('panel_source', None)
        if ops is not None and (not ops.get('snapshot_anchors')):
            ops.pop('snapshot_anchors', None)
        if gp is not None and (not gp.get('g2_anchor')):
            gp.pop('g2_anchor', None)
        if gp is not None and (not gp.get('g2_every_g1')):
            gp.pop('g2_every_g1', None)
        if ops is not None:
            for key in ('matchup_share', 'matchup_deck', 'matchup_models', 'matchup_weights', 'matchup_il_share', 'matchup2_share', 'matchup2_deck', 'matchup2_models', 'matchup2_weights', 'matchup2_il_share'):
                if not ops.get(key):
                    ops.pop(key, None)
        if gp is not None:
            for key in ('matchup_games', 'matchup_anchor', 'matchup2_games', 'matchup2_anchor'):
                if not gp.get(key):
                    gp.pop(key, None)
        wu = out.get('critic', {}).get('warmup')
        if wu is not None and wu.get('early_stop_min_updates') is None:
            wu.pop('early_stop_min_updates', None)
        if wu is not None and wu.get('overlap') is False:
            wu.pop('overlap', None)
        if wu is not None and wu.get('plateau_gain') is None:
            wu.pop('plateau_gain', None)
            wu.pop('plateau_window', None)
        learner = out.get('learner')
        if learner and learner.get('compile_mode') == '':
            out.pop('learner', None)
        return out

    def digest(self) -> str:
        self.validate()
        blob = json.dumps({'schema': CONFIG_SCHEMA, 'config': self.to_dict()}, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False)
        return hashlib.sha256(blob.encode('ascii')).hexdigest()

    def describe(self) -> Dict[str, Any]:
        try:
            thresholds: Optional[Dict[str, Any]] = json.loads(json.dumps(self.monitor_thresholds()))
        except ConfigError:
            thresholds = None
        return {'schema': CONFIG_SCHEMA, 'digest': self.digest(), 'config': self.to_dict(), 'derived': {'mix': {ph: self.effective_mix(ph) for ph in PHASES}, 'il_share': {ph: sum((self.effective_mix(ph)[k] for k in IL_KINDS)) for ph in PHASES}, 'trained_seats_per_game': {ph: self.trained_seats_per_game(ph) for ph in PHASES}, 'king_level_by_level': {str(lv): lv for lv in LEVELS if self.levels.mix[lv] > 0}, 'tower_troop_key': TOWER_TROOP_GIDS.get(self.user.tower_troop) if self.user.tower_troop else None, 'lambda_per_block': self.gae.lambda_tick ** 10, 'lambda_scale_ticks': 1.0 / (1.0 - self.gae.lambda_tick) if self.gae.lambda_tick < 1 else None, 'kl_reference_before_first_promotion': 'il', 'kl_reference_after_first_promotion': self.user.kl_reference_after_promotion, 'g1c_enabled': self.user.h1_reading == 'crn_then_seatswap', 'bc_weight': self.bc.weight if self.user.bc_enabled else 0.0, 'monitor_thresholds': thresholds, 'opponent_settings': self.opponent_settings(), 'chain_args': self.chain_args(), 'landing_delay_pmf': {k: {str(g): p for g, p in self.landing_delay_pmf(k).items()} for k in LANDING_KINDS}, 'client_env_digest_without_tables': self.env_digest(), 'max_stamp_push': self.max_stamp_push(), 'model_roles': dict(MODEL_ROLES)}, 'sampling': {'KAPPA': {s: str(k) for s, k in SMP.KAPPA.items()}, 'WEIGHT': dict(SMP.WEIGHT)}, 'readiness': {st: self.missing(st) for st in READINESS_STAGES}, 'invariants': {'gate_bias_train': None, 'gate_bias_reference': None, 'gate_bias_deploy': 0.0, 'gate_temperature': 1.0, 'rollout_temperature': 1.0, 'play_blocked': 'fold_into_wait', 'kl_entropy': 'folded_families', 'ema_for_acting': False, 'deploy_weights_key': 'model_ema', 'sim2real_in_client_package': False, 'truncated_games': 'dropped_no_bootstrap', 'runtime_lr_beta': 'learner_state_not_config', 'client_mask_deploy': 'required' if self.rollout.client_mask else 'off'}}

def _canon(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj + 0.0
    if isinstance(obj, list):
        return [_canon(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _canon(v) for k, v in obj.items()}
    return obj

def _coerce_key(tp: Any, k: Any, path: str) -> Any:
    if tp is int:
        if isinstance(k, bool):
            raise ConfigError(f'{path}: key {k!r} is not an integer')
        if isinstance(k, int):
            return k
        if isinstance(k, str) and k.strip().isdigit():
            return int(k.strip())
        raise ConfigError(f'{path}: key {k!r} is not an integer')
    return str(k)

def _coerce(tp: Any, v: Any, path: str) -> Any:
    if tp is str and path == 'learner.compile_mode' and (v is None):
        return ''
    origin = get_origin(tp)
    if origin is Union:
        args = get_args(tp)
        if v is None:
            if type(None) in args:
                return None
            raise ConfigError(f'{path}: null is not allowed')
        inner = [a for a in args if a is not type(None)]
        return _coerce(inner[0], v, path)
    if v is None:
        raise ConfigError(f'{path}: null is not allowed')
    if is_dataclass(tp):
        if not isinstance(v, dict):
            raise ConfigError(f'{path}: expected a mapping, got {type(v).__name__}')
        return _build(tp, v, path)
    if tp is bool:
        if not isinstance(v, bool):
            raise ConfigError(f'{path}: expected true/false, got {v!r}')
        return v
    if tp is int:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ConfigError(f'{path}: expected an integer, got {v!r}')
        return v
    if tp is float:
        if isinstance(v, str):
            try:
                v = float(v)
            except ValueError:
                raise ConfigError(f'{path}: expected a number, got {v!r}') from None
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ConfigError(f'{path}: expected a number, got {v!r}')
        try:
            f = float(v)
        except OverflowError:
            raise ConfigError(f'{path}: number too large, got an integer of {len(str(abs(v)))} digits') from None
        if not math.isfinite(f):
            raise ConfigError(f'{path}: must be finite, got {v!r}')
        return f + 0.0
    if tp is str:
        if isinstance(v, str) and v == '' and (path == 'learner.compile_mode'):
            return v
        if not isinstance(v, str) or v == '':
            raise ConfigError(f'{path}: expected a non-empty string, got {v!r}')
        return v
    if origin in (list, List):
        if not isinstance(v, (list, tuple)):
            raise ConfigError(f'{path}: expected a list, got {v!r}')
        arg, = get_args(tp)
        return [_coerce(arg, x, f'{path}[{i}]') for i, x in enumerate(v)]
    if origin in (tuple, Tuple):
        args = get_args(tp)
        if not isinstance(v, (list, tuple)) or len(v) != len(args):
            raise ConfigError(f'{path}: expected a list of {len(args)} values, got {v!r}')
        return tuple((_coerce(a, x, f'{path}[{i}]') for i, (a, x) in enumerate(zip(args, v))))
    if origin in (dict, Dict):
        if not isinstance(v, dict):
            raise ConfigError(f'{path}: expected a mapping, got {v!r}')
        key_t, val_t = get_args(tp)
        out: Dict[Any, Any] = {}
        for k, x in v.items():
            kk = _coerce_key(key_t, k, path)
            if kk in out:
                raise ConfigError(f'{path}: key {kk!r} given twice')
            out[kk] = _coerce(val_t, x, f'{path}.{k}')
        return out
    raise ConfigError(f'{path}: unsupported type {tp!r}')

def _build(cls: Any, data: Dict[str, Any], path: str) -> Any:
    hints = get_type_hints(cls)
    names = [f.name for f in fields(cls) if f.init]
    unknown = sorted(set(map(str, data)) - set(names))
    if unknown:
        raise ConfigError(f"{path or '<root>'}: unknown key(s) {unknown}; allowed: {names}")
    kw = {k: _coerce(hints[k], data[k], f'{path}.{k}' if path else k) for k in names if k in data}
    return cls(**kw)

def from_dict(data: Dict[str, Any]) -> PPOConfig:
    if not isinstance(data, dict):
        raise ConfigError('config root must be a mapping')
    try:
        return _build(PPOConfig, data, '')
    except ConfigError:
        raise
    except (TypeError, ValueError, OverflowError) as exc:
        raise ConfigError(str(exc)) from exc

def lint_yaml_text(text: str) -> None:
    stack: List[Tuple[int, set, str]] = [(-1, set(), '')]
    for no, raw in enumerate(text.splitlines(), 1):
        line = raw.split(' #')[0].rstrip() if not raw.lstrip().startswith('#') else ''
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        key, _, rest = line.strip().partition(':')
        key = key.strip()
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        _, seen, parent = stack[-1]
        path = f'{parent}.{key}' if parent else key
        if key in seen:
            raise ConfigError(f'line {no}: key {path!r} appears twice in one mapping (the earlier one would be dropped)')
        seen.add(key)
        v = rest.strip()
        if v == '':
            stack.append((indent, set(), path))
            continue
        items = v[1:-1].split(',') if v.startswith('[') and v.endswith(']') else [v]
        for it in items:
            if it.strip() in _AMBIGUOUS_SCALARS:
                raise ConfigError(f'line {no}: {path}: bare {it.strip()!r} reads differently under PyYAML and the il_v7 subset; quote it (or write null / true / false)')

def apply_overrides(data: Dict[str, Any], overrides: Sequence[str]) -> Dict[str, Any]:
    from model_core.train.il_v7 import load_yaml
    out = json.loads(json.dumps(data))
    for item in overrides:
        key, sep, raw = item.partition('=')
        if not sep or not key.strip():
            raise ConfigError(f'override {item!r}: expected key.path=value')
        parts = key.strip().split('.')
        node = out
        for p in parts[:-1]:
            nxt = node.get(p)
            if nxt is None:
                nxt = node[p] = {}
            if not isinstance(nxt, dict):
                raise ConfigError(f'override {item!r}: {p!r} is not a mapping')
            node = nxt
        text = f"v: {(raw.strip() if raw.strip() else 'null')}"
        lint_yaml_text(text)
        node[parts[-1]] = load_yaml(text)['v']
    return out

def load_config(path: Union[str, Path], overrides: Sequence[str]=()) -> PPOConfig:
    from model_core.train.il_v7 import load_yaml
    text = Path(path).read_text(encoding='utf-8')
    lint_yaml_text(text)
    data = load_yaml(text)
    if overrides:
        data = apply_overrides(data, overrides)
    return from_dict(data)
RUNTIME_CHANGE_KEYS: Tuple[str, ...] = ('kl.beta', 'policy.lr', 'gae.lambda_tick', 'rollout.games_per_update', 'critic.epochs', 'early_stop.joint_k3', 'early_stop.play_k3', 'early_stop.gate_kl', 'early_stop.lr_halve_if_stopped_frac', 'early_stop.lr_halve_window', 'monitor.tiny_ratio_share_max', 'monitor.gate_trend_act_rel_max', 'monitor.gate_trend_adv_gap_max', 'monitor.entropy_max_frac_of_ref', 'monitor.flip_rate_max', 'gates.canary_alarm_lb')
RUNTIME_THRESHOLD_KEYS: Dict[str, str] = {'early_stop.lr_halve_if_stopped_frac': 'early_stop_frac', 'early_stop.lr_halve_window': 'early_stop_window', 'monitor.tiny_ratio_share_max': 'tiny_share_max', 'monitor.gate_trend_act_rel_max': 'trend_act_rel_max', 'monitor.gate_trend_adv_gap_max': 'trend_adv_gap_max', 'monitor.entropy_max_frac_of_ref': 'entropy_ref_max_ratio', 'monitor.flip_rate_max': 'flip_max'}
CONFIG_CHANGE_SCHEMA = 'ppo-v7-config-change.1'
LAG_SWITCH_KEY = 'policy.rollout_lag'
LAG_SWITCH_KEYS: Tuple[str, ...] = (LAG_SWITCH_KEY,)
COMPILE_SWITCH_KEYS: Tuple[str, ...] = ('learner.compile_mode', 'learner.compile_dynamic')

def _change_keys(allow_lag: bool, allow_compile: bool=False) -> Tuple[str, ...]:
    keys = RUNTIME_CHANGE_KEYS + LAG_SWITCH_KEYS if allow_lag else RUNTIME_CHANGE_KEYS
    return keys + COMPILE_SWITCH_KEYS if allow_compile else keys

def _leaves(d: Any, prefix: str='') -> Dict[str, Any]:
    if isinstance(d, dict):
        out: Dict[str, Any] = {}
        for k, v in d.items():
            out.update(_leaves(v, f'{prefix}.{k}' if prefix else str(k)))
        return out
    return {prefix: d}

def config_diff(old: PPOConfig, new: PPOConfig) -> Dict[str, Tuple[Any, Any]]:
    a, b = (_leaves(old.to_dict()), _leaves(new.to_dict()))
    return {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}

def with_changes(cfg: PPOConfig, changes: Mapping[str, Any], *, allow_lag: bool=False, allow_compile: bool=False) -> PPOConfig:
    allowed = _change_keys(allow_lag, allow_compile)
    bad = sorted((k for k in changes if k not in allowed))
    if bad:
        raise ConfigError(f'{bad} may not change mid-run (allowed: {list(allowed)})')
    d = cfg.to_dict()
    for key, v in changes.items():
        node = d
        parts = key.split('.')
        if parts[0] == 'learner' and 'learner' not in node:
            node['learner'] = {'compile_mode': '', 'compile_dynamic': False}
        if parts[0] == 'rollout' and 'games_per_worker' not in node.get('rollout', {}) and (parts[-1] == 'games_per_worker'):
            node.setdefault('rollout', {})['games_per_worker'] = 1
        for part in parts[:-1]:
            node = node[part]
        node[parts[-1]] = v
    return from_dict(d)

def config_change(old: PPOConfig, new: PPOConfig, *, update: int, reason: str, allow_lag: bool=False, allow_compile: bool=False) -> Dict[str, Any]:
    if isinstance(update, bool) or not isinstance(update, int) or update < 1:
        raise ConfigError(f'config change: update must be an int >= 1, got {update!r}')
    if not isinstance(reason, str) or not reason.strip():
        raise ConfigError('config change: a non-empty reason is required')
    diff = config_diff(old, new)
    if not diff:
        raise ConfigError('config change: the two configs are identical')
    allowed = _change_keys(allow_lag, allow_compile)
    bad = sorted((k for k in diff if k not in allowed))
    if bad:
        raise ConfigError(f'config change: {bad} may not change mid-run (allowed: {list(allowed)}); start a new run instead')
    rec = {'schema': CONFIG_CHANGE_SCHEMA, 'update': int(update), 'reason': reason.strip(), 'old_digest': old.digest(), 'new_digest': new.digest(), 'changes': {k: [o, n] for k, (o, n) in diff.items()}}
    if LAG_SWITCH_KEY in diff:
        rec['lag_switch'] = list(diff[LAG_SWITCH_KEY])
    if any((k in diff for k in COMPILE_SWITCH_KEYS)):
        rec['compile_switch'] = True
    return rec

def parse_runtime_changes(assignments: Sequence[str], *, allow_lag: bool=False) -> Dict[str, Any]:
    allowed = _change_keys(allow_lag)
    out: Dict[str, Any] = {}
    for item in assignments:
        key = item.partition('=')[0].strip()
        if key in out:
            raise ConfigError(f'runtime change {key!r} given twice')
        if key not in allowed:
            raise ConfigError(f'{key!r} may not change mid-run (allowed: {list(allowed)})')
        node: Any = apply_overrides({}, [item])
        for part in key.split('.'):
            node = node[part]
        out[key] = node
    if not out:
        raise ConfigError('runtime change: no key=value given')
    return out

def runtime_change(cfg: PPOConfig, assignments: Union[Sequence[str], Mapping[str, Any]], *, update: int, reason: str, allow_lag: bool=False) -> Tuple[PPOConfig, Dict[str, Any]]:
    changes = dict(assignments) if isinstance(assignments, Mapping) else parse_runtime_changes(list(assignments), allow_lag=allow_lag)
    new = with_changes(cfg, changes, allow_lag=allow_lag)
    return (new, config_change(cfg, new, update=update, reason=reason, allow_lag=allow_lag))

def check_config_change(record: Mapping[str, Any], old: PPOConfig, new: PPOConfig) -> None:
    if not isinstance(record, Mapping) or record.get('schema') != CONFIG_CHANGE_SCHEMA:
        raise ConfigError(f'not a {CONFIG_CHANGE_SCHEMA} record: {record!r}')
    want = config_change(old, new, update=record.get('update'), reason=record.get('reason'), allow_lag='lag_switch' in record, allow_compile='compile_switch' in record)
    got = json.loads(json.dumps(dict(record)))
    if got != json.loads(json.dumps(want)):
        diff = sorted((k for k in set(want) | set(got) if want.get(k) != got.get(k)))
        raise ConfigError(f'config change record does not match the two configs (fields {diff})')

@functools.lru_cache(maxsize=1)
def _object_names() -> frozenset:
    p = CODE_ROOT / OBJECT_VOCAB
    try:
        return frozenset(json.loads(p.read_text(encoding='utf-8'))['ids'])
    except (OSError, ValueError, KeyError) as exc:
        raise ConfigError(f'cannot read the object vocab {p} to check delta_lag override names: {exc}') from exc

def _err(path: str, msg: str) -> ConfigError:
    return ConfigError(f'{path}: {msg}')

def _in(path: str, x: float, lo: float, hi: float, lo_open: bool=False, hi_open: bool=False) -> None:
    ok_lo = x > lo if lo_open else x >= lo
    ok_hi = x < hi if hi_open else x <= hi
    if not (ok_lo and ok_hi):
        raise _err(path, f"{x!r} outside {('(' if lo_open else '[')}{lo}, {hi}{(')' if hi_open else ']')}")

def _temp(path: str, t: float) -> None:
    _in(path, t, 0.0, 1.0)
    if 0.0 < t < T_MIN:
        raise _err(path, f'{t!r} is neither 0.0 (greedy) nor >= {T_MIN} (logprob.T_MIN)')

def _choice(path: str, x: Any, choices: Sequence[Any]) -> None:
    if x not in choices:
        raise _err(path, f'{x!r} not one of {tuple(choices)}')

def _fixed(path: str, x: Any, want: Any, why: str) -> None:
    if x != want:
        raise _err(path, f'must be {want!r} ({why}), got {x!r}')

def _keys(path: str, d: Dict[Any, Any], want: Sequence[Any]) -> None:
    if set(d) != set(want):
        raise _err(path, f'keys must be exactly {sorted(want)}, got {sorted(d)}')

def _mix(path: str, d: Dict[Any, float], want: Sequence[Any]) -> None:
    _keys(path, d, want)
    for k, v in d.items():
        _in(f'{path}.{k}', v, 0.0, 1.0)
    if abs(sum(d.values()) - 1.0) > 1e-09:
        raise _err(path, f'shares must sum to 1, got {sum(d.values())!r}')

def deck_base_key(key: str) -> str:
    for suf in DECK_SLOT_SUFFIXES:
        if key.endswith(suf):
            return key[:-len(suf)]
    return key

def _check_deck_slots(deck: Sequence[str]) -> None:
    evo = sum((1 for k in deck if k.endswith('-ev1')))
    hero = sum((1 for k in deck if k.endswith('-hero')))
    if evo > MAX_DECK_EVOLUTIONS or hero > MAX_DECK_HEROES or evo + hero > MAX_DECK_SPECIAL:
        raise _err('user.deck', f'{evo} evolutions and {hero} heroes; a real deck holds at most {MAX_DECK_EVOLUTIONS} evolutions, {MAX_DECK_HEROES} heroes and {MAX_DECK_SPECIAL} of both')
    base = [deck_base_key(k) for k in deck]
    dup = sorted({b for b in base if base.count(b) > 1})
    if dup:
        raise _err('user.deck', f'two forms of one card: {dup}')

def _validate(c: PPOConfig) -> None:
    if not c.name:
        raise _err('name', 'must be non-empty')
    u = c.user
    if u.deck is not None:
        if len(u.deck) != 8 or len(set(u.deck)) != 8 or any((not x for x in u.deck)):
            raise _err('user.deck', f'must be 8 distinct card keys, got {u.deck!r}')
        _check_deck_slots(u.deck)
    if u.tower_troop is not None:
        _choice('user.tower_troop', u.tower_troop, tuple(TOWER_TROOP_GIDS))
    _choice('user.kl_reference_after_promotion', u.kl_reference_after_promotion, KL_REFERENCE_CHOICES)
    _choice('user.h1_reading', u.h1_reading, H1_READING_CHOICES)
    _choice('user.opponent_design', u.opponent_design, OPPONENT_DESIGN_CHOICES)
    r = c.rollout
    _in('rollout.games_per_update', r.games_per_update, 1, 1 << 16)
    _in('rollout.replicas_per_group', r.replicas_per_group, 1, 64)
    if r.games_per_update % r.replicas_per_group:
        raise _err('rollout.replicas_per_group', 'must divide games_per_update')
    _fixed('rollout.temperature', r.temperature, 1.0, 'plan: theta_k is sampled at T = 1, never greedy')
    _fixed('rollout.gate_temperature', r.gate_temperature, 1.0, 'plan: the gate is sampled at T = 1')
    if r.hazard_dt is not None:
        _choice('rollout.hazard_dt', r.hazard_dt, HAZARD_DT_MODES)
    _in('rollout.max_env_slots', r.max_env_slots, 1, MAX_ENV_SLOTS_CEILING)
    if isinstance(r.games_per_worker, bool) or not isinstance(r.games_per_worker, int):
        raise _err('rollout.games_per_worker', 'must be an integer')
    _in('rollout.games_per_worker', r.games_per_worker, 1, 8)
    _choice('rollout.env_path', r.env_path, ENV_PATHS)
    _in('rollout.emu_spot_check_games', r.emu_spot_check_games, 0, 10000)
    ld = r.landing_delay
    for kind in LANDING_KINDS:
        pmf = getattr(ld, f'{kind}_pmf')
        if pmf is None:
            continue
        if not pmf:
            raise _err(f'rollout.landing_delay.{kind}_pmf', 'must list at least one delay (or be null: legacy range)')
        for g, w in pmf.items():
            _in(f'rollout.landing_delay.{kind}_pmf.{g}', g, 0, MAX_LANDING_DELAY)
            _in(f'rollout.landing_delay.{kind}_pmf.{g}', w, 0.0, 1000000000.0)
        if not sum(pmf.values()) > 0.0:
            raise _err(f'rollout.landing_delay.{kind}_pmf', 'weights must sum to a positive number')
    _in('rollout.landing_delay.uniform_mix', ld.uniform_mix, 0.0, 1.0)
    _in('rollout.landing_delay.uniform_max', ld.uniform_max, 0, MAX_LANDING_DELAY)
    if len(set(ld.uniform_kinds)) != len(ld.uniform_kinds):
        raise _err('rollout.landing_delay.uniform_kinds', f'must be distinct, got {ld.uniform_kinds!r}')
    for i, kd in enumerate(ld.uniform_kinds):
        _choice(f'rollout.landing_delay.uniform_kinds[{i}]', kd, LANDING_KINDS)
    if r.min_tap_tick is not None:
        _in('rollout.min_tap_tick', r.min_tap_tick, 0, 1000)
    sr = r.stamp_rule
    if len(set(sr.blocked_mod10)) != len(sr.blocked_mod10):
        raise _err('rollout.stamp_rule.blocked_mod10', f'must be distinct, got {sr.blocked_mod10!r}')
    for i, x in enumerate(sr.blocked_mod10):
        _in(f'rollout.stamp_rule.blocked_mod10[{i}]', x, 0, 9)
    _in('rollout.stamp_rule.push_to_mod10', sr.push_to_mod10, 0, 9)
    if sr.push_to_mod10 in sr.blocked_mod10:
        raise _err('rollout.stamp_rule.push_to_mod10', f'{sr.push_to_mod10} is itself blocked {sr.blocked_mod10}')
    ar = r.arrival
    _choice('rollout.arrival.model', ar.model, ARRIVAL_MODELS)
    _in('rollout.arrival.period', ar.period, 1, MAX_LANDING_DELAY)
    if not ar.j_pmf:
        raise _err('rollout.arrival.j_pmf', 'must list at least one offset j')
    for j, w in ar.j_pmf.items():
        _in(f'rollout.arrival.j_pmf.{j}', j, 1, ar.period)
        _in(f'rollout.arrival.j_pmf.{j}', w, 0.0, 1000000000.0)
    if not sum(ar.j_pmf.values()) > 0.0:
        raise _err('rollout.arrival.j_pmf', 'weights must sum to a positive number')
    j_hi = max((j for j, w in ar.j_pmf.items() if w > 0.0))
    if ar.period + j_hi > MAX_LANDING_DELAY:
        raise _err('rollout.arrival', f'largest delta_arr {ar.period + j_hi} (period + j, a stamp on a batch boundary) must stay <= {MAX_LANDING_DELAY}: a command is visible before it executes at D')
    if ar.source_sha256 is not None and (not _SHA256_RE.fullmatch(ar.source_sha256)):
        raise _err('rollout.arrival.source_sha256', f'must be 64 lowercase hex characters or null, got {ar.source_sha256!r}')
    if not r.client_rules_seats:
        raise _err('rollout.client_rules_seats', 'must name at least one seat role (G12a: train, opponent, gate)')
    if len(set(r.client_rules_seats)) != len(r.client_rules_seats):
        raise _err('rollout.client_rules_seats', f'must be distinct, got {r.client_rules_seats!r}')
    for i, role in enumerate(r.client_rules_seats):
        _choice(f'rollout.client_rules_seats[{i}]', role, CLIENT_SEAT_ROLES)
    rm = r.remote
    if rm.root is not None and (not rm.root.startswith('/')):
        raise _err('rollout.remote.root', f'must be an absolute path or null, got {rm.root!r}')
    _in('rollout.remote.lease_s', rm.lease_s, 60, 86400)
    _in('rollout.remote.max_actors', rm.max_actors, 1, 64)
    if rm.tail_speed_margin is not None:
        _in('rollout.remote.tail_speed_margin', rm.tail_speed_margin, 1.0, 100.0)
    sv = r.server
    for key in ('flush_rows', 'opponent_flush_rows'):
        if getattr(sv, key) is not None:
            _in(f'rollout.server.{key}', getattr(sv, key), 1, 255)
    for key in ('max_wait_ms', 'opponent_max_wait_ms'):
        if getattr(sv, key) is not None:
            _in(f'rollout.server.{key}', getattr(sv, key), 0.0, 1000.0)
    p = c.policy
    _in('policy.clip_eps', p.clip_eps, 0.0, 1.0, lo_open=True, hi_open=True)
    _in('policy.dual_clip', p.dual_clip, 1.0 + p.clip_eps, 100.0, lo_open=True)
    _in('policy.lr', p.lr, 0.0, 0.001, lo_open=True)
    _choice('policy.lr_schedule', p.lr_schedule, ('constant',))
    for i, b in enumerate(p.betas):
        _in(f'policy.betas[{i}]', b, 0.0, 1.0, hi_open=True)
    _in('policy.adam_eps', p.adam_eps, 0.0, 0.01, lo_open=True)
    _in('policy.weight_decay', p.weight_decay, 0.0, 0.1)
    _in('policy.grad_clip', p.grad_clip, 0.0, 100.0, lo_open=True)
    _in('policy.grad_clip_raised', p.grad_clip_raised, p.grad_clip, 100.0)
    _in('policy.grad_clip_raise_after_updates', p.grad_clip_raise_after_updates, 1, 1000)
    _in('policy.grad_clip_raise_clipped_frac', p.grad_clip_raise_clipped_frac, 0.0, 1.0, lo_open=True)
    _in('policy.minibatch_seat_games', p.minibatch_seat_games, 1, 1 << 16)
    _in('policy.epochs', p.epochs, 1, 32)
    _fixed('policy.dropout', p.dropout, 0.0, 'plan: dropout breaks on-policy ratios')
    _choice('policy.train_scope', p.train_scope, TRAIN_SCOPE_CHOICES)
    _choice('policy.advantage_norm', p.advantage_norm, ('per_update',))
    _in('policy.is_ratio_cap_lag1', p.is_ratio_cap_lag1, 1.0, 100.0)
    _in('policy.gae_trace_cap_lag1', p.gae_trace_cap_lag1, 0.0, p.is_ratio_cap_lag1, lo_open=True)
    _choice('policy.rollout_lag', p.rollout_lag, (0, 1, 2))
    _choice('policy.backbone_dtype', p.backbone_dtype, BACKBONE_DTYPES)
    _in('policy.micro_rows', p.micro_rows, 1, 1 << 20)
    _in('policy.max_micro_tokens', p.max_micro_tokens, 0, 1 << 32)
    lc = c.learner
    if lc.compile_mode not in ('', 'default', 'max-autotune-no-cudagraphs'):
        raise _err('learner.compile_mode', 'must be empty, default, or max-autotune-no-cudagraphs')
    if not isinstance(lc.compile_dynamic, bool):
        raise _err('learner.compile_dynamic', 'must be true or false')
    k = c.kl
    _in('kl.beta_min', k.beta_min, 0.0, 1.0, lo_open=True)
    _in('kl.beta_max', k.beta_max, k.beta_min, 1.0)
    _in('kl.beta', k.beta, k.beta_min, k.beta_max)
    _choice('kl.normalisation', k.normalisation, ('surrogate_denominator',))
    e = c.early_stop
    for name in ('joint_k3', 'play_k3', 'gate_kl'):
        _in(f'early_stop.{name}', getattr(e, name), 0.0, 10.0, lo_open=True)
    _in('early_stop.lr_halve_if_stopped_frac', e.lr_halve_if_stopped_frac, 0.0, 1.0)
    _in('early_stop.lr_halve_window', e.lr_halve_window, 1, 1000)
    _keys('entropy.coef', c.entropy.coef, ('gate', 'slot', 'cells', 'ability'))
    for name, v in c.entropy.coef.items():
        _in(f'entropy.coef.{name}', v, 0.0, 0.1)
    _fixed('entropy.coef.gate', c.entropy.coef['gate'], 0.0, 'plan: no gate entropy bonus')
    _in('entropy.cell_bonus', c.entropy.cell_bonus, 0.0, 0.1)
    _in('entropy.cell_trigger_frac_of_il', c.entropy.cell_trigger_frac_of_il, 0.0, 1.0)
    _in('gae.gamma', c.gae.gamma, 0.0, 1.0, lo_open=True)
    _in('gae.lambda_tick', c.gae.lambda_tick, 0.0, 1.0, lo_open=True)
    _in('gae.lambda_tick_f1', c.gae.lambda_tick_f1, 0.0, 1.0, lo_open=True)
    cr = c.critic
    _choice('critic.loss', cr.loss, ('mse',))
    _in('critic.lr', cr.lr, 0.0, 0.01, lo_open=True)
    for i, b in enumerate(cr.betas):
        _in(f'critic.betas[{i}]', b, 0.0, 1.0, hi_open=True)
    _in('critic.adam_eps', cr.adam_eps, 0.0, 0.01, lo_open=True)
    _in('critic.grad_clip', cr.grad_clip, 0.0, 100.0, lo_open=True)
    _in('critic.epochs', cr.epochs, 1, 64)
    w = cr.warmup
    _in('critic.warmup.games_per_batch', w.games_per_batch, 1, 1 << 16)
    _in('critic.warmup.max_updates', w.max_updates, 1, 1000)
    _in('critic.warmup.fixed_set_games', w.fixed_set_games, 1, 1 << 20)
    _in('critic.warmup.stop_trend_updates', w.stop_trend_updates, 1, w.max_updates)
    if not isinstance(w.overlap, bool):
        raise _err('critic.warmup.overlap', 'must be true or false')
    if w.early_stop_min_updates is not None:
        if isinstance(w.early_stop_min_updates, bool) or not isinstance(w.early_stop_min_updates, int):
            raise _err('critic.warmup.early_stop_min_updates', 'must be null or an integer')
        _in('critic.warmup.early_stop_min_updates', w.early_stop_min_updates, 1, w.max_updates)
    if w.plateau_gain is not None:
        if isinstance(w.plateau_gain, bool) or not isinstance(w.plateau_gain, (int, float)):
            raise _err('critic.warmup.plateau_gain', 'must be null or a number')
        _in('critic.warmup.plateau_gain', w.plateau_gain, 0.0, 1.0, lo_open=True)
    if isinstance(w.plateau_window, bool) or not isinstance(w.plateau_window, int):
        raise _err('critic.warmup.plateau_window', 'must be an integer')
    _in('critic.warmup.plateau_window', w.plateau_window, 1, w.max_updates)
    _in('critic.warmup.pass_ev_overall', w.pass_ev_overall, -1.0, 1.0)
    _in('critic.warmup.pass_ev_last_third', w.pass_ev_last_third, -1.0, 1.0)
    rw = c.reward
    _fixed('reward.win', rw.win, 1.0, 'plan: terminal +1')
    _fixed('reward.loss', rw.loss, -1.0, 'plan: terminal -1')
    _fixed('reward.draw', rw.draw, 0.0, 'plan: draw 0')
    _choice('reward.shaping', rw.shaping, SHAPING_CHOICES)
    _in('reward.short_head_coef', rw.short_head_coef, 0.0, 1.0)
    _in('reward.short_head_gamma', rw.short_head_gamma, 0.0, 1.0, lo_open=True)
    _in('reward.short_head_decision_ticks', rw.short_head_decision_ticks, 1, 1000)
    _in('bc.weight', c.bc.weight, 0.0, 1.0)
    _in('bc.start_weight', c.bc.start_weight, 0.0, 1.0)
    _in('bc.min_rows_per_update', c.bc.min_rows_per_update, 0, 1 << 24)
    if u.bc_enabled and c.bc.weight <= 0:
        raise _err('bc.weight', f'user.bc_enabled is true but the weight is 0')
    if not u.bc_enabled and c.bc.weight != 0:
        raise _err('bc.weight', 'must be 0 while user.bc_enabled is false')
    wt = c.weights
    _fixed('weights.seat_ours', wt.seat_ours, 1.0, 'plan')
    _in('weights.seat_theta_opp', wt.seat_theta_opp, 0.0, 1.0)
    _in('weights.seat_mirror', wt.seat_mirror, 0.0, 1.0)
    _fixed('weights.ht_action', wt.ht_action, 1.0, 'plan: action rows weigh 1')
    _fixed('weights.forced', wt.forced, 0.0, 'plan: forced rows weigh 0')
    _keys('weights.ht_wait', wt.ht_wait, tuple(SMP.WEIGHT))
    for s, v in wt.ht_wait.items():
        if abs(v - SMP.WEIGHT[s]) > 1e-12:
            raise _err(f'weights.ht_wait.{s}', f'must equal 1/KAPPA = {SMP.WEIGHT[s]!r} (sampling.WEIGHT), got {v!r}')
    o = c.opponents
    _in('opponents.pilot_updates', o.pilot_updates, 0, 1000)
    _mix('opponents.pilot', o.pilot, OPPONENT_KINDS)
    _mix('opponents.main', o.main, OPPONENT_KINDS)
    _fixed('opponents.pilot.snapshot', o.pilot['snapshot'], 0.0, 'plan: no snapshots in the pilot')
    _in('opponents.il_floor', o.il_floor, 0.0, 1.0)
    if isinstance(o.general_share, bool) or not isinstance(o.general_share, (int, float)):
        raise _err('opponents.general_share', 'must be a number')
    _in('opponents.general_share', o.general_share, 0.0, 1.0)
    _choice('opponents.general_opponents', o.general_opponents, GENERAL_OPPONENTS)
    if o.general_opponents != 'self' and (not o.general_share):
        raise _err('opponents.general_opponents', 'needs opponents.general_share > 0 (there are no general games)')
    if u.opponent_design == 'selfplay_il30':
        for ph in PHASES:
            il = sum((getattr(o, ph)[kk] for kk in IL_KINDS))
            if il < o.il_floor - 1e-09:
                raise _err(f'opponents.{ph}', f'IL share {il:.3f} below il_floor {o.il_floor}')
    else:
        for ph in PHASES:
            if sum((getattr(o, ph)[kk] for kk in IL_KINDS)) <= 0:
                raise _err(f'opponents.{ph}', 'il_only needs a positive IL share to renormalise')
    _in('opponents.snapshot_every', o.snapshot_every, 1, 1000)
    _in('opponents.snapshot_pool_recent', o.snapshot_pool_recent, 1, 64)
    if not isinstance(o.snapshot_anchors, (list, tuple)):
        raise _err('opponents.snapshot_anchors', 'must be a list of NAME|PATH|SHA256')
    seen_a: Dict[str, str] = {}
    for item in o.snapshot_anchors:
        try:
            an = parse_anchor(item)
        except ValueError as e:
            raise _err('opponents.snapshot_anchors', str(e)) from e
        if an['name'] in seen_a or an['sha256'] in seen_a.values():
            raise _err('opponents.snapshot_anchors', f"{an['name']}: a name or a file named twice")
        seen_a[an['name']] = an['sha256']
    if len(o.snapshot_anchors) > 16:
        raise _err('opponents.snapshot_anchors', 'at most 16 anchors')
    seen_m: Dict[str, str] = {}
    for mp in ('matchup', 'matchup2'):
        for key in (f'{mp}_share', f'{mp}_il_share'):
            v = getattr(o, key)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise _err(f'opponents.{key}', 'must be a number')
            _in(f'opponents.{key}', v, 0.0, 1.0)
        for key in (f'{mp}_deck', f'{mp}_models', f'{mp}_weights'):
            if not isinstance(getattr(o, key), (list, tuple)):
                raise _err(f'opponents.{key}', 'must be a list')
        raw = getattr(o, f'{mp}_deck')
        deck, mods, ws = (list(raw), list(getattr(o, f'{mp}_models')), list(getattr(o, f'{mp}_weights')))
        share, il = (float(getattr(o, f'{mp}_share')), float(getattr(o, f'{mp}_il_share')))
        if deck:
            if len(deck) != 8 or len(set(deck)) != 8 or any((not isinstance(x, str) or not x for x in deck)):
                raise _err(f'opponents.{mp}_deck', f'must be 8 distinct card keys, got {raw!r}')
            try:
                _check_deck_slots(deck)
            except ConfigError as e:
                raise _err(f'opponents.{mp}_deck', str(e).split(': ', 1)[-1]) from e
            if u.deck is not None and sorted(deck) == sorted(u.deck):
                raise _err(f'opponents.{mp}_deck', "is user.deck itself (a mirror game is the 'mirror' opponent kind)")
        here: Dict[str, str] = {}
        for item in mods:
            try:
                an = parse_anchor(item)
            except ValueError as e:
                raise _err(f'opponents.{mp}_models', str(e)) from e
            if an['name'] in here or an['sha256'] in here.values():
                raise _err(f'opponents.{mp}_models', f"{an['name']}: a name or a file named twice")
            if seen_a.get(an['name'], an['sha256']) != an['sha256'] or any((s == an['sha256'] and n != an['name'] for n, s in seen_a.items())):
                raise _err(f'opponents.{mp}_models', f"{an['name']}: a league anchor has this name or this file under another name / file")
            if seen_m.get(an['name'], an['sha256']) != an['sha256'] or any((s == an['sha256'] and n != an['name'] for n, s in seen_m.items())):
                raise _err(f'opponents.{mp}_models', f"{an['name']}: the other matchup has this name or this file under another name / file")
            here[an['name']] = an['sha256']
            seen_m[an['name']] = an['sha256']
        if len(mods) > 8:
            raise _err(f'opponents.{mp}_models', 'at most 8 models')
        if ws:
            if len(ws) != len(mods):
                raise _err(f'opponents.{mp}_weights', f'{len(ws)} weights for {len(mods)} models (empty = uniform)')
            if any((isinstance(w, bool) or not isinstance(w, (int, float)) or (not w > 0) for w in ws)):
                raise _err(f'opponents.{mp}_weights', 'every weight must be a positive number')
        if share:
            if not deck:
                raise _err(f'opponents.{mp}_share', f'needs opponents.{mp}_deck (the deck on the other seat)')
            if not mods and il < 1.0:
                raise _err(f'opponents.{mp}_share', f'needs opponents.{mp}_models (or {mp}_il_share = 1)')
        if il and (not share):
            raise _err(f'opponents.{mp}_il_share', f'needs opponents.{mp}_share > 0 (there are no matchup games)')
    if float(o.general_share) + float(o.matchup_share) > 1.0 + 1e-09:
        raise _err('opponents.matchup_share', f'general_share {o.general_share} + matchup_share {o.matchup_share} > 1')
    if float(o.general_share) + float(o.matchup_share) + float(o.matchup2_share) > 1.0 + 1e-09:
        raise _err('opponents.matchup2_share', f'general_share {o.general_share} + matchup_share {o.matchup_share} + matchup2_share {o.matchup2_share} > 1')
    if o.matchup2_deck:
        if not o.matchup_deck:
            raise _err('opponents.matchup2_deck', 'needs opponents.matchup_deck (the first matchup comes first)')
        if sorted(o.matchup2_deck) == sorted(o.matchup_deck):
            raise _err('opponents.matchup2_deck', 'is opponents.matchup_deck (one matchup per deck)')
    _keys('opponents.temperature', o.temperature, FROZEN_TEMPERATURE_KINDS)
    for kk, t in o.temperature.items():
        if t is not None:
            _temp(f'opponents.temperature.{kk}', t)
    _fixed('opponents.temperature.il_v4_t1', o.temperature['il_v4_t1'], 1.0, 'plan: the human proxy at T = 1')
    _fixed('opponents.temperature.il_v3_t1', o.temperature['il_v3_t1'], 1.0, 'plan: old IL at T = 1')
    _fixed('opponents.temperature.il_v2_heldout', o.temperature['il_v2_heldout'], 1.0, 'plan,: the held-out gate opponent (v4 raw, no gate bias) plays at T = 1')
    _keys('opponents.checkpoint', o.checkpoint, CHECKPOINT_KINDS)
    for kk, ck in o.checkpoint.items():
        if ck is not None and (not ck.strip()):
            raise _err(f'opponents.checkpoint.{kk}', 'must be a path or null')
    _keys('opponents.checkpoint_sha256', o.checkpoint_sha256, CHECKPOINT_KINDS)
    for kk, sha in o.checkpoint_sha256.items():
        if sha is not None and (not _SHA256_RE.fullmatch(sha)):
            raise _err(f'opponents.checkpoint_sha256.{kk}', f'must be 64 lowercase hex characters or null, got {sha!r}')
    _keys('opponents.gate_bias', o.gate_bias, GATE_BIAS_MODELS)
    for mdl, gb in o.gate_bias.items():
        _keys(f'opponents.gate_bias.{mdl}', gb, ('base', 'threat'))
        for row, vals in gb.items():
            if len(vals) != N_FAMILIES:
                raise _err(f'opponents.gate_bias.{mdl}.{row}', f'needs {N_FAMILIES} values (wait, play, ability), got {vals!r}')
            for i, x in enumerate(vals):
                _in(f'opponents.gate_bias.{mdl}.{row}[{i}]', x, -10.0, 10.0)
    _keys('opponents.hazard_dt', o.hazard_dt, OLD_TREE_MODELS)
    for mdl, hz in o.hazard_dt.items():
        if hz is not None:
            _choice(f'opponents.hazard_dt.{mdl}', hz, HAZARD_DT_MODES)
    _keys('opponents.code_tree', o.code_tree, OLD_TREE_MODELS)
    s2 = c.sim2real
    for kind in ('play', 'ability'):
        lo, hi = getattr(s2.landing_delay, kind)
        _in(f'sim2real.landing_delay.{kind}[0]', lo, 0, 19)
        _in(f'sim2real.landing_delay.{kind}[1]', hi, lo, 19)
    if r.stamp_rule.enabled and r.stamp_rule.blocked_mod10:
        push = c.max_stamp_push()
        for kind in LANDING_KINDS:
            g_hi = max(c.landing_delay_pmf(kind))
            if g_hi + push > MAX_LANDING_DELAY:
                raise _err('rollout.stamp_rule', f'{kind} delay {g_hi} + stamp push {push} > {MAX_LANDING_DELAY} (the lead D - tap = 20 must stay above it)')
    s_hi = c.own_sighting_delay_range()[1]
    for kind in LANDING_KINDS:
        e_hi = c.max_stamped_delay(kind)
        if e_hi + s_hi >= DISPATCH_LEAD:
            raise _err(f'rollout.landing_delay.{kind}_pmf', f'stamped {kind} delay up to {e_hi} + own sighting {s_hi} ({c.own_sighting_model()}) >= {DISPATCH_LEAD}: the client would judge its command rejected before it sees it')
    _in('sim2real.delta_lag.default_ticks', s2.delta_lag.default_ticks, 0, 20)
    if s2.delta_lag.overrides:
        unknown = sorted(set(s2.delta_lag.overrides) - _object_names())
        if unknown:
            raise _err('sim2real.delta_lag.overrides', f"{unknown} are not object names of {OBJECT_VOCAB} 'ids'")
    for kk, v in s2.delta_lag.overrides.items():
        _in(f'sim2real.delta_lag.overrides.{kk}', v, 0, 20)
    if s2.delta_lag.default_ticks != 0:
        raise _err('sim2real.delta_lag.default_ticks', f'must be 0, got {s2.delta_lag.default_ticks}: {DELTA_LAG_G12A}')
    for kk, v in sorted(s2.delta_lag.overrides.items()):
        if v != 0:
            raise _err(f'sim2real.delta_lag.overrides.{kk}', f'must be 0, got {v}: {DELTA_LAG_G12A}')
    if not s2.delta_arr_table.endswith('.json'):
        raise _err('sim2real.delta_arr_table', 'must be a .json arrival table')
    lv = c.levels
    _mix('levels.mix', lv.mix, LEVELS)
    _keys('levels.population', lv.population, LEVELS)
    if lv.population[16] is None and lv.mix[16] > 0:
        raise _err('levels.population.16', 'must be set')
    for kk, pop in lv.population.items():
        if pop is not None:
            _choice(f'levels.population.{kk}', pop, POPULATIONS if kk == 16 else POPULATION_L11_CHOICES)
    g = c.gates
    _in('gates.g1.every_updates', g.g1.every_updates, 1, 1000)
    if g.flow == 'crn':
        _in('gates.screen.at_update_in_cycle', g.screen.at_update_in_cycle, 1, g.g1.every_updates)
    _in('gates.screen.games', g.screen.games, 1, 1 << 20)
    _in('gates.g1.games_per_side', g.g1.games_per_side, 1, 1 << 20)
    _in('gates.g1.alpha_one_sided', g.g1.alpha_one_sided, 0.0, 0.5, lo_open=True)
    _in('gates.g1.heldout_min_delta_pp', g.g1.heldout_min_delta_pp, -100.0, 100.0)
    _in('gates.g1c.pairs', g.g1c.pairs, 1, 1 << 20)
    _in('gates.g2.pairs', g.g2.pairs, 1, 1 << 20)
    _fixed('gates.g2.record_only', g.g2.record_only, True, 'plan: the trend gate never blocks')
    _in('gates.release.pairs', g.release.pairs, 1, 1 << 20)
    _in('gates.release.mirror_games', g.release.mirror_games, 0, 1 << 20)
    _in('gates.release.transitivity_pairs', g.release.transitivity_pairs, 0, 1 << 20)
    _in('gates.release.live_games_min', g.release.live_games_min, 1, 1000)
    _mix('gates.crn_panel', g.crn_panel, ('il_v2_heldout', 'il_v4_tstar', 'il_v4_t1'))
    _in('gates.min_completion', g.min_completion, 0.5, 1.0)
    _in('gates.bootstrap_resamples', g.bootstrap_resamples, 100, 1 << 20)
    _in('gates.aa_null_pairs', g.aa_null_pairs, 1, 1 << 20)
    for name in ('il_temperature_sweep', 'deploy_temperature_sweep'):
        ts = getattr(g, name)
        if not ts or len(set(ts)) != len(ts):
            raise _err(f'gates.{name}', 'must be a non-empty list of distinct temperatures')
        for i, t in enumerate(ts):
            _temp(f'gates.{name}[{i}]', t)
    _in('gates.sweep_games', g.sweep_games, 1, 1 << 20)
    if len(set(g.canaries)) != len(g.canaries):
        raise _err('gates.canaries', f'must be distinct, got {g.canaries!r}')
    for i, cn in enumerate(g.canaries):
        _choice(f'gates.canaries[{i}]', cn, CANARY_KINDS)
    _in('gates.canary_games', g.canary_games, 1, 1 << 20)
    _in('gates.canary_alarm_lb', g.canary_alarm_lb, 0.0, 1.0, lo_open=True, hi_open=True)
    if g.panel_level is not None:
        _choice('gates.panel_level', g.panel_level, LEVELS)
        if c.levels.mix[g.panel_level] <= 0:
            raise _err('gates.panel_level', f'level {g.panel_level} has no share in levels.mix')
    _choice('gates.panel_source', g.panel_source, PANEL_SOURCES)
    if g.g2_anchor:
        try:
            parse_anchor(g.g2_anchor)
        except ValueError as e:
            raise _err('gates.g2_anchor', str(e)) from e
    if isinstance(g.g2_every_g1, bool) or not isinstance(g.g2_every_g1, int):
        raise _err('gates.g2_every_g1', 'must be an integer')
    _in('gates.g2_every_g1', g.g2_every_g1, 0, 1000)
    for mp in ('matchup', 'matchup2'):
        games, anchor = (getattr(g, f'{mp}_games'), getattr(g, f'{mp}_anchor'))
        if isinstance(games, bool) or not isinstance(games, int):
            raise _err(f'gates.{mp}_games', 'must be an integer')
        _in(f'gates.{mp}_games', games, 0, 4096)
        if anchor:
            try:
                parse_anchor(anchor)
            except ValueError as e:
                raise _err(f'gates.{mp}_anchor', str(e)) from e
        if games:
            if not anchor:
                raise _err(f'gates.{mp}_games', f'needs gates.{mp}_anchor (the fixed model on the matchup deck)')
            if not getattr(c.opponents, f'{mp}_deck'):
                raise _err(f'gates.{mp}_games', f'needs opponents.{mp}_deck (the deck of the matchup)')
    if g.panel_source == 'general' and (not c.opponents.general_share):
        raise _err('gates.panel_source', "'general' needs opponents.general_share > 0 (the general line)")
    _choice('gates.g2_mode', g.g2_mode, G2_MODES)
    _in('gates.sprt_h1_pp', g.sprt_h1_pp, 0.0, 100.0, lo_open=True)
    _choice('gates.flow', g.flow, GATE_FLOWS)
    if g.h2h_stop_alpha is not None:
        if isinstance(g.h2h_stop_alpha, bool):
            raise _err('gates.h2h_stop_alpha', 'must be null or a number')
        _in('gates.h2h_stop_alpha', g.h2h_stop_alpha, 0.0, 0.05, lo_open=True)
    _in('gates.h2h_h1_pp', g.h2h_h1_pp, 0.0, 50.0, lo_open=True)
    _in('gates.h2h_guard_pairs', g.h2h_guard_pairs, 0, 1 << 20)
    _in('gates.h2h_guard_alpha', g.h2h_guard_alpha, 0.0, 0.5, lo_open=True)
    if g.flow == 'crn' and (g.h2h_stop_alpha is not None or g.h2h_h1_pp != 5.0 or g.h2h_guard_pairs != 256 or (g.h2h_guard_alpha != 0.05)):
        raise _err('gates.flow', 'the gates.h2h_* keys need gates.flow=h2h')
    if g.sprt_stop_alpha is not None:
        if isinstance(g.sprt_stop_alpha, bool):
            raise _err('gates.sprt_stop_alpha', 'must be null or a number')
        _in('gates.sprt_stop_alpha', g.sprt_stop_alpha, 0.0, 0.05, lo_open=True)
    for name, hi in (('games_per_worker', 8), ('workers', 32)):
        v = getattr(g, name)
        if v is not None:
            if isinstance(v, bool) or not isinstance(v, int):
                raise _err(f'gates.{name}', 'must be null or an integer')
            _in(f'gates.{name}', v, 1, hi)
    _in('gates.pilot_min_delta_pp', g.pilot_min_delta_pp, -100.0, 0.0)
    _in('gates.p6_entry_g2_min_score', g.p6_entry_g2_min_score, 0.5, 1.0)
    _in('gates.restart_swap_min_score', g.restart_swap_min_score, 0.5, 1.0)
    _in('gates.rollback_delta_pp', g.rollback_delta_pp, -100.0, 0.0)
    _in('gates.rollback_consecutive', g.rollback_consecutive, 1, 100)
    _in('gates.rollback_lr_mult', g.rollback_lr_mult, 0.0, 1.0, lo_open=True)
    _in('gates.rollback_beta_double_window', g.rollback_beta_double_window, 1, 1000)
    _in('gates.rollback_beta_mult', g.rollback_beta_mult, 1.0, 10.0)
    _in('gates.stall_g1_without_promotion', g.stall_g1_without_promotion, 1, 100)
    _in('gates.stall_step_min_updates', g.stall_step_min_updates, 1, 1000)
    _in('gates.stall_games_per_update', g.stall_games_per_update, c.rollout.games_per_update, 1 << 16)
    _in('gates.pilot_joint_kl_median_max', g.pilot_joint_kl_median_max, 0.0, 1.0, lo_open=True)
    _in('gates.stall_stop_g1', g.stall_stop_g1, g.stall_g1_without_promotion, 1000)
    _in('gates.release_after_g1_without_new', g.release_after_g1_without_new, 1, 100)
    m = c.monitor
    pm = m.parity
    for name in ('max_abs_dlogp_fp32', 'ratio_tol', 'kl_theta0_ref_max'):
        _in(f'monitor.parity.{name}', getattr(pm, name), 0.0, 1.0, lo_open=True)
    _keys('monitor.parity.dlogp_tol_bf16', pm.dlogp_tol_bf16, ROW_TYPES)
    for rt, tol in pm.dlogp_tol_bf16.items():
        if tol is not None:
            _in(f'monitor.parity.dlogp_tol_bf16.{rt}', tol, 0.0, 1.0, lo_open=True)
    _keys('monitor.parity.dlogp_tol_fp16', pm.dlogp_tol_fp16, ROW_TYPES)
    for rt, tol in pm.dlogp_tol_fp16.items():
        if tol is not None:
            _in(f'monitor.parity.dlogp_tol_fp16.{rt}', tol, 0.0, 1.0, lo_open=True)
    _in('monitor.parity.replay_games', pm.replay_games, 0, 10000)
    _in('monitor.parity.games', pm.games, 1, 10000)
    _in('monitor.clip_frac_max', m.clip_frac_max, 0.0, 1.0, lo_open=True)
    for name in ('clip_frac_consecutive', 'kl_stall_window', 'kl_stall_g1_without_promotion', 'core_card_consecutive', 'core_rollbacks_before_stop', 'mask_recheck_every', 'value_ev_consecutive', 'drift_every', 'swap_slot_reduction', 'nan_skip_consecutive_stop'):
        _in(f'monitor.{name}', getattr(m, name), 1, 1000)
    _in('monitor.kl_stall_band', m.kl_stall_band, 0.0, 1.0, lo_open=True)
    _in('monitor.temp_lr_mult', m.temp_lr_mult, 0.0, 1.0, lo_open=True)
    _in('monitor.temp_lr_floor', m.temp_lr_floor, 0.0, 1.0, lo_open=True)
    _in('monitor.kl_stall_beta_mult', m.kl_stall_beta_mult, 0.0, 1.0, lo_open=True)
    _in('monitor.lr_stall_mult', m.lr_stall_mult, 1.0, 10.0, lo_open=True)
    _in('monitor.kl_step_skip_growth', m.kl_step_skip_growth, 1.0, 100.0, lo_open=True)
    _in('monitor.kl_step_skip_g1_move_pp', m.kl_step_skip_g1_move_pp, 0.0, 100.0)
    _in('monitor.kl_grad_ratio_min', m.kl_grad_ratio_min, 0.0, 1.0)
    _in('monitor.tiny_log_ratio', m.tiny_log_ratio, -1000.0, 0.0, hi_open=True)
    _in('monitor.gate_trend_window', m.gate_trend_window, 2, 1000)
    _in('monitor.probe_rows', m.probe_rows, 0, 1 << 20)
    for name, hi in (('tiny_ratio_share_max', 1.0), ('gate_trend_act_rel_max', 100.0), ('gate_trend_adv_gap_max', 100.0), ('flip_rate_max', 1.0)):
        if getattr(m, name) is not None:
            _in(f'monitor.{name}', getattr(m, name), 0.0, hi, lo_open=True)
    if m.flip_rate_max is not None and m.probe_rows == 0:
        raise ConfigError('monitor.flip_rate_max needs the argmax probe (monitor.probe_rows > 0): without it no probe_flip/* metric exists and the alarm could never fire')
    if m.entropy_max_frac_of_ref is not None:
        _in('monitor.entropy_max_frac_of_ref', m.entropy_max_frac_of_ref, 1.0, 100.0, lo_open=True)
    for name in ('plays_per_min_band', 'card_rate_band'):
        lo, hi = getattr(m, name)
        _in(f'monitor.{name}[0]', lo, 0.0, 1.0, lo_open=True)
        _in(f'monitor.{name}[1]', hi, 1.0, 100.0)
    for name in ('entropy_min_frac_of_il', 'core_card_min_frac_of_il', 'pilot_core_card_min_frac', 'opp_nonwait_min_frac', 'throughput_min_frac'):
        _in(f'monitor.{name}', getattr(m, name), 0.0, 1.0, lo_open=True)
    if not m.core_cards or any((not x for x in m.core_cards)):
        raise _err('monitor.core_cards', 'must list at least one card key')
    if u.deck is not None:
        extra = sorted(set(m.core_cards) - set(u.deck))
        if extra:
            raise _err('monitor.core_cards', f'{extra} not in user.deck')
        absent = [x for x in CORE_CARD_CANDIDATES if x in u.deck and x not in m.core_cards]
        if absent:
            raise _err('monitor.core_cards', f'{absent} in user.deck must be monitored')
    _in('monitor.illegal_cell_code', m.illegal_cell_code, 0, 1 << 16)
    _in('monitor.legal_refused_max_ratio_vs_il', m.legal_refused_max_ratio_vs_il, 1.0, 100.0)
    _in('monitor.forced_frac_alarm_abs', m.forced_frac_alarm_abs, 0.0, 1.0, lo_open=True)
    _in('monitor.drop_rate_warn', m.drop_rate_warn, 0.0, 1.0)
    _in('monitor.drop_rate_stop', m.drop_rate_stop, m.drop_rate_warn, 1.0)
    _in('monitor.value_ev_overall_min', m.value_ev_overall_min, -1.0, 1.0)
    _in('monitor.value_ev_last_third_min', m.value_ev_last_third_min, -1.0, 1.0)
    _in('monitor.value_ev_drop_from_warmup', m.value_ev_drop_from_warmup, 0.0, 2.0, lo_open=True)
    _in('monitor.min_free_mem_gb', m.min_free_mem_gb, 0.0, 64.0)
    _in('monitor.swap_growth_gb', m.swap_growth_gb, 0.0, 64.0, lo_open=True)
    _in('monitor.swap_window_s', m.swap_window_s, 1.0, 86400.0)
    _in('monitor.swap_cooldown_s', m.swap_cooldown_s, 0.0, 86400.0)
    if not isinstance(m.host_memory_events, bool):
        raise _err('monitor.host_memory_events', 'must be true or false')
    for key in ('code19_stop_per_update', 'code19_stop_consecutive'):
        v = getattr(m, key)
        if isinstance(v, bool) or not isinstance(v, int):
            raise _err(f'monitor.{key}', 'must be an integer')
        _in(f'monitor.{key}', v, 1, 1000000)
    if m.swap_mem_guard_gb is not None:
        _in('monitor.swap_mem_guard_gb', m.swap_mem_guard_gb, 0.0, 1024.0, lo_open=True)
    if m.opp_score_alarm is not None:
        if isinstance(m.opp_score_alarm, bool):
            raise _err('monitor.opp_score_alarm', 'must be null or a number')
        _in('monitor.opp_score_alarm', m.opp_score_alarm, 0.0, 1.0, lo_open=True, hi_open=True)
    _choice('monitor.opp_score_kind', m.opp_score_kind, OPPONENT_KINDS)
    for key in ('opp_score_window', 'opp_score_min_games'):
        v = getattr(m, key)
        if isinstance(v, bool) or not isinstance(v, int):
            raise _err(f'monitor.{key}', 'must be an integer')
        _in(f'monitor.{key}', v, 1, 1000000)
    if m.opp_score_alarm is None and (m.opp_score_kind, m.opp_score_window, m.opp_score_min_games) != ('il_v4_tstar', 5, 200):
        raise _err('monitor.opp_score_alarm', 'the monitor.opp_score_* keys need monitor.opp_score_alarm')
    dr = c.drift
    _in('drift.subset_games', dr.subset_games, 1, 1 << 20)
    _keys('drift.nll_increase_max', dr.nll_increase_max, DRIFT_HEADS)
    for kk, v in dr.nll_increase_max.items():
        _in(f'drift.nll_increase_max.{kk}', v, 0.0, 10.0, lo_open=True)
    _in('drift.gate_auc_drop_max', dr.gate_auc_drop_max, 0.0, 1.0, lo_open=True)
    lo, hi = dr.calibration_ratio_band
    _in('drift.calibration_ratio_band[0]', lo, 0.0, 1.0, lo_open=True)
    _in('drift.calibration_ratio_band[1]', hi, 1.0, 100.0)
    ex = c.cases.exclude_population
    if len(set(ex)) != len(ex):
        raise _err('cases.exclude_population', f'must be distinct, got {ex!r}')
    for i, pop in enumerate(ex):
        _choice(f'cases.exclude_population[{i}]', pop, POPULATIONS)
    _in('chain.block_timeout_s', c.chain.block_timeout_s, 600, 86400)
    _in('chain.kill_after_s', c.chain.kill_after_s, 60, 7200)
    _choice('storage.rows', c.storage.rows, ('committed_tokens',))
    _in('storage.keep_updates', c.storage.keep_updates, 1, 100)
