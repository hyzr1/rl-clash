from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
SCHEMA_ID = 'sf-net-v1'
SHARD_SCHEMA = 'cr-il-v7'
TILE = 1000
ARENA_W, ARENA_H = (18000, 32000)
GRID_X, GRID_Y = (18, 32)
N_CELLS = GRID_X * GRID_Y
ELIXIR_ONE = 10000
ELIXIR_MAX = 100000
HAND_SLOTS = 4
DECK_SLOTS = 8
N_TOWERS = 6
ENT_CAP, OBJ_CAP = (128, 256)
EVENT_CAP, PENDING_CAP, OPP_PENDING_CAP = (16, 4, 4)
ABILITY_POINTER = 64
LINK_CODES = 512
N_SELF_MAX = N_TOWERS + ENT_CAP + OBJ_CAP + EVENT_CAP + PENDING_CAP + OPP_PENDING_CAP
assert N_SELF_MAX < LINK_CODES
from model_core.v7 import sampling as _sampling
U_TICKS = int(_sampling.U)
KAPPA = {'base': float(_sampling.KAPPA_FLOAT['base']), 'threat': float(_sampling.KAPPA_FLOAT['threat'])}
WINDOW_TICKS = 1280
WINDOW_ROWS = 96
TQ_STEP = 5
FAMILY_WAIT, FAMILY_PLAY, FAMILY_ABILITY = (0, 1, 2)
N_FAMILIES = 3
STRATUM_ACTION, STRATUM_BASE, STRATUM_THREAT = (0, 1, 2)
CARD_VOCAB_V7 = 244
OBJECT_VOCAB_V7 = 767
N_FORMS = 3
N_POPULATIONS = 8
STATE_CAP = 32
FAMILY_CAP = 8
SELF_SLOT = {0: (0, 1, 2, 3, 4, 5), 1: (3, 5, 4, 0, 2, 1)}
TOWER_SLOT_XY = ((9000, 3000), (3500, 6500), (14500, 6500), (9000, 29000), (3500, 25500), (14500, 25500))
TOWER_SLOT_IS_SELF = (1, 1, 1, 0, 0, 0)
INT16_MIN = -32768
INT16_MAX = 32767
GAME_V7 = np.dtype([('replay_id', 'S12'), ('split', 'u1'), ('method', 'u1'), ('caster_resolution', 'u1'), ('mode_recorded', '<u2'), ('mode_native', '<u2'), ('population', 'u1'), ('seed', '<i4'), ('n_equivalent_plans', 'u1'), ('six_hp_exact', '?'), ('outcome_exact', '?'), ('tower_hp_matches', 'u1'), ('hp_l1_rel', '<f4'), ('hp_total_rel', '<f4'), ('rejected', '<u2'), ('not_reached', '<u2'), ('forced_deals', '<u2'), ('first_forced_deal', '<i2', (2,)), ('source_end', '<i2'), ('native_stop', '<i2'), ('real_end', '<i2'), ('post_end_rows_dropped', '<u2'), ('deck_card', '<i2', (2, 8)), ('deck_level', 'i1', (2, 8)), ('deck_cost', 'i1', (2, 8)), ('deck_el', 'u1', (2, 8)), ('tower_obj', '<i2', (6,)), ('tower_uid', '<i4', (6,)), ('tower_max_hp', '<i4', (6,)), ('result', 'i1', (2,)), ('final_crowns', 'i1', (2,)), ('row_lo', '<i8', (2,)), ('row_hi', '<i8', (2,)), ('evt_lo', '<i8'), ('evt_hi', '<i8'), ('life_lo', '<i8'), ('life_hi', '<i8'), ('thp_lo', '<i8'), ('thp_hi', '<i8'), ('bur_lo', '<i8'), ('bur_hi', '<i8'), ('plan_sha256', 'S32'), ('case_digest', 'S32'), ('export_revision', '<u2'), ('form_mismatch', 'u1')])
EVT_V7 = np.dtype([('game', '<u4'), ('idx', '<i2'), ('owner', 'u1'), ('kind', 'u1'), ('tap', '<i2'), ('D', '<i2'), ('status', 'i1'), ('deck', 'i1'), ('card', '<i2'), ('card_vis', '<i2'), ('el_vis', 'u1'), ('caster_obj', '<i2'), ('caster_uid', '<i4'), ('raw_x', '<i4'), ('raw_y', '<i4'), ('gx', 'i1'), ('gy', 'i1'), ('cost', 'i1'), ('cost_paid', 'i1'), ('pd_flags', 'u1'), ('pd_src', 'u1'), ('forced_deal', 'u1')])
ROW_V7 = np.dtype([('game', '<u4'), ('side', 'u1'), ('seq', 'u1'), ('tick', '<i2'), ('kind', 'i1'), ('stratum', 'u1'), ('weight', '<f4'), ('threat', 'u1'), ('elixir', '<i4'), ('opp_elixir', '<i4'), ('crowns', 'i1', (2,)), ('multiplier', 'u1'), ('hand_deck', 'i1', (4,)), ('hand_cost', 'i1', (4,)), ('hand_cost_eng', 'i1', (4,)), ('hand_flags', 'u1', (4,)), ('hand_evo', 'u1', (4,)), ('next_deck', 'i1'), ('queue', 'i1', (4,)), ('tower_hp', '<i4', (6,)), ('tower_flags', 'u1', (6,)), ('lab_slot', 'i1'), ('lab_deck', 'i1'), ('lab_gx', 'i1'), ('lab_gy', 'i1'), ('lab_cost', 'i1'), ('lab_ability_uid', '<i4'), ('lab_event', '<i2'), ('lab_status', 'i1'), ('n_ent', 'u1'), ('n_obj', '<u2')])
ENT_V7 = np.dtype([('uid', '<i4'), ('obj', '<i2'), ('is_self', 'u1'), ('x2', '<i2'), ('y2', '<i2'), ('vx', '<i2'), ('vy', '<i2'), ('z', '<i2'), ('vz', '<i2'), ('hp', '<i4'), ('max_hp', '<i4'), ('level', 'i1'), ('state', 'i1'), ('deploy_left', '<i2'), ('head_x', '<i2'), ('head_y', '<i2'), ('ab', 'u1'), ('shot_target_uid', '<i4'), ('born_dt', '<i2'), ('spawn_event', '<i2')])
OBJ_V7 = np.dtype([('uid', '<i4'), ('obj', '<i2'), ('is_self', 'u1'), ('family', 'u1'), ('x2', '<i2'), ('y2', '<i2'), ('vx', '<i2'), ('vy', '<i2'), ('z', '<i4'), ('vz', '<i4'), ('tx2', '<i2'), ('ty2', '<i2'), ('target_uid', '<i4'), ('source_uid', '<i4'), ('area_left', '<i2'), ('countdown', '<i2'), ('eta', '<i2'), ('born_dt', '<i2'), ('spawn_event', '<i2'), ('flags', 'u1')])
LIFE_DIED_ALIVE_AT_END = -1
LIFE_DIED_EXCLUDED = -2
LIFE_V7 = np.dtype([('game', '<u4'), ('uid', '<i4'), ('obj_first', '<i2'), ('obj_last', '<i2'), ('owner', 'u1'), ('family', 'u1'), ('born', '<i2'), ('died', '<i2'), ('gone', '<i2'), ('bx', '<i2'), ('by', '<i2'), ('btx', '<i2'), ('bty', '<i2'), ('lx', '<i2'), ('ly', '<i2'), ('ltx', '<i2'), ('lty', '<i2'), ('src_birth', '<i4'), ('tgt_last', '<i4'), ('play_birth', '<i2'), ('spawn_event', '<i2')])
TOWERHP_V7 = np.dtype([('game', '<u4'), ('tick', '<i2'), ('hp', '<i4', (6,))])
BURROW_V7 = np.dtype([('game', '<u4'), ('uid', '<i4'), ('tick', '<i2'), ('old_state', 'i1'), ('new_state', 'i1'), ('x', '<i2'), ('y', '<i2')])
PRIV_V7 = np.dtype([('opp_hand', 'i1', (4,)), ('opp_queue', 'i1', (4,)), ('opp_el', 'u1', (4,)), ('opp_evo', 'u1', (4,))])
SHARD_TABLES: Dict[str, np.dtype] = {'games': GAME_V7, 'events': EVT_V7, 'rows': ROW_V7, 'entity': ENT_V7, 'object': OBJ_V7, 'life': LIFE_V7, 'towerhp': TOWERHP_V7, 'burrow': BURROW_V7, 'priv': PRIV_V7}
FORM_MISMATCH_COLUMNS: Dict[str, Tuple[str, ...]] = {'HAND': ('evolved_if_played', 'hero', 'evo_counter'), 'PENDING': ('evolved',), 'EVENT_RECENT': ('evolved', 'hero')}
OPP_FORM_MISMATCH_COLUMNS: Dict[str, Tuple[str, ...]] = {'EVENT_RECENT': ('evolved', 'hero'), 'OPP_PENDING': ('evolved', 'hero'), 'DECK_OPP': ('evolved_seen',)}

def form_mismatch_side(game: np.void, side: int) -> bool:
    return bool(int(game['form_mismatch']) >> int(side) & 1)

def form_mismatch_from(game: np.void, side: int) -> Optional[int]:
    if not form_mismatch_side(game, side):
        return None
    ffd = int(game['first_forced_deal'][int(side)])
    return ffd if ffd >= 0 else -1
HF_AFFORDABLE, HF_LEGAL, HF_KNOWN, HF_EVOLVED, HF_HERO = (1, 2, 4, 8, 16)
AB_BOUND, AB_READY, AB_SPAWN_ROOT, AB_LEGAL = (1, 2, 4, 8)
OF_TARGET_VALID, OF_TARGET_UNCHANGED, OF_HOMING, OF_SPAWN_ROOT = (1, 2, 4, 8)
TF_PRESENT, TF_DESTROYED, TF_ACTIVATED = (1, 2, 4)
PLAY_DISPATCH = 20
PLAY_OVERTIME_TICK = 3600
PLAY_BATTLE_END_TICK = 6000
PLAY_LANDING_RULE = 1

def play_landing_decided(tick: np.ndarray, crowns: np.ndarray) -> np.ndarray:
    t = np.asarray(tick).astype(np.int64)
    c = np.asarray(crowns).astype(np.int64)
    unequal = c[..., 0] != c[..., 1]
    landing = t + PLAY_DISPATCH
    return (np.maximum(c[..., 0], c[..., 1]) >= 3) | (landing > PLAY_OVERTIME_TICK) & unequal | (landing > PLAY_BATTLE_END_TICK)

def hand_flags_at_landing(tick: np.ndarray, crowns: np.ndarray, hand_flags: np.ndarray) -> np.ndarray:
    hf = np.asarray(hand_flags).astype(np.int64)
    dec = play_landing_decided(tick, crowns)
    return np.where(dec[..., None], hf & ~HF_LEGAL, hf)
INPUT_RULES: Dict[str, Dict[str, object]] = {'': {'slot_rule': 'landing', 'tap_slack_ticks': 0, 'deploy_open_tick': 0, 'ability_rule': 'landing'}, 'v6': {'slot_rule': 'tap', 'tap_slack_ticks': 2, 'deploy_open_tick': 90, 'ability_rule': 'landing'}, 'l1': {'slot_rule': 'tap', 'tap_slack_ticks': 2, 'deploy_open_tick': 90, 'ability_rule': 'tap'}}
MIN_PLAY_COST_KEYS = frozenset({'spiritempress', 'mergemaiden', 'mergemaidenmounted'})
MIN_PLAY_COST = 3
ELIXIR_RATES = ((2400, 178), (4800, 357), (1 << 40, 537))

def input_rules(name: str) -> Dict[str, object]:
    if name not in INPUT_RULES:
        raise ValueError(f'unknown input_rules {name!r} (known: {sorted(INPUT_RULES)})')
    return INPUT_RULES[name]

def elixir_generated(t0: np.ndarray, t1: np.ndarray) -> np.ndarray:

    def total(t: np.ndarray) -> np.ndarray:
        t = np.asarray(t).astype(np.int64)
        out, lo = (np.zeros_like(t), 0)
        for hi, r in ELIXIR_RATES:
            out = out + r * np.clip(t - lo, 0, hi - lo)
            lo = hi
        return out
    return np.maximum(total(t1) - total(t0), 0)

def tap_affordable(tick: np.ndarray, elixir: np.ndarray, hand_cost: np.ndarray, pending_cost: np.ndarray, min_cost3: np.ndarray, slack_ticks: int=0) -> np.ndarray:
    t = np.asarray(tick).astype(np.int64)
    hc = np.asarray(hand_cost).astype(np.int64)
    cost = np.where(np.asarray(min_cost3).astype(bool), np.minimum(hc, MIN_PLAY_COST), hc)
    have = np.minimum(ELIXIR_MAX, np.asarray(elixir).astype(np.int64) + elixir_generated(t, t + int(slack_ticks)))
    have = have - np.asarray(pending_cost).astype(np.int64) * ELIXIR_ONE
    return (hc >= 0) & (have[..., None] >= cost * ELIXIR_ONE)

def ability_tap_ok(elixir: np.ndarray, cost: np.ndarray, pending_cost: np.ndarray) -> np.ndarray:
    c = np.asarray(cost).astype(np.int64)
    have = np.asarray(elixir).astype(np.int64) - np.asarray(pending_cost).astype(np.int64) * ELIXIR_ONE
    return (c >= 0) & (have >= c * ELIXIR_ONE)
COORD_KX = tuple(range(-1, 5))
COORD_KY = tuple(range(-1, 6))
COORD_X_DIM = 1 + 2 * len(COORD_KX)
COORD_Y_DIM = 1 + 2 * len(COORD_KY)
COORD_DIM = COORD_X_DIM + COORD_Y_DIM

def coord_basis(u: np.ndarray, ks: Sequence[int]) -> np.ndarray:
    u = np.asarray(u, dtype=np.float64)
    parts = [u[..., None]]
    for k in ks:
        a = math.pi * 2.0 ** k * u
        parts.append(np.sin(a)[..., None])
        parts.append(np.cos(a)[..., None])
    return np.concatenate(parts, axis=-1).astype(np.float32)

def coord_xy(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return np.concatenate([coord_basis(x / ARENA_W, COORD_KX), coord_basis(y / ARENA_H, COORD_KY)], axis=-1)

def cell_centres() -> Tuple[np.ndarray, np.ndarray]:
    c = np.arange(N_CELLS)
    gx, gy = (c % GRID_X, c // GRID_X)
    return ((gx + 0.5) * TILE, (gy + 0.5) * TILE)

def cell_query_coords() -> np.ndarray:
    x, y = cell_centres()
    return coord_xy(x, y)

def tile_centre(v: np.ndarray) -> np.ndarray:
    return (np.floor(np.asarray(v, dtype=np.float64) / TILE) + 0.5) * TILE

def t_lin(dt: np.ndarray, s: float) -> np.ndarray:
    return (np.clip(np.asarray(dt, dtype=np.float64), 0.0, s) / s).astype(np.float32)

def t_log(dt: np.ndarray, s: float) -> np.ndarray:
    return (np.log1p(np.maximum(np.asarray(dt, dtype=np.float64), 0.0)) / math.log1p(s)).astype(np.float32)

def lin_log(x: np.ndarray, s: float) -> np.ndarray:
    y = np.asarray(x, dtype=np.float64) / float(s)
    a = np.abs(y)
    return np.where(a <= 1.0, y, np.sign(y) * (1.0 + np.log(np.maximum(a, 1.0)))).astype(np.float32)

def quantise_tick(tick: np.ndarray) -> np.ndarray:
    t = np.asarray(tick, dtype=np.int64)
    return TQ_STEP * np.floor_divide(t, TQ_STEP)

def rope_positions(tq: np.ndarray) -> np.ndarray:
    return (np.asarray(tq, dtype=np.float64) / TQ_STEP).astype(np.float32)

def to_view(x: np.ndarray, y: np.ndarray, side: int) -> Tuple[np.ndarray, np.ndarray]:
    if int(side) == 0:
        return (x, y)
    return (ARENA_W - x, ARENA_H - y)

def multiplier_of_tick(tick: np.ndarray) -> np.ndarray:
    t = np.asarray(tick)
    return np.where(t < 2400, 1, np.where(t < 4800, 2, 3))
LINK_ROLES = ('self', 'target', 'source', 'shot_target', 'spawn', 'caster')
LINK_NONE, LINK_ABSENT = (-1, -2)
CAT_TABLES: Dict[str, Tuple[int, object]] = {'card': (256, 0), 'base': (256, 0), 'form': (N_FORMS + 1, 0), 'obj': (1024, 0), 'family': (FAMILY_CAP + 1, 0), 'state': (STATE_CAP + 1, 0), 'handslot': (HAND_SLOTS + 1, 0), 'dslot': (DECK_SLOTS + 1, 0), 'tslot': (N_TOWERS + 1, 0), 'pop': (N_POPULATIONS, None)}

@dataclass(frozen=True)
class GroupSpec:
    name: str
    cap: int
    features: Tuple[str, ...]
    cats: Tuple[Tuple[str, str], ...]
    roles: Tuple[str, ...]
    ragged: bool = False
    engine_only: bool = False
    always_valid: bool = False
    e_features: Tuple[str, ...] = ()
    e_roles: Tuple[str, ...] = ()

    @property
    def n_features(self) -> int:
        return len(self.features)

    def column(self, name: str) -> int:
        return self.features.index(name)

    def columns(self, prefix: str) -> List[int]:
        return [i for i, f in enumerate(self.features) if f == prefix or f.startswith(prefix + '[')]

def _coord(prefix: str) -> Tuple[str, ...]:
    return tuple((f'{prefix}x[{i}]' for i in range(COORD_X_DIM))) + tuple((f'{prefix}y[{i}]' for i in range(COORD_Y_DIM)))

def _onehot(name: str, n: int) -> Tuple[str, ...]:
    return tuple((f'{name}[{i}]' for i in range(n)))
GLOBAL = GroupSpec('GLOBAL', 1, ('tq', 'tq_left') + _onehot('mult', 3) + ('overtime', 'e_self', 'e_self_after_pending', 'e_opp', 'crowns_self', 'crowns_opp', 'play_count_self', 'play_count_opp', 'hand_known', 'opp_cycle_known'), (('pop', 'pop'),), (), always_valid=True, e_features=('e_opp',))
TOWER = GroupSpec('TOWER', N_TOWERS, ('is_self',) + _coord('c') + ('hp_frac', 'max_hp_log', 'present', 'destroyed', 'activated'), (('tslot', 'tslot'), ('obj', 'obj')), ('self',), always_valid=True)
HAND = GroupSpec('HAND', HAND_SLOTS, ('cost', 'level', 'is_spell', 'affordable', 'legal', 'known', 'evolved_if_played', 'hero', 'evo_counter', 'pending_slot', 'valid'), (('handslot', 'handslot'), ('dslot', 'dslot'), ('card', 'card'), ('base', 'base'), ('form', 'form')), (), always_valid=True)
NEXT = GroupSpec('NEXT', 1, ('cost', 'level', 'is_spell', 'valid'), (('dslot', 'dslot'), ('card', 'card'), ('base', 'base'), ('form', 'form')), ())
DECK_SELF = GroupSpec('DECK_SELF', DECK_SLOTS, ('cost', 'level', 'is_spell') + _onehot('in_hand', 5) + _onehot('queue_pos', 5) + ('is_next', 'plays'), (('dslot', 'dslot'), ('card', 'card'), ('base', 'base'), ('form', 'form')), ())
DECK_OPP = GroupSpec('DECK_OPP', DECK_SLOTS, ('revealed', 'plays', 'since_last', 'evolved_seen') + _onehot('derived_in_hand', 3) + _onehot('derived_queue_pos', 5) + ('derived_is_next',), (('card', 'card'), ('base', 'base'), ('form', 'form')), ())
EVENT_RECENT = GroupSpec('EVENT_RECENT', EVENT_CAP, ('is_self', 'is_ability', 'age_lin', 'age_log') + _coord('c') + ('evolved', 'hero', 'status_accepted', 'status_rejected', 'cost'), (('card', 'card'), ('base', 'base'), ('form', 'form'), ('caster_obj', 'obj')), ('self', 'caster'), e_features=_coord('c'))
PENDING = GroupSpec('PENDING', PENDING_CAP, ('due_in', 'is_ability') + _coord('c') + ('cost', 'evolved'), (('card', 'card'), ('base', 'base'), ('form', 'form'), ('caster_obj', 'obj'), ('dslot', 'dslot')), ('self', 'caster'))
OPP_PENDING = GroupSpec('OPP_PENDING', OPP_PENDING_CAP, ('due_in', 'since_tap', 'is_ability') + _coord('c') + ('cost', 'evolved', 'hero'), (('card', 'card'), ('base', 'base'), ('form', 'form'), ('caster_obj', 'obj')), ('self', 'caster'), engine_only=True)
ENTITY = GroupSpec('ENTITY', ENT_CAP, ('is_self',) + _coord('c') + ('z', 'vx', 'vy', 'vz', 'move_speed', 'hp_frac', 'max_hp_log', 'level', 'deploy_left', 'head_x', 'head_y', 'ability_capable', 'ability_ready', 'hp_known', 'is_visual_only', 'born', 'shot_target_valid', 'spawn_root'), (('obj', 'obj'), ('family', 'family'), ('state', 'state')), ('self', 'shot_target', 'spawn'), ragged=True, e_features=_coord('c') + ('z', 'deploy_left', 'shot_target_valid', 'spawn_root'), e_roles=('shot_target', 'spawn'))
OBJECT = GroupSpec('OBJECT', OBJ_CAP, ('is_self',) + _onehot('family', 4) + _coord('c') + ('z', 'vx', 'vy', 'vz') + _coord('t') + ('rel_tx', 'rel_ty', 'target_valid', 'target_unchanged', 'homing', 'eta_lin', 'eta_log', 'eta_valid', 'area_lin', 'area_log', 'area_valid', 'cd_lin', 'cd_log', 'cd_valid', 'radius', 'radius_known', 'born', 'spawn_root'), (('obj', 'obj'), ('family', 'family')), ('self', 'target', 'source', 'spawn'), ragged=True, e_features=('z',) + _coord('t') + ('rel_tx', 'rel_ty', 'target_unchanged', 'eta_lin', 'eta_log', 'eta_valid', 'area_lin', 'area_log', 'area_valid', 'cd_lin', 'cd_log', 'cd_valid', 'spawn_root'), e_roles=('target', 'source', 'spawn'))
GROUP_ORDER: Tuple[str, ...] = ('GLOBAL', 'TOWER', 'HAND', 'NEXT', 'DECK_SELF', 'DECK_OPP', 'EVENT_RECENT', 'PENDING', 'OPP_PENDING', 'ENTITY', 'OBJECT')
GROUPS: Dict[str, GroupSpec] = {g.name: g for g in (GLOBAL, TOWER, HAND, NEXT, DECK_SELF, DECK_OPP, EVENT_RECENT, PENDING, OPP_PENDING, ENTITY, OBJECT)}
SELF_LINK_ORDER: Tuple[str, ...] = ('TOWER', 'ENTITY', 'OBJECT', 'EVENT_RECENT', 'PENDING', 'OPP_PENDING')
VISUAL_TILE_QUANTISED = {'EVENT_RECENT': 'c', 'ENTITY': 'c'}
PRIV_CARD_COLUMNS = 8
PRIV_SCALAR_COLUMNS = 9
PRIV_DIM = PRIV_CARD_COLUMNS + PRIV_SCALAR_COLUMNS
CELL_OWN, CELL_HALF, CELL_BOTH, CELL_ANY = (1, 2, 4, 8)
CELL_MIRROR = 16
CELL_TOWER_STATES = 16
N_CELL_MASKS = 16 * CELL_TOWER_STATES
CELL_TOWER_SLOTS = (1, 2, 4, 5)
CELL_RULES_VERSION = 'cell-rules-v7.r1'
TROOP_GRID_ROWS = ('......######......', '#######....#######', '#######....#######', '#######....#######', '#######....#######', '##...########...##', '##...########...##', '##...########...##', '##################', '##################', '##################', '##################', '##################', '##################', '.################.')
CELL_PRINCESS_TILES = ((3, 6), (14, 6), (3, 25), (14, 25))
CELL_BRIDGE_COLS = (3, 14)
CELL_POCKET_ROWS = (17, 21)
CELL_CLASS_BY_KEY = {'log': CELL_HALF, 'thelog': CELL_HALF, 'barblog': CELL_HALF, 'barbarianbarrel': CELL_HALF, 'royaldelivery': CELL_HALF, 'miner': CELL_BOTH, 'goblindrill': CELL_BOTH, 'darkelixirbottle': CELL_BOTH, 'globallightning': CELL_OWN, 'mirror': CELL_MIRROR}

def card_cell_class(base_key: Optional[str], is_spell: bool) -> int:
    if base_key in CELL_CLASS_BY_KEY:
        return CELL_CLASS_BY_KEY[str(base_key)]
    return CELL_ANY if is_spell else CELL_OWN

def cell_tower_bits(tower_flags: np.ndarray) -> np.ndarray:
    tf = np.asarray(tower_flags).astype(np.int64)
    bits = np.zeros(tf.shape[:-1], np.int64)
    for b, k in enumerate(CELL_TOWER_SLOTS):
        bits |= (tf[..., k] & TF_DESTROYED != 0).astype(np.int64) << b
    return bits

def _troop_grid() -> np.ndarray:
    g = np.zeros((GRID_Y, GRID_X), bool)
    g[:15] = np.array([[c == '#' for c in r] for r in TROOP_GRID_ROWS], bool)
    return g

def cell_grid(class_bits: int, tower_bits: int) -> np.ndarray:
    troop = _troop_grid()
    reflected = troop[::-1, ::-1]
    out = np.zeros((GRID_Y, GRID_X), bool)
    lanes = (slice(0, GRID_X // 2), slice(GRID_X // 2, GRID_X))
    p_lo, p_hi = CELL_POCKET_ROWS

    def footprint(g: np.ndarray, k: int) -> None:
        cx, cy = CELL_PRINCESS_TILES[k]
        g[cy - 1:cy + 2, cx - 1:cx + 2] = True
    if class_bits & CELL_ANY:
        out[:] = True
    for cls in (CELL_OWN, CELL_HALF):
        if not class_bits & cls:
            continue
        g = troop.copy() if cls == CELL_OWN else np.zeros_like(troop)
        if cls == CELL_HALF:
            g[:15] = True
        for k in (0, 1):
            if tower_bits >> k & 1:
                footprint(g, k)
        for lane in (0, 1):
            if tower_bits >> 2 + lane & 1:
                if cls == CELL_OWN:
                    g[15:17, CELL_BRIDGE_COLS[lane]] = True
                else:
                    g[15:17, lanes[lane]] = True
                pocket = reflected[p_lo:p_hi, lanes[lane]] if cls == CELL_OWN else True
                g[p_lo:p_hi, lanes[lane]] |= pocket
        out |= g
    if class_bits & CELL_BOTH:
        g = troop | reflected
        g[15:17, list(CELL_BRIDGE_COLS)] = True
        for k in range(4):
            if tower_bits >> k & 1:
                footprint(g, k)
        out |= g
    return out
_CELL_BANK: Optional[np.ndarray] = None

def cell_mask_bank() -> np.ndarray:
    global _CELL_BANK
    if _CELL_BANK is None:
        bank = np.zeros((N_CELL_MASKS, N_CELLS), bool)
        for cb in range(16):
            for tb in range(CELL_TOWER_STATES):
                bank[cb * CELL_TOWER_STATES + tb] = cell_grid(cb, tb).reshape(-1)
        bank.setflags(write=False)
        _CELL_BANK = bank
    return _CELL_BANK

def group_cap(name: str) -> int:
    return GROUPS[name].cap

def describe() -> Dict[str, object]:
    return {'schema': SCHEMA_ID, 'groups': {n: {'cap': g.cap, 'features': g.n_features, 'cats': [c for c, _ in g.cats], 'roles': list(g.roles), 'ragged': g.ragged, 'engine_only': g.engine_only} for n, g in GROUPS.items()}, 'link_codes': LINK_CODES, 'n_self_max': N_SELF_MAX, 'window_ticks': WINDOW_TICKS, 'window_rows': WINDOW_ROWS, 'tq_step': TQ_STEP, 'coord_dim': COORD_DIM}
__all__ = [n for n in dir() if n.isupper() or n in ('GroupSpec', 'coord_basis', 'coord_xy', 'cell_centres', 'cell_query_coords', 'tile_centre', 't_lin', 't_log', 'quantise_tick', 'rope_positions', 'to_view', 'multiplier_of_tick', 'group_cap', 'describe', 'form_mismatch_side', 'form_mismatch_from', 'card_cell_class', 'input_rules', 'elixir_generated', 'tap_affordable', 'ability_tap_ok', 'cell_tower_bits', 'cell_grid', 'cell_mask_bank')]
