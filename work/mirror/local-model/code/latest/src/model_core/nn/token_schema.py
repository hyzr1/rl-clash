from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Tuple
from ..rl_env import ACTION_COUNT as _ENV_ACTION_COUNT
from ..rl_env import CARD_SLOTS as _ENV_CARD_SLOTS
from ..rl_env import CELLS_PER_SLOT as _ENV_CELLS_PER_SLOT
from ..rl_env import GRID_X as _ENV_GRID_X
from ..rl_env import GRID_Y as _ENV_GRID_Y
from ..rl_env import WAIT_ACTION as _ENV_WAIT_ACTION
TOKEN_SCHEMA_VERSION = 'cr-token-v6'
SEQ_TOKENS = 195
CARD_VOCAB_SIZE = 182
PAD_CARD = 0
UNK_CARD = 1
OBJECT_VOCAB_SIZE = 589
PAD_OBJECT = 0
UNK_OBJECT = 1
GRID_X = 18
GRID_Y = 32
N_CELLS = GRID_X * GRID_Y
HAND_SLOTS = 4
DECK_SLOTS = 8
RECENT_EVENTS = 8
HALF_ROWS = GRID_Y // 2
WAIT_ACTION = 0
PLAY_ACTION_COUNT = 1 + HAND_SLOTS * N_CELLS
ACTION_WAIT = 0
ACTION_PLAY = 1
ACTION_ABILITY = 2
FOURIER_FREQS: Tuple[float, ...] = (1.0, 2.0, 4.0, 8.0)
FOURIER_DIM = 2 * len(FOURIER_FREQS)
TICK_HORIZON = 6000.0
TICKS_PER_DECISION = 5
ELIXIR_CAP = 10.0
COST_SCALE = 10.0
LEVEL_SCALE = 16.0
COUNT_LOG_SCALE = 12.0
RECENT_DTICK_SCALE = 1200.0
LAST_SEEN_SCALE = 2400.0
CYCLE_LENGTH = 4
CROWN_SCALE = 3.0
N_PHASES = 3
GLOBAL = ['tick_norm', 'seconds_remaining_norm', 'phase_id_norm', 'e_self_norm', 'e_opp_est_norm', 'e_opp_known', 'crowns_self_norm', 'crowns_opp_norm', 'hand_known', 'play_index_self_online', 'play_index_opp_online']
TOWER = ['is_self', 'x_norm', 'y_norm', 'hp_ratio', 'max_hp_norm', 'destroyed', 'is_king', 'activated', 'tower_slot_norm', 'card_id', 'valid']
HAND = ['deck_slot_norm', 'card_id', 'cost_norm', 'affordable', 'known', 'level_norm', 'is_spell', 'valid']
DECK_SELF = ['card_id', 'cost_norm', 'level_norm', 'played_count_norm', 'in_hand', 'valid']
DECK_OPP = ['card_id', 'revealed', 'play_count_norm', 'last_seen_delta_norm', 'cycle_pos_norm', 'valid']
EVENT_RECENT = ['dtick_norm', 'card_id', 'is_self', 'gx_norm', 'gy_norm', 'is_spell', 'is_ability', 'valid']
ENTITY = ['is_self', 'kind_troop', 'kind_building', 'kind_spell', 'card_id', 'x_norm', 'y_norm', 'velocity_x_norm', 'velocity_y_norm', 'move_speed_norm', 'hp_ratio', 'max_hp_norm', 'level_norm', 'state_norm', 'deploy_remaining_norm', 'heading_x_norm', 'heading_y_norm', 'target_dx_norm', 'target_dy_norm', 'target_valid', 'ability_ready', 'hp_known', 'is_visual_only', 'valid']
PROJECTILE = ['is_self', 'card_id', 'x_norm', 'y_norm', 'velocity_x_norm', 'velocity_y_norm', 'kind_projectile', 'kind_area', 'kind_other', 'radius_norm', 'radius_known', 'is_visual_only', 'valid']
GROUP_ORDER: Tuple[str, ...] = ('GLOBAL', 'TOWER', 'HAND', 'DECK_SELF', 'DECK_OPP', 'EVENT_RECENT', 'ENTITY', 'PROJECTILE')
GROUP_TOKENS: Dict[str, int] = {'GLOBAL': 1, 'TOWER': 6, 'HAND': 4, 'DECK_SELF': 8, 'DECK_OPP': 8, 'EVENT_RECENT': 8, 'ENTITY': 64, 'PROJECTILE': 96}
ABILITY_SLOTS = GROUP_TOKENS['ENTITY']
ABILITY_ACTION_OFFSET = PLAY_ACTION_COUNT
ACTION_COUNT = PLAY_ACTION_COUNT + ABILITY_SLOTS
GROUP_COLUMNS: Dict[str, Tuple[str, ...]] = {'GLOBAL': tuple(GLOBAL), 'TOWER': tuple(TOWER), 'HAND': tuple(HAND), 'DECK_SELF': tuple(DECK_SELF), 'DECK_OPP': tuple(DECK_OPP), 'EVENT_RECENT': tuple(EVENT_RECENT), 'ENTITY': tuple(ENTITY), 'PROJECTILE': tuple(PROJECTILE)}
CARD_COLUMN = 'card_id'
VALID_COLUMN = 'valid'
COORD_X_COLUMNS = frozenset({'x_norm', 'gx_norm', 'target_dx_norm'})
COORD_Y_COLUMNS = frozenset({'y_norm', 'gy_norm', 'target_dy_norm'})
NPZ_UNOBSERVED_GROUPS: Tuple[str, ...] = ()
DROPPABLE_GROUPS: Tuple[str, ...] = ('PROJECTILE',)
PRIVILEGED_COLUMNS: Tuple[str, ...] = ('opp_true_elixir_norm', 'opp_cycle_pos_norm', 'opp_next_card_id', 'opp_hand_card_0', 'opp_hand_card_1', 'opp_hand_card_2', 'opp_hand_card_3')
PRIVILEGED_RAW_DIM = len(PRIVILEGED_COLUMNS)
PRIVILEGED_SCALAR_COLUMNS: Tuple[int, ...] = (0, 1)
PRIVILEGED_CARD_COLUMNS: Tuple[int, ...] = (2, 3, 4, 5, 6)

@dataclass(frozen=True)
class GroupSpec:
    name: str
    n_tokens: int
    columns: Tuple[str, ...]
    offset: int
    card_index: Optional[int]
    valid_index: Optional[int]
    scalar_indices: Tuple[int, ...]
    coord_indices: Tuple[int, ...]

    @property
    def n_features(self) -> int:
        return len(self.columns)

    def column(self, name: str) -> int:
        try:
            return self.columns.index(name)
        except ValueError as exc:
            raise KeyError(f'{self.name} has no column {name!r}') from exc

def _build_specs() -> Dict[str, GroupSpec]:
    specs: Dict[str, GroupSpec] = {}
    offset = 0
    for name in GROUP_ORDER:
        columns = GROUP_COLUMNS[name]
        if len(set(columns)) != len(columns):
            raise ValueError(f'duplicate column in group {name}')
        card_index = columns.index(CARD_COLUMN) if CARD_COLUMN in columns else None
        valid_index = columns.index(VALID_COLUMN) if VALID_COLUMN in columns else None
        coord = tuple((i for i, c in enumerate(columns) if c in COORD_X_COLUMNS or c in COORD_Y_COLUMNS))
        scalar = tuple((i for i in range(len(columns)) if i not in coord and i != card_index and (i != valid_index)))
        specs[name] = GroupSpec(name=name, n_tokens=GROUP_TOKENS[name], columns=columns, offset=offset, card_index=card_index, valid_index=valid_index, scalar_indices=scalar, coord_indices=coord)
        offset += GROUP_TOKENS[name]
    if offset != SEQ_TOKENS:
        raise ValueError(f'token groups sum to {offset}, expected {SEQ_TOKENS}')
    return specs
GROUP_SPECS: Dict[str, GroupSpec] = _build_specs()
MAX_FEATURES = max((spec.n_features for spec in GROUP_SPECS.values()))

def _check_action_space() -> None:
    expected = {'GRID_X': (GRID_X, _ENV_GRID_X), 'GRID_Y': (GRID_Y, _ENV_GRID_Y), 'HAND_SLOTS': (HAND_SLOTS, _ENV_CARD_SLOTS), 'N_CELLS': (N_CELLS, _ENV_CELLS_PER_SLOT), 'PLAY_ACTION_COUNT': (PLAY_ACTION_COUNT, _ENV_ACTION_COUNT), 'WAIT_ACTION': (WAIT_ACTION, _ENV_WAIT_ACTION)}
    bad = {k: v for k, v in expected.items() if v[0] != v[1]}
    if bad:
        raise ValueError(f'token schema disagrees with rl_env action space: {bad}')
_check_action_space()

def encode_action(slot: int, cell: int) -> int:
    if not 0 <= int(slot) < HAND_SLOTS or not 0 <= int(cell) < N_CELLS:
        raise ValueError(f'slot/cell out of range: {slot}/{cell}')
    return 1 + int(slot) * N_CELLS + int(cell)

def encode_ability_action(entity_slot: int) -> int:
    if not 0 <= int(entity_slot) < ABILITY_SLOTS:
        raise ValueError(f'entity_slot out of range: {entity_slot}')
    return ABILITY_ACTION_OFFSET + int(entity_slot)

def decode_action(action_id: int) -> Optional[Tuple[int, int]]:
    action_id = int(action_id)
    if action_id == WAIT_ACTION:
        return None
    if not 0 < action_id < PLAY_ACTION_COUNT:
        raise ValueError(f'action id is not wait/play: {action_id}')
    slot, cell = divmod(action_id - 1, N_CELLS)
    return (slot, cell)

def decode_policy_action(action_id: int) -> Tuple[int, Optional[int], Optional[int]]:
    action_id = int(action_id)
    if action_id == WAIT_ACTION:
        return (ACTION_WAIT, None, None)
    if 0 < action_id < PLAY_ACTION_COUNT:
        decoded = decode_action(action_id)
        assert decoded is not None
        slot, cell = decoded
        return (ACTION_PLAY, slot, cell)
    if ABILITY_ACTION_OFFSET <= action_id < ACTION_COUNT:
        return (ACTION_ABILITY, None, action_id - ABILITY_ACTION_OFFSET)
    raise ValueError(f'action id out of range: {action_id}')

def cell_index(gx: int, gy: int) -> int:
    return int(gy) * GRID_X + int(gx)

def self_frame_cell(gx: int, gy: int, side: int) -> Tuple[int, int]:
    if int(side) == 0:
        return (int(gx), int(gy))
    return (GRID_X - 1 - int(gx), GRID_Y - 1 - int(gy))

def self_frame_cell_index(cell: int, side: int) -> int:
    if int(side) == 0:
        return int(cell)
    return N_CELLS - 1 - int(cell)

def self_frame_xy(x: float, y: float, side: int) -> Tuple[float, float]:
    if int(side) == 0:
        return (float(x), float(y))
    return (float(_ENV_GRID_X) - float(x), float(_ENV_GRID_Y) - float(y))

def validate_step_inputs(step_feats: Mapping[str, object], step_cards: Mapping[str, object], step_valid: Mapping[str, object]) -> Tuple[int, int]:
    names = set(GROUP_ORDER)
    for label, mapping in (('step_feats', step_feats), ('step_cards', step_cards), ('step_valid', step_valid)):
        got = set(mapping.keys())
        if got != names:
            raise ValueError(f'{label} groups {sorted(got)} != schema {sorted(names)}')
    lead: Optional[Tuple[int, int]] = None
    for name in GROUP_ORDER:
        spec = GROUP_SPECS[name]
        f_shape = tuple(step_feats[name].shape)
        c_shape = tuple(step_cards[name].shape)
        v_shape = tuple(step_valid[name].shape)
        if len(f_shape) != 4 or f_shape[2:] != (spec.n_tokens, spec.n_features):
            raise ValueError(f'step_feats[{name}] shape {f_shape} != [B, K, {spec.n_tokens}, {spec.n_features}]')
        if c_shape != f_shape[:3]:
            raise ValueError(f'step_cards[{name}] shape {c_shape} != {f_shape[:3]}')
        if v_shape != f_shape[:3]:
            raise ValueError(f'step_valid[{name}] shape {v_shape} != {f_shape[:3]}')
        if lead is None:
            lead = (int(f_shape[0]), int(f_shape[1]))
        elif lead != (int(f_shape[0]), int(f_shape[1])):
            raise ValueError(f'group {name} leading dims {f_shape[:2]} != {lead}')
    assert lead is not None
    return lead

def schema_manifest(object_vocab_size: int=OBJECT_VOCAB_SIZE) -> Dict[str, object]:
    return {'version': TOKEN_SCHEMA_VERSION, 'seq_tokens': SEQ_TOKENS, 'card_vocab_size': CARD_VOCAB_SIZE, 'object_vocab_size': object_vocab_size, 'groups': [{'name': s.name, 'tokens': s.n_tokens, 'offset': s.offset, 'columns': list(s.columns)} for s in GROUP_SPECS.values()], 'fourier_freqs': list(FOURIER_FREQS), 'privileged_columns': list(PRIVILEGED_COLUMNS), 'action_count': ACTION_COUNT, 'play_action_count': PLAY_ACTION_COUNT, 'action_kinds': {'wait': ACTION_WAIT, 'play': ACTION_PLAY, 'ability': ACTION_ABILITY}, 'ability_slots': ABILITY_SLOTS, 'frame': 'self frame: observer owns gy 0..15; side 1 / RED rotated 180 deg'}
__all__ = ['ABILITY_ACTION_OFFSET', 'ABILITY_SLOTS', 'ACTION_ABILITY', 'ACTION_COUNT', 'ACTION_PLAY', 'ACTION_WAIT', 'CARD_COLUMN', 'CARD_VOCAB_SIZE', 'COORD_X_COLUMNS', 'COORD_Y_COLUMNS', 'COST_SCALE', 'COUNT_LOG_SCALE', 'CROWN_SCALE', 'CYCLE_LENGTH', 'DECK_OPP', 'DECK_SELF', 'DECK_SLOTS', 'DROPPABLE_GROUPS', 'ELIXIR_CAP', 'ENTITY', 'EVENT_RECENT', 'FOURIER_DIM', 'FOURIER_FREQS', 'GLOBAL', 'GRID_X', 'GRID_Y', 'GROUP_COLUMNS', 'GROUP_ORDER', 'GROUP_SPECS', 'GROUP_TOKENS', 'GroupSpec', 'HALF_ROWS', 'HAND', 'HAND_SLOTS', 'LAST_SEEN_SCALE', 'LEVEL_SCALE', 'MAX_FEATURES', 'NPZ_UNOBSERVED_GROUPS', 'N_CELLS', 'N_PHASES', 'OBJECT_VOCAB_SIZE', 'PAD_CARD', 'PAD_OBJECT', 'PLAY_ACTION_COUNT', 'PRIVILEGED_CARD_COLUMNS', 'PRIVILEGED_COLUMNS', 'PRIVILEGED_RAW_DIM', 'PRIVILEGED_SCALAR_COLUMNS', 'PROJECTILE', 'RECENT_DTICK_SCALE', 'RECENT_EVENTS', 'SEQ_TOKENS', 'TICKS_PER_DECISION', 'TICK_HORIZON', 'TOKEN_SCHEMA_VERSION', 'TOWER', 'UNK_CARD', 'UNK_OBJECT', 'VALID_COLUMN', 'WAIT_ACTION', 'cell_index', 'decode_action', 'decode_policy_action', 'encode_action', 'encode_ability_action', 'schema_manifest', 'self_frame_cell', 'self_frame_cell_index', 'self_frame_xy', 'validate_step_inputs']
