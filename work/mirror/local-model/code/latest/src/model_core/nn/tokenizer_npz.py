from __future__ import annotations
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple
import numpy as np
from ..card_costs import minimum_play_cost
from .npz_storage import load_arrays
try:
    import torch
    from torch.utils.data import Dataset, Sampler
except ImportError:
    torch = None
    Dataset = Sampler = object
from .elixir_online import ElixirOnlineParams, estimate_between, recursion
from .token_schema import ABILITY_SLOTS, CARD_VOCAB_SIZE, COST_SCALE, COUNT_LOG_SCALE, CYCLE_LENGTH, DECK_SLOTS, ELIXIR_CAP, GRID_X, GRID_Y, GROUP_ORDER, GROUP_SPECS, HALF_ROWS, HAND_SLOTS, LAST_SEEN_SCALE, LEVEL_SCALE, MAX_FEATURES, N_CELLS, N_PHASES, PAD_CARD, RECENT_DTICK_SCALE, RECENT_EVENTS, TICK_HORIZON
SETTINGS = ('partial_obs', 'full_obs')
SPLITS = ('train', 'val')
VARIANTS = ('noleak', 'leak')
SEQUENCE_MODES = ('episode', 'window')
PARITY_STATUS = 'reconstruction_only'
_LOG_COUNT = float(np.log1p(COUNT_LOG_SCALE))
_TICK_KEY = 1 << 20

def find_repo_roots(start: Optional[Path]=None) -> List[Path]:
    here = (start or Path(__file__)).resolve()
    roots: List[Path] = []
    for parent in here.parents:
        if (parent / 'data').is_dir() and ((parent / 'code').is_dir() or (parent / 'src').is_dir()):
            roots.append(parent)
    return roots

def resolve_data_root(path: Optional[str]=None) -> Path:
    rel = Path(path or 'data/il_train')
    if rel.is_absolute():
        if not rel.is_dir():
            raise FileNotFoundError(f'data root {rel} does not exist')
        return rel.resolve()
    candidates = [Path.cwd() / rel] + [root / rel for root in find_repo_roots()]
    for cand in candidates:
        if cand.is_dir():
            return cand.resolve()
    raise FileNotFoundError(f'data root {rel} not found (tried {[str(c) for c in candidates]})')

def registry_path(data_root: Path) -> Path:
    local = data_root / 'card_registry.json'
    return local if local.is_file() else data_root.parent / 'card_registry.json'

def elixir_params_path(data_root: Path) -> Path:
    local = data_root / 'elixir_online.json'
    return local if local.is_file() else data_root.parent / 'elixir_online.json'

def sha256_file(path: Path, prefix: Optional[int]=None) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    out = digest.hexdigest()
    return out[:prefix] if prefix else out

def expected_hashes(data_root: Path) -> Dict[str, Dict[str, Any]]:
    doc = json.loads((data_root / 'INSPECT.json').read_text(encoding='utf-8'))
    out: Dict[str, Dict[str, Any]] = {}
    for setting, splits in doc['settings'].items():
        for split, info in splits.items():
            out[f'{setting}/{split}'] = {'sha256_16': info['sha256_16'], 'n_samples': info['n_samples'], 'bytes': info['bytes']}
    return out

@dataclass
class NpzSplit:
    setting: str
    split: str
    path: Path
    sha256: str
    n: int
    arrays: Dict[str, np.ndarray]
    meta: Dict[str, Any]

    @property
    def vocab(self) -> Dict[str, int]:
        return dict(self.meta['card_vocab'])

def load_split(data_root: Path, setting: str, split: str, *, verify_hash: bool=True, expected: Optional[Mapping[str, Mapping[str, Any]]]=None) -> NpzSplit:
    if setting not in SETTINGS or split not in SPLITS:
        raise ValueError(f'unknown setting/split {setting}/{split}')
    path = data_root / setting / f'{split}.npz'
    meta = json.loads((data_root / setting / f'{split}_meta.json').read_text(encoding='utf-8'))
    sha = sha256_file(path)
    if verify_hash:
        table = expected if expected is not None else expected_hashes(data_root)
        want = table[f'{setting}/{split}']
        if sha[:16] != want['sha256_16']:
            raise ValueError(f"{path}: sha256 {sha[:16]} != INSPECT.json {want['sha256_16']}")
    arrays = load_arrays(path, sha)
    n = int(arrays['label_slot'].shape[0])
    if n != int(meta['n_samples']):
        raise ValueError(f"{path}: {n} samples != meta {meta['n_samples']}")
    if 'legal_cell_mask' in arrays and arrays['legal_cell_mask'].shape != (n, HAND_SLOTS, N_CELLS):
        raise ValueError(f"{path}: legal_cell_mask shape {arrays['legal_cell_mask'].shape} != {(n, HAND_SLOTS, N_CELLS)}")
    for label_key in ('label_action_kind', 'label_ability_slot', 'label_action_cost'):
        if label_key in arrays and arrays[label_key].shape != (n,):
            raise ValueError(f'{path}: {label_key} shape {arrays[label_key].shape} != {(n,)}')
    if (setting == 'full_obs') != ('opp_deck_ids' in arrays):
        raise ValueError(f'{path}: opp_deck_ids presence does not match setting {setting}')
    return NpzSplit(setting, split, path, sha, n, arrays, meta)

@dataclass(frozen=True)
class CardTable:
    vocab: Tuple[str, ...]
    is_spell: np.ndarray
    kind: np.ndarray
    elixir: np.ndarray
    registry_unmapped: Tuple[str, ...]
    vocab_unmapped: Tuple[str, ...]
    index: Mapping[str, int] = field(default_factory=dict)

    def id_of(self, card_id: str) -> int:
        return int(self.index.get(card_id.casefold(), 1))

    @classmethod
    def from_files(cls, vocab: Mapping[str, int], registry_file: Path) -> 'CardTable':
        names = [''] * len(vocab)
        for name, idx in vocab.items():
            names[int(idx)] = name
        if len(names) != CARD_VOCAB_SIZE or names[0] != '<pad>' or names[1] != '<unk>':
            raise ValueError('card vocab must have 182 entries with <pad>=0 and <unk>=1')
        registry = json.loads(registry_file.read_text(encoding='utf-8'))
        by_id = {str(c['card_id']).casefold(): c for c in registry}
        kind_code = {'troop': 1, 'building': 2, 'spell': 3}
        is_spell = np.zeros(CARD_VOCAB_SIZE, dtype=bool)
        kind = np.zeros(CARD_VOCAB_SIZE, dtype=np.int8)
        elixir = np.zeros(CARD_VOCAB_SIZE, dtype=np.float32)
        vocab_unmapped = []
        for idx, name in enumerate(names):
            if idx < 2:
                continue
            card = by_id.get(name)
            if card is None:
                vocab_unmapped.append(name)
                continue
            kind[idx] = kind_code[str(card['kind'])]
            is_spell[idx] = card['kind'] == 'spell'
            elixir[idx] = float(card['elixir'])
        name_set = set(names)
        reg_unmapped = tuple(sorted((cid for cid in by_id if cid not in name_set)))
        index = {name: i for i, name in enumerate(names)}
        return cls(tuple(names), is_spell, kind, elixir, reg_unmapped, tuple(vocab_unmapped), index)

@dataclass(frozen=True)
class CellRules:
    pocket_rows: int
    anywhere_cards: Tuple[str, ...]
    threshold: float
    min_count: int
    source: str

    def card_cell_table(self, cards: CardTable) -> np.ndarray:
        rows = np.arange(N_CELLS) // GRID_X
        troop_rows = rows < HALF_ROWS + self.pocket_rows
        table = np.zeros((CARD_VOCAB_SIZE, N_CELLS), dtype=bool)
        anywhere = {cards.id_of(name) for name in self.anywhere_cards}
        for idx in range(2, CARD_VOCAB_SIZE):
            if cards.is_spell[idx] or idx in anywhere:
                table[idx] = True
            else:
                table[idx] = troop_rows
        table[:2] = True
        return table

    def to_dict(self) -> Dict[str, Any]:
        return {'pocket_rows': self.pocket_rows, 'anywhere_cards': list(self.anywhere_cards), 'threshold': self.threshold, 'min_count': self.min_count, 'source': self.source}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> 'CellRules':
        return cls(int(data['pocket_rows']), tuple(data['anywhere_cards']), float(data['threshold']), int(data['min_count']), str(data['source']))

def self_frame_rows_cols(gx: np.ndarray, gy: np.ndarray, side: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    flip = np.asarray(side) == 1
    sx = np.where(flip, GRID_X - 1 - np.asarray(gx, dtype=np.int64), np.asarray(gx, dtype=np.int64))
    sy = np.where(flip, GRID_Y - 1 - np.asarray(gy, dtype=np.int64), np.asarray(gy, dtype=np.int64))
    return (sx, sy)

def fit_cell_rules(train: NpzSplit, cards: CardTable, *, pocket_rows: int=5, threshold: float=0.2, min_count: int=20) -> CellRules:
    a = train.arrays
    is_play = np.asarray(a.get('label_action_kind', np.ones(train.n)), dtype=np.int64) == 1
    lab = a['label_slot'].astype(np.int64)
    if np.any(is_play & ((lab < 0) | (lab >= DECK_SLOTS))):
        raise ValueError('play rows require label_slot in [0, 7]')
    safe_slot = np.where(is_play, lab, 0)
    card = np.take_along_axis(a['deck_ids'].astype(np.int64), safe_slot[:, None], axis=1)[:, 0]
    _, sy = self_frame_rows_cols(a['label_gx'], a['label_gy'], a['side'])
    beyond = (sy >= HALF_ROWS + pocket_rows) & is_play
    total = np.bincount(card[is_play], minlength=CARD_VOCAB_SIZE)
    far = np.bincount(card[beyond], minlength=CARD_VOCAB_SIZE)
    anywhere = []
    for idx in range(2, CARD_VOCAB_SIZE):
        if cards.is_spell[idx] or total[idx] < min_count:
            continue
        if far[idx] / total[idx] >= threshold:
            anywhere.append(cards.vocab[idx])
    return CellRules(pocket_rows, tuple(sorted(anywhere)), threshold, min_count, f'{train.setting}/{train.split} labels (sha256 {train.sha256[:16]})')

def _group_layout(key: np.ndarray, tick: np.ndarray) -> Dict[str, np.ndarray]:
    n = key.shape[0]
    order = np.lexsort((np.arange(n), tick, key))
    k_sorted = key[order]
    starts = np.flatnonzero(np.r_[True, k_sorted[1:] != k_sorted[:-1]])
    lens = np.diff(np.r_[starts, n])
    g_sorted = np.repeat(np.arange(starts.size), lens)
    pos_sorted = np.arange(n) - starts[g_sorted]
    group = np.empty(n, dtype=np.int64)
    pos = np.empty(n, dtype=np.int64)
    group[order] = g_sorted
    pos[order] = pos_sorted
    return {'order': order, 'starts': starts, 'lens': lens, 'group': group, 'pos': pos, 'group_key': k_sorted[starts], 'combined': k_sorted * _TICK_KEY + tick[order]}

def _pad(values: np.ndarray, group: np.ndarray, pos: np.ndarray, shape: Tuple[int, int], fill: Any, dtype: Any) -> np.ndarray:
    out = np.full(shape, fill, dtype=dtype)
    out[group, pos] = values
    return out

def play_matrices(arrays: Mapping[str, np.ndarray], *, strict_same_tick: bool=False) -> Dict[str, np.ndarray]:
    tick = arrays['tick'].astype(np.int64)
    side = arrays['side'].astype(np.int64)
    replay = arrays['replay_index'].astype(np.int64)
    label = arrays['label_slot'].astype(np.int64)
    action_kind = np.asarray(arrays.get('label_action_kind', np.ones_like(tick)), dtype=np.int64)
    if action_kind.shape != tick.shape or np.any((action_kind < 0) | (action_kind > 2)):
        raise ValueError('label_action_kind must be [N] with 0=wait, 1=play, 2=ability')
    is_play = action_kind == 1
    safe_label = np.where(is_play, label, 0)
    card_cost = np.take_along_axis(arrays['deck_costs'].astype(np.float64), safe_label[:, None], 1)[:, 0]
    if 'label_action_cost' in arrays:
        cost = np.asarray(arrays['label_action_cost'], dtype=np.float64)
    elif np.any(action_kind == 2):
        raise ValueError('ability rows require label_action_cost from the replay reconstruction')
    else:
        cost = np.where(is_play, card_cost, 0.0)
    if cost.shape != tick.shape or not np.isfinite(cost).all() or np.any(cost < 0):
        raise ValueError('label_action_cost must be finite, non-negative, and shaped [N]')
    if np.any(is_play & (np.abs(cost - card_cost) > 1e-05)):
        raise ValueError('play rows label_action_cost must equal the played card cost')
    lay = _group_layout(replay * 2 + side, tick)
    group, pos = (lay['group'], lay['pos'])
    decision = is_play.copy()
    if strict_same_tick:
        play_rows = np.flatnonzero(is_play)
        ordered_plays = play_rows[np.lexsort((pos[play_rows], tick[play_rows], group[play_rows]))]
        if ordered_plays.size:
            first_play = np.r_[True, (group[ordered_plays[1:]] != group[ordered_plays[:-1]]) | (tick[ordered_plays[1:]] != tick[ordered_plays[:-1]])]
            decision[:] = False
            decision[ordered_plays[first_play]] = True
    known = (arrays['scalar'][:, 8] > 0.5) & decision
    shape = (int(lay['starts'].size), int(lay['lens'].max()))
    return {'tick': _pad(tick.astype(np.float64), group, pos, shape, 0.0, np.float64), 'cost': _pad(cost, group, pos, shape, 0.0, np.float64), 'valid': _pad(np.ones(tick.size, dtype=bool), group, pos, shape, False, bool), 'known': _pad(known, group, pos, shape, False, bool), 'decision': _pad(decision, group, pos, shape, False, bool), 'strict_same_tick': strict_same_tick, 'replay': lay['group_key'] // 2, 'side': lay['group_key'] % 2}

def precompute_online(arrays: Mapping[str, np.ndarray], params: ElixirOnlineParams, *, strict_same_tick: bool=False) -> Dict[str, np.ndarray]:
    tick = arrays['tick'].astype(np.int64)
    action_tick = arrays.get('action_tick')
    landing_timeline = action_tick is not None
    event_tick = np.asarray(action_tick, dtype=np.int64) if landing_timeline else tick
    if event_tick.shape != tick.shape or np.any(event_tick < tick):
        raise ValueError('action_tick must be shaped [N] and no earlier than its observation tick')
    side = arrays['side'].astype(np.int64)
    replay = arrays['replay_index'].astype(np.int64)
    label = arrays['label_slot'].astype(np.int64)
    action_kind = np.asarray(arrays.get('label_action_kind', np.ones_like(tick)), dtype=np.int64)
    if action_kind.shape != tick.shape or np.any((action_kind < 0) | (action_kind > 2)):
        raise ValueError('label_action_kind must be [N] with 0=wait, 1=play, 2=ability')
    is_play = action_kind == 1
    if np.any(is_play & ((label < 0) | (label >= DECK_SLOTS))):
        raise ValueError('play rows require label_slot in [0, 7]')
    safe_label = np.where(is_play, label, 0)
    deck_ids = arrays['deck_ids'].astype(np.int64)
    card_cost = np.take_along_axis(arrays['deck_costs'].astype(np.float64), safe_label[:, None], 1)[:, 0]
    action_costs = arrays.get('label_action_cost')
    if action_costs is None:
        if np.any(action_kind == 2):
            raise ValueError('ability rows require label_action_cost from the replay reconstruction')
        cost = np.where(is_play, card_cost, 0.0)
    else:
        cost = np.asarray(action_costs, dtype=np.float64)
        if cost.shape != tick.shape or not np.isfinite(cost).all() or np.any(cost < 0):
            raise ValueError('label_action_cost must be finite, non-negative, and shaped [N]')
        if np.any(is_play & (np.abs(cost - card_cost) > 1e-05)):
            raise ValueError('play rows label_action_cost must equal the played card cost')
        if np.any((action_kind == 0) & (cost != 0)):
            raise ValueError('wait rows must have label_action_cost=0')
    card = np.take_along_axis(deck_ids, safe_label[:, None], 1)[:, 0]
    card = np.where(is_play, card, PAD_CARD)
    key = replay * 2 + side
    lay = _group_layout(key, event_tick)
    group, pos, starts, lens = (lay['group'], lay['pos'], lay['starts'], lay['lens'])
    n_groups, max_len = (int(starts.size), int(lens.max()))
    shape = (n_groups, max_len)
    valid = _pad(np.ones_like(tick, dtype=bool), group, pos, shape, False, bool)
    t_mat = _pad(event_tick.astype(np.float64), group, pos, shape, 0.0, np.float64)
    c_mat = _pad(cost, group, pos, shape, 0.0, np.float64)
    card_mat = _pad(card, group, pos, shape, 0, np.int64)
    e_pre, e_after, mult_after = recursion(t_mat, c_mat, valid, params)
    play_event = _pad(is_play, group, pos, shape, False, bool)
    play_cumulative = np.zeros((n_groups, max_len + 1), dtype=np.int16)
    play_cumulative[:, 1:] = np.cumsum(play_event, axis=1, dtype=np.int16)
    onehot = np.zeros((n_groups, max_len, DECK_SLOTS), dtype=np.int16)
    onehot[group[is_play], pos[is_play], label[is_play]] = 1
    if strict_same_tick or landing_timeline:
        own_query = key * _TICK_KEY + tick
        own_before = np.searchsorted(lay['combined'], own_query, side='left' if strict_same_tick else 'right') - starts[group]
        own_before = np.clip(own_before, 0, max_len).astype(np.int64)
        n_self = play_cumulative[group, own_before].astype(np.int16)
        count_prefix = np.zeros((n_groups, max_len + 1, DECK_SLOTS), dtype=np.int16)
        count_prefix[:, 1:] = np.cumsum(onehot, axis=1, dtype=np.int16)
        deck_counts = count_prefix[group, own_before]
        prev = np.maximum(own_before - 1, 0)
        has_prev = own_before > 0
        e_self = estimate_between(np.where(has_prev, e_after[group, prev], params.start), np.where(has_prev, t_mat[group, prev], 0.0), tick, params, np.where(has_prev, mult_after[group, prev], 1.0))
    else:
        e_self = e_pre[group, pos]
        n_self = play_cumulative[group, pos].astype(np.int16)
        deck_counts = (np.cumsum(onehot, axis=1, dtype=np.int16) - onehot)[group, pos]
    opp_key = replay * 2 + (1 - side)
    g_idx = np.searchsorted(lay['group_key'], opp_key)
    g_idx_c = np.minimum(g_idx, n_groups - 1)
    has_opp = lay['group_key'][g_idx_c] == opp_key
    opp_group = np.where(has_opp, g_idx_c, -1)
    query = opp_key * _TICK_KEY + tick
    j_right = np.searchsorted(lay['combined'], query, side='right')
    j_left = np.searchsorted(lay['combined'], query, side='left')
    if strict_same_tick:
        j = j_left - starts[g_idx_c]
    elif landing_timeline:
        j = j_right - starts[g_idx_c]
    else:
        j = np.where(side == 1, j_right, j_left) - starts[g_idx_c]
    n_opp_events = np.where(has_opp, j, 0).astype(np.int64)
    og = np.maximum(opp_group, 0)
    last = np.maximum(n_opp_events - 1, 0)
    e_last = np.where(n_opp_events > 0, e_after[og, last], params.start)
    t_last = np.where(n_opp_events > 0, t_mat[og, last], 0.0)
    m_last = np.where(n_opp_events > 0, mult_after[og, last], 1.0)
    e_opp = estimate_between(e_last, t_last, tick.astype(np.float64), params, m_last)
    j_c = np.clip(n_opp_events, 0, max_len)
    n_opp = np.where(has_opp, play_cumulative[og, j_c], 0).astype(np.int64)
    play_rows = np.flatnonzero(is_play)
    first_pos = np.full_like(pos, -1)
    if play_rows.size:
        o2 = play_rows[np.lexsort((pos[play_rows], card[play_rows], group[play_rows]))]
        gc = group[o2] * CARD_VOCAB_SIZE + card[o2]
        run_start = np.r_[True, gc[1:] != gc[:-1]]
        first_pos_sorted = pos[o2][np.maximum.accumulate(np.where(run_start, np.arange(o2.size), 0))]
        first_pos[o2] = first_pos_sorted
    is_first = _pad(is_play & (first_pos == pos), group, pos, shape, False, bool)
    rank_mat = np.cumsum(is_first, axis=1) - 1
    rank = np.zeros_like(pos)
    rank[play_rows] = rank_mat[group[play_rows], pos[play_rows]]
    overflow = int((rank >= DECK_SLOTS).sum())
    rank = np.minimum(rank, DECK_SLOTS - 1)
    rank_onehot = np.zeros((n_groups, max_len, DECK_SLOTS), dtype=bool)
    rank_onehot[group[play_rows], pos[play_rows], rank[play_rows]] = True
    counts_cum = np.zeros((n_groups, max_len + 1, DECK_SLOTS), dtype=np.int16)
    counts_cum[:, 1:] = np.cumsum(rank_onehot, axis=1, dtype=np.int16)
    last_idx = np.full((n_groups, max_len + 1, DECK_SLOTS), -1, dtype=np.int16)
    marks = np.where(rank_onehot, np.arange(max_len, dtype=np.int16)[None, :, None], -1)
    last_idx[:, 1:] = np.maximum.accumulate(marks, axis=1)
    rank_card = np.zeros((n_groups, DECK_SLOTS), dtype=np.int64)
    firsts = is_play & (first_pos == pos)
    rank_card[group[firsts], rank[firsts]] = card[firsts]
    opp_counts = np.where(has_opp[:, None], counts_cum[og, j_c], 0).astype(np.int16)
    opp_last = np.where(has_opp[:, None], last_idx[og, j_c], -1).astype(np.int64)
    opp_cards = np.where(opp_counts > 0, rank_card[og], PAD_CARD).astype(np.int16)
    last_tick = t_mat[og[:, None], np.maximum(opp_last, 0)]
    opp_dt = np.where(opp_counts > 0, tick[:, None] - last_tick, 0).astype(np.int32)
    last_play_count = play_cumulative[og[:, None], np.clip(opp_last + 1, 0, max_len)]
    opp_since = np.where(opp_counts > 0, n_opp[:, None] - last_play_count, 0).astype(np.int16)
    event_pos = np.broadcast_to(np.arange(max_len, dtype=np.int64), shape)
    next_pos = np.where(play_event, event_pos, max_len)
    next_pos = np.minimum.accumulate(next_pos[:, ::-1], axis=1)[:, ::-1]
    next_card_mat = np.full((n_groups, max_len + 1), -1, dtype=np.int64)
    gathered_next = np.take_along_axis(card_mat, np.minimum(next_pos, max_len - 1), axis=1)
    next_card_mat[:, :max_len] = np.where(next_pos < max_len, gathered_next, -1)
    next_card = np.where(has_opp, next_card_mat[og, np.clip(n_opp_events, 0, max_len)], -1)
    result = arrays['result']
    win0 = result == 'victory'
    lose0 = result == 'defeat'
    outcome0 = np.where(win0, 2, np.where(lose0, 0, 1))
    outcome = np.where(side == 0, outcome0, 2 - outcome0).astype(np.int8)
    hs = arrays['hand_slots'].astype(np.int64)
    found = (hs == label[:, None]) & is_play[:, None]
    known = (hs >= 0).any(axis=1)
    slot_index = np.where(is_play & found.any(axis=1), found.argmax(axis=1), -1)
    bad = int((is_play & ((slot_index >= 0) != known)).sum())
    if bad:
        raise ValueError(f"{bad} samples break 'hand_slots known <=> label in hand' (docs/DATA_SPEC.md)")
    sample_lay = _group_layout(key, tick) if landing_timeline else lay
    if 'public_play_counts' in arrays:
        n_self, n_opp = arrays['public_play_counts'].T
        deck_counts = arrays['public_deck_counts']
        opp_cards, opp_counts = (arrays['public_opp_cards'], arrays['public_opp_counts'])
        opp_dt, opp_since = (arrays['public_opp_dt'], arrays['public_opp_since'])
    return {'group': sample_lay['group'], 'pos': sample_lay['pos'], 'order': sample_lay['order'], 'starts': sample_lay['starts'], 'lens': sample_lay['lens'], 'e_self': e_self.astype(np.float32), 'e_opp': e_opp.astype(np.float32), 'n_self': n_self, 'n_opp': n_opp.astype(np.int16), 'deck_counts': deck_counts.astype(np.int16), 'opp_cards': opp_cards, 'opp_counts': opp_counts, 'opp_dt': opp_dt, 'opp_since': opp_since, 'next_opp_card': next_card.astype(np.int16), 'outcome': outcome, 'slot_index': slot_index.astype(np.int8), 'label_card': card.astype(np.int16), 'label_cost': cost.astype(np.float32), 'phase': params.phase(tick).astype(np.int8), 'rank_overflow': np.asarray(overflow)}

@dataclass
class IlBatch:
    step_feats: Dict[str, torch.Tensor]
    step_cards: Dict[str, torch.Tensor]
    step_valid: Dict[str, torch.Tensor]
    positions: torch.Tensor
    target_action_kind: torch.Tensor
    target_slot: torch.Tensor
    target_card: torch.Tensor
    target_cell: torch.Tensor
    cell_mask: torch.Tensor
    ability_mask: torch.Tensor
    target_ability_slot: torch.Tensor
    target_opp_card: torch.Tensor
    target_result: torch.Tensor
    weight: torch.Tensor
    sample_index: torch.Tensor
    action_cell_mask: Optional[torch.Tensor] = None

    def to(self, device: torch.device, non_blocking: bool=False) -> 'IlBatch':

        def mv(x: torch.Tensor) -> torch.Tensor:
            return x.to(device, non_blocking=non_blocking)
        return IlBatch({k: mv(v) for k, v in self.step_feats.items()}, {k: mv(v) for k, v in self.step_cards.items()}, {k: mv(v) for k, v in self.step_valid.items()}, mv(self.positions), mv(self.target_action_kind), mv(self.target_slot), mv(self.target_card), mv(self.target_cell), mv(self.cell_mask), mv(self.ability_mask), mv(self.target_ability_slot), mv(self.target_opp_card), mv(self.target_result), mv(self.weight), mv(self.sample_index), None if self.action_cell_mask is None else mv(self.action_cell_mask))

    def digest(self) -> str:
        h = hashlib.sha256()
        for name in GROUP_ORDER:
            for t in (self.step_feats[name], self.step_cards[name], self.step_valid[name]):
                h.update(t.cpu().contiguous().numpy().tobytes())
        for t in (self.positions, self.target_action_kind, self.target_slot, self.target_card, self.target_cell, self.cell_mask, self.ability_mask, self.target_ability_slot, self.target_opp_card, self.target_result, self.weight, self.sample_index):
            h.update(t.cpu().contiguous().numpy().tobytes())
        if self.action_cell_mask is not None:
            h.update(self.action_cell_mask.cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

class IlSequenceData:

    def __init__(self, split: NpzSplit, cards: CardTable, params: ElixirOnlineParams, rules: CellRules, *, variant: str='noleak', play_weight: float=1.0) -> None:
        if variant not in VARIANTS:
            raise ValueError(f'variant must be one of {VARIANTS}')
        if cards.vocab_unmapped or cards.registry_unmapped:
            raise ValueError(f'card mapping misses: vocab {cards.vocab_unmapped}, registry {cards.registry_unmapped}')
        self.split = split
        self.cards = cards
        self.params = params
        self.rules = rules
        self.variant = variant
        self.play_weight = float(play_weight)
        self.a = split.arrays
        sample_weight = np.asarray(self.a.get('sample_weight', np.ones(split.n)), dtype=np.float32)
        if sample_weight.shape != (split.n,) or not np.isfinite(sample_weight).all() or np.any(sample_weight < 0):
            raise ValueError('sample_weight must be finite, non-negative, and shaped [N]')
        self.sample_weight = sample_weight * self.play_weight
        strict_same_tick = split.meta.get('sample_timing') == 'pre_action_at_source_tick' and 'action_tick' not in self.a
        self.pre = precompute_online(self.a, params, strict_same_tick=strict_same_tick)
        self.cell_table = rules.card_cell_table(cards)
        self.has_opp_deck = 'opp_deck_ids' in self.a
        sx, sy = self_frame_rows_cols(self.a['label_gx'], self.a['label_gy'], self.a['side'])
        self.label_cell = (sy * GRID_X + sx).astype(np.int64)
        lens = self.pre['lens']
        order, starts = (self.pre['order'], self.pre['starts'])
        self.group_replay = self.a['replay_index'].astype(np.int64)[order[starts]]
        self.n_groups = int(lens.size)

    @property
    def n(self) -> int:
        return self.split.n

    def episode(self, g: int) -> np.ndarray:
        start = int(self.pre['starts'][g])
        return self.pre['order'][start:start + int(self.pre['lens'][g])].astype(np.int64)

    def window(self, i: int, k: int) -> np.ndarray:
        g, p = (int(self.pre['group'][i]), int(self.pre['pos'][i]))
        start = int(self.pre['starts'][g])
        lo = max(0, p - k + 1)
        members = self.pre['order'][start + lo:start + p + 1].astype(np.int64)
        out = np.full(k, -1, dtype=np.int64)
        out[k - members.size:] = members
        return out

    def _tokens(self, idx: np.ndarray) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        a, pre, m = (self.a, self.pre, idx.size)
        tick = a['tick'][idx].astype(np.float64)
        side = a['side'][idx].astype(np.int64)
        scalar = a['scalar'][idx]
        feats: Dict[str, np.ndarray] = {}
        cards: Dict[str, np.ndarray] = {}
        valid: Dict[str, np.ndarray] = {}
        n_self = pre['n_self'][idx].astype(np.float64)
        n_opp = pre['n_opp'][idx].astype(np.float64)
        e_self = pre['e_self'][idx].astype(np.float64)
        glob = np.zeros((m, 1, 11), dtype=np.float32)
        glob[:, 0, 0] = np.minimum(tick, TICK_HORIZON) / TICK_HORIZON
        glob[:, 0, 1] = np.maximum(0.0, TICK_HORIZON - tick) / TICK_HORIZON
        glob[:, 0, 2] = pre['phase'][idx] / float(N_PHASES - 1)
        if self.variant == 'noleak':
            if 'native_self_elixir' in a:
                native_e_self = np.clip(a['native_self_elixir'][idx], 0.0, ELIXIR_CAP)
                glob[:, 0, 3] = native_e_self / ELIXIR_CAP
            else:
                native_e_self = e_self
                glob[:, 0, 3] = e_self / ELIXIR_CAP
            e_opp = pre['e_opp'][idx]
            if 'opp_elixir_known' in a:
                opp_known = np.asarray(a['opp_elixir_known'][idx], dtype=bool)
                if 'native_opp_elixir_estimate' in a:
                    e_opp = np.clip(a['native_opp_elixir_estimate'][idx], 0.0, ELIXIR_CAP)
                e_opp = np.where(opp_known, e_opp, 0.0)
            glob[:, 0, 4] = e_opp / ELIXIR_CAP
            glob[:, 0, 9] = np.log1p(n_self) / _LOG_COUNT
            glob[:, 0, 10] = np.log1p(n_opp) / _LOG_COUNT
        else:
            native_e_self = e_self
            glob[:, 0, 3] = scalar[:, 2]
            glob[:, 0, 4] = scalar[:, 3]
            glob[:, 0, 9] = scalar[:, 4]
            glob[:, 0, 10] = scalar[:, 5]
        if 'opp_elixir_known' in a:
            glob[:, 0, 5] = np.asarray(a['opp_elixir_known'][idx], dtype=bool)
        else:
            glob[:, 0, 5] = n_opp > 0
        glob[:, 0, 8] = scalar[:, 8]
        feats['GLOBAL'], cards['GLOBAL'] = (glob, np.zeros((m, 1), dtype=np.int64))
        valid['GLOBAL'] = np.ones((m, 1), dtype=bool)
        deck = a['deck_ids'][idx].astype(np.int64)
        costs = a['deck_costs'][idx].astype(np.float32)
        levels = a['deck_levels'][idx].astype(np.float32)
        hs = a['hand_slots'][idx].astype(np.int64)
        known = hs >= 0
        slot = np.clip(hs, 0, DECK_SLOTS - 1)
        h_card = np.where(known, np.take_along_axis(deck, slot, 1), PAD_CARD)
        h_cost = np.take_along_axis(costs, slot, 1)
        minimum_costs = np.asarray([minimum_play_cost(name, float('inf')) for name in self.cards.vocab], dtype=np.float32)
        affordability_cost = np.minimum(h_cost, minimum_costs[h_card])
        hand = np.zeros((m, HAND_SLOTS, 8), dtype=np.float32)
        hand[..., 0] = slot / float(DECK_SLOTS - 1)
        hand[..., 1] = h_card
        hand[..., 2] = h_cost / COST_SCALE
        if self.variant == 'noleak':
            hand[..., 3] = native_e_self[:, None] + 1e-06 >= affordability_cost
        else:
            hand[..., 3] = a['hand_afford'][idx] == 1
        hand[..., 4] = 1.0
        hand[..., 5] = np.take_along_axis(levels, slot, 1) / LEVEL_SCALE
        hand[..., 6] = self.cards.is_spell[h_card]
        hand[..., 7] = 1.0
        hand *= known[..., None]
        feats['HAND'], cards['HAND'], valid['HAND'] = (hand, h_card, known)
        dself = np.zeros((m, DECK_SLOTS, 6), dtype=np.float32)
        dself[..., 0] = deck
        dself[..., 1] = costs / COST_SCALE
        dself[..., 2] = levels / LEVEL_SCALE
        dself[..., 3] = np.log1p(pre['deck_counts'][idx].astype(np.float32)) / _LOG_COUNT
        in_hand = (hs[:, :, None] == np.arange(DECK_SLOTS)[None, None, :]) & known[:, :, None]
        dself[..., 4] = in_hand.any(axis=1)
        dself[..., 5] = 1.0
        feats['DECK_SELF'], cards['DECK_SELF'] = (dself, deck)
        valid['DECK_SELF'] = deck > PAD_CARD
        o_cards = pre['opp_cards'][idx].astype(np.int64)
        o_counts = pre['opp_counts'][idx].astype(np.float32)
        o_dt = pre['opp_dt'][idx].astype(np.float32)
        o_since = pre['opp_since'][idx].astype(np.float32)
        dopp = np.zeros((m, DECK_SLOTS, 6), dtype=np.float32)
        if self.has_opp_deck:
            odeck = a['opp_deck_ids'][idx].astype(np.int64)
            match = (o_cards[:, None, :] == odeck[:, :, None]) & (o_counts[:, None, :] > 0)
            seen = match.any(axis=2)
            r = match.argmax(axis=2)
            cnt = np.where(seen, np.take_along_axis(o_counts, r, 1), 0.0)
            dt = np.where(seen, np.take_along_axis(o_dt, r, 1), LAST_SEEN_SCALE)
            since = np.where(seen, np.take_along_axis(o_since, r, 1), 0.0)
            dopp[..., 0] = odeck
            dopp[..., 1] = seen
            dopp[..., 2] = np.log1p(cnt) / _LOG_COUNT
            dopp[..., 3] = np.minimum(dt, LAST_SEEN_SCALE) / LAST_SEEN_SCALE
            dopp[..., 4] = np.where(seen, np.minimum(since, CYCLE_LENGTH) / CYCLE_LENGTH, 0.0)
            dopp[..., 5] = 1.0
            feats['DECK_OPP'], cards['DECK_OPP'] = (dopp, odeck)
            valid['DECK_OPP'] = odeck > PAD_CARD
        else:
            rev = o_counts > 0
            dopp[..., 0] = o_cards
            dopp[..., 1] = rev
            dopp[..., 2] = np.log1p(o_counts) / _LOG_COUNT
            dopp[..., 3] = np.minimum(o_dt, LAST_SEEN_SCALE) / LAST_SEEN_SCALE
            dopp[..., 4] = np.minimum(o_since, CYCLE_LENGTH) / CYCLE_LENGTH
            dopp[..., 5] = rev
            dopp *= rev[..., None]
            feats['DECK_OPP'], cards['DECK_OPP'], valid['DECK_OPP'] = (dopp, o_cards * rev, rev)
        rec = a['recent'][idx].astype(np.int64)
        r_valid = rec[..., 0] >= 0
        r_card = np.where(r_valid, np.clip(rec[..., 1], 0, CARD_VOCAB_SIZE - 1), PAD_CARD)
        flip = side[:, None] == 1
        gx = np.where(flip, GRID_X - 1 - rec[..., 3], rec[..., 3])
        gy = np.where(flip, GRID_Y - 1 - rec[..., 4], rec[..., 4])
        ev = np.zeros((m, RECENT_EVENTS, 8), dtype=np.float32)
        ev[..., 0] = np.minimum(tick[:, None] - rec[..., 0], RECENT_DTICK_SCALE) / RECENT_DTICK_SCALE
        ev[..., 1] = r_card
        ev[..., 2] = rec[..., 2] == side[:, None]
        ev[..., 3] = (gx + 0.5) / GRID_X
        ev[..., 4] = (gy + 0.5) / GRID_Y
        ev[..., 5] = self.cards.is_spell[r_card]
        ev[..., 6] = 0.0
        ev[..., 7] = 1.0
        ev *= r_valid[..., None]
        feats['EVENT_RECENT'], cards['EVENT_RECENT'], valid['EVENT_RECENT'] = (ev, r_card, r_valid)
        for name in ('TOWER', 'ENTITY', 'PROJECTILE'):
            spec = GROUP_SPECS[name]
            lower = name.lower()
            f_key, v_key, c_key = (f'{lower}_features', f'{lower}_valid', f'{lower}_cards')
            if f_key not in a:
                feats[name] = np.zeros((m, spec.n_tokens, spec.n_features), dtype=np.float32)
                cards[name] = np.zeros((m, spec.n_tokens), dtype=np.int64)
                valid[name] = np.zeros((m, spec.n_tokens), dtype=bool)
                continue
            f_all = np.asarray(a[f_key])
            v_all = np.asarray(a.get(v_key), dtype=bool)
            expected_f = (self.n, spec.n_tokens, spec.n_features)
            expected_v = (self.n, spec.n_tokens)
            if f_all.shape != expected_f or v_all.shape != expected_v:
                raise ValueError(f'{f_key}/{v_key} shapes {f_all.shape}/{v_all.shape} != {expected_f}/{expected_v}')
            feats[name] = f_all[idx].astype(np.float32, copy=True)
            valid[name] = v_all[idx].copy()
            if c_key in a:
                c_all = np.asarray(a[c_key])
                if c_all.shape != expected_v:
                    raise ValueError(f'{c_key} shape {c_all.shape} != {expected_v}')
                cards[name] = np.where(v_all[idx], c_all[idx], PAD_CARD).astype(np.int64)
            elif spec.card_index is not None:
                cards[name] = np.where(v_all[idx], np.rint(f_all[idx, ..., spec.card_index]).astype(np.int64), PAD_CARD)
            else:
                cards[name] = np.zeros((m, spec.n_tokens), dtype=np.int64)
        return (feats, cards, valid)

    def build_batch(self, index: np.ndarray, weight: Optional[np.ndarray]=None) -> IlBatch:
        if torch is None:
            raise RuntimeError('PyTorch is required to build IL model batches')
        index = np.asarray(index, dtype=np.int64)
        if index.ndim != 2:
            raise ValueError('index must be [B, T]')
        b, t = index.shape
        flat = index.reshape(-1)
        real = flat >= 0
        safe = np.where(real, flat, 0)
        feats, cards, valid = self._tokens(safe)
        out_f, out_c, out_v = ({}, {}, {})
        for name in GROUP_ORDER:
            spec = GROUP_SPECS[name]
            v = valid[name] & real[:, None]
            out_f[name] = torch.from_numpy((feats[name] * v[..., None]).reshape(b, t, spec.n_tokens, spec.n_features))
            out_c[name] = torch.from_numpy((cards[name] * v).reshape(b, t, spec.n_tokens))
            out_v[name] = torch.from_numpy(v.reshape(b, t, spec.n_tokens))
        pre = self.pre
        if weight is None:
            weight = np.where(real, self.sample_weight[safe], 0.0).reshape(b, t)
        weight = np.where(real.reshape(b, t), weight, 0.0).astype(np.float32)
        label_card = pre['label_card'][safe].astype(np.int64)
        cell = np.where(real, self.label_cell[safe], -1)
        mask = self.cell_table[label_card] & real[:, None]
        action_kind = self.a.get('label_action_kind')
        if action_kind is None:
            action_kind = np.ones(self.n, dtype=np.int8)
        ability_slot = self.a.get('label_ability_slot')
        if ability_slot is None:
            ability_slot = np.full(self.n, -1, dtype=np.int8)
        action_kind = np.asarray(action_kind, dtype=np.int64)[safe]
        ability_slot = np.asarray(ability_slot, dtype=np.int64)[safe]
        if np.any(real & ((action_kind < 0) | (action_kind > 2))):
            raise ValueError('label_action_kind must be 0=wait, 1=play, or 2=ability')
        action_kind = np.where(real, action_kind, -1)
        ability_slot = np.where(real, ability_slot, -1)
        label_card = np.where(action_kind == 1, label_card, PAD_CARD)
        cell = np.where(action_kind == 1, cell, -1)
        m_ability = valid['ENTITY'] & (feats['ENTITY'][..., GROUP_SPECS['ENTITY'].column('ability_ready')] > 0.5)
        m_ability &= real[:, None]
        ability_rows = real & (action_kind == 2)
        if ability_rows.any() and (not m_ability[ability_rows].any(axis=1).all()):
            raise ValueError('ability action has no entity with a ready ability button')
        known_ability = real & (action_kind == 2) & (ability_slot >= 0)
        if known_ability.any() and (not m_ability[known_ability, ability_slot[known_ability]].all()):
            raise ValueError('ability label points to an entity without a ready ability button')

        def bt(x: np.ndarray, fill: int) -> torch.Tensor:
            return torch.from_numpy(np.where(real, x, fill).reshape(b, t).astype(np.int64))
        action_cell_mask = None
        if 'legal_cell_mask' in self.a:
            action_cell_mask = torch.from_numpy((np.asarray(self.a['legal_cell_mask'][safe], dtype=bool) & real[:, None, None]).reshape(b, t, HAND_SLOTS, N_CELLS))
        return IlBatch(step_feats=out_f, step_cards=out_c, step_valid=out_v, positions=torch.from_numpy(np.where(real, self.a['tick'][safe], 0).reshape(b, t).astype(np.float32)), target_action_kind=torch.from_numpy(action_kind.reshape(b, t)), target_slot=bt(np.where(action_kind == 1, pre['slot_index'][safe], -1), -1), target_card=bt(np.where(action_kind == 1, label_card, PAD_CARD), PAD_CARD), target_cell=bt(np.where(action_kind == 1, cell, -1), -1), cell_mask=torch.from_numpy(mask.reshape(b, t, N_CELLS)), ability_mask=torch.from_numpy(m_ability.reshape(b, t, ABILITY_SLOTS)), target_ability_slot=torch.from_numpy(ability_slot.reshape(b, t)), target_opp_card=bt(pre['next_opp_card'][safe].astype(np.int64), -1), target_result=bt(pre['outcome'][safe].astype(np.int64), -1), weight=torch.from_numpy(weight), sample_index=torch.from_numpy(np.where(real, flat, -1).reshape(b, t)), action_cell_mask=action_cell_mask)

    def describe(self) -> Dict[str, Any]:
        a, pre = (self.a, self.pre)
        known = (a['hand_slots'] >= 0).any(axis=1)
        return {'setting': self.split.setting, 'split': self.split.split, 'variant': self.variant, 'n': self.n, 'groups': self.n_groups, 'replays': int(np.unique(a['replay_index']).size), 'hand_known_rate': round(float(known.mean()), 6), 'slot_mappable_rate': round(float((pre['slot_index'] >= 0).mean()), 6), 'group_len': {'mean': round(float(pre['lens'].mean()), 3), 'median': float(np.median(pre['lens'])), 'p90': float(np.percentile(pre['lens'], 90)), 'max': int(pre['lens'].max())}, 'opp_rank_overflow': int(pre['rank_overflow']), 'sha256_16': self.split.sha256[:16], 'parity_status': PARITY_STATUS}

class NpzEpisodeDataset(Dataset):

    def __init__(self, data: IlSequenceData) -> None:
        self.data = data

    def __len__(self) -> int:
        return self.data.n_groups

    def __getitem__(self, g: int) -> np.ndarray:
        return self.data.episode(int(g))

    def item_replays(self) -> np.ndarray:
        return self.data.group_replay

class NpzWindowDataset(Dataset):

    def __init__(self, data: IlSequenceData, window: int) -> None:
        if window < 1:
            raise ValueError('window must be >= 1')
        self.data = data
        self.window = int(window)

    def __len__(self) -> int:
        return self.data.n

    def __getitem__(self, i: int) -> np.ndarray:
        return self.data.window(int(i), self.window)

    def item_replays(self) -> np.ndarray:
        return self.data.a['replay_index'].astype(np.int64)

class ReplayBatchSampler(Sampler):

    def __init__(self, item_replays: np.ndarray, batch_size: int, *, shuffle: bool=True, seed: int=0, drop_last: bool=False, shuffle_items: bool=False) -> None:
        if batch_size < 1:
            raise ValueError('batch_size must be >= 1')
        self.item_replays = np.asarray(item_replays, dtype=np.int64)
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.seed = int(seed)
        self.drop_last = drop_last
        self.shuffle_items = shuffle_items
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def ordered_items(self) -> np.ndarray:
        n = self.item_replays.size
        if not self.shuffle:
            return np.arange(n)
        rng = np.random.default_rng(self.seed + self.epoch)
        if self.shuffle_items:
            return rng.permutation(n)
        replays, inverse = np.unique(self.item_replays, return_inverse=True)
        rank = rng.permutation(replays.size)[inverse]
        return np.lexsort((np.arange(n), rank))

    def __iter__(self) -> Iterator[List[int]]:
        items = self.ordered_items()
        for start in range(0, items.size, self.batch_size):
            chunk = items[start:start + self.batch_size]
            if self.drop_last and chunk.size < self.batch_size:
                return
            yield chunk.tolist()

    def __len__(self) -> int:
        n = self.item_replays.size
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)

class IlCollate:

    def __init__(self, data: IlSequenceData, mode: str='episode', mid_supervision: float=0.0, pad_multiple: int=16) -> None:
        if mode not in SEQUENCE_MODES:
            raise ValueError(f'mode must be one of {SEQUENCE_MODES}')
        self.data = data
        self.mode = mode
        self.mid_supervision = float(mid_supervision)
        self.pad_multiple = max(1, int(pad_multiple))

    def __call__(self, items: Sequence[np.ndarray]) -> IlBatch:
        t = max((int(x.size) for x in items))
        if self.mode == 'episode':
            t = -(-t // self.pad_multiple) * self.pad_multiple
        index = np.full((len(items), t), -1, dtype=np.int64)
        for row, x in enumerate(items):
            if self.mode == 'window':
                index[row, t - x.size:] = x
            else:
                index[row, :x.size] = x
        real = index >= 0
        safe_index = np.maximum(index, 0)
        weight = np.where(real, self.data.sample_weight[safe_index], 0.0)
        if self.mode == 'window':
            mid = np.zeros_like(weight)
            mid[:, :-1] = self.mid_supervision
            mid[:, -1] = 1.0
            weight = weight * mid
        return self.data.build_batch(index, weight)

def iterate_batches(data: IlSequenceData, *, mode: str, batch_size: int, window: int, shuffle: bool, seed: int, epoch: int=0, mid_supervision: float=0.0) -> Iterator[IlBatch]:
    dataset = NpzEpisodeDataset(data) if mode == 'episode' else NpzWindowDataset(data, window)
    sampler = ReplayBatchSampler(dataset.item_replays(), batch_size, shuffle=shuffle, seed=seed, shuffle_items=mode == 'window')
    sampler.set_epoch(epoch)
    collate = IlCollate(data, mode, mid_supervision)
    for batch_ids in sampler:
        yield collate([dataset[i] for i in batch_ids])

def flatten_tokens(step_feats: Mapping[str, torch.Tensor]) -> torch.Tensor:
    parts = []
    for name in GROUP_ORDER:
        x = step_feats[name]
        pad = MAX_FEATURES - x.shape[-1]
        parts.append(torch.nn.functional.pad(x, (0, pad)))
    return torch.cat(parts, dim=2)
__all__ = ['CardTable', 'CellRules', 'IlBatch', 'IlCollate', 'IlSequenceData', 'NpzEpisodeDataset', 'NpzSplit', 'NpzWindowDataset', 'PARITY_STATUS', 'ReplayBatchSampler', 'SEQUENCE_MODES', 'SETTINGS', 'SPLITS', 'VARIANTS', 'elixir_params_path', 'expected_hashes', 'find_repo_roots', 'fit_cell_rules', 'flatten_tokens', 'iterate_batches', 'load_split', 'play_matrices', 'precompute_online', 'registry_path', 'resolve_data_root', 'self_frame_rows_cols', 'sha256_file']
