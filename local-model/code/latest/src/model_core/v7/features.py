from __future__ import annotations
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
import numpy as np
from model_core.nn import schema_sfnet_v1 as S
from model_core.v7 import vocab as V
FEATURES_VERSION = 'features-v7.r1'
ROOT = Path(__file__).resolve().parents[3]
TILE = 1000
ARENA_W, ARENA_H = (18000, 32000)
HALF_W, HALF_H = (ARENA_W // 2, ARENA_H // 2)
ELIXIR_UNIT = 10000
ELIXIR_CAP = 100000
ELIXIR_START = 60000
DISPATCH = 20
DEPLOY_OPENS = 90
OVERTIME_TICK = 3600
BATTLE_END_TICK = 6000
ID_CLASS_DIVISOR = 1000000
FAMILY_AREA, FAMILY_PROJECTILE, FAMILY_CHARACTER = (3, 4, 5)
INT32_MIN, INT32_MAX = (-2 ** 31, 2 ** 31 - 1)
INT16_MIN, INT16_MAX = (-32768, 32767)
STATE_UNDERGROUND = 6
EVT_PLAY, EVT_ABILITY = (1, 2)
ST_ACCEPTED, ST_REJECTED, ST_NOT_REACHED = (0, 1, 2)
STATUS_CODES = {'accepted': ST_ACCEPTED, 'rejected': ST_REJECTED, 'not_reached': ST_NOT_REACHED}
WORLD_TOWER_XY = ((9000, 3000), (3500, 6500), (14500, 6500), (9000, 29000), (3500, 25500), (14500, 25500))
KING_SLOT = (0, 3)
MIRROR_KEYS = frozenset({'mirror'})
SPIRIT_EMPRESS_KEYS = frozenset({'spiritempress', 'mergemaiden', 'mergemaidenmounted'})
MINIMUM_PLAY_COST_KEYS = SPIRIT_EMPRESS_KEYS
CHAMPION_KEYS = frozenset({'archerqueen', 'barbarianking', 'bossbandit', 'goblinstein', 'goldenknight', 'littleprince', 'mightyminer', 'monk', 'skeletonking'})
ELIXIR_COLLECTOR_PREFIX = 'ElixirCollector'
ELIXIR_GOLEM_PREFIX = 'ElixirGolem'

class FeatureError(ValueError):
    pass

def rate(t: int) -> int:
    return 178 if t < 2400 else 357 if t < 4800 else 537

def multiplier(t: int) -> int:
    return 1 if t < 2400 else 2 if t < 4800 else 3

def generated(t0: int, t1: int) -> int:
    total, t = (0, int(t0))
    t1 = int(t1)
    for boundary, r in ((2400, 178), (4800, 357), (1 << 40, 537)):
        if t >= t1:
            break
        if t < boundary:
            stop = min(boundary, t1)
            total += r * (stop - t)
            t = stop
    return total

def to_view(x, y, owner: int):
    return (x, y) if owner == 0 else (ARENA_W - x, ARENA_H - y)

def tile_of(x: int, y: int) -> Tuple[int, int]:
    return (min(17, max(0, int(x) // TILE)), min(31, max(0, int(y) // TILE)))

def _valid_coord(v) -> bool:
    return v is not None and v != INT32_MIN

def _clip16(v: int) -> int:
    return max(INT16_MIN, min(INT16_MAX, int(v)))

def half_world(v: Optional[int]) -> int:
    if not _valid_coord(v):
        return INT16_MIN
    return _clip16(int(v) >> 1)

def half_view(xv, yv, side: int) -> Tuple[int, int]:
    if not (_valid_coord(xv) and _valid_coord(yv)):
        return (INT16_MIN, INT16_MIN)
    xw, yw = to_view(int(xv), int(yv), side)
    x2, y2 = (int(xw) >> 1, int(yw) >> 1)
    if side == 1:
        x2, y2 = (HALF_W - x2, HALF_H - y2)
    return (_clip16(x2), _clip16(y2))

def load_ability_costs(path: Optional[Path]=None) -> Dict[str, int]:
    path = Path(path or ROOT / 'native-v7' / 'ability_costs.json')
    doc = json.loads(path.read_text())
    return {str(k): int(v['elixir']) for k, v in doc['units'].items()}

def load_motion(path: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    if path is None or not Path(path).is_file():
        return {}
    doc = json.loads(Path(path).read_text())
    table = doc.get('objects', doc.get('motion', doc))
    return {str(k): dict(v) for k, v in table.items() if isinstance(v, dict)}

@dataclass(frozen=True)
class DeckCard:
    card: int
    base: int
    form: int
    level: int
    cost: int
    key: str
    evo_cycle: Optional[int]
    champion: bool

@dataclass
class GameContext:
    side: int
    deck: Tuple[DeckCard, ...]
    tower_uid: Tuple[int, ...]
    tower_obj: Tuple[int, ...]
    tower_max_hp: Tuple[int, ...]
    cards: V.CardVocab
    objects: V.ObjectVocab
    ability_costs: Mapping[str, int]
    motion: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    population: int = 0
    profile: str = 'engine'
    stats: Counter = field(default_factory=Counter)
    asset_names: Mapping[int, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.side not in (0, 1):
            raise FeatureError(f'side {self.side}')
        if len(self.deck) != S.DECK_SLOTS:
            raise FeatureError(f'deck has {len(self.deck)} cards')
        if len(self.tower_uid) != 6:
            raise FeatureError('tower_uid needs the six world slots')
        self.ability_units = frozenset(self.ability_costs)
        self._king_uid = (int(self.tower_uid[KING_SLOT[0]]), int(self.tower_uid[KING_SLOT[1]]))

    def object_id(self, name: Optional[str], where: str='policy') -> int:
        oid = self.objects.ids.get(str(name)) if name else None
        if oid is None or oid < 2:
            self.stats[f'object_unknown_{where}' if name else f'object_name_missing_{where}'] += 1
            return 1
        return oid

    @staticmethod
    def deck_card(cards: V.CardVocab, card_id: int, level: int) -> DeckCard:
        base = cards.base_id(card_id)
        form = cards.form(card_id)
        cost = cards.elixir(card_id)
        if cost is None:
            raise FeatureError(f"card {card_id} ({cards.entry(card_id)['key']}) has no static elixir")
        key = str(cards.entry(base)['key'])
        cycle = cards.entry(card_id).get('evo_cycle')
        if form == V.FORM_EVO and cycle is None:
            raise FeatureError(f"card {card_id} ({cards.entry(card_id)['key']}): evo_cycle is not frozen (card_vocab_v7.json; part D freeze --evo-cycle-from)")
        return DeckCard(card=int(card_id), base=int(base), form=int(form), level=int(level), cost=int(cost), key=key, evo_cycle=None if cycle is None else int(cycle), champion=key in CHAMPION_KEYS)

def world_tower_slots(towers: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    if len(towers) != 6:
        raise FeatureError(f'{len(towers)} towers')
    out: List[Optional[Mapping[str, Any]]] = [None] * 6
    for t in towers:
        cand = [k for k in range(6) if (k < 3) == (int(t['owner']) == 0)]
        k = min(cand, key=lambda k: (int(t['x']) - WORLD_TOWER_XY[k][0]) ** 2 + (int(t['y']) - WORLD_TOWER_XY[k][1]) ** 2)
        if out[k] is not None:
            raise FeatureError(f'two towers in world slot {k}')
        out[k] = t
    return out

@dataclass
class Event:
    owner: int
    idx: int
    kind: int
    tap: int
    D: int
    deck: int = -1
    card: int = -1
    x: int = 0
    y: int = 0
    cost: int = -1
    el: int = 0
    card_vis: int = -1
    cgid: int = -1
    caster_name: Optional[str] = None
    pd: Optional[int] = None
    status: Optional[int] = None
    base: int = -1

@dataclass
class FirstSeen:
    uid: int
    owner: int
    family: int
    born: int
    bx: int
    by: int
    btx: int
    bty: int
    src_birth: int
    play_index: int
    birth_observed: bool
    asset: Any = None
    root: int = 0

class PublicHistory:

    def __init__(self, ctx: GameContext):
        self.ctx = ctx
        self.side = ctx.side
        self.t = 0
        self.events: Dict[Tuple[int, int], Event] = {}
        self.own_taps: List[Event] = []
        self.accepted_plays: Dict[int, List[Event]] = {0: [], 1: []}
        self.opp_cycle_list: List[int] = []
        self.opp_commands: List[Dict[str, Any]] = []
        self.first_seen: Dict[int, FirstSeen] = {}
        self.root_born: Dict[Tuple[int, int], int] = {}
        self.present: set = set()
        self.last_read: Optional[int] = None
        self._next_idx = 0
        self.opp_elixir_public = ELIXIR_START
        self.opp_elixir_lower_bound = False
        self._opp_spend: Dict[int, int] = {}

    def advance(self, t: int) -> None:
        t = int(t)
        if t < self.t:
            raise FeatureError(f'history moved back in time ({self.t} -> {t})')
        e = self.opp_elixir_public
        for tick in range(self.t, t):
            e = min(ELIXIR_CAP, max(0, e - self._opp_spend.pop(tick, 0)) + rate(tick))
        self.opp_elixir_public = e
        self.t = t

    def on_own_tap(self, tap: int, kind: int, deck: int, cgid: Optional[int], x: int, y: int, cost_fixed: int, *, source_index: Optional[int]=None, D: Optional[int]=None, card: int=-1, el: int=0, card_vis: int=-1, caster_name: Optional[str]=None, pd: Optional[int]=None) -> int:
        idx = self._next_idx if source_index is None else int(source_index)
        self._next_idx = max(self._next_idx, idx + 1)
        key = (self.side, idx)
        if key in self.events:
            raise FeatureError(f'own event {idx} registered twice')
        ev = Event(owner=self.side, idx=idx, kind=int(kind), tap=int(tap), D=int(tap + DISPATCH if D is None else D), deck=-1 if deck is None else int(deck), card=int(card), x=int(x), y=int(y), cost=int(cost_fixed), el=int(el), card_vis=int(card_vis), cgid=-1 if cgid is None else int(cgid), caster_name=caster_name, pd=pd)
        if ev.kind == EVT_PLAY and 0 <= ev.deck < S.DECK_SLOTS:
            ev.base = self.ctx.deck[ev.deck].base
        self.events[key] = ev
        self.own_taps.append(ev)
        return idx

    def set_own_D(self, idx: int, D: int) -> None:
        self.events[self.side, int(idx)].D = int(D)

    def on_opp_command(self, tap: int, kind: int, card_gid: Optional[int], x: int, y: int, pd: Optional[int], cgid: Optional[int], *, source_index: Optional[int]=None, seen: Optional[int]=None) -> None:
        self.opp_commands.append({'tap': int(tap), 'kind': int(kind), 'card_gid': card_gid, 'x': int(x), 'y': int(y), 'pd': pd, 'cgid': cgid, 'source_index': source_index, 'seen': self.t if seen is None else int(seen)})

    def on_dispatch(self, owner: int, D: int, kind: int, card: int, deck: int, x: int, y: int, pd: Optional[int], cost: int, status: int, *, source_index: Optional[int]=None, tap: Optional[int]=None, el: Optional[int]=None, card_vis: Optional[int]=None, cgid: Optional[int]=None, caster_name: Optional[str]=None) -> None:
        owner, D, kind, status = (int(owner), int(D), int(kind), int(status))
        key = (owner, int(source_index)) if source_index is not None else None
        ev = self.events.get(key) if key is not None else None
        if ev is None:
            if owner == self.side and key is None:
                raise FeatureError('own dispatch without its tap index')
            idx = int(source_index) if source_index is not None else -(len(self.events) + 1)
            ev = Event(owner=owner, idx=idx, kind=kind, tap=int(D - DISPATCH if tap is None else tap), D=D, deck=-1 if deck is None else int(deck), card=int(card), x=int(x), y=int(y), cost=int(cost), cgid=-1 if cgid is None else int(cgid), caster_name=caster_name, pd=pd)
            self.events[owner, idx] = ev
        ev.D = D
        ev.status = status
        ev.pd = pd if pd is not None else ev.pd
        if el is not None:
            ev.el = int(el)
        if card_vis is not None:
            ev.card_vis = int(card_vis)
        if owner != self.side:
            ev.cost = int(cost)
        if kind == EVT_PLAY:
            cv = ev.card_vis if ev.card_vis >= 0 else ev.card
            if owner == self.side and 0 <= ev.deck < S.DECK_SLOTS:
                ev.base = self.ctx.deck[ev.deck].base
            elif cv >= 0:
                ev.base = self.ctx.cards.base_id(cv)
        if status == ST_ACCEPTED and kind == EVT_PLAY:
            plays = self.accepted_plays[owner]
            plays.append(ev)
            plays.sort(key=lambda e: (e.D, e.idx))
            if owner != self.side and ev.base >= 0:
                self.opp_cycle_list.append(ev.base)
        if status == ST_ACCEPTED and owner != self.side:
            spend = max(0, int(cost)) * ELIXIR_UNIT
            if spend:
                if D < self.t:
                    raise FeatureError(f'opponent dispatch at D={D} fed after advance({self.t})')
                self._opp_spend[D] = self._opp_spend.get(D, 0) + spend

    def _first(self, uid: int, rec: FirstSeen) -> None:
        self.first_seen[uid] = rec
        p = rec.play_index
        if p is not None and p >= 0:
            k = (rec.owner, p)
            if k not in self.root_born:
                self.root_born[k] = rec.born
            rec.root = int(rec.born == self.root_born[k])

    def observe_births(self, records: Iterable[Mapping[str, Any]]) -> None:
        for r in sorted(records, key=lambda r: (int(r['born']), int(r['id']))):
            uid = int(r['id'])
            if uid in self.first_seen:
                continue
            if int(r['born']) > self.t:
                raise FeatureError(f"birth of {uid} at {r['born']} fed before advance({r['born']}) (now {self.t})")
            self._first(uid, FirstSeen(uid=uid, owner=int(r['owner']), family=int(r['family']), born=int(r['born']), bx=int(r['bx']), by=int(r['by']), btx=int(r['btx']), bty=int(r['bty']), src_birth=int(r['src_birth']), play_index=int(r['play_birth']), birth_observed=True, asset=r.get('asset_first')))

    def observe_objects(self, t: int, obs: Mapping[str, Any], contiguous: bool=True) -> None:
        side = self.side
        seen = set()
        for row in list(obs.get('towers', [])) + list(obs.get('units', [])):
            uid = int(row['id'])
            seen.add(uid)
            owner = side if row.get('side') == 'self' else 1 - side
            name = unit_name(row, self.ctx)
            if owner != side and name and str(name).startswith(ELIXIR_COLLECTOR_PREFIX):
                self.opp_elixir_lower_bound = True
            if uid in self.first_seen:
                continue
            family = int(row.get('family', uid // ID_CLASS_DIVISOR))
            has_born = row.get('born') is not None and int(row['born']) >= 0
            born = int(row['born']) if has_born else int(t)
            bxv, byv = (row.get('bx'), row.get('by')) if has_born else (row.get('x'), row.get('y'))
            bx, by = _world(bxv, byv, side)
            if family == FAMILY_PROJECTILE:
                tb = (row.get('btx'), row.get('bty')) if has_born and 'btx' in row else (row.get('tx'), row.get('ty'))
                btx, bty = _world(tb[0], tb[1], side)
            else:
                btx = bty = INT32_MIN
            src = row.get('src_birth') if has_born else row.get('source_id')
            pidx = row.get('play_index')
            self._first(uid, FirstSeen(uid=uid, owner=owner, family=family, born=born, bx=bx, by=by, btx=btx, bty=bty, src_birth=-1 if src is None else int(src), play_index=-1 if pidx is None else int(pidx), birth_observed=bool(has_born or contiguous), asset=name or self.ctx.asset_names.get(_int_or_none(row.get('asset_id')))))
        for uid in self.present - seen:
            self.on_object_gone(uid, t)
        self.present = seen
        self.last_read = int(t)

    def on_object_gone(self, uid: int, t: int) -> None:
        rec = self.first_seen.get(uid)
        if rec is not None and rec.owner == self.side and isinstance(rec.asset, str) and rec.asset.startswith(ELIXIR_GOLEM_PREFIX):
            self.opp_elixir_lower_bound = True

    def own_pending(self, t: Optional[int]=None) -> List[Event]:
        t = self.t if t is None else int(t)
        return sorted((e for e in self.own_taps if e.tap < t <= e.D), key=lambda e: (e.tap, e.idx))

    def own_accepted_plays(self, before: int) -> List[Event]:
        return [e for e in self.accepted_plays[self.side] if e.D < before]

    def slot_plays(self, deck: int, before: int) -> int:
        return sum((1 for e in self.own_accepted_plays(before) if e.deck == deck))

    def last_own_play_status(self, deck: int, before: int) -> Optional[int]:
        cand = [e for e in self.own_taps if e.kind == EVT_PLAY and e.deck == deck and (e.status is not None) and (e.D < before)]
        return max(cand, key=lambda e: (e.D, e.idx)).status if cand else None

    def mirror_reference(self, before: int, extra: Sequence[Event]=()) -> Optional[int]:
        plays = list(self.own_accepted_plays(before)) + list(extra)
        plays.sort(key=lambda e: (e.D, e.idx))
        for e in reversed(plays):
            dc = self.ctx.deck[e.deck] if 0 <= e.deck < S.DECK_SLOTS else None
            if dc is None or dc.key in MIRROR_KEYS:
                continue
            return e.cost
        return None

    def play_event(self, owner: int, p: int, t: Optional[int]=None) -> int:
        t = self.t if t is None else int(t)
        plays = [e for e in self.accepted_plays[owner] if e.D < t]
        return plays[p].idx if 0 <= p < len(plays) else -1

def _world(xv, yv, side: int) -> Tuple[int, int]:
    if not (_valid_coord(xv) and _valid_coord(yv)):
        return (INT32_MIN, INT32_MIN)
    x, y = to_view(int(xv), int(yv), side)
    return (int(x), int(y))

def own_form_state(form: int, evo_cycle: Optional[int], n_j: int) -> Tuple[int, int, int]:
    if form == V.FORM_HERO:
        return (1, 0, 0)
    if form == V.FORM_EVO:
        if evo_cycle is None:
            raise FeatureError('evo_cycle not frozen')
        c = int(evo_cycle)
        phase = int(n_j) % (c + 1)
        return (0, phase + 1, int(phase == c))
    return (0, 0, 0)

def form_bits(form: int, evo_cycle: Optional[int], n_j: int) -> int:
    hero, counter, evolved = own_form_state(form, evo_cycle, n_j)
    return evolved & 1 | hero << 1 | counter << 7

def el_bits(hero: int, evolved: int) -> int:
    return (1 if evolved else 0) | (2 if hero else 0)

def hand_cost(card: DeckCard, raw_fixed: Optional[int], hist: PublicHistory, t: int, extra_plays: Sequence[Event]=()) -> int:
    if card.key in SPIRIT_EMPRESS_KEYS:
        if raw_fixed is None:
            return -1
        return 6 if int(raw_fixed) // ELIXIR_UNIT >= 6 else 3
    if card.key in MIRROR_KEYS:
        ref = hist.mirror_reference(t, extra_plays)
        return 1 + (ref if ref is not None and ref >= 0 else 0)
    return card.cost

def minimum_play_cost(card: DeckCard, cost: int) -> int:
    if card.key in MINIMUM_PLAY_COST_KEYS:
        return min(cost, 3)
    return cost

def card_visible(cards: V.CardVocab, card: int, el: int) -> int:
    form = V.FORM_HERO if el & 2 else V.FORM_EVO if el & 1 else V.FORM_BASE
    base = cards.base_id(card)
    try:
        return cards.form_id(base, form)
    except V.VocabError:
        return base

def crowns_from_hp(hp_world: Sequence[int]) -> Tuple[int, int]:

    def side(k, p1, p2):
        return 3 if hp_world[k] <= 0 else int(hp_world[p1] <= 0) + int(hp_world[p2] <= 0)
    return (side(3, 4, 5), side(0, 1, 2))

def tower_hp_world(obs: Mapping[str, Any], ctx: GameContext) -> Tuple[List[int], List[bool]]:
    by_id = {int(r['id']): r for r in obs.get('towers', []) if r.get('id') is not None}
    hp, present = ([], [])
    for uid in ctx.tower_uid:
        r = by_id.get(int(uid))
        present.append(r is not None)
        hp.append(max(0, int(r.get('hp') or 0)) if r is not None else 0)
    return (hp, present)

def ability_bits(row: Mapping[str, Any], owner: int, obs: Mapping[str, Any], ctx: GameContext, king_alive: Sequence[bool], battle_over: bool) -> Tuple[bool, bool]:
    player = obs['self'] if owner == ctx.side else obs.get('opp', {})
    slots = player.get('ab_slots') or []
    pi = row.get('play_index')
    if pi is None:
        return (False, False)
    for k, slot in enumerate(slots):
        if not slot or not slot.get('card'):
            continue
        unit_uids = slot.get('unit_uids')
        if unit_uids is None:
            same_unit = slot.get('unit_index') == pi
        else:
            same_unit = row.get('id') in unit_uids
        if not same_unit:
            continue
        if 'ab_match' in row:
            match = bool(int(row['ab_match']) >> k & 1)
        else:
            match = bool(slot.get('card_match')) and str(row.get('name')) in ctx.ability_units
        if not match or int(row.get('ab_lock', 0)) != 0:
            continue
        mask = int(player.get('ab_block_mask') or 0)
        ready = not battle_over and bool(king_alive[owner]) and (int(slot.get('cooldown', 1)) <= 0) and (int(slot.get('uses', 0)) != 0) and (int(slot.get('ab_ad', 0) or 0) != 0) and (int(row.get('ab_busy', 0)) == 0) and (int(row.get('uflags', 0)) & mask == 0)
        return (True, bool(ready))
    return (False, False)

def spawn_link(rec: Optional[FirstSeen], hist: PublicHistory, play_index: Optional[int]=None, owner: Optional[int]=None, plays: Optional[Dict[int, List[Event]]]=None) -> Tuple[int, int]:
    if rec is None:
        return (-1, 0)
    p = rec.play_index if play_index is None else int(play_index)
    o = rec.owner if owner is None else int(owner)
    if p is None or p < 0:
        return (-1, 0)
    if plays is None:
        sev = hist.play_event(o, p)
    else:
        lst = plays.get(o)
        if lst is None:
            lst = plays[o] = [e for e in hist.accepted_plays[o] if e.D < hist.t]
        sev = lst[p].idx if 0 <= p < len(lst) else -1
    return (sev, int(bool(rec.root) and rec.play_index == p and (rec.owner == o)))

def _int_or_none(v) -> Optional[int]:
    try:
        return None if v is None else int(v)
    except (TypeError, ValueError):
        return None

def projectile_group_last_offsets(units: Sequence[Mapping[str, Any]], born: Any=None) -> Dict[int, int]:
    return {int(u['id']): V.snapshot_group_last_offset(u, units, born) for u in units if int(u['id']) // ID_CLASS_DIVISOR == FAMILY_PROJECTILE}

def opp_cycle(hist: PublicHistory, t: Optional[int]=None) -> Tuple[Optional[List[int]], Optional[int], Optional[List[int]], bool]:
    t = hist.t if t is None else int(t)
    seq = [e.base for e in hist.accepted_plays[1 - hist.side] if e.D < t and e.base >= 0]
    return fifo_cycle(seq)

def fifo_cycle(seq: Sequence[int]):
    revealed: List[int] = []
    for b in seq:
        if b not in revealed:
            revealed.append(b)
    if len(seq) < 4:
        return (None, None, None, False)
    queue = list(seq[-4:])
    hand = [b for b in revealed if b not in queue] if len(revealed) >= 8 else None
    return (queue, queue[0], hand, True)
ELIXIR_BONUS_SLACK = ELIXIR_UNIT

def elixir_bonus_slack(units: Iterable[Mapping[str, Any]], side: int, ctx: Optional['GameContext']=None) -> int:
    for u in units:
        if u.get('side') == 'self':
            continue
        name = u.get('name') or (unit_name(u, ctx) if ctx is not None else None)
        if name and str(name).startswith(ELIXIR_GOLEM_PREFIX):
            return ELIXIR_BONUS_SLACK
    return 0

def projected_mana(t: int, elixir: int, pending: Sequence[Event], slack: int=0) -> int:
    mana = min(ELIXIR_CAP, int(elixir) + generated(t, t + DISPATCH) + int(slack))
    for e in pending:
        mana -= max(0, e.cost) * ELIXIR_UNIT
    return mana

def ability_legal(uid: int, cost: Optional[int], t: int, elixir: int, pending: Sequence[Event], mana: Optional[int]=None) -> bool:
    if cost is None or int(cost) < 0:
        return False
    for e in pending:
        if e.kind == EVT_ABILITY and e.cgid >= 0 and (int(e.cgid) == int(uid)):
            return False
    if mana is None:
        mana = projected_mana(t, elixir, pending)
    return mana >= int(cost) * ELIXIR_UNIT

def battle_decided(t: int, crowns: Sequence[int]) -> bool:
    return max(int(crowns[0]), int(crowns[1])) >= 3 or (int(t) >= OVERTIME_TICK and int(crowns[0]) != int(crowns[1]))

def decided_at_landing(t: int, crowns: Sequence[int]) -> bool:
    return bool(S.play_landing_decided(np.asarray([int(t)]), np.asarray([[int(crowns[0]), int(crowns[1])]]))[0])
assert DISPATCH == S.PLAY_DISPATCH and OVERTIME_TICK == S.PLAY_OVERTIME_TICK and (BATTLE_END_TICK == S.PLAY_BATTLE_END_TICK)

def legal_at_dispatch(card: DeckCard, deck: int, t: int, elixir: int, pending: Sequence[Event], hist: PublicHistory, raw_fixed: int, slack: int=0, decided: bool=False) -> bool:
    landing = t + DISPATCH
    if landing < DEPLOY_OPENS or decided:
        return False
    mana = projected_mana(t, elixir, pending, slack)
    pend_decks = set()
    for e in pending:
        if e.kind == EVT_PLAY and e.deck >= 0:
            pend_decks.add(e.deck)
    if deck in pend_decks:
        return False
    pend_plays = [e for e in pending if e.kind == EVT_PLAY]
    cost = hand_cost(card, raw_fixed, hist, t, extra_plays=pend_plays)
    if cost < 0:
        return False
    return mana >= minimum_play_cost(card, cost) * ELIXIR_UNIT
ROW_POLICY_COLUMNS = ('tick', 'elixir', 'opp_elixir', 'crowns', 'multiplier', 'hand_deck', 'hand_cost', 'hand_flags', 'hand_evo', 'next_deck', 'queue', 'tower_hp', 'tower_flags', 'n_ent', 'n_obj')

def card_cell_class(card: 'DeckCard', is_spell: bool) -> int:
    return S.card_cell_class(card.key, bool(is_spell))

def cell_tower_bits(tower_flags: Sequence[int]) -> int:
    return int(S.cell_tower_bits(np.asarray([list(tower_flags)]))[0])

def cell_legal(card_class: int, tower_flags: Sequence[int]) -> np.ndarray:
    return S.cell_mask_bank()[int(card_class) * S.CELL_TOWER_STATES + cell_tower_bits(tower_flags)]

@dataclass
class RowResult:
    row: Dict[str, Any]
    ent: np.ndarray
    obj: np.ndarray
    ready_uids: List[int]
    audit: Dict[str, Any]
    truncated: Tuple[int, int] = (0, 0)
    legal_uids: List[int] = field(default_factory=list)

def row_from_obs(obs: Mapping[str, Any], hist: PublicHistory, ctx: GameContext, battle_over: Optional[bool]=None) -> RowResult:
    side = ctx.side
    t = int(obs['tick'])
    if t != hist.t:
        raise FeatureError(f'row at {t} but history at {hist.t} (call advance(t) first)')
    me, foe = (obs['self'], obs.get('opp', {}))
    if 'elixir_fixed' not in me:
        raise FeatureError('obs.self.elixir_fixed missing')
    elixir = int(me['elixir_fixed'])
    opp_elixir = int(foe['elixir_fixed']) if foe.get('elixir_fixed') is not None else -1
    if battle_over is None:
        battle_over = bool(obs.get('battle_over', False))
    hp_w, present_w = tower_hp_world(obs, ctx)
    king_alive = (hp_w[KING_SLOT[0]] > 0, hp_w[KING_SLOT[1]] > 0)
    c0, c1 = crowns_from_hp(hp_w)
    crowns = (c0, c1) if side == 0 else (c1, c0)
    perm = S.SELF_SLOT[side]
    tower_hp = [hp_w[k] for k in perm]
    tower_flags = []
    for k in perm:
        f = (S.TF_PRESENT if present_w[k] else 0) | (S.TF_DESTROYED if hp_w[k] <= 0 else 0)
        if k in KING_SLOT and present_w[k] and (hp_w[k] < int(ctx.tower_max_hp[k])):
            f |= S.TF_ACTIVATED
        tower_flags.append(f)
    pending = hist.own_pending(t)
    decided = battle_decided(t, crowns)
    tower_ids0 = set((int(u) for u in ctx.tower_uid))
    slack = elixir_bonus_slack([u for u in obs.get('units', []) if int(u['id']) not in tower_ids0], side, ctx)
    hand = list(me.get('hand', []))[:S.HAND_SLOTS]
    hand_deck, hcost, hcost_eng, hflags, hevo = ([], [], [], [], [])
    for i in range(S.HAND_SLOTS):
        h = hand[i] if i < len(hand) else {'deck_index': -1}
        d = int(h.get('deck_index') if h.get('deck_index') is not None else -1)
        pd = h.get('pd')
        hcost_eng.append(int(pd) >> 28 if pd is not None else -1)
        if not 0 <= d < S.DECK_SLOTS:
            hand_deck.append(-1)
            hcost.append(-1)
            hflags.append(0)
            hevo.append(0)
            continue
        card = ctx.deck[d]
        cost = hand_cost(card, elixir, hist, t)
        hero, counter, evolved = own_form_state(card.form, card.evo_cycle, hist.slot_plays(d, t))
        f = S.HF_KNOWN
        if cost >= 0 and elixir // ELIXIR_UNIT >= cost:
            f |= S.HF_AFFORDABLE
        if legal_at_dispatch(card, d, t, elixir, pending, hist, elixir, slack, decided):
            f |= S.HF_LEGAL
        if evolved:
            f |= S.HF_EVOLVED
        if hero:
            f |= S.HF_HERO
        hand_deck.append(d)
        hcost.append(cost)
        hflags.append(f)
        hevo.append(counter)
    queue = [int(q) for q in me.get('queue') or []][:4]
    queue += [-1] * (4 - len(queue))
    nd = me.get('next_deck_index')
    row = {'tick': t, 'elixir': elixir, 'opp_elixir': opp_elixir, 'crowns': crowns, 'multiplier': multiplier(t), 'hand_deck': hand_deck, 'hand_cost': hcost, 'hand_cost_eng': hcost_eng, 'hand_flags': hflags, 'hand_evo': hevo, 'next_deck': -1 if nd is None else int(nd), 'queue': queue, 'tower_hp': tower_hp, 'tower_flags': tower_flags}
    tower_ids = set((int(u) for u in ctx.tower_uid))
    units = [u if u.get('name') else dict(u, name=unit_name(u, ctx)) for u in obs.get('units', []) if int(u['id']) not in tower_ids]
    group_last = projectile_group_last_offsets(units, lambda u: _first_seen_born(hist, u, t))
    shot: Dict[int, Tuple[int, int]] = {}
    for u in units:
        if int(u['id']) // ID_CLASS_DIVISOR == FAMILY_PROJECTILE and u.get('hp') is None:
            src, tgt = (u.get('source_id'), u.get('target_id'))
            if src is not None and int(src) >= 0 and (tgt is not None) and (int(tgt) >= 0):
                best = shot.get(int(src))
                if best is None or int(u['id']) > best[0]:
                    shot[int(src)] = (int(u['id']), int(tgt))
    ent_rows, obj_rows, ready_uids, legal_uids = ([], [], [], [])
    mana_landing = projected_mana(t, elixir, pending, slack)
    unlinked = 0
    plays_lt_t: Dict[int, List[Event]] = {}
    for u in units:
        uid = int(u['id'])
        owner = side if u.get('side') == 'self' else 1 - side
        is_self = int(owner == side)
        rec = hist.first_seen.get(uid)
        born = rec.born if rec is not None else t
        born_dt = max(0, min(INT16_MAX, t - born))
        cur_p = _int_or_none(u.get('play_index'))
        sev, root = spawn_link(rec, hist, cur_p, owner, plays_lt_t)
        if sev < 0 and (cur_p if cur_p is not None else rec.play_index if rec is not None else -1) >= 0:
            unlinked += 1
        x2, y2 = half_view(u.get('x'), u.get('y'), side)
        vx, vy = (_clip16(u.get('vx') or 0), _clip16(u.get('vy') or 0))
        z = int(u.get('z') or 0)
        vz = z - int(u.get('pz') if u.get('pz') is not None else z)
        oid = ctx.object_id(unit_name(u, ctx))
        if u.get('hp') is not None:
            bound, ready = (False, False)
            if uid // ID_CLASS_DIVISOR == FAMILY_CHARACTER:
                bound, ready = ability_bits(u, owner, obs, ctx, king_alive, battle_over)
            legal = bool(ready and is_self and ability_legal(uid, ctx.ability_costs.get(str(u.get('name'))), t, elixir, pending, mana_landing))
            ab = (S.AB_BOUND if bound else 0) | (S.AB_READY if ready else 0) | (S.AB_SPAWN_ROOT if root else 0) | (S.AB_LEGAL if legal else 0)
            if ready and is_self:
                ready_uids.append(uid)
            if legal:
                legal_uids.append(uid)
            head = u.get('heading') or (0, 0)
            ms = u.get('deploy_left_ms')
            ent_rows.append((bool(bound and is_self), uid, (uid, oid, is_self, x2, y2, vx, vy, _clip16(z), _clip16(vz), int(u.get('hp') or 0), int(u.get('max_hp') or 0), _clip8(u.get('level')), _clip8(u.get('state')), _clip16(int(ms) // 50) if ms is not None else 0, _clip16(head[0]), _clip16(head[1]), ab, shot.get(uid, (0, -1))[1], born_dt, _clip16(sev))))
        else:
            fam = uid // ID_CLASS_DIVISOR
            tx2 = ty2 = INT16_MIN
            tvalid = False
            unchanged = False
            target_uid = source_uid = -1
            area = countdown = eta = -1
            homing = False
            if fam == FAMILY_PROJECTILE:
                tx, ty = (u.get('tx'), u.get('ty'))
                if _valid_coord(tx) and _valid_coord(ty):
                    tvalid = True
                    tx2, ty2 = half_view(tx, ty, side)
                    if rec is not None and rec.birth_observed and _valid_coord(rec.btx):
                        unchanged = _world(tx, ty, side) == (rec.btx, rec.bty)
                target_uid = int(u['target_id']) if u.get('target_id') is not None else -1
                source_uid = int(u['source_id']) if u.get('source_id') is not None else -1
                mot = ctx.motion.get(str(u.get('name')))
                if mot:
                    homing = mot.get('eta_model') == 'homing'
                    if tvalid:
                        e = V.projectile_eta(mot, u.get('x'), u.get('y'), tx, ty, u.get('vx'), u.get('vy'), age=t - born, group_last_offset=group_last.get(uid))
                        eta = max(-1, min(INT16_MAX, int(e)))
            elif fam == FAMILY_AREA:
                if u.get('area_left_ms') is not None:
                    area = _clip16(int(u['area_left_ms']) // 50)
                source_uid = int(u['source_id']) if u.get('source_id') is not None else -1
            elif fam == FAMILY_CHARACTER:
                if u.get('deploy_left_ms') is not None:
                    countdown = _clip16(int(u['deploy_left_ms']) // 50)
            flags = (S.OF_TARGET_VALID if tvalid else 0) | (S.OF_TARGET_UNCHANGED if unchanged else 0) | (S.OF_HOMING if homing else 0) | (S.OF_SPAWN_ROOT if root else 0)
            obj_rows.append((uid, (uid, oid, is_self, fam, x2, y2, vx, vy, _clip32(z), _clip32(vz), tx2, ty2, target_uid, source_uid, area, countdown, eta, born_dt, _clip16(sev), flags)))
    ent_rows.sort(key=lambda r: (not r[0], r[1]))
    obj_rows.sort(key=lambda r: r[0])
    trunc = (max(0, len(ent_rows) - S.ENT_CAP), max(0, len(obj_rows) - S.OBJ_CAP))
    ent = np.array([r[2] for r in ent_rows[:S.ENT_CAP]], dtype=S.ENT_V7) if ent_rows else np.zeros(0, S.ENT_V7)
    obj = np.array([r[1] for r in obj_rows[:S.OBJ_CAP]], dtype=S.OBJ_V7) if obj_rows else np.zeros(0, S.OBJ_V7)
    row['n_ent'], row['n_obj'] = (len(ent), len(obj))
    audit = {'hp_world': hp_w, 'battle_over': battle_over, 'king_alive': king_alive, 'spawn_unlinked': unlinked, 'slack': slack, 'decided': decided}
    return RowResult(row=row, ent=ent, obj=obj, ready_uids=sorted(ready_uids), audit=audit, truncated=trunc, legal_uids=sorted(legal_uids))

def _clip8(v) -> int:
    return max(-128, min(127, int(v or 0)))

def _clip32(v) -> int:
    return max(INT32_MIN, min(INT32_MAX, int(v)))

def _first_seen_born(hist: PublicHistory, u: Mapping[str, Any], t: int) -> int:
    rec = hist.first_seen.get(int(u['id']))
    return rec.born if rec is not None else int(t)

def unit_name(u: Mapping[str, Any], ctx: GameContext) -> Optional[str]:
    return u.get('name') or ctx.asset_names.get(_int_or_none(u.get('asset_id')))

def own_event_values(ev_kind: int, deck: int, tap: int, ctx: GameContext, hist: PublicHistory, raw_fixed_at_tap: Optional[int], caster_name: Optional[str]=None) -> Tuple[int, int, int, int]:
    if ev_kind == EVT_ABILITY:
        cost = ctx.ability_costs.get(str(caster_name)) if caster_name else None
        return (-1 if cost is None else int(cost), 0, -1, -1)
    if not 0 <= deck < S.DECK_SLOTS:
        raise FeatureError(f'own play without a deck slot ({deck})')
    card = ctx.deck[deck]
    pend = hist.own_pending(tap)
    if card.key in SPIRIT_EMPRESS_KEYS:
        if raw_fixed_at_tap is None:
            cost = -1
        else:
            avail = int(raw_fixed_at_tap) - sum((max(0, e.cost) for e in pend)) * ELIXIR_UNIT
            cost = 6 if avail // ELIXIR_UNIT >= 6 else 3
    elif card.key in MIRROR_KEYS:
        land_first = [e for e in pend if e.kind == EVT_PLAY and e.D < tap + DISPATCH]
        cost = hand_cost(card, raw_fixed_at_tap, hist, tap, extra_plays=land_first)
    else:
        cost = hand_cost(card, raw_fixed_at_tap, hist, tap)
    hero, _, evolved = own_form_state(card.form, card.evo_cycle, hist.slot_plays(deck, tap))
    el = el_bits(hero, evolved)
    return (cost, el, card.card, card_visible(ctx.cards, card.card, el))

def opp_event_values(kind: int, card_any: int, pd: Optional[int], cards: V.CardVocab, ability_costs: Mapping[str, int], caster_name: Optional[str]=None) -> Tuple[int, int, int]:
    if kind == EVT_ABILITY:
        cost = ability_costs.get(str(caster_name)) if caster_name else None
        return (-1 if cost is None else int(cost), 0, -1)
    if pd is None:
        raise FeatureError('opponent play without pd (pd_src must supply one)')
    pd = int(pd)
    try:
        cv = cards.visible_card_id(card_any, pd)
    except V.VocabError:
        cv = cards.base_id(card_any)
    return (pd >> 28, pd & 3, cv)
__all__ = [n for n in dir() if not n.startswith('_')]
