from __future__ import annotations
from dataclasses import dataclass, field
import json
from typing import Mapping, Sequence
SCHEMA = 'cr-obs.v7'
ARENA_W, ARENA_H, TILE = (18, 32, 1000)
ELIXIR_UNIT = 10000
ELIXIR_PER_CLOCK = 10000 / 56
ID_CLASS_DIVISOR = 1000000
FAMILY_AREA, FAMILY_PROJECTILE, FAMILY_CHARACTER = (3, 4, 5)
INT32_MIN = -2 ** 31
SEPARATORS = (',', ':')
V7_TOP = ('opp',)
V7_SELF = ('queue', 'next_deck_index', 'elixir_fixed', 'ab_slots', 'ab_block_mask', 'pending')
V7_HAND = ('pd', 'el', 'evo_counter')
V7_ROW_ALL = ('id', 'asset_id', 'family', 'cls', 'z', 'pz', 'play_index', 'born', 'src_birth', 'bx', 'by')
V7_ROW_HP = ('ab_busy', 'ab_lock', 'uflags')
V8_ROW_HP = ('buffs',)
V7_ROW_PROJECTILE = ('tx', 'ty', 'btx', 'bty', 'source_id', 'target_id')
V7_ROW_AREA = ('area_left_ms', 'source_id')
V7_ROW_CHAR_NO_HP = ('level', 'state', 'deploy_left_ms', 'heading')
LEGACY_HP_FIELDS = ('max_hp', 'level', 'state', 'deploy_left_ms')
V7_PLAYER = ('elixir_fixed', 'ab_slots', 'ab_block_mask')

class ObsSchemaError(ValueError):
    pass

def to_view(x, y, owner):
    return (x, y) if owner == 0 else (ARENA_W * TILE - x, ARENA_H * TILE - y)

def tile_of(x, y):
    return (min(ARENA_W - 1, max(0, x // TILE)), min(ARENA_H - 1, max(0, y // TILE)))

def tile_center(i, j):
    return (i * TILE + TILE // 2, j * TILE + TILE // 2)

def multiplier(tick):
    return 1 if tick < 2400 else 2 if tick < 4800 else 3

def _is_coord(v):
    return v is not None and v != INT32_MIN

def _own(v):
    if isinstance(v, list):
        return [_own(x) for x in v]
    if isinstance(v, dict):
        return {k: _own(x) for k, x in v.items()}
    if isinstance(v, tuple):
        return [_own(x) for x in v]
    return v

def _flip(heading, owner):
    return list(heading) if owner == 0 else [-heading[0], -heading[1]]

def view_point(x, y, owner):
    if _is_coord(x) and _is_coord(y):
        return to_view(x, y, owner)
    return (x, y)

def generated(start_tick, end_tick):
    total, t = (0.0, start_tick)
    for boundary in (2400, 4800, end_tick):
        if t >= end_tick:
            break
        stop = min(boundary, end_tick) if boundary > t else t
        total += ELIXIR_PER_CLOCK * multiplier(t) * (stop - t)
        t = stop
    return total

class PublicTracker:

    def __init__(self, start_fixed, start_tick=0):
        self.bar, self.last, self.spends, self.revealed = (float(start_fixed), start_tick, [], [])
        self.card_plays, self.known = (0, True)

    def _advance(self, tick):
        if tick > self.last:
            self.bar = min(10 * ELIXIR_UNIT, self.bar + generated(self.last, tick))
            self.last = tick

    def record(self, tick, card_key, cost):
        self.record_spend(tick, cost)
        self.card_plays += 1
        if card_key and card_key not in self.revealed:
            self.revealed.append(card_key)

    def record_spend(self, tick, cost):
        self._advance(tick)
        self.spends.append((tick, cost))
        if cost is None:
            self.known = False
            return
        self.bar = max(0.0, self.bar - (cost or 0) * ELIXIR_UNIT)

    def estimate(self, tick):
        self._advance(tick)
        return self.bar / ELIXIR_UNIT

def opponent_block(tracker: PublicTracker, tick: int) -> dict:
    return {'elixir_estimate': round(tracker.estimate(tick), 3), 'revealed': list(tracker.revealed), 'cards_played': tracker.card_plays, 'elixir_known': tracker.known}

@dataclass(frozen=True)
class ObsContext:
    decks: Mapping[int, Sequence[Mapping]]
    tower_ids: frozenset
    opponent: Mapping[int, Mapping] = field(default_factory=dict)
    own_taps: Mapping[int, Sequence[Mapping]] = field(default_factory=dict)
    strict: bool = True
    engine_calls: bool = True

def context_from_case(meta: Mapping, first_raw: Mapping, **kw) -> ObsContext:
    decks = {owner: meta['decks'][side]['cards'] for owner, side in enumerate(meta['side_by_owner'])}
    return ObsContext(decks=decks, tower_ids=tower_ids_of(first_raw), **kw)

def tower_ids_of(first_raw: Mapping) -> frozenset:
    ids = sorted((e['id'] for e in first_raw['entities'] if e['hp'] is not None))[:6]
    if len(ids) != 6:
        raise ObsSchemaError(f'expected six towers in the first snapshot, found {len(ids)}')
    return frozenset(ids)

def _need(d: Mapping, key: str, strict: bool, what: str):
    if key in d:
        return (d[key], True)
    if strict:
        raise ObsSchemaError(f'v7 key {key!r} missing on {what}')
    return (None, False)

def _player_v7(p: Mapping, strict: bool, what: str) -> dict:
    out = {}
    legacy = p.get('elixir', {}).get('fixed')
    if 'elixir_fixed' in p:
        if legacy is not None and legacy != p['elixir_fixed']:
            raise ObsSchemaError(f"{what}: elixir_fixed {p['elixir_fixed']} != elixir.fixed {legacy}")
        out['elixir_fixed'] = p['elixir_fixed']
    elif legacy is not None:
        out['elixir_fixed'] = legacy
    elif strict:
        raise ObsSchemaError(f'{what}: no elixir_fixed')
    for key in ('ab_slots', 'ab_block_mask'):
        value, ok = _need(p, key, strict, what)
        if ok:
            out[key] = _own(value)
    return out
TRACKER_KEYS = frozenset({'cls', 'born', 'src_birth', 'bx', 'by', 'btx', 'bty'})

def _row_v7(e: Mapping, row: dict, owner: int, strict: bool, engine: bool=True) -> None:
    what = f"entity {e.get('id')} ({e.get('name')})"
    family = int(e['id']) // ID_CLASS_DIVISOR
    has_hp = e['hp'] is not None
    row['id'] = e['id']
    row['asset_id'] = e['asset_id']
    row['family'] = family

    def need(key):
        return _need(e, key, strict and (engine or key not in TRACKER_KEYS), what)
    for key in ('cls', 'z', 'pz', 'play_index', 'born', 'src_birth'):
        value, ok = need(key)
        if ok:
            row[key] = _own(value)
    bx, okx = need('bx')
    by, oky = need('by')
    if okx and oky:
        row['bx'], row['by'] = view_point(bx, by, owner)
    if has_hp and family == FAMILY_CHARACTER:
        for key in V7_ROW_HP:
            value, ok = need(key)
            if ok:
                row[key] = _own(value)
    if family == FAMILY_PROJECTILE:
        for a, b in (('tx', 'ty'), ('btx', 'bty')):
            xa, oka = need(a)
            yb, okb = need(b)
            if oka and okb:
                row[a], row[b] = view_point(xa, yb, owner)
        for key in ('source_id', 'target_id'):
            value, ok = need(key)
            if ok:
                row[key] = _own(value)
    elif family == FAMILY_AREA:
        for key in V7_ROW_AREA:
            value, ok = need(key)
            if ok:
                row[key] = _own(value)
    elif family == FAMILY_CHARACTER and (not has_hp):
        for key in ('level', 'state', 'deploy_left_ms'):
            value, ok = need(key)
            if ok:
                row[key] = _own(value)
        heading, ok = need('heading')
        if ok:
            row['heading'] = _flip(heading, owner)

def buff_rows(e: Mapping) -> list:
    what = f"entity {e.get('id')} ({e.get('name')})"
    buffs = e['buffs']
    if buffs is None:
        raise ObsSchemaError(f"{what}: buff read failed ({e.get('buff_error')})")
    if e.get('hp') is None:
        raise ObsSchemaError(f'{what}: buffs on an entity without HP')
    out = []
    for b in buffs:
        if len(b) < 3 or any((type(v) is not int for v in b[:3])):
            raise ObsSchemaError(f'{what}: malformed buff record {b!r}')
        out.append([b[0], b[1], b[2]])
    return out

def pending_items(ctx: ObsContext, owner: int, tick: int) -> list:
    out = []
    for tap in sorted(ctx.own_taps.get(owner, ()), key=lambda r: (r['tap'], r['source_index'])):
        if not tap['tap'] < tick <= tap['due']:
            continue
        x, y = to_view(tap['x'], tap['y'], owner)
        out.append(_own({'source_index': tap['source_index'], 'kind': tap['kind'], 'deck_index': tap['deck_index'], 'cgid': tap.get('cgid'), 'tile': list(tile_of(x, y)), 'x': x, 'y': y, 'tap': tap['tap'], 'due': tap['due'], 'cost_eng': tap.get('cost_eng'), 'pd': tap.get('pd')}))
    return out

def observation_v7(raw: Mapping, owner: int, ctx: ObsContext) -> dict:
    strict, engine = (ctx.strict, ctx.engine_calls)
    tick = raw['tick']
    me, foe = (raw['players'][owner], raw['players'][1 - owner])
    deck = ctx.decks[owner]
    masks = raw.get('masks')
    if masks is None and engine:
        raise ObsSchemaError('raw has no masks (full snapshots carry mask 0 and mask 1)')
    cards = {c['slot']: c for c in masks[owner]['cards']} if masks is not None else None
    hand_cards = me.get('hand_cards')
    if hand_cards is None and engine:
        raise ObsSchemaError('players[owner].hand_cards missing (observe needs costs)')
    hand = []
    for slot, deck_index in enumerate(me['hand']):
        card = deck[deck_index] if deck_index >= 0 else None
        item = {'slot': slot, 'deck_index': deck_index, 'card_key': card and card['card_key'], 'base_name': card and card['base_name']}
        if cards is not None:
            mask = cards.get(slot, {})
            item['cost'], item['affordable'] = (mask.get('cost'), bool(mask.get('affordable')))
        else:
            item['cost'], item['affordable'] = (None, None)
        hc = hand_cards[slot] if hand_cards is not None else None
        if hc is not None and 'pd' not in hc and strict and engine:
            raise ObsSchemaError(f'hand_cards[{slot}].pd missing (observe needs costs v7)')
        pd = hc.get('pd') if hc is not None else None
        item['pd'] = pd
        item['el'] = None if pd is None else pd & 3
        item['evo_counter'] = None if pd is None else pd >> 7 & 3
        hand.append(item)
    queue = me.get('queue') or []
    opponent = ctx.opponent.get(owner)
    if opponent is None and engine:
        raise ObsSchemaError(f'ctx.opponent has no legacy opponent block for owner {owner}')
    crowns = raw.get('crowns')
    if crowns is None and engine:
        raise ObsSchemaError('raw has no crowns')
    fixed = me['elixir']['fixed'] if 'elixir' in me else me['elixir_fixed']
    obs = {'tick': tick, 'multiplier': multiplier(tick), 'crowns': None if crowns is None else [crowns[owner], crowns[1 - owner]], 'self': {'elixir': fixed / ELIXIR_UNIT, 'hand': hand, 'next': deck[queue[0]]['card_key'] if queue and queue[0] >= 0 else None, 'abilities': None if masks is None else [{'cgid': u['cgid'], 'name': u['name'], 'validation': _own(u['validation']), 'ready': bool(u['ready'])} for u in masks[owner]['ability_units']]}, 'opponent': None if opponent is None else {'elixir_estimate': opponent['elixir_estimate'], 'revealed': _own(list(opponent['revealed'])), 'cards_played': _own(opponent['cards_played']), 'elixir_known': _own(opponent['elixir_known'])}, 'towers': [], 'units': []}
    for e in raw['entities']:
        x, y = to_view(e.get('x', 0), e.get('y', 0), owner)
        px, py = to_view(e.get('px', e.get('x', 0)), e.get('py', e.get('y', 0)), owner)
        side = 'self' if e['owner'] == owner else 'enemy'
        row = {'side': side, 'name': e['name'], 'x': x, 'y': y, 'vx': x - px, 'vy': y - py, 'hp': e['hp']}
        if e['hp'] is not None:
            for key in LEGACY_HP_FIELDS:
                if key in e:
                    row[key] = _own(e[key])
            if 'heading' in e:
                row['heading'] = _flip(e['heading'], owner)
        _row_v7(e, row, owner, strict, engine)
        if 'buffs' in e:
            row['buffs'] = buff_rows(e)
        (obs['towers'] if e['id'] in ctx.tower_ids else obs['units']).append(row)
    s = obs['self']
    s['queue'] = _own(list(queue))
    s['next_deck_index'] = queue[0] if queue and queue[0] >= 0 else None
    s.update(_player_v7(me, strict, f'players[{owner}]'))
    s['pending'] = pending_items(ctx, owner, tick)
    obs['opp'] = _player_v7(foe, strict, f'players[{1 - owner}]')
    return obs
observation = observation_v7

def legacy_view(obs: Mapping) -> dict:
    out = {k: v for k, v in obs.items() if k not in V7_TOP}
    out['self'] = {k: v for k, v in obs['self'].items() if k not in V7_SELF}
    out['self']['hand'] = [{k: v for k, v in h.items() if k not in V7_HAND} for h in obs['self']['hand']]
    for group in ('towers', 'units'):
        rows = []
        for row in obs[group]:
            drop = set(V7_ROW_ALL) | set(V7_ROW_HP) | set(V8_ROW_HP) | set(V7_ROW_PROJECTILE) | set(V7_ROW_AREA)
            if row['hp'] is None:
                drop |= set(V7_ROW_CHAR_NO_HP)
            rows.append({k: v for k, v in row.items() if k not in drop})
        out[group] = rows
    return out
LEGACY_ENTITY_KEYS = ('id', 'owner', 'asset_id', 'name', 'hp', 'x', 'y', 'px', 'py')
LEGACY_ENTITY_HP_KEYS = ('max_hp', 'level', 'state', 'deploy_left_ms', 'heading')
LEGACY_PLAYER_KEYS = ('owner', 'hand', 'queue', 'elixir', 'hand_cards')
LEGACY_CARD_KEYS = ('os', 'fs', 'name', 'cost')

def legacy_raw(raw: Mapping) -> dict:
    out = dict(raw)
    players = []
    for p in raw['players']:
        q = {k: p[k] for k in LEGACY_PLAYER_KEYS if k in p}
        if q.get('hand_cards') is not None:
            q['hand_cards'] = [None if c is None else {k: c[k] for k in LEGACY_CARD_KEYS if k in c} for c in q['hand_cards']]
        players.append(q)
    out['players'] = players
    if 'entities' in raw:
        ents = []
        for e in raw['entities']:
            keys = LEGACY_ENTITY_KEYS + (LEGACY_ENTITY_HP_KEYS if e['hp'] is not None else ())
            ents.append({k: e[k] for k in keys if k in e})
        out['entities'] = ents
    return out

def dumps(obj) -> str:
    return json.dumps(obj, separators=SEPARATORS)
