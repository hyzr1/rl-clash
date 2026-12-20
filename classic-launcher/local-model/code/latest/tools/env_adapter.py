from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import gzip
import hashlib
import importlib.util
import dataclasses
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback
import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
from model_core.nn import schema_sfnet_v1 as S
from model_core.nn import tokenizer_v7 as TK
from model_core.v7 import features as F
from model_core.v7 import sampling as WS
from model_core.v7 import vocab as V
TOKENS_FROM_ROWS = TK.tokens_from_rows
DATA = ROOT / 'data'
NATIVE = ROOT / 'native-v7'
FAMILY_WAIT, FAMILY_PLAY, FAMILY_ABILITY = (S.FAMILY_WAIT, S.FAMILY_PLAY, S.FAMILY_ABILITY)
STATUS_CODE = {'accepted': F.ST_ACCEPTED, 'rejected': F.ST_REJECTED, 'not_reached': F.ST_NOT_REACHED}
TRACKER_KEYS = ('born', 'src_birth', 'bx', 'by', 'btx', 'bty')
ENGINE_ENTITY_KEYS = ('cls', 'a_validate', 'a_hpc', 'a_has', 'ab_match')
SELF_CHECK_WINDOW = 5
HAZARD_DT_MODES = ('block', 'interval')
DEFAULT_HAZARD_DT = 'block'
HAZARD_DT_ENV = 'V7_HAZARD_DT'

def resolve_hazard_dt(mode: Optional[str]=None, name: Optional[str]=None) -> str:
    m = mode
    if m is None and name:
        m = os.environ.get(f'{HAZARD_DT_ENV}_{str(name).upper()}') or None
    if m is None:
        m = os.environ.get(HAZARD_DT_ENV) or DEFAULT_HAZARD_DT
    if m not in HAZARD_DT_MODES:
        raise ValueError(f'hazard_dt must be one of {HAZARD_DT_MODES}, not {m!r}')
    return m

def hazard_dt_ticks(mode: str, t: int, t_prev_query: Optional[int]) -> float:
    if mode == 'block' or t_prev_query is None:
        return float(WS.U)
    if mode == 'interval':
        return float(t - t_prev_query)
    raise ValueError(mode)

def _load(name, path):
    module = sys.modules.get(name)
    if module is not None and Path(getattr(module, '__file__', '') or '').resolve() == Path(path).resolve():
        return module
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module

def env_modules():
    R = _load('replay_driver_v7', NATIVE / 'replay_driver.py')
    return (R.E, R, R.E.O)

def obs_module():
    sib = NATIVE / 'obs_v7.py'
    return _load('obs_v7', sib if sib.is_file() else ROOT / 'src' / 'model_core' / 'v7' / 'obs.py')
O = obs_module()

class AdapterTables:

    def __init__(self, root: Path=ROOT, overrides: Optional[Mapping[str, Path]]=None, threat_path: Optional[Path]=None, arrival: Optional[Path]=None):
        IM = _load('import_native_il_v7', Path(root) / 'tools' / 'import_native_il_v7.py')
        self.IM = IM
        self.im = IM.load_tables(Path(root), **dict(overrides or {}))
        self.cards = self.im.vocabs.cards
        self.objects = self.im.vocabs.objects
        self.modes = self.im.vocabs.modes
        self.ability_costs = self.im.ability_costs
        self.motion = self.im.motion
        self.asset_names = self.im.asset_names
        d = Path(root) / 'data'
        self.tok = TK.TokenizerTables.from_files(str(d / 'card_vocab_v7.json'), str(d / 'object_vocab_v7.json'), str(arrival or d / 'opp_cmd_arrival_v7.json'), str(d / 'native_object_catalog.json'), str(d / 'object_alias_visual_v7.json'))
        ac = np.full(self.tok.obj_vocab_size, -1, np.int64)
        for name, elixir in dict(self.ability_costs).items():
            oid = self.objects.ids.get(str(name))
            if oid is not None and 0 <= int(oid) < len(ac) and (int(elixir) >= 0):
                ac[int(oid)] = int(elixir)
        self.tok = dataclasses.replace(self.tok, obj_ability_cost=ac)
        sp = d / 'spawn_names_v7.json'
        self.spawn_plays = json.loads(sp.read_text()).get('plays', {}) if sp.is_file() else {}
        tp = Path(threat_path or self.im.paths['threat_objects_v7.json'])
        self.card_cast, self.threat_sha = WS.load_card_cast(tp)

def client_raw(raw: Mapping[str, Any], tracker: bool=True) -> Dict[str, Any]:
    out = {k: v for k, v in raw.items() if k not in ('masks', 'crowns')}
    players = []
    for p in raw['players']:
        q = {k: v for k, v in p.items() if k not in ('hand_cards', 'elixir')}
        if 'elixir_fixed' not in q and 'elixir' in p:
            q['elixir_fixed'] = p['elixir']['fixed']
        players.append(q)
    out['players'] = players
    drop = set(ENGINE_ENTITY_KEYS) | (set() if tracker else set(TRACKER_KEYS))
    out['entities'] = [{k: v for k, v in e.items() if k not in drop} for e in raw['entities']]
    return out
DUMMY_OPPONENT = {'elixir_estimate': 0.0, 'revealed': [], 'cards_played': 0, 'elixir_known': True}
CORNER_CARD_KEYS = frozenset({'tesla', 'goblindrill'})

def corner_card(base_key: Optional[str]) -> bool:
    return base_key in CORNER_CARD_KEYS

def decode_cell(cell: int, side: int, corner: bool=False) -> Tuple[int, int]:
    cell = int(cell)
    gx, gy = (cell % S.GRID_X, cell // S.GRID_X)
    p = (max(gx, 1) * O.TILE, max(gy, 1) * O.TILE) if corner else O.tile_center(gx, gy)
    return O.to_view(*p, int(side))

def mirror_copy_deck(own_taps: Sequence[Any], t: int, deck_keys: Sequence[Optional[str]]) -> Optional[int]:
    best = None
    for e in own_taps:
        if e.kind != F.EVT_PLAY or not 0 <= e.deck < len(deck_keys) or deck_keys[e.deck] in F.MIRROR_KEYS:
            continue
        if not e.tap < t or (e.status == F.ST_REJECTED and e.D < t):
            continue
        if best is None or e.tap >= best.tap:
            best = e
    return None if best is None else int(best.deck)

class SeatAdapter:

    def __init__(self, side: int, deck_cards: Sequence[Mapping[str, Any]], tables: AdapterTables, *, population: int, level: Optional[int]=None, variant: str='engine', parity_tag: Optional[str]=None, policy: Any=None, profile: str='engine', seed: int=0, greedy: Optional[bool]=None, device: str='cpu', name: Optional[str]=None, cell_mask: str='model', hazard_dt: Optional[str]=None, input_rules: Optional[str]=None, client_rules: Optional[Mapping[str, Any]]=None):
        if greedy is not None and (not isinstance(greedy, (bool, np.bool_))):
            raise ValueError(f"greedy must be None (the model's settings), True or False, not {greedy!r}")
        self._gate_gen: Optional[Tuple[Any, Any]] = None
        self._override_noted = False
        if variant not in ('engine', 'client', 'emu'):
            raise ValueError(variant)
        if cell_mask not in ('model', 'on', 'off'):
            raise ValueError(f'cell_mask must be model | on | off, not {cell_mask!r}')
        self.cell_mask = cell_mask
        self.side, self.tables, self.variant, self.profile = (int(side), tables, variant, profile)
        self.tok = TK.with_input_rules(tables.tok, TK.input_rules_of(policy) if input_rules is None else input_rules)
        self.client_rules = dict(client_rules) if client_rules else None
        known = {'client_mask', 'min_tap_tick', 'ability_tap_slack'}
        if self.client_rules and set(self.client_rules) - known:
            raise ValueError(f'client_rules: unknown keys {sorted(set(self.client_rules) - known)}')
        self.name = name or variant
        self.hazard_dt = resolve_hazard_dt(hazard_dt, self.name)
        self.deck_cards = [dict(c) for c in deck_cards]
        cards = tables.cards
        levels = {c.get('display_level') for c in self.deck_cards}
        self.level = int(level if level is not None else levels.pop() if len(levels) == 1 else 0)
        self.deck_ids = [cards.deck_card_id(c) for c in self.deck_cards]
        self.deck = tuple((F.GameContext.deck_card(cards, cid, self.level) for cid in self.deck_ids))
        self.population = int(population)
        self.parity_tag = parity_tag
        self.rng = random.Random((seed, side).__hash__() if parity_tag is None else 0)
        self._arr_profile: Optional[int] = None
        self.nprng = np.random.default_rng(seed * 2 + side)
        self.policy, self.greedy, self.device = (policy, greedy, device)
        self.started = False
        self.halted = False
        self.flags: List[Dict[str, Any]] = []
        self.unexplained: List[Dict[str, Any]] = []
        self._unexplained_deck: set = set()
        self.rows: List[Dict[str, Any]] = []
        self.counts: Counter = Counter()

    def start(self, raw0: Mapping[str, Any], towers: Sequence[Mapping[str, Any]]):
        slots = F.world_tower_slots(towers)
        self.ctx = F.GameContext(side=self.side, deck=self.deck, tower_uid=tuple((int(t['id']) for t in slots)), tower_obj=(0,) * 6, tower_max_hp=tuple((int(t.get('max_hp') or 0) for t in slots)), cards=self.tables.cards, objects=self.tables.objects, ability_costs=self.tables.ability_costs, motion=self.tables.motion, population=self.population, profile=self.profile, asset_names=self.tables.asset_names)
        self.tower_obj = tuple((self.ctx.object_id(t.get('name'), 'policy') for t in slots))
        self.tower_ids = frozenset((int(t['id']) for t in towers))
        self._arr_profile = None
        self.hist = F.PublicHistory(self.ctx)
        g = np.zeros(1, S.GAME_V7)[0]
        g['deck_card'][self.side] = self.deck_ids
        g['deck_level'][self.side] = [self.level] * 8
        g['deck_cost'][self.side] = [d.cost for d in self.deck]
        g['population'] = self.population
        g['tower_obj'] = self.tower_obj
        g['tower_uid'] = self.ctx.tower_uid
        g['tower_max_hp'] = self.ctx.tower_max_hp
        g['first_forced_deal'] = [-1, -1]
        g['form_mismatch'] = 0
        self.game = g
        self.pi = TK.parity_pi(self.parity_tag, self.side) if self.parity_tag is not None else self.nprng.permutation(S.DECK_SLOTS).astype(np.int64)
        self.queue: List[Tuple[tuple, str, Any]] = []
        self.evt: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self.own_cmds: Dict[int, Dict[str, Any]] = {}
        self._evt_cache: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._own_taps_cache: Optional[List[Dict[str, Any]]] = None
        self._tok_memo: Dict[str, Any] = {}
        self.t = None
        self.last_read = None
        self.obs = None
        self.pending_checks: List[Dict[str, Any]] = []
        self.unresolved: set = set()
        self.state = None
        self.t_prev_query = None
        self.started = True
        if self.policy is not None:
            import torch
            p = next(self.policy.parameters())
            self.state = self.policy.initial_state(1, device=p.device, dtype=p.dtype)
            self.torch_gen = torch.Generator(device='cpu').manual_seed(int(self.nprng.integers(1 << 62)))

    def _push(self, key: tuple, kind: str, payload: Any) -> None:
        self.queue.append((key, kind, payload))

    def on_own_scheduled(self, rec: Mapping[str, Any]) -> None:
        if rec['owner'] != self.side:
            return
        if self.t != rec['tap']:
            raise F.FeatureError(f"own command at {rec['tap']} registered at {self.t}")
        kind = F.EVT_PLAY if rec['kind'] == 'play' else F.EVT_ABILITY
        idx = int(rec['source_index'])
        caster = rec.get('caster_name') if kind == F.EVT_ABILITY else None
        raw_fixed = int(self.obs['self']['elixir_fixed'])
        deck = int(rec['deck_index']) if kind == F.EVT_PLAY else -1
        cost, el, card, cv = F.own_event_values(kind, deck, int(rec['tap']), self.ctx, self.hist, raw_fixed, caster)
        cgid = rec.get('cgid') if kind == F.EVT_ABILITY else None
        e = {'idx': idx, 'owner': self.side, 'kind': kind, 'tap': int(rec['tap']), 'D': int(rec['D']), 'status': -1, 'deck': deck, 'card': card, 'card_vis': cv, 'el_vis': el, 'caster_obj': self.ctx.object_id(caster, 'policy') if caster else -1, 'caster_uid': -1 if cgid is None else int(cgid), 'raw_x': int(rec['x']), 'raw_y': int(rec['y']), 'cost': cost, 'delta': 0, 'caster_name': caster}
        self.evt[self.side, idx] = e
        self._evt_changed()
        in_hand = kind != F.EVT_PLAY or deck in [h.get('deck_index') for h in self.obs['self']['hand']]
        self.own_cmds[idx] = {'rec': dict(rec), 'cost': cost, 'el': el, 'card': card, 'cv': cv, 'in_hand_at_tap': in_hand}
        self._own_taps_cache = None
        self._push((e['tap'] + 1, 0, 1, e['D'], self.side, idx), 'own_tap', e)

    def on_opp_command(self, pub: Mapping[str, Any], observed_tick=None) -> None:
        if pub['owner'] == self.side:
            return
        idx = int(pub['source_index'])
        tok = self.tok
        if observed_tick is not None:
            delta = max(0, int(observed_tick)-int(pub['tap']))
        elif self.parity_tag is not None:
            delta = TK.parity_delta(self.parity_tag, int(pub['owner']), idx, tok, tap=int(pub['tap']))
        elif getattr(tok, 'arrival_rule', 'table') == 'table':
            delta = int(TK.inverse_cdf(tok.arrival_cdf, self.rng.random()))
        else:
            if self._arr_profile is None:
                self._arr_profile = self.rng.randrange(len(tok.arrival_j_cdf))
            j = int(TK.arrival_j(tok.arrival_j_cdf[self._arr_profile], self.rng.random()))
            delta = int(TK.batched_delta(int(pub['tap']), j))
        self._push((int(pub['tap']) + delta, 0, 0, int(pub['D']), int(pub['owner']), idx), 'opp_cmd', (dict(pub), delta))

    def on_outcome(self, rec: Mapping[str, Any]) -> None:
        owner, idx = (int(rec['owner']), int(rec['source_index']))
        if owner == self.side and idx not in self.own_cmds:
            return
        self._push((int(rec['D']) + 1, 0, 2, int(rec['D']), owner, idx), 'dispatch', dict(rec))

    def on_info(self, info: Mapping[str, Any]) -> None:
        for pub in info['opp_commands'][self.side]:
            self.on_opp_command(pub)
        for rec in info['outcomes']:
            self.on_outcome(rec)

    def _opp_values(self, pub: Mapping[str, Any]) -> Tuple[int, int, int, Optional[str]]:
        cards = self.tables.cards
        if pub['kind'] == 'ability':
            name = pub.get('caster_name')
            cost = self.tables.ability_costs.get(str(name)) if name else None
            return (-1 if cost is None else int(cost), 0, -1, name)
        pd = pub.get('pd')
        gid = pub.get('card_gid')
        if pd is None:
            self.counts['opp_pd_unknown_at_tap'] += 1
            base = cards.base_by_gid.get(int(gid)) if gid is not None else None
            cost = cards.elixir(base) if base is not None else None
            return (-1 if cost is None else int(cost), 0, -1 if base is None else base, None)
        try:
            card_any = cards.live_card_id(int(gid), int(pd) & ~3) if gid is not None else 1
        except V.VocabError:
            card_any = 1
        cost, el, cv = F.opp_event_values(F.EVT_PLAY, card_any, int(pd), cards, self.tables.ability_costs)
        return (cost, el, cv, None)

    def _feed(self, t: int) -> None:
        self.queue.sort(key=lambda it: it[0])
        keep = []
        for key, kind, payload in self.queue:
            if key[0] > t:
                keep.append((key, kind, payload))
                continue
            if kind == 'own_tap':
                e = payload
                o = self.own_cmds[e['idx']]
                self.hist.on_own_tap(e['tap'], e['kind'], e['deck'], o['rec'].get('cgid') if e['kind'] == F.EVT_ABILITY else None, e['raw_x'], e['raw_y'], o['cost'], source_index=e['idx'], D=e['D'], card=e['card'], el=o['el'], card_vis=o['cv'], caster_name=e['caster_name'])
            elif kind == 'opp_cmd':
                pub, delta = payload
                idx = int(pub['source_index'])
                kd = F.EVT_PLAY if pub['kind'] == 'play' else F.EVT_ABILITY
                cost, el, cv, caster = self._opp_values(pub)
                if kd == F.EVT_ABILITY:
                    self.counts['opp_ability_known' if cost >= 0 else 'opp_ability_unknown'] += 1
                cgid = pub.get('cgid') if kd == F.EVT_ABILITY else None
                prior = self.evt.get((int(pub['owner']), idx))
                if prior is not None:
                    prior['delta'] = int(delta)
                    self._evt_changed()
                    self.hist.on_opp_command(int(pub['tap']), kd, pub.get('card_gid'), int(pub['x']), int(pub['y']), pub.get('pd'), cgid, source_index=idx, seen=t)
                    continue
                self.evt[int(pub['owner']), idx] = {'idx': idx, 'owner': int(pub['owner']), 'kind': kd, 'tap': int(pub['tap']), 'D': int(pub['D']), 'status': -1, 'deck': -1, 'card': cv, 'card_vis': cv, 'el_vis': el, 'caster_obj': self.ctx.object_id(caster, 'policy') if caster else -1, 'caster_uid': -1 if cgid is None else int(cgid), 'raw_x': int(pub['x']), 'raw_y': int(pub['y']), 'cost': cost, 'delta': int(delta), 'caster_name': caster, 'pd': pub.get('pd')}
                self._evt_changed()
                self.hist.on_opp_command(int(pub['tap']), kd, pub.get('card_gid'), int(pub['x']), int(pub['y']), pub.get('pd'), cgid, source_index=idx, seen=t)
            else:
                self._dispatch(payload, t)
        self.queue = keep

    def _dispatch(self, rec: Mapping[str, Any], t: int) -> None:
        self._evt_changed()
        owner, idx = (int(rec['owner']), int(rec['source_index']))
        status = STATUS_CODE[rec['status']]
        kind = F.EVT_PLAY if rec['kind'] == 'play' else F.EVT_ABILITY
        e = self.evt.get((owner, idx))
        if e is None:
            pub = {k: rec.get(k) for k in ('owner', 'source_index', 'tap', 'D', 'kind', 'card_gid', 'x', 'y', 'pd', 'cgid', 'caster_name')}
            pub['pd'] = rec.get('tap_pd', rec.get('pd')) if kind == F.EVT_PLAY else None
            cost, el, cv, caster = self._opp_values(pub)
            cgid = pub.get('cgid') if kind == F.EVT_ABILITY else None
            e = {'idx': idx, 'owner': owner, 'kind': kind, 'tap': int(rec['tap']), 'D': int(rec['D']), 'status': -1, 'deck': -1, 'card': cv, 'card_vis': cv, 'el_vis': el, 'caster_obj': self.ctx.object_id(caster, 'policy') if caster else -1, 'caster_uid': -1 if cgid is None else int(cgid), 'raw_x': int(rec['x']), 'raw_y': int(rec['y']), 'cost': cost, 'delta': 99, 'caster_name': caster}
            self.evt[owner, idx] = e
            self.counts['opp_dispatch_before_arrival'] += 1
        e['status'] = status
        if kind == F.EVT_ABILITY:
            cg = rec.get('cgid_landed')
            landed = None if cg is None or int(cg) < 0 else int(cg)
            e['landed_uid'] = -1 if landed is None else landed
            if landed is not None and landed != e['caster_uid']:
                self.counts['ability_landed_unit_ne_tap_unit'] += 1
            e['card_vis'] = self._caster_card(e['caster_uid'])
            if e['card_vis'] < 0 and e['caster_uid'] >= 0:
                self.unresolved.add((owner, idx))
        own = owner == self.side
        self.hist.on_dispatch(owner, int(rec['D']), kind, e['card'], e['deck'] if own else -1, e['raw_x'], e['raw_y'], rec.get('pd'), e['cost'], status, source_index=idx, tap=int(rec['tap']), el=e['el_vis'], card_vis=e['card_vis'], cgid=e['caster_uid'], caster_name=e['caster_name'])
        if own and kind == F.EVT_PLAY and (status == F.ST_ACCEPTED):
            p = len([x for x in self.hist.accepted_plays[self.side] if x.D <= int(rec['D'])]) - 1
            self.pending_checks.append({'idx': idx, 'D': int(rec['D']), 'deck': e['deck'], 'p': p, 'el': e['el_vis'], 'in_hand_at_tap': self.own_cmds[idx].get('in_hand_at_tap', True)})

    def _caster_card(self, cgid: int) -> int:
        rec = self.hist.first_seen.get(int(cgid)) if cgid is not None and cgid >= 0 else None
        if rec is None or rec.play_index is None or rec.play_index < 0:
            return -1
        plays = [e for e in self.hist.accepted_plays[rec.owner]]
        if rec.play_index >= len(plays):
            return -1
        ev = self.evt.get((rec.owner, plays[rec.play_index].idx))
        return -1 if ev is None else int(ev['card_vis'])

    def flush(self) -> None:
        self._feed(1 << 30)

    def observe(self, t: int, raw: Optional[Mapping[str, Any]], births: Optional[Sequence[Mapping[str, Any]]]=None, asset_names: Optional[Mapping[int, str]]=None, obs: Optional[Mapping[str, Any]]=None) -> Dict[str, Any]:
        t = int(t)
        engine = self.variant == 'engine'
        if os.environ.get('SF_AQ_LATE')=='1':
            self.aq_frame=raw
        self._feed(t)
        if obs is None:
            octx = O.ObsContext(decks={self.side: self.deck_cards}, tower_ids=self.tower_ids, opponent={self.side: DUMMY_OPPONENT} if engine else {}, own_taps={self.side: self._own_taps()}, strict=True, engine_calls=engine)
            obs = O.observation_v7(raw, self.side, octx)
        if int(obs['tick']) != t:
            raise F.FeatureError(f"observation at {obs['tick']} fed as tick {t}")
        self.hist.advance(t)
        if births is not None:
            names = asset_names or {}
            seen, glob = (self.hist.first_seen, self.tables.asset_names)
            new = [dict(b, asset_first=names.get(int(b['asset_first'])) or glob.get(int(b['asset_first']))) for b in births if int(b['id']) not in seen and int(b['born']) <= t]
            self.hist.observe_births(new)
        contiguous = self.last_read is not None and self.last_read == t - 1
        self.hist.observe_objects(t, obs, contiguous=contiguous if births is None else False)
        for key in sorted(self.unresolved):
            cv = self._caster_card(self.evt[key]['caster_uid'])
            if cv >= 0:
                self.evt[key]['card_vis'] = cv
                self.unresolved.discard(key)
                self._evt_changed()
        self.obs, self.t, self.last_read = (obs, t, t)
        self._self_check(t, obs)
        return obs

    def _own_taps(self):
        if self._own_taps_cache is not None:
            return self._own_taps_cache
        out = []
        for idx, o in self.own_cmds.items():
            r = o['rec']
            out.append({'source_index': idx, 'kind': r['kind'], 'deck_index': r['deck_index'] if r['kind'] == 'play' else None, 'cgid': r.get('cgid'), 'x': r['x'], 'y': r['y'], 'tap': r['tap'], 'due': r['D'], 'cost_eng': None, 'pd': None})
        self._own_taps_cache = out
        return out

    def _self_check(self, t: int, obs: Mapping[str, Any]) -> None:
        keep = []
        for c in self.pending_checks:
            if t < c['D'] + 1:
                keep.append(c)
                continue
            if c.get('hand_checked') is None:
                hand = [h.get('deck_index') for h in obs['self']['hand']]
                c['hand_checked'] = True
                if not c.get('in_hand_at_tap', True):
                    self.counts['self_check_hand_skipped_not_in_hand'] += 1
                elif c['deck'] in hand:
                    self._flag('deck_index_still_in_hand', c, t)
            names = self._expected_names(c)
            objs = [r.asset for r in self.hist.first_seen.values() if r.owner == self.side and r.play_index == c['p'] and (r.born == c['D'] + 1)]
            if names and objs:
                if any((n in names for n in objs)):
                    self.counts['self_check_ok'] += 1
                    self._unexplained_deck.discard(c['deck'])
                    continue
                detail = dict(c, seen=sorted(map(str, objs)), expected=sorted(names))
                other = self._other_deck_names(c)
                if any((n in other for n in objs)):
                    self._flag('spawn_names_mismatch', dict(detail, other_deck_card=True), t)
                elif c['deck'] in self._unexplained_deck:
                    self._flag('spawn_names_mismatch', dict(detail, repeated=True), t)
                else:
                    self._unexplained_deck.add(c['deck'])
                    self.counts['self_check_unexplained'] += 1
                    if len(self.unexplained) < 5:
                        self.unexplained.append({'check': 'spawn_names_unexplained', 'tick': t, **{k: v for k, v in detail.items() if k != 'hand_checked'}})
                continue
            if t < c['D'] + 1 + SELF_CHECK_WINDOW:
                keep.append(c)
            else:
                self.counts['self_check_unverified'] += 1
        self.pending_checks = keep

    def _other_deck_names(self, c) -> set:
        own = self.deck[c['deck']].key if 0 <= c['deck'] < 8 else None
        out = set()
        for d in self.deck:
            if d is None or d.key == own:
                continue
            entry = self.tables.spawn_plays.get(d.key) or {}
            out.update(entry.get('names') or [])
            for cls in (entry.get('classes') or {}).values():
                out.update(cls.get('names') or [])
        return out

    def _expected_names(self, c) -> set:
        dc = self.deck[c['deck']] if 0 <= c['deck'] < 8 else None
        entry = self.tables.spawn_plays.get(dc.key) if dc is not None else None
        if not entry:
            return set()
        cls = (entry.get('classes') or {}).get(str(int(c['el']) & 3), {})
        return set(cls.get('names') or entry.get('names') or [])

    def _flag(self, what, detail, t):
        self.halted = True
        self.flags.append({'check': what, 'tick': t, **{k: v for k, v in detail.items() if k != 'hand_checked'}})

    def _evt_changed(self) -> None:
        self._evt_cache = None

    def apply_client_rules(self, tokens: Dict[str, Any], rec: np.ndarray, evt: np.ndarray, t: int) -> None:
        row = tokens['row']
        gate = self.client_rules.get('min_tap_tick')
        if gate is not None and int(t) < int(gate):
            if row['slot_legal'].any() or row['ability_ready'].any():
                self.counts['client_gated'] += 1
            row['slot_legal'] = np.zeros_like(row['slot_legal'])
            row['ability_ready'] = np.zeros_like(row['ability_ready'])
            return
        if self.client_rules.get('client_mask'):
            ok = TK.tap_rule_ok(self.game, rec, evt, self.tok, 0)
            if (row['slot_legal'] & ~ok).any():
                self.counts['client_masked'] += 1
            row['slot_legal'] = row['slot_legal'] & ok
        slack = self.client_rules.get('ability_tap_slack')
        if slack is not None and row['ability_ready'].any():
            ready = row['ability_ready'].copy()
            for k in np.nonzero(ready[0])[0]:
                if not self.ability_tap_ok(tokens, rec, evt, int(k), t, int(slack)):
                    ready[0, k] = False
            if (ready != row['ability_ready']).any():
                self.counts['client_ability_masked'] += 1
            row['ability_ready'] = ready

    def ability_tap_ok(self, tokens: Mapping[str, Any], rec: np.ndarray, evt: np.ndarray, pointer: int, t: int, slack_ticks: int=0) -> bool:
        uids = tokens['row']['ent_uid'][0]
        uid = int(uids[pointer]) if pointer < len(uids) else -1
        name = next((u.get('name') or F.unit_name(u, self.ctx) for u in (self.obs or {}).get('units', []) if int(u['id']) == uid), None)
        cost = self.tables.ability_costs.get(str(name))
        if cost is None or int(cost) < 0:
            return False
        own = evt['owner'].astype(np.int64) == self.side
        tap, D = (evt['tap'].astype(np.int64), evt['D'].astype(np.int64))
        pending = int((np.maximum(evt['cost'].astype(np.int64), 0) * (own & (tap < t) & (t <= D))).sum())
        tt = np.array([int(t)])
        have = min(S.ELIXIR_MAX, int(rec['elixir'][0]) + int(S.elixir_generated(tt, tt + int(slack_ticks))[0]))
        return have - pending * S.ELIXIR_ONE >= int(cost) * S.ELIXIR_ONE

    def client_play_ok(self, row: Mapping[str, Any], slot: int, t: int) -> bool:
        if int(t) < int(S.INPUT_RULES['v6']['deploy_open_tick']):
            return False
        return bool(TK.tap_rule_ok(self.game, row['row'], row['evt'], self.tok, 0)[0][int(slot)])

    def evt_array(self) -> Tuple[np.ndarray, np.ndarray]:
        if self._evt_cache is None:
            a, d = self._evt_build()
            a.setflags(write=False)
            d.setflags(write=False)
            self._evt_cache = (a, d)
        return self._evt_cache

    def _evt_build(self) -> Tuple[np.ndarray, np.ndarray]:
        recs = sorted(self.evt.values(), key=lambda e: (e['D'], e['owner'], e['idx']))
        a = np.zeros(len(recs), S.EVT_V7)
        for i, e in enumerate(recs):
            gx, gy = F.tile_of(e['raw_x'], e['raw_y'])
            a[i] = (0, e['idx'], e['owner'], e['kind'], e['tap'], e['D'], e['status'], e['deck'], e['card'], e['card_vis'], e['el_vis'], e['caster_obj'], e['caster_uid'], e['raw_x'], e['raw_y'], gx, gy, max(-128, min(127, e['cost'])), -1, 0, 0, 0)
        return (a, np.array([e['delta'] for e in recs], dtype=np.int64))

    def make_row(self, seq: int=0, kind: int=FAMILY_WAIT, stratum: int=S.STRATUM_ACTION, weight: float=1.0, threat: bool=False, labels: Optional[Mapping[str, int]]=None, tokens: bool=True) -> Dict[str, Any]:
        t = self.t
        if not WS.residue_supported(t):
            raise AssertionError(f'row at tick {t}: P_TAP[{t % 10}] = 0')
        res = F.row_from_obs(self.obs, self.hist, self.ctx)
        rr = res.row
        lab = {'lab_slot': -1, 'lab_deck': -1, 'lab_gx': -1, 'lab_gy': -1, 'lab_cost': -1, 'lab_ability_uid': -1, 'lab_event': -1, 'lab_status': -1}
        lab.update(labels or {})
        rec = np.zeros(1, S.ROW_V7)
        rec[0] = (0, self.side, seq, t, kind, stratum, weight, int(bool(threat)), rr['elixir'], rr['opp_elixir'], rr['crowns'], rr['multiplier'], rr['hand_deck'], rr['hand_cost'], rr['hand_cost_eng'], rr['hand_flags'], rr['hand_evo'], rr['next_deck'], rr['queue'], rr['tower_hp'], rr['tower_flags'], lab['lab_slot'], lab['lab_deck'], lab['lab_gx'], lab['lab_gy'], lab['lab_cost'], lab['lab_ability_uid'], lab['lab_event'], lab['lab_status'], rr['n_ent'], rr['n_obj'])
        out = {'tick': t, 'seq': seq, 'row': rec, 'ent': res.ent, 'obj': res.obj, 'ready_uids': res.ready_uids, 'truncated': res.truncated}
        if tokens:
            evt, delta = self.evt_array()
            perm = (TK.parity_link_perm(self.parity_tag, self.side, t, seq) if self.parity_tag is not None else self.nprng.permutation(S.LINK_CODES).astype(np.int16))[None, :]
            draws = TK.EpisodeDraws(link_perm=perm, pi=self.pi, pop_null=False, delta=delta)
            out['tokens'] = TK.tokens_from_rows(self.game, rec, res.ent, res.obj, evt, draws, self.tok, self.profile, memo=self._tok_memo)
            if self.client_rules:
                self.apply_client_rules(out['tokens'], rec, evt, t)
            out['evt'] = evt
        self.rows.append(out)
        return out

    @property
    def act_params(self):
        from model_core.nn.sf_net import PolicyParams
        return PolicyParams.of(self.policy)

    @property
    def effective_params(self):
        return self.act_params.with_greedy(self.greedy)

    @property
    def gate_gen(self):
        from model_core.nn.sf_net import gate_generator_for
        if self._gate_gen is None or self._gate_gen[0] is not self.torch_gen:
            self._gate_gen = (self.torch_gen, gate_generator_for(self.torch_gen))
        return self._gate_gen[1]

    def corner_play(self, deck_index: int, t: int) -> bool:
        if not 0 <= deck_index < len(self.deck):
            return False
        keys = [d.key for d in self.deck]
        key = keys[deck_index]
        if key in F.MIRROR_KEYS:
            ref = mirror_copy_deck(self.hist.own_taps, t, keys)
            key = None if ref is None else keys[ref]
        return corner_card(key)

    def gameplay_history(self, tick):
        events = []
        cards = self.tables.cards.entries
        for event in self.evt.values():
            own = event['owner'] == self.side
            visible = event['tap'] if own else event['D']
            status = event['status']
            if visible >= tick or status in (F.ST_REJECTED, F.ST_NOT_REACHED) or (not own and status != F.ST_ACCEPTED):
                continue
            if event['kind'] == F.EVT_ABILITY:
                key, cell = '<ability>', S.N_CELLS
            else:
                card = event['card_vis']
                item = cards[card] if 0 <= card < len(cards) else {}
                key = item.get('card_key') or item.get('key') or '<unknown>'
                x, y = O.to_view(event['raw_x'], event['raw_y'], self.side)
                gx, gy = x // O.TILE, y // O.TILE
                cell = gy * S.GRID_X + gx if 0 <= gx < S.GRID_X and 0 <= gy < S.GRID_Y else S.N_CELLS
            events.append((visible, key, cell, 1 if own else 2))
        return events

    def query(self, t: int, threat: bool, u_commit: int, *, commit_candidate: bool=True, blocked_slots: Sequence[int]=(), barrel_placement=None, gameplay_policy=None) -> Dict[str, Any]:
        import torch
        from model_core.nn.sf_net import MASK_FILL, sample_actions
        if self.policy is None:
            raise RuntimeError('no policy')
        if not WS.residue_supported(t):
            raise AssertionError(f'query at tick {t}: P_TAP[{t % 10}] = 0')
        s = 'threat' if threat else 'base'
        row = self.make_row(kind=FAMILY_WAIT, stratum=S.STRATUM_THREAT if threat else S.STRATUM_BASE, weight=WS.WEIGHT[s], threat=threat)
        tok = row['tokens']
        if blocked_slots:
            legal = tok['row']['slot_legal'].copy()
            legal[:, list(blocked_slots)] = False
            tok['row']['slot_legal'] = legal
        p = next(self.policy.parameters())
        fdt = p.dtype
        from_np = torch.from_numpy

        def conv(v):
            x = from_np(np.ascontiguousarray(v))
            return x.to(fdt) if v.dtype.kind == 'f' and x.dtype != fdt else x
        tt = {'groups': {name: {k: conv(v) for k, v in grp.items()} for name, grp in tok['groups'].items()}, 'row': {k: conv(tok['row'][k]) for k in ('slot_legal', 'ability_ready', 'cell_mask_id')}}
        tt['row']['threat'] = torch.tensor([int(bool(threat))])
        pos = torch.from_numpy(tok['row']['pos']).to(p.dtype)
        out = self.policy.peek(tt, pos, self.state, ticks=torch.tensor([t]))
        if self.cell_mask == 'on':
            from model_core.nn.sf_net import apply_cell_mask
            out = dict(out)
            out['cells'] = apply_cell_mask(out['cells'], tt['row']['cell_mask_id'].reshape(out['cells'].shape[:-1]))
        if gameplay_policy is not None:
            if hasattr(gameplay_policy, 'blend_live'):
                out = gameplay_policy.blend_live(out, self, row['row'], t, MASK_FILL)
            else:
                out = gameplay_policy.blend(out, t, [c['card_key'] for c in self.deck_cards],
                                            self.gameplay_history(t), row['row']['hand_deck'][0], MASK_FILL)
            self.counts['gameplay_policy_queries'] += 1
        dt_ticks = hazard_dt_ticks(self.hazard_dt, t, self.t_prev_query)
        pp = self.act_params
        if self.greedy is not None and (not self._override_noted) and (pp.with_greedy(self.greedy) != pp):
            self._override_noted = True
            self.counts['greedy_override'] += 1
            warnings.warn(f"SeatAdapter {self.name}: explicit greedy={self.greedy} overrides the checkpoint's greedy flags {pp.greedy} (experiments only; deployment passes no greedy)", stacklevel=2)
        act = sample_actions(out, torch.tensor([dt_ticks]), greedy=self.greedy, params=pp, generator=self.torch_gen, gate_generator=self.gate_gen if pp.gate_stream == 'separate' else None)
        if getattr(self,'aq_frame',None) is not None:
            from aq_late import protect
            protect(self,t,self.aq_frame,row,tok,out,act,blocked_slots)
        family = int(act['family'][0])
        if self.halted:
            family = FAMILY_WAIT
        decision = {'family': family, 'probs': act['probs'][0].tolist(), 'tick': t, 'dt': dt_ticks}
        if family == FAMILY_PLAY:
            slot = int(act['slot'][0])
            cell = int(act['cell'][0])
            deck_index = int(row['row']['hand_deck'][0][slot])
            if barrel_placement is not None and 0 <= deck_index < len(self.deck_cards):
                from model_core.barrel_placement import BARREL_KEYS, locate, relative_cell

                key = self.deck_cards[deck_index]['card_key']
                if key in BARREL_KEYS:
                    previous = None
                    for idx in reversed(self.own_cmds):
                        event = self.evt.get((self.side, idx))
                        if not event or event['kind'] != F.EVT_PLAY or event['deck'] != deck_index or event['status'] != F.ST_ACCEPTED:
                            continue
                        previous_cell = relative_cell(event['raw_x'], event['raw_y'], self.side)
                        if previous_cell is not None:
                            lane, offset = locate(previous_cell)
                            if offset is not None:
                                previous = (lane, offset)
                        break
                    adjusted = barrel_placement.choose(
                        cell, out['cells'][0, slot].tolist(), t, previous,
                        key == 'goblin-barrel-ev1', row['row']['tower_hp'][0], MASK_FILL / 2,
                    )
                    if adjusted != cell:
                        self.counts['barrel_placement_adjusted'] += 1
                        cell = adjusted
            corner = self.corner_play(deck_index, t)
            x, y = decode_cell(cell, self.side, corner)
            if corner:
                self.counts['corner_decode'] += 1
            decision.update(slot=slot, deck_index=deck_index, cell=cell, x=x, y=y)
            self.counts['play_decisions'] += 1
            if not self.client_play_ok(row, slot, t):
                self.counts['play_client_refused'] += 1
        elif family == FAMILY_ABILITY:
            k = int(act['ability'][0])
            uid = tok['row']['ent_uid'][0][k] if k < tok['row']['ent_uid'].shape[1] else -1
            decision.update(pointer=k, cgid=int(uid))
            self.counts['ability_decisions'] += 1
            if not self.ability_tap_ok(tok, row['row'], row['evt'], k, t, 0):
                self.counts['ability_client_refused'] += 1
        committed = family != FAMILY_WAIT or (commit_candidate and WS.commit_wait(u_commit, s))
        self.policy.commit(self.state, torch.tensor([committed]))
        decision['committed'] = committed
        self.t_prev_query = t
        self.rows[-1]['committed'] = committed
        return decision

class DecisionClock:

    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.blocks: Dict[int, Tuple[int, int]] = {}

    def block(self, k: int) -> Tuple[int, int]:
        if k not in self.blocks:
            r = WS.decision_residue(self.rng.getrandbits(64))
            self.blocks[k] = (10 * k + r, self.rng.getrandbits(64))
        return self.blocks[k]

    def next_tick(self, after: int) -> Tuple[int, int]:
        k = max(0, int(after) // 10)
        while True:
            tick, u = self.block(k)
            if tick > after:
                if not WS.residue_supported(tick):
                    raise AssertionError(f'decision tick {tick} off P_TAP support')
                return (tick, u)
            k += 1
PLAY_EPISODE_VARIANTS = ('engine', 'emu')

def play_episode(env, seats: Mapping[int, Any], tables: AdapterTables, *, seed: int=0, events='source', max_ticks: Optional[int]=None) -> Dict[str, Any]:
    E, R, _ = env_modules()
    for o, seat in seats.items():
        if isinstance(seat, SeatAdapter) and seat.variant not in PLAY_EPISODE_VARIANTS:
            raise ValueError(f'seat {o}: variant {seat.variant!r} is a parity diagnostic; play_episode supports {PLAY_EPISODE_VARIANTS}')
    raw = env.reset(events=events)
    clocks, nxt = ({}, {})
    for o, seat in seats.items():
        if isinstance(seat, SeatAdapter):
            seat.start(raw, env.towers)
            clocks[o] = DecisionClock(int(seed) * 1000003 + o & 4294967295)
            nxt[o] = clocks[o].next_tick(env.tick - 1)
    replays = [s for s in seats.values() if not isinstance(s, SeatAdapter)]
    decisions, refused, landed = (defaultdict(list), [], [])
    agents = {o for o, s in seats.items() if isinstance(s, SeatAdapter)}
    budget = min(env.budget, max_ticks or env.budget)
    every_tick = [o for o, s in seats.items() if isinstance(s, SeatAdapter) and s.variant == 'emu']
    overflow = None
    while not env.stopped and env.tick < budget:
        t = env.tick
        here = [o for o in nxt if nxt[o][0] == t]
        replay_here = any((t in s.by_tap for s in replays))
        between = [o for o in every_tick if o not in here]
        if between:
            probe = env.snapshot('probe')
            for o in between:
                seats[o].observe(t, client_raw(probe, tracker=False))
        if here or replay_here:
            full = env.snapshot('full')
            for o in here:
                seat = seats[o]
                engine = seat.variant == 'engine'
                raw_o = full if engine else client_raw(full, tracker=False)
                seat.observe(t, raw_o, births=env.births(t) if engine else None, asset_names=env.asset_names)
                d = seat.query(t, WS.threat(raw_o, o, tables.card_cast), nxt[o][1])
                decisions[o].append(d)
                cmd = None
                if d['family'] == FAMILY_PLAY and d.get('deck_index', -1) >= 0:
                    cmd = E.Command(owner=o, kind='play', tap=t, deck_index=d['deck_index'], x=d['x'], y=d['y'])
                elif d['family'] == FAMILY_ABILITY and d.get('cgid', -1) >= 0:
                    cmd = E.Command(owner=o, kind='ability', tap=t, cgid=d['cgid'])
                if cmd is not None:
                    rec = env.schedule(cmd)
                    if rec.get('stage') == 'schedule':
                        refused.append(rec)
                    else:
                        seat.on_own_scheduled(rec)
                nxt[o] = clocks[o].next_tick(t)
            if replay_here:
                for _, cmd in R.commands_at(replays, t):
                    env.schedule(cmd)
        stops = [nxt[o][0] for o in nxt] + [budget] + ([t + 1] if every_tick else [])
        for seat in replays:
            stops += [x for x in seat.taps() if x > t][:1]
        info = env.step_to(min((x for x in stops if x > t)))
        overflow = info.get('overflow_fixed', overflow)
        for o, seat in seats.items():
            if isinstance(seat, SeatAdapter):
                seat.on_info(info)
        landed += [rec for rec in info.get('outcomes', []) if int(rec.get('owner', -1)) in agents]
    if not env.stopped:
        tail = env.step_to(env.budget)
        overflow = tail.get('overflow_fixed', overflow)
        landed += [rec for rec in tail.get('outcomes', []) if int(rec.get('owner', -1)) in agents]
    term = env.terminal()
    return {'terminal': term, 'decisions': dict(decisions), 'refused': refused, 'landed': landed, 'flags': {o: s.flags for o, s in seats.items() if isinstance(s, SeatAdapter)}, 'env_counters': dict(getattr(env, 'counters', {})), 'overflow_fixed': overflow}

def record_feed(game: Mapping[str, Any], caster: str='tap'):
    if caster not in ('tap', 'landing'):
        raise ValueError(caster)
    decks = game['decks']
    sched, pubs, outs = ([], [], [])
    for ev in game['events']:
        o = int(ev['owner'])
        kind = ev['kind']
        cg, name = (None, None)
        if kind == 'ability' and caster == 'landing':
            cg = ev.get('cgid') if ev.get('cgid') is not None and ev.get('cgid') >= 0 else None
            name = ev.get('caster_name') if cg is not None else None
        elif kind == 'ability' and 'pending_cgid' not in ev:
            cg = ev.get('cgid') if ev.get('cgid') is not None and ev.get('cgid') >= 0 else None
            name = ev.get('caster_name') if cg is not None else None
        elif kind == 'ability':
            cg = ev.get('pending_cgid')
            if cg is not None:
                name = ev.get('tap_caster_name') if cg == ev.get('tap_cgid') else ev.get('caster_name') if cg == ev.get('cgid') else None
        base = {'owner': o, 'source_index': int(ev['source_index']), 'tap': int(ev['tap']), 'D': int(ev['landing_clock']), 'kind': kind, 'x': int(ev['raw_x']), 'y': int(ev['raw_y'])}
        di = ev.get('deck_index')
        sched.append(dict(base, deck_index=-1 if di is None else int(di), cgid=cg, caster_name=name))
        pubs.append(dict(base, card_gid=decks[o][di].get('native_gid') if di is not None else None, pd=ev.get('pd'), cgid=cg, caster_name=name))
        outs.append(dict(base, status=ev['status'], pd=ev.get('pd'), cgid_landed=ev.get('cgid'), caster_landed=ev.get('caster_name')))
    return (sched, pubs, outs)

def replay_record_side(game: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], side: int, tables: AdapterTables, *, population: int, tag: Optional[str]=None, caster: str='tap', input_rules: Optional[str]=None) -> SeatAdapter:
    tag = tag or game['replay_id']
    real_end = int(game['real_end_tick'])
    a = SeatAdapter(side, game['decks'][side], tables, population=population, parity_tag=tag, input_rules=input_rules)
    first = min(rows, key=lambda r: int(r['tick']))
    towers = [{'id': t['id'], 'owner': t['owner'], 'x': t['x'], 'y': t['y'], 'max_hp': t['max_hp'], 'name': t['name']} for t in game['towers']]
    a.start(None, towers)
    sched, pubs, outs = record_feed(game, caster)
    for p in pubs:
        a.on_opp_command(p)
    for r in outs:
        if r['owner'] != side:
            a.on_outcome(r)
    cols = list(game['object_columns'])
    names = {int(k): v for k, v in (game.get('asset_names') or {}).items()}
    births = sorted((dict(zip(cols, o)) for o in game['objects']), key=lambda b: (b['born'], b['id']))
    by_tick: Dict[int, List[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        if int(r['owner']) == side and int(r['tick']) <= real_end:
            by_tick[int(r['tick'])].append(r)
    own_by_tap = defaultdict(list)
    for rec in sched:
        if rec['owner'] == side:
            own_by_tap[rec['tap']].append(rec)
    out_by_idx = {r['source_index']: r for r in outs if r['owner'] == side}
    for t in sorted(by_tick):
        rs = sorted(by_tick[t], key=lambda r: int(r['seq']))
        a.observe(t, None, births=[b for b in births if b['born'] <= t], asset_names=names, obs=rs[0]['obs'])
        for r in rs:
            act = r['action']
            kind = {'wait': FAMILY_WAIT, 'play': FAMILY_PLAY, 'ability': FAMILY_ABILITY}[act[0]]
            w = r.get('wait') or {}
            stratum = S.STRATUM_ACTION if kind != FAMILY_WAIT else S.STRATUM_THREAT if w.get('stratum') == 'threat' else S.STRATUM_BASE
            a.make_row(seq=int(r['seq']), kind=kind, stratum=stratum, weight=float(w.get('weight', 1.0)), threat=bool(r.get('threat')))
        for rec in sorted(own_by_tap.get(t, ()), key=lambda r: r['source_index']):
            a.on_own_scheduled(rec)
            a.on_outcome(out_by_idx[rec['source_index']])
    a.flush()
    return a

def compare_records(a: np.ndarray, b: np.ndarray, skip=()) -> Dict[str, int]:
    if len(a) != len(b):
        return {'__len__': 1}
    out = {}
    for name in a.dtype.names:
        if name in skip:
            continue
        x, y = (a[name], b[name])
        neq = ~np.all((x == y).reshape(len(x), -1), axis=1) if len(x) else np.zeros(0, bool)
        if neq.any():
            out[name] = int(neq.sum())
    return out

def compare_tokens(ref: Mapping[str, Any], r: int, got: Mapping[str, Any]) -> Dict[str, Any]:
    diffs = {}
    for name, spec in S.GROUPS.items():
        A, B = (ref['groups'][name], got['groups'][name])
        va, vb = (A['valid'][r], B['valid'][0])
        n = max(len(va), len(vb))
        pa = np.zeros(n, bool)
        pa[:len(va)] = va
        pb = np.zeros(n, bool)
        pb[:len(vb)] = vb
        if not np.array_equal(pa, pb):
            diffs[name] = {'valid': [int(pa.sum()), int(pb.sum())]}
            continue
        idx = np.nonzero(pa)[0]
        if not len(idx):
            continue
        bad = {}
        fa, fb = (A['feat'][r][idx], B['feat'][0][idx])
        if not np.array_equal(fa, fb):
            cols = np.nonzero(np.any(fa != fb, axis=0))[0]
            bad['feat'] = sorted({spec.features[c].split('[')[0] for c in cols})
        ca, cb = (A['cat'][r][idx], B['cat'][0][idx])
        if not np.array_equal(ca, cb):
            cols = np.nonzero(np.any(ca != cb, axis=0))[0]
            bad['cat'] = [spec.cats[c][0] for c in cols]
        la, lb = (A['lnk'][r][idx], B['lnk'][0][idx])
        if not np.array_equal(la, lb):
            cols = np.nonzero(np.any(la != lb, axis=0))[0]
            bad['lnk'] = [spec.roles[c] for c in cols]
        if bad:
            diffs[name] = bad
    for k in ('slot_legal', 'ability_ready', 'n_self', 'tq', 'cell_mask_id'):
        if not np.array_equal(np.asarray(ref['row'][k][r]), np.asarray(got['row'][k][0])):
            diffs[f'row.{k}'] = True
    return diffs

def _ref_side(arrays, side, tag, tables):
    g = arrays['games'][0].copy()
    g['form_mismatch'] = 0
    lo, hi = (int(g['row_lo'][side]), int(g['row_hi'][side]))
    rows = arrays['rows'][lo:hi]
    n_ent = arrays['rows']['n_ent'].astype(np.int64)
    n_obj = arrays['rows']['n_obj'].astype(np.int64)
    eo = np.concatenate([[0], np.cumsum(n_ent)])
    oo = np.concatenate([[0], np.cumsum(n_obj)])
    ent, obj = (arrays['entity'][eo[lo]:eo[hi]], arrays['object'][oo[lo]:oo[hi]])
    evt = arrays['events'][int(g['evt_lo']):int(g['evt_hi'])]
    draws = TK.draw_parity(tag, side, rows, evt, tables.tok)
    toks = TOKENS_FROM_ROWS(g, rows, ent, obj, evt, draws, tables.tok)
    ent_rows = [ent[eo[lo + i] - eo[lo]:eo[lo + i + 1] - eo[lo]] for i in range(hi - lo)]
    obj_rows = [obj[oo[lo + i] - oo[lo]:oo[lo + i + 1] - oo[lo]] for i in range(hi - lo)]
    return {'rows': rows, 'ent': ent_rows, 'obj': obj_rows, 'tokens': toks, 'evt': evt}
ROW_SKIP = ('game',)
ROW_SKIP_CLIENT = ('game', 'hand_cost_eng')
EVT_PUBLIC = ('idx', 'owner', 'kind', 'tap', 'D', 'status', 'card_vis', 'el_vis', 'caster_obj', 'caster_uid', 'raw_x', 'raw_y', 'gx', 'gy', 'cost')
LEAK_PREFIXES = ('ROW.hand_flags', 'TOK.GLOBAL.feat.e_self_after_pending', 'TOK.PENDING.', 'TOK.OPP_PENDING.', 'TOK.HAND.', 'TOK.row.slot_legal')

def row_diff_keys(d, de, do, td) -> List[str]:
    keys = ['ROW.' + c for c in d] + ['ENT.' + c for c in de] + ['OBJ.' + c for c in do]
    for g, v in td.items():
        if isinstance(v, dict):
            for kk, names in v.items():
                keys += [f'TOK.{g}.valid'] if kk == 'valid' else [f'TOK.{g}.{kk}.{nm}' for nm in names]
        else:
            keys.append('TOK.' + g)
    return keys
GAP_MARKS = ('born', 'target_unchanged', 'spawn', 'OBJ.flags', 'ENT.ab', 'eta', '.lnk.')
OPP_CARD_PREFIXES = ('TOK.OPP_PENDING.', 'TOK.EVENT_RECENT.', 'TOK.DECK_OPP.')

def classify_row(keys: Sequence[str], tick: int, leak_windows: Sequence[Tuple[int, int]], gap: bool=False, pd_windows: Sequence[Tuple[int, int]]=()) -> str:
    if keys and all(('eta' in k for k in keys)):
        return 'eta'
    if keys and all((k.startswith(OPP_CARD_PREFIXES) for k in keys)) and any((lo < tick <= hi for lo, hi in pd_windows)):
        return 'opp_pd_tap_vs_landing'
    if gap and keys and all((any((m in k for m in GAP_MARKS)) for k in keys)):
        return 'read_gap'
    if keys and all((k.startswith(LEAK_PREFIXES) for k in keys)) and any((lo <= tick <= hi for lo, hi in leak_windows)):
        return 'importer_tap_caster'
    return 'other'

def leak_windows_of(game: Mapping[str, Any]) -> List[Tuple[int, int]]:
    out = []
    for e in game.get('events', ()):
        if e.get('kind') != 'ability' or 'pending_cgid' not in e:
            continue
        landing = e.get('cgid') if e.get('cgid') is not None and int(e['cgid']) >= 0 else None
        if e.get('pending_cgid') != landing:
            out.append((int(e['tap']), int(e['landing_clock']) + 1))
    return out

def compare_side(ref, rows: List[Dict[str, Any]], real_end: int, variant: str, leak_windows: Sequence[Tuple[int, int]]=(), gap: bool=False, pd_windows: Sequence[Tuple[int, int]]=()) -> Dict[str, Any]:
    byk = {(int(r['tick']), int(r['seq'])): r for r in rows}
    classes = Counter()
    rep = Counter()
    cols = Counter()
    groups = Counter()
    examples = []
    is_gap, gap = (gap, Counter())
    skip = ROW_SKIP if variant == 'engine' else ROW_SKIP_CLIENT
    seen = set()
    for i, rr in enumerate(ref['rows']):
        key = (int(rr['tick']), int(rr['seq']))
        rep['ref_rows'] += 1
        a = byk.get(key)
        if a is None:
            rep['missing_rows'] += 1
            if len(examples) < 8:
                examples.append({'tick': key[0], 'seq': key[1], 'missing': True})
            continue
        seen.add(key)
        bad = False
        d = compare_records(ref['rows'][i:i + 1], a['row'], skip)
        for c in d:
            cols['ROW.' + c] += 1
        bad |= bool(d)
        de = compare_records(ref['ent'][i], a['ent'])
        do = compare_records(ref['obj'][i], a['obj'])
        for c in de:
            cols['ENT.' + c] += 1
        for c in do:
            cols['OBJ.' + c] += 1
        bad |= bool(de) or bool(do)
        if variant != 'engine':
            if any((c in de for c in ('born_dt', '__len__'))) or any((c in do for c in ('born_dt', '__len__'))):
                gap['born_dt'] += 1
            if '__len__' not in do and len(a['obj']) and np.any(ref['obj'][i]['flags'] & S.OF_TARGET_UNCHANGED != a['obj']['flags'] & S.OF_TARGET_UNCHANGED):
                gap['target_unchanged'] += 1
            sr = False
            if '__len__' not in de and len(a['ent']):
                sr |= bool(np.any(ref['ent'][i]['ab'] & S.AB_SPAWN_ROOT != a['ent']['ab'] & S.AB_SPAWN_ROOT))
            if '__len__' not in do and len(a['obj']):
                sr |= bool(np.any(ref['obj'][i]['flags'] & S.OF_SPAWN_ROOT != a['obj']['flags'] & S.OF_SPAWN_ROOT))
            gap['spawn_root'] += sr
            gap['any_of_three'] += bool(sr or 'born_dt' in de or 'born_dt' in do or ('__len__' not in do and len(a['obj']) and np.any(ref['obj'][i]['flags'] & S.OF_TARGET_UNCHANGED != a['obj']['flags'] & S.OF_TARGET_UNCHANGED)))
        td = compare_tokens(ref['tokens'], i, a['tokens'])
        for g, v in td.items():
            if isinstance(v, dict):
                for kk, names in v.items():
                    if kk == 'valid':
                        groups[f'{g}.valid'] += 1
                    else:
                        for nm in names:
                            groups[f'{g}.{kk}.{nm}'] += 1
            else:
                groups[g] += 1
        rep['token_rows_mismatch'] += bool(td)
        rep['array_rows_mismatch'] += bad
        cls = None
        if bad or td:
            cls = classify_row(row_diff_keys(d, de, do, td), key[0], leak_windows, is_gap, pd_windows)
            classes[cls] += 1
        if (bad or td) and len(examples) < 8:
            examples.append({'tick': key[0], 'seq': key[1], 'class': cls, 'row': d, 'ent': de, 'obj': do, 'tokens': {k: v for k, v in td.items()}})
    extra = [k for k in byk if k not in seen]
    rep['extra_rows_post_end'] = sum((1 for k in extra if k[0] > real_end))
    rep['extra_rows'] = len(extra) - rep['extra_rows_post_end']
    return {'counts': dict(rep), 'columns': dict(cols), 'token_groups': dict(groups), 'examples': examples, 'read_gap': dict(gap), 'row_classes': dict(classes)}

def compare_evt(ref_evt: np.ndarray, adapter: SeatAdapter, stop: int=1 << 30) -> Dict[str, Any]:
    got, _ = adapter.evt_array()
    side = adapter.side
    ref = {(int(e['owner']), int(e['idx'])): e for e in ref_evt}
    out = Counter()
    ex = []
    for e in got:
        k = (int(e['owner']), int(e['idx']))
        r = ref.get(k)
        if r is None:
            out['extra'] += 1
            continue
        for c in EVT_PUBLIC + (('deck', 'card') if k[0] == side else ()):
            if r[c] != e[c]:
                out[('own.' if k[0] == side else 'opp.') + c] += 1
                if len(ex) < 12:
                    ex.append({'owner': k[0], 'idx': k[1], 'col': c, 'ref': int(r[c]), 'got': int(e[c]), 'kind': int(r['kind']), 'status': int(r['status']), 'pd_src': int(r['pd_src'])})
    have = {(int(e['owner']), int(e['idx'])) for e in got}
    for k, r in ref.items():
        if k in have:
            continue
        out['missing_tap_at_or_after_stop' if int(r['tap']) >= stop else 'missing'] += 1
    return {'counts': dict(out), 'examples': ex}

def locate_case(tag, cases_root=None):
    roots = ([Path(cases_root)] if cases_root else []) + [Path('/opt/sf/work/il-v7/full-export/cases-v6'), Path('/opt/sf/work/il-v6/full-export/cases')]
    for r in roots:
        if (r / tag / 'case.json').is_file():
            return r / tag
    base = Path('/opt/sf/work/il-v7/full-export/reference/v6-baseline/games') / tag / 'case'
    if (base / 'case.json').is_file():
        return base
    raise FileNotFoundError(f'no case for {tag}')

def remote_case_for(tag, case_dir, prefix):
    link = Path(prefix) / 'cases' / tag
    real = os.path.realpath(case_dir)
    if link.exists() and os.path.realpath(link) == real:
        return (f'cases/{tag}', [])
    return (real, ['-v', f'{real}:{real}:ro'])

def read_game(pilot: Path, tag: str, chunk_of: Mapping[str, str]):
    IM = _load('import_native_il_v7', ROOT / 'tools' / 'import_native_il_v7.py')
    path = Path(pilot) / 'samples' / chunk_of[tag]
    for game, rows in IM.ChunkReader(path):
        if game.get('replay_id') == tag:
            return (game, rows)
    raise KeyError(tag)

def chunk_index(pilot: Path) -> Dict[str, str]:
    import re
    pat = re.compile('"replay_id":"([^"]+)"')
    out = {}
    for p in sorted((Path(pilot) / 'samples').glob('chunk-*.jsonl.gz')):
        with gzip.open(p, 'rt') as f:
            for line in f:
                if line.startswith('{"kind":"game"'):
                    out[pat.search(line[:200]).group(1)] = p.name
    return out

def parity_game(tag: str, game: Mapping[str, Any], rows: List[Mapping[str, Any]], args, tables: AdapterTables) -> Dict[str, Any]:
    E, R, _ = env_modules()
    t0 = time.time()
    IM = tables.IM
    ga = IM.import_game(game, rows, tables.im)
    arrays = IM.assemble([ga])
    ref = {s: _ref_side(arrays, s, tag, tables) for s in (0, 1)}
    case_dir = locate_case(tag, args.cases_root)
    plan = json.loads((case_dir / 'plan.json').read_text())
    remote, mounts = remote_case_for(tag, case_dir, args.prefix)
    env = E.BattleEnvV7(case_dir, prefix=args.prefix, remote_case=remote, mounts=mounts, budget=int(game['budget']))
    tap_mode = getattr(args, 'tap_units', 'record')
    tap_units = R.tap_units_from_record(game) if tap_mode == 'record' else None
    variants = [v for v in args.variants.split(',') if v]
    every_tick = any((v.startswith(('emu', 'gap')) for v in variants))
    gap_rates = {'gap1': args.gap_rate, 'gap2': 2 * args.gap_rate}
    population = int(arrays['games'][0]['population'])
    real_end = int(game['real_end_tick'])
    report: Dict[str, Any] = {'tag': tag, 'variants': {}, 'rows_ref': {s: len(ref[s]['rows']) for s in (0, 1)}}
    try:
        raw0 = env.reset(seed=plan.get('seed'), events='source')
        drivers = R.ReplayDriver.pair(case_dir, 'force', plan, tap_units=tap_units)
        decks = {o: game['decks'][o] for o in (0, 1)}
        adapters: Dict[str, Dict[int, SeatAdapter]] = {}
        for v in variants:
            base = 'engine' if v == 'engine' else 'client' if v == 'client' else 'emu'
            adapters[v] = {}
            for s in (0, 1):
                a = SeatAdapter(s, decks[s], tables, population=population, variant=base, parity_tag=tag, name=v)
                a.start(raw0, env.towers)
                adapters[v][s] = a
        taps = {o: [max(0, t) for t in drivers[o].tap_ticks_raw()] for o in (0, 1)}
        source_end = int(game['source_end_tick'])
        profiles, planned = WS.plan_game(tag, taps, min(source_end, env.budget), native_stop_tick=env.budget + 1)
        blocks = {o: {b.tick: b for b in planned[o]} for o in (0, 1)}
        own_stops = {o: set(drivers[o].taps()) | set(blocks[o]) for o in (0, 1)}
        sparse = sorted(own_stops[0] | own_stops[1])
        gap_rng = {v: random.Random(f'{tag}|{v}') for v in variants}
        gap_reads = {v: Counter() for v in variants if v in gap_rates}
        t_start = env.tick
        stops = range(t_start, env.budget) if every_tick else [t for t in sparse if t >= t_start]
        for c in stops:
            info = env.step_to(c)
            if env.stopped:
                for v in variants:
                    for s in (0, 1):
                        adapters[v][s].on_info(info)
                break
            for v in variants:
                for s in (0, 1):
                    adapters[v][s].on_info(info)
            at_stop = c in own_stops[0] or c in own_stops[1]
            full = env.snapshot('full') if at_stop else None
            probe = full if full is not None else env.snapshot('probe') if every_tick else None
            births = env.births(c) if at_stop and any((v in ('engine', 'client') for v in variants)) else None
            for v in variants:
                for s in (0, 1):
                    a = adapters[v][s]
                    mine = c in own_stops[s]
                    if v == 'engine':
                        if mine:
                            a.observe(c, full, births=births, asset_names=env.asset_names)
                    elif v == 'client':
                        if mine:
                            a.observe(c, client_raw(full, tracker=True), births=births, asset_names=env.asset_names)
                    else:
                        if v in gap_rates and (not mine):
                            gap_reads[v]['eligible'] += 1
                            if gap_rng[v].random() < gap_rates[v]:
                                gap_reads[v]['dropped'] += 1
                                continue
                        a.observe(c, client_raw(probe, tracker=False))
            for s in (0, 1):
                events_here = [r for r in drivers[s].by_tap.get(c, ())]
                if events_here:
                    for seq, r in enumerate(sorted(events_here, key=lambda r: r['source_index'])):
                        kind = FAMILY_ABILITY if r['kind'] == 'ability' else FAMILY_PLAY
                        for v in variants:
                            a = adapters[v][s]
                            labels = {'lab_event': r['source_index']}
                            if kind == FAMILY_PLAY:
                                hand = [h.get('deck_index') for h in a.obs['self']['hand']]
                                gx, gy = O.tile_of(*O.to_view(r['x'], r['y'], s))
                                labels.update(lab_slot=hand.index(r['deck_index']) if r['deck_index'] in hand else -1, lab_deck=r['deck_index'], lab_gx=gx, lab_gy=gy)
                            row = a.make_row(seq=seq, kind=kind, stratum=S.STRATUM_ACTION, weight=1.0, threat=WS.threat(full, s, tables.card_cast), labels=labels)
                            row['source_index'] = r['source_index']
                elif c in blocks[s]:
                    threat = WS.threat(full, s, tables.card_cast)
                    dec = WS.decide(blocks[s][c], threat)
                    if dec is not None:
                        for v in variants:
                            adapters[v][s].make_row(seq=0, kind=FAMILY_WAIT, stratum=S.STRATUM_THREAT if dec.stratum == 'threat' else S.STRATUM_BASE, weight=dec.weight, threat=threat)
            for _, cmd in R.commands_at(drivers, c):
                s = cmd.owner
                rec = env.schedule(cmd)
                if rec.get('stage') == 'schedule':
                    report.setdefault('schedule_refusals', []).append(rec)
                    continue
                for v in variants:
                    adapters[v][s].on_own_scheduled(rec)
        info = env.step_to(env.budget)
        for v in variants:
            for s in (0, 1):
                adapters[v][s].on_info(info)
                adapters[v][s].flush()
        term = env.terminal()
    finally:
        env.close()
    out_check = R.outcome_check(term, game)
    report['outcome'] = out_check
    report['choices'] = {'used_at_tap': len(drivers[0].cursor.decisions), 'plan': len(plan.get('choices') or [])}
    if gap_rates:
        report['read_gap_reads'] = {v: {'assumed_rate': gap_rates[v], **dict(gap_reads.get(v, {}))} for v in gap_rates if v in variants}
    pd_windows = {o: [] for o in (0, 1)}
    for o in (0, 1):
        for cmd in env.history[o]:
            if cmd.kind != 'play' or cmd.status not in ('accepted', 'rejected'):
                continue
            landed = ((cmd.response or {}).get('selection') or {}).get('pd')
            if landed is not None and (cmd.tap_pd is None or (int(landed) >> 28, int(landed) & 3) != (int(cmd.tap_pd) >> 28, int(cmd.tap_pd) & 3)):
                pd_windows[o].append((int(cmd.tap), 1 << 30))
    report['opp_pd_tap_vs_landing_events'] = {o: len(w) for o, w in pd_windows.items()}
    report['tap_units'] = {'mode': tap_mode, 'from_record': tap_units is not None}
    report['env_counters'] = dict(env.counters)
    leak = leak_windows_of(game)
    report['importer_tap_caster_events'] = len(leak)
    for v in variants:
        for s in (0, 1):
            a = adapters[v][s]
            for row in a.rows:
                si = row.get('source_index')
                if si is None:
                    continue
                o = a.own_cmds.get(si)
                e = a.evt.get((s, si))
                rr = row['row']
                rr['lab_status'] = e['status'] if e is not None else -1
                if rr['kind'][0] == FAMILY_PLAY and o is not None:
                    rr['lab_cost'] = o['cost']
                if rr['kind'][0] == FAMILY_ABILITY and e is not None:
                    cg = e.get('landed_uid', -1) if e['status'] == F.ST_ACCEPTED else -1
                    rr['lab_ability_uid'] = cg if cg >= 0 and cg in row['ready_uids'] else -1
    for v in variants:
        report['variants'][v] = {}
        for s in (0, 1):
            a = adapters[v][s]
            cmp = compare_side(ref[s], a.rows, real_end, 'engine' if v == 'engine' else 'client', leak, gap=v.startswith('gap'), pd_windows=pd_windows[1 - s])
            cmp['evt'] = compare_evt(ref[s]['evt'], a, int(game['native_stop_tick']))
            cmp['adapter_counts'] = dict(a.counts)
            cmp['self_check_flags'] = a.flags
            report['variants'][v][s] = cmp
    report['seconds'] = round(time.time() - t0, 1)
    return report

def _parity_job(tag, args_dict):
    args = argparse.Namespace(**args_dict)
    try:
        tables = AdapterTables(ROOT, overrides=args.table_overrides)
        chunk_of = {tag: args.chunk_of[tag]}
        game, rows = read_game(Path(args.pilot), tag, chunk_of)
        return parity_game(tag, game, rows, args, tables)
    except Exception as error:
        return {'tag': tag, 'error': f'{type(error).__name__}: {error}', 'traceback': traceback.format_exc()[-4000:]}

def summarize(reports: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {'games': len(reports), 'errors': [r['tag'] for r in reports if 'error' in r]}
    ok = [r for r in reports if 'error' not in r]
    out['outcome_ok'] = sum((1 for r in ok if r['outcome']['ok']))
    out['outcome_fail'] = [r['tag'] for r in ok if not r['outcome']['ok']]
    per = {}
    for r in ok:
        for v, sides in r['variants'].items():
            agg = per.setdefault(v, {'counts': Counter(), 'columns': Counter(), 'token_groups': Counter(), 'evt': Counter(), 'read_gap': Counter(), 'games_token_clean': 0, 'games_array_clean': 0, 'adapter_counts': Counter(), 'self_check_flags': 0, 'row_classes': Counter(), 'games_clean_but_importer_leak': 0, 'games_other_mismatch': []})
            clean_t = clean_a = True
            for s, cmp in sides.items():
                agg['counts'].update(cmp['counts'])
                agg['columns'].update(cmp['columns'])
                agg['token_groups'].update(cmp['token_groups'])
                agg['evt'].update(cmp['evt']['counts'])
                agg['read_gap'].update(cmp['read_gap'])
                agg['adapter_counts'].update(cmp['adapter_counts'])
                agg['self_check_flags'] += len(cmp['self_check_flags'])
                agg['row_classes'].update(cmp.get('row_classes', {}))
                clean_t &= cmp['counts'].get('token_rows_mismatch', 0) == 0 and cmp['counts'].get('missing_rows', 0) == 0
                clean_a &= cmp['counts'].get('array_rows_mismatch', 0) == 0 and cmp['counts'].get('missing_rows', 0) == 0
            agg['games_token_clean'] += clean_t
            agg['games_array_clean'] += clean_a
            other = sum((cmp.get('row_classes', {}).get('other', 0) + cmp['counts'].get('missing_rows', 0) for cmp in sides.values()))
            if not clean_t and other == 0 and all((set(cmp.get('row_classes', {})) <= {'importer_tap_caster'} for cmp in sides.values())):
                agg['games_clean_but_importer_leak'] += 1
            if other:
                agg['games_other_mismatch'].append(r['tag'])
    out['variants'] = {v: {k: dict(x) if isinstance(x, Counter) else x for k, x in agg.items()} for v, agg in per.items()}
    env_c = Counter()
    for r in ok:
        env_c.update(r.get('env_counters', {}))
    out['env_counters'] = dict(env_c)
    out['importer_tap_caster_events'] = sum((r.get('importer_tap_caster_events', 0) for r in ok))
    out['games_with_importer_tap_caster_events'] = [r['tag'] for r in ok if r.get('importer_tap_caster_events')]
    out['choices'] = {'used_at_tap': sum((r['choices']['used_at_tap'] for r in ok)), 'plan': sum((r['choices']['plan'] for r in ok))}
    out['opp_pd_tap_vs_landing_events'] = sum((sum(r.get('opp_pd_tap_vs_landing_events', {}).values()) for r in ok))
    out['read_gap'] = read_gap_result(ok)
    return out

def read_gap_result(reports: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for r in reports:
        for v, reads in (r.get('read_gap_reads') or {}).items():
            agg = out.setdefault(v, {'assumed_rate': reads.get('assumed_rate'), 'rate_source': 'assumed (G12a pending)', 'eligible_reads': 0, 'dropped_reads': 0, 'games': 0, 'ref_rows': 0, 'rows_mismatch_by_class': Counter(), 'read_gap_columns': Counter()})
            if agg['assumed_rate'] != reads.get('assumed_rate'):
                raise ValueError(f'{v}: games ran with different assumed rates')
            agg['eligible_reads'] += int(reads.get('eligible', 0))
            agg['dropped_reads'] += int(reads.get('dropped', 0))
            agg['games'] += 1
            for cmp in (r.get('variants', {}).get(v) or {}).values():
                agg['ref_rows'] += int(cmp['counts'].get('ref_rows', 0))
                agg['rows_mismatch_by_class'].update(cmp.get('row_classes', {}))
                agg['read_gap_columns'].update(cmp.get('read_gap', {}))
    for v, agg in out.items():
        agg['realised_rate'] = round(agg['dropped_reads'] / agg['eligible_reads'], 6) if agg['eligible_reads'] else None
        agg['rows_mismatch_by_class'] = dict(agg['rows_mismatch_by_class'])
        agg['read_gap_columns'] = dict(agg['read_gap_columns'])
        agg['decision'] = 'none here: augmentation goes to part G/K after G12a measures the live rate'
    return out

def command_refusals(res: Mapping[str, Any], seat: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    mine = [r for r in res.get('landed', []) if int(r.get('owner', -1)) == seat]
    for kind in ('play', 'ability'):
        sched = [r for r in res['refused'] if int(r.get('owner', -1)) == seat and r.get('kind') == kind]
        land = [r for r in mine if r.get('kind') == kind and r.get('status') != 'not_reached']
        unreached = sum((1 for r in mine if r.get('kind') == kind and r.get('status') == 'not_reached'))
        ref = [r for r in land if r.get('status') != 'accepted']
        n = len(sched) + len(land)
        by_ret = Counter((str(r.get('return')) for r in ref))
        margin = Counter()
        for r in land:
            cost = (r.get('selection') or {}).get('cost') if kind == 'play' else r.get('cost_paid')
            if r.get('elixir_before') is None or cost is None or (kind == 'ability' and r.get('status') != 'accepted'):
                continue
            paid = sum((int(q.get('cost_paid') or 0) for q in mine if q.get('status') == 'accepted' and int(r['tap']) < int(q['D']) < int(r['D'])))
            m = int(r['elixir_before']) - F.generated(int(r['tap']), int(r['D'])) + paid - int(cost) * F.ELIXIR_UNIT
            rate = F.generated(int(r['tap']), int(r['tap']) + 1)
            key = 'ok' if m >= 0 else f'short_ticks_{-(m // rate)}'
            margin[f"{('accepted' if r.get('status') == 'accepted' else 'ret' + str(r.get('return')))}:{key}"] += 1
        out[kind] = {'issued': n, 'accepted': len(land) - len(ref), 'not_reached': unreached, 'tap_margin': dict(sorted(margin.items())), 'schedule_refused': dict(Counter((str(r.get('reason')) for r in sched))), 'landing_refused_by_return': dict(sorted(by_ret.items())), 'landing_refused_reasons': dict(Counter((str(r.get('reason')) for r in ref))), 'refused_per_100': round(100.0 * (len(sched) + len(ref)) / n, 2) if n else None, 'landing_refused_per_100_by_return': {k: round(100.0 * v / n, 2) for k, v in sorted(by_ret.items())} if n else {}, 'landing_refused_examples': [{k: r.get(k) for k in ('tap', 'D', 'return', 'elixir_before', 'tap_mana', 'deck_index', 'x', 'y', 'cgid', 'cgid_landed', 'card_key', 'selection')} for r in ref[:12]]}
    return out

def smoke(a) -> int:
    import torch
    from model_core.nn.sf_net import SFNet, SFNetConfig
    from model_core.v7 import runtime_guard
    guard = runtime_guard.check()
    E, R, _ = env_modules()
    tables = AdapterTables(ROOT, overrides=dict((x.split('=', 1) for x in a.table_file)))
    case_dir = locate_case(a.tag, a.cases_root)
    meta = json.loads((case_dir / 'case.json').read_text())
    remote, mounts = remote_case_for(a.tag, case_dir, a.prefix)
    game = read_game(Path(a.pilot), a.tag, chunk_index(Path(a.pilot)))[0] if a.pilot else None
    budget = int(game['budget']) if game is not None else E.BUDGET
    env = E.BattleEnvV7(case_dir, prefix=a.prefix, remote_case=remote, mounts=mounts, budget=budget)
    if a.checkpoint:
        ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
        if 'model_config' in ck:
            model = SFNet(SFNetConfig.from_dict(ck['model_config']))
            model.load_state_dict(ck['model_ema'])
        else:
            model = SFNet(SFNetConfig.from_dict(ck['config']))
            model.load_state_dict(ck['model'])
    else:
        torch.manual_seed(a.seed)
        model = SFNet(SFNetConfig(d_model=32, n_heads=4, ffn_mult=2, n_step_layers=2, n_temporal_layers=2, dropout=0.0, d_lnk=8, cell_dim=16, cell_heads=2, cell_layers=1))
    if a.model_cell_mask:
        model.cfg.cell_mask = True
    model.eval()
    deck = meta['decks'][meta['side_by_owner'][a.seat]]['cards']
    pop = tables.modes.population_id((meta.get('mode') or {}).get('recorded_asset'))
    seat = SeatAdapter(a.seat, deck, tables, population=pop, variant=a.variant, policy=model, seed=a.seed, greedy=a.greedy, cell_mask=a.cell_mask, hazard_dt=a.hazard_dt)
    plan = R.read_plan(case_dir)
    tap_units = R.tap_units_from_record(game) if game is not None else None
    other = R.ReplayDriver(case_dir, 1 - a.seat, a.replay_mode, plan, tap_units=tap_units)
    t0 = time.time()
    try:
        res = play_episode(env, {a.seat: seat, 1 - a.seat: other}, tables, seed=a.seed)
    finally:
        env.close()
    dec = res['decisions'].get(a.seat, [])
    fam = Counter((d['family'] for d in dec))
    ticks = [d['tick'] for d in dec]
    committed = [d['tick'] for d in dec if d['committed']]
    length = res['terminal']['terminal']['tick']
    out = {'tag': a.tag, 'seat': a.seat, 'guard': guard, 'seconds': round(time.time() - t0, 1), 'length': length, 'queries': len(dec), 'families': {str(k): v for k, v in fam.items()}, 'committed': len(committed), 'plays_per_min': round(fam.get(FAMILY_PLAY, 0) / max(length, 1) * 1200, 2), 'query_residues': np.bincount(np.array(ticks) % 10, minlength=10).tolist(), 'off_support_queries': sum((1 for x in ticks if not WS.residue_supported(x))), 'refused_schedule': Counter((r['reason'] for r in res['refused'])), 'self_check_flags': res['flags'].get(a.seat), 'self_check_counts': dict(seat.counts), 'terminal_hp': res['terminal']['terminal']['towers']['hp'], 'overflow_fixed': res['terminal'].get('overflow_fixed'), 'overflow_fixed_info': res.get('overflow_fixed'), 'opponent_refusals': other.refusals(), 'env_counters': res.get('env_counters'), 'opponent_tap_units': 'predict (plan cursor)' if other.predict_tap_units else 'record'}
    out['agent_commands'] = command_refusals(res, a.seat)
    out['cell_mask'] = {'adapter': a.cell_mask, 'model': bool(model.cfg.cell_mask)}
    out['hazard_dt'] = seat.hazard_dt
    out['policy_params'] = seat.effective_params.to_dict()
    out['greedy_override'] = seat.greedy
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, default=str, indent=1) + '\n')
    print(json.dumps({k: out[k] for k in ('queries', 'families', 'committed', 'plays_per_min', 'off_support_queries', 'refused_schedule', 'self_check_flags', 'seconds', 'agent_commands')}, default=str))
    return 0

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('parity')
    p.add_argument('--tags-file', required=True)
    p.add_argument('--pilot', default='/opt/sf/work/il-v7/pilot/r1')
    p.add_argument('--out', required=True)
    p.add_argument('--prefix', default='/opt/sf/work/il-v7/full-export/native')
    p.add_argument('--cases-root', default=None)
    p.add_argument('--jobs', type=int, default=3)
    p.add_argument('--variants', default='engine,client,emu,gap1,gap2')
    p.add_argument('--gap-rate', type=float, default=0.05, help='ASSUMED read-gap rate (G12a not measured yet)')
    p.add_argument('--tap-units', default='record', choices=('record', 'predict'))
    p.add_argument('--table-file', action='append', default=[], help='NAME=PATH importer table override')
    p.add_argument('--limit', type=int, default=0)
    q = sub.add_parser('smoke', help='closed-loop smoke: a SeatAdapter with an (untrained) policy vs a replay seat')
    q.add_argument('--tag', required=True)
    q.add_argument('--out', required=True)
    q.add_argument('--prefix', default='/opt/sf/work/il-v7/full-export/native')
    q.add_argument('--cases-root', default=None)
    q.add_argument('--pilot', default='/opt/sf/work/il-v7/pilot/r1', help="pilot samples holding the game record (opponent tap units, budget); '' = predict mode")
    q.add_argument('--checkpoint', default=None, help='model checkpoint; default: a tiny random SFNet (smoke only)')
    q.add_argument('--seat', type=int, default=0)
    q.add_argument('--replay-mode', default='force', choices=('force', 'hand'))
    q.add_argument('--variant', default='engine', choices=PLAY_EPISODE_VARIANTS)
    q.add_argument('--greedy', action='store_const', const=True, default=None, help="experiment override: all three heads greedy (default: the checkpoint's policy_params)")
    q.add_argument('--seed', type=int, default=0)
    q.add_argument('--table-file', action='append', default=[])
    q.add_argument('--cell-mask', default='model', choices=('model', 'on', 'off'), help="SeatAdapter cell_mask (WAVE-5): 'on' masks the cell logits in the adapter")
    q.add_argument('--model-cell-mask', action='store_true', help='set cfg.cell_mask on the policy (peek masks)')
    q.add_argument('--hazard-dt', default=None, choices=HAZARD_DT_MODES, help=f'gate hazard interval (default: ${HAZARD_DT_ENV} or {DEFAULT_HAZARD_DT})')
    a = ap.parse_args(argv)
    if a.cmd == 'smoke':
        return smoke(a)
    if a.jobs > 3:
        raise SystemExit('at most 3 native worker containers (part H)')
    sys.path.insert(0, str(ROOT / 'src'))
    from model_core.v7 import runtime_guard
    guard = runtime_guard.check()
    tags = [l.split('\t')[0].strip() for l in Path(a.tags_file).read_text().splitlines() if l.strip() and (not l.startswith('#')) and (l.split('\t')[0] != 'tag')]
    if a.limit:
        tags = tags[:a.limit]
    overrides = dict((x.split('=', 1) for x in a.table_file))
    chunk_of = chunk_index(Path(a.pilot))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    args_dict = {'pilot': a.pilot, 'prefix': a.prefix, 'cases_root': a.cases_root, 'variants': a.variants, 'gap_rate': a.gap_rate, 'table_overrides': overrides, 'chunk_of': chunk_of, 'tap_units': a.tap_units}
    reports = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        futs = {pool.submit(_parity_job, tag, args_dict): tag for tag in tags}
        for f in as_completed(futs):
            r = f.result()
            reports.append(r)
            (out / 'games').mkdir(exist_ok=True)
            (out / 'games' / f"{r['tag']}.json").write_text(json.dumps(r, default=str, indent=1) + '\n')
            print(json.dumps({'tag': r['tag'], 'error': r.get('error'), 'seconds': r.get('seconds'), 'outcome': (r.get('outcome') or {}).get('ok')}), flush=True)
    summary = summarize(sorted(reports, key=lambda r: r['tag']))
    summary.update({'tags': tags, 'wall_seconds': round(time.time() - t0, 1), 'guard': guard, 'pilot': a.pilot, 'variants_run': a.variants, 'gap_rate': a.gap_rate, 'gap_rate_assumed': True, 'tap_units': a.tap_units, 'table_overrides': overrides, 'code': {rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() for rel in ('native-v7/battle_env.py', 'native-v7/replay_driver.py', 'tools/env_adapter.py', 'src/model_core/v7/features.py', 'src/model_core/nn/tokenizer_v7.py', 'tools/import_native_il_v7.py', 'native-v7/worker.py')}})
    (out / 'SUMMARY.json').write_text(json.dumps(summary, default=str, indent=1) + '\n')
    print(json.dumps({k: summary[k] for k in ('games', 'errors', 'outcome_ok', 'outcome_fail')}))
    return 0
__all__ = ['SeatAdapter', 'AdapterTables', 'DecisionClock', 'client_raw', 'play_episode', 'parity_game', 'compare_tokens', 'compare_records', 'TOKENS_FROM_ROWS']
if __name__ == '__main__':
    raise SystemExit(main())
