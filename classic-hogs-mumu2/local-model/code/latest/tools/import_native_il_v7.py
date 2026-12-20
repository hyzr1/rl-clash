from __future__ import annotations
import argparse
import gzip
import hashlib
import json
import sys
import time
from collections import ChainMap, Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
from model_core.nn import schema_sfnet_v1 as S
from model_core.v7 import features as F
from model_core.v7 import sampling as WS
from model_core.v7 import storage as ST
from model_core.v7 import vocab as V
IMPORTER = 'import_native_il_v7.r1'
KNOWN_EXPORT_REVISIONS = (1, 2, 3)
ABILITY_LEGAL_RULE = 2
SAMPLES_SCHEMA = 'cr-il-samples.v2'
LEVELS = (11, 16)
MAX_GAMES_PER_SHARD = 4096
ASSET_NAMES_SCHEMA = 'cr-asset-names-v7.v1'
ENUMS_SCHEMA = 'cr-enums-v7.v1'
ARENA_CLEAR_TICK = 6001
LIFE_DIED_EXCLUDED = S.LIFE_DIED_EXCLUDED
FREEZE_HINT = 'tools/freeze_asset_names_v7.py asset-names --coverage --samples <samples dir> [--previous data/asset_names_v7.json] (freeze r+1, append-only), then re-run the import'
INT16_WATCH = {'entity': ('x2', 'y2', 'vx', 'vy', 'z', 'vz', 'deploy_left', 'head_x', 'head_y', 'born_dt'), 'object': ('x2', 'y2', 'vx', 'vy', 'tx2', 'ty2', 'area_left', 'countdown', 'eta', 'born_dt'), 'life': ('born', 'died', 'gone', 'bx', 'by', 'btx', 'bty', 'lx', 'ly', 'ltx', 'lty'), 'burrow': ('x', 'y')}
KIND_CODES = {'play': F.EVT_PLAY, 'play_card': F.EVT_PLAY, 'ability': F.EVT_ABILITY, 'activate_ability': F.EVT_ABILITY}
STRATUM_CODES = {'base': S.STRATUM_BASE, 'threat': S.STRATUM_THREAT}
TABLE_FILES = {'card_vocab_v7.json': 'data/card_vocab_v7.json', 'object_vocab_v7.json': 'data/object_vocab_v7.json', 'game_mode_vocab_v7.json': 'data/game_mode_vocab_v7.json', 'object_alias_visual_v7.json': 'data/object_alias_visual_v7.json', 'native_object_catalog.json': 'data/native_object_catalog.json', 'client_sources_v7.json': 'data/client_sources_v7.json', 'threat_objects_v7.json': 'data/threat_objects_v7.json', 'tap_residue_v7.json': 'data/tap_residue_v7.json', 'ability_costs.json': 'native-v7/ability_costs.json', 'projectile_motion_v7.json': 'data/projectile_motion_v7.json', 'asset_names_v7.json': 'data/asset_names_v7.json', 'enums_v7.json': 'data/enums_v7.json'}
OPTIONAL_TABLE_FILES = {'spawn_names_v7.json': 'data/spawn_names_v7.json'}
CODE_FILES = ('tools/import_native_il_v7.py', 'src/model_core/v7/features.py', 'src/model_core/v7/storage.py', 'src/model_core/v7/vocab.py', 'src/model_core/v7/sampling.py', 'src/model_core/nn/schema_sfnet_v1.py')
BLOCKING = ('hand_cost', 'bit0', 'ability_ready', 'multiplier', 'form_state', 'evt_evolved', 'tower_hp_frame', 'pending', 'pending_caster')
REPORTED = ('hand_cost_mirror', 'bit0_mirror', 'ability_ready_battle_over', 'form_state_mirror', 'form_state_prev_refused', 'form_state_forced_deal', 'evt_evolved_mirror', 'evt_evolved_prev_refused', 'evt_evolved_forced_deal', 'crowns', 'hand_cost_eng', 'evt_cost_own_vs_pub', 'evt_el_own_vs_pub')

class ImportFailure(RuntimeError):

    def __init__(self, tag: str, code: str, message: str=''):
        super().__init__(f'{tag}: {code}: {message}')
        self.tag, self.code, self.message = (tag, code, message)

    def __reduce__(self):
        return (self.__class__, (self.tag, self.code, self.message))

class ImportBlocked(ImportFailure):
    pass

@dataclass
class Tables:
    root: Path
    vocabs: V.Vocabs
    ability_costs: Dict[str, int]
    motion: Dict[str, Dict[str, Any]]
    digests: Dict[str, str]
    paths: Dict[str, Path]
    importer_digest: str
    code_files: Dict[str, str]
    asset_names: Dict[int, str] = field(default_factory=dict)
    enums: Dict[str, Dict[Any, int]] = field(default_factory=dict)

def sha256_file(path: Path) -> str:
    return ST.sha256_file(Path(path))

def _repo_enum_codes(name: str) -> Dict[Any, int]:
    try:
        return enum_codes(V.load_verified(ROOT / 'data' / 'enums_v7.json', ENUMS_SCHEMA), name)
    except (OSError, ValueError, KeyError):
        return {}

def load_tables(root: Path=ROOT, data_dir: Optional[Path]=None, **override: Path) -> Tables:
    root = Path(root)
    paths: Dict[str, Path] = {}
    for name, rel in TABLE_FILES.items():
        p = Path(override.get(name) or (Path(data_dir) / name if data_dir and rel.startswith('data/') else root / rel))
        if not p.is_file():
            raise FileNotFoundError(f'importer table {name} missing at {p}')
        paths[name] = p
    for name, rel in OPTIONAL_TABLE_FILES.items():
        p = Path(override.get(name) or (Path(data_dir) / name if data_dir else root / rel))
        if p.is_file():
            paths[name] = p
    vocabs = V.Vocabs(V.CardVocab.from_file(paths['card_vocab_v7.json']), V.ObjectVocab.from_file(paths['object_vocab_v7.json']), V.GameModeVocab.from_file(paths['game_mode_vocab_v7.json']), V.VisualAlias.from_file(paths['object_alias_visual_v7.json']))
    cs = V.load_verified(paths['client_sources_v7.json'], 'cr-client-sources-v7.v1')
    if cs.get('features_version') != F.FEATURES_VERSION:
        raise ValueError(f"client_sources_v7.json is for {cs.get('features_version')}, features is {F.FEATURES_VERSION}")
    V.load_verified(paths['projectile_motion_v7.json'], V.MOTION_SCHEMA)
    an = V.load_verified(paths['asset_names_v7.json'], ASSET_NAMES_SCHEMA)
    asset_names = {int(k): str(v) for k, v in an['names'].items()}
    en = V.load_verified(paths['enums_v7.json'], ENUMS_SCHEMA)
    enums = {name: enum_codes(en, name) for name in en['enums']}
    for name in ('method', 'caster_resolution'):
        if name not in enums:
            raise ValueError(f'enums_v7.json lacks the {name} enum')
    digests = {name: sha256_file(p) for name, p in sorted(paths.items())}
    code = {rel: sha256_file(root / rel) for rel in CODE_FILES}
    h = hashlib.sha256()
    for rel in sorted(code):
        h.update(f'{rel}\t{code[rel]}\n'.encode())
    return Tables(root=root, vocabs=vocabs, ability_costs=F.load_ability_costs(paths['ability_costs.json']), motion=F.load_motion(paths.get('projectile_motion_v7.json')), digests=digests, paths=paths, importer_digest=h.hexdigest(), code_files=code, asset_names=asset_names, enums=enums)

def enum_codes(doc: Mapping[str, Any], name: str) -> Dict[Any, int]:
    e = doc['enums'][name]
    m: Dict[Any, int] = {}
    for x in e['entries']:
        if x['name'] in m:
            raise ValueError(f"enum {name}: {x['name']!r} twice")
        m[x['name']] = int(x['code'])
    for alias, target in (e.get('aliases') or {}).items():
        m[alias] = m[target]
    return m

class ChunkReader:

    def __init__(self, path: Path):
        self.path = Path(path)
        self.digest: Optional[str] = None

    def raw_games(self) -> Iterator[bytes]:
        h = hashlib.sha256()
        opener = gzip.open if self.path.suffix == '.gz' else open
        cur: List[bytes] = []
        with opener(self.path, 'rb') as fh:
            for line in fh:
                h.update(line)
                if not line.strip():
                    continue
                if line.startswith(b'{"kind":"game"') and cur:
                    yield b''.join(cur)
                    cur = []
                cur.append(line)
        if cur:
            yield b''.join(cur)
        self.digest = h.hexdigest()

    def __iter__(self) -> Iterator[Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
        h = hashlib.sha256()
        opener = gzip.open if self.path.suffix == '.gz' else open
        cur: Optional[Tuple[Dict[str, Any], List[Dict[str, Any]]]] = None
        with opener(self.path, 'rb') as fh:
            for n, line in enumerate(fh, 1):
                h.update(line)
                if not line.strip():
                    continue
                rec = json.loads(line)
                kind = rec.get('kind')
                if kind == 'game':
                    if cur is not None:
                        yield cur
                    cur = (rec, [])
                elif kind == 'row':
                    if cur is None or rec.get('replay_id') != cur[0].get('replay_id'):
                        raise ValueError(f"{self.path}:{n}: row of {rec.get('replay_id')} outside its game")
                    cur[1].append(rec)
                else:
                    raise ValueError(f'{self.path}:{n}: unknown record kind {kind!r}')
        if cur is not None:
            yield cur
        self.digest = h.hexdigest()

def parse_game(blob: bytes, where: str='') -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    game: Optional[Dict[str, Any]] = None
    rows: List[Dict[str, Any]] = []
    for line in blob.splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        kind = rec.get('kind')
        if kind == 'game':
            if game is not None:
                raise ValueError(f'{where}: two game records in one game blob')
            game = rec
        elif kind == 'row':
            if game is None or rec.get('replay_id') != game.get('replay_id'):
                raise ValueError(f"{where}: row of {rec.get('replay_id')} outside its game")
            rows.append(rec)
        else:
            raise ValueError(f'{where}: unknown record kind {kind!r}')
    if game is None:
        raise ValueError(f'{where}: rows without a game record')
    return (game, rows)

def read_chunk(path: Path) -> Tuple[str, List[Tuple[Dict[str, Any], List[Dict[str, Any]]]]]:
    reader = ChunkReader(path)
    games = list(reader)
    return (reader.digest, games)

@dataclass
class GameArrays:
    tag: str
    game: Dict[str, Any]
    rows: np.ndarray
    priv: np.ndarray
    ent: np.ndarray
    obj: np.ndarray
    evt: np.ndarray
    life: np.ndarray
    towerhp: np.ndarray
    burrow: np.ndarray
    counts: Counter
    checks: Dict[str, List[int]]
    form_mismatch: int
    export_revision: int
    diag: Dict[str, Any] = field(default_factory=dict)

def _status(v: Any) -> int:
    if isinstance(v, int):
        return v
    if v not in F.STATUS_CODES:
        raise ValueError(f'status {v!r}')
    return F.STATUS_CODES[v]

def _i(v: Any, default: int=-1) -> int:
    return default if v is None else int(v)

def tap_caster(tag: str, e: Mapping[str, Any], export_revision: int, birth_name: Mapping[int, Optional[str]], counts: Counter) -> Tuple[int, Optional[str]]:
    if 'pending_cgid' in e:
        pc = e.get('pending_cgid')
        if pc is None:
            counts['evt_ability_caster_tap_none'] += 1
            return (-1, None)
        pc = int(pc)
        if e.get('tap_cgid') is not None and pc == int(e['tap_cgid']):
            name = e.get('tap_caster_name')
        else:
            name = birth_name.get(pc)
        if not name:
            raise ImportFailure(tag, 'pending_caster', f"ability {e.get('source_index')}: pending_cgid {pc} has no tap_caster_name and no tracked birth name")
        counts['evt_ability_caster_tap'] += 1
        counts['evt_ability_caster_tap_ne_landing'] += pc != _i(e.get('cgid'))
        return (pc, name)
    if export_revision >= 2:
        raise ImportFailure(tag, 'pending_caster', f"ability {e.get('source_index')} has no pending_cgid (export_revision {export_revision})")
    counts['evt_ability_caster_legacy_record_cgid'] += 1
    return (_i(e.get('cgid')), e.get('caster_name'))

def _status_name(st: Any) -> str:
    return {F.ST_ACCEPTED: 'accepted', F.ST_REJECTED: 'rejected', F.ST_NOT_REACHED: 'not_reached'}.get(None if st is None else int(st), 'unknown')

def _unit_name_at(obs: Mapping[str, Any], uid: int, ctx: Any) -> Optional[str]:
    for u in obs.get('units', []):
        if int(u['id']) == int(uid):
            return u.get('name') or F.unit_name(u, ctx)
    return None

def _legality_reason(counts: Counter, fam: str, t: int, elixir: int, pending: Sequence[Any], *, uid: int=-1, deck: int=-1, cost: Optional[int]=None, slack: int=0, decided: bool=False) -> None:
    if fam == 'play' and t + F.DISPATCH < F.DEPLOY_OPENS:
        counts['play_not_legal_reason_before_deploy'] += 1
        return
    if fam == 'play' and decided:
        counts['play_not_legal_reason_battle_decided'] += 1
        return
    if fam == 'play' and any((p.kind == F.EVT_PLAY and p.deck == deck for p in pending)):
        counts['play_not_legal_reason_slot_pending'] += 1
        return
    if fam == 'ability' and any((p.kind == F.EVT_ABILITY and p.cgid == uid for p in pending)):
        counts['ability_not_legal_reason_unit_pending'] += 1
        return
    if cost is None or int(cost) < 0:
        counts[f'{fam}_not_legal_reason_cost_unknown'] += 1
        return
    short = int(cost) * F.ELIXIR_UNIT - F.projected_mana(t, elixir, pending, slack)
    counts[f'{fam}_not_legal_reason_elixir'] += 1
    counts[f'{fam}_not_legal_short_tenths_{-(-short // 1000)}'] += 1
    if pending:
        counts[f'{fam}_not_legal_elixir_with_pending'] += 1
    if slack:
        counts[f'{fam}_not_legal_elixir_with_slack'] += 1
    if int(elixir) + F.generated(t, t + F.DISPATCH) > F.ELIXIR_CAP:
        counts[f'{fam}_not_legal_elixir_capped'] += 1

def _check(checks: Dict[str, List[int]], name: str, ok: bool, example: Any=None) -> None:
    c = checks.setdefault(name, [0, 0, []])
    c[0] += 1
    if not ok:
        c[1] += 1
        if example is not None and len(c[2]) < 3:
            c[2].append(example)

def _level_rule(tag: str, game: Mapping[str, Any]) -> int:
    levels = [c.get('display_level') for o in (0, 1) for c in game['decks'][o]]
    levels += [(game.get('tower_troop') or [{}, {}])[o].get('display_level') for o in (0, 1)]
    if len(levels) != 18 or any((lv is None for lv in levels)) or len(set(levels)) != 1 or (levels[0] not in LEVELS):
        raise ImportFailure(tag, 'level_rule', f'display levels {sorted(set(map(str, levels)))}')
    return int(levels[0])

def import_game(game: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], tables: Tables, *, extend_vocab: bool=False, game_index: int=0) -> Optional[GameArrays]:
    tag = str(game.get('replay_id'))
    if game.get('schema') != SAMPLES_SCHEMA:
        raise ImportFailure(tag, 'schema', f"{game.get('schema')!r}")
    for k in ('objects', 'events', 'fidelity', 'decks', 'towers', 'mode', 'tower_hp', 'burrow'):
        if game.get(k) is None:
            raise ImportFailure(tag, 'missing_key', k)
    cards, objects, modes = (tables.vocabs.cards, tables.vocabs.objects, tables.vocabs.modes)
    mode = game['mode']
    if modes.is_excluded(mode.get('recorded_asset')):
        return None
    level = _level_rule(tag, game)
    population = modes.population_id(mode.get('recorded_asset'))
    counts: Counter = Counter()
    checks: Dict[str, List[int]] = {}
    _check_table_pins(tag, game, tables)
    deck_ids = [[cards.deck_card_id(c, extend=extend_vocab) for c in game['decks'][o]] for o in (0, 1)]
    for o in (0, 1):
        if len(deck_ids[o]) != 8:
            raise ImportFailure(tag, 'deck', f'owner {o} has {len(deck_ids[o])} cards')
    decks = [tuple((F.GameContext.deck_card(cards, deck_ids[o][j], level) for j in range(8))) for o in (0, 1)]
    towers = F.world_tower_slots(game['towers'])
    tower_uid = tuple((int(t['id']) for t in towers))
    tower_max = tuple((int(t.get('max_hp') or 0) for t in towers))
    stats: Counter = Counter()
    ctx = [F.GameContext(side=o, deck=decks[o], tower_uid=tower_uid, tower_obj=(0,) * 6, tower_max_hp=tower_max, cards=cards, objects=objects, ability_costs=tables.ability_costs, motion=tables.motion, population=population, stats=stats, asset_names=tables.asset_names) for o in (0, 1)]
    tower_obj = tuple((ctx[0].object_id(t.get('name'), 'policy') for t in towers))
    cols = list(game.get('object_columns') or ('id', 'owner', 'asset_first', 'asset_last', 'family', 'born', 'last_seen', 'alive', 'bx', 'by', 'bz', 'btx', 'bty', 'lx', 'ly', 'lz', 'ltx', 'lty', 'src_birth', 'tgt_last', 'hp_last', 'play_birth'))
    objs = [dict(zip(cols, r)) for r in game['objects']]
    names: Dict[int, str] = {int(k): v for k, v in (game.get('asset_names') or {}).items()}
    if not names:
        for r in rows:
            for u in list(r['obs'].get('towers', [])) + list(r['obs'].get('units', [])):
                if u.get('asset_id') is not None and u.get('name'):
                    names.setdefault(int(u['asset_id']), u['name'])
    for aid in sorted({int(o[k]) for o in objs for k in ('asset_first', 'asset_last')}):
        if aid in names:
            continue
        g_name = tables.asset_names.get(aid)
        if g_name is None:
            raise ImportFailure(tag, 'asset_name_unknown', f"asset id {aid} is in neither the game's asset_names nor data/asset_names_v7.json (re-freeze it, r+1)")
        names[aid] = g_name
        counts['asset_name_global_fallback_ids'] += 1
    for c in ctx:
        c.asset_names = ChainMap(names, tables.asset_names)
    births = sorted(({'id': o['id'], 'owner': o['owner'], 'asset_first': names.get(int(o['asset_first'])), 'family': o['family'], 'born': o['born'], 'bx': o['bx'], 'by': o['by'], 'btx': o['btx'], 'bty': o['bty'], 'src_birth': o['src_birth'], 'play_birth': o['play_birth']} for o in objs), key=lambda b: (int(b['born']), int(b['id'])))
    evs: List[Dict[str, Any]] = []
    export_revision = int(game.get('export_revision') or 0)
    if export_revision not in KNOWN_EXPORT_REVISIONS:
        raise ImportFailure(tag, 'export_revision', f"unknown export_revision {game.get('export_revision')!r} (known {KNOWN_EXPORT_REVISIONS})")
    birth_name = {int(o['id']): names.get(int(o['asset_first'])) for o in objs}
    for e in game['events']:
        kind = KIND_CODES.get(e.get('kind'))
        if kind is None:
            raise ImportFailure(tag, 'event_kind', repr(e.get('kind')))
        owner = int(e['owner'])
        deck = _i(e.get('deck_index'))
        card = deck_ids[owner][deck] if kind == F.EVT_PLAY and 0 <= deck < 8 else -1
        if kind == F.EVT_PLAY and card < 0:
            raise ImportFailure(tag, 'event_deck', f"play {e.get('source_index')} without a deck slot")
        pd = e.get('pd')
        if kind == F.EVT_PLAY and pd is None:
            raise ImportFailure(tag, 'pd_absent', f"play {e.get('source_index')} ({e.get('status')}) has no pd")
        cgid, caster = tap_caster(tag, e, export_revision, birth_name, counts) if kind == F.EVT_ABILITY else (_i(e.get('cgid')), None)
        pub_cost, pub_el, pub_cv = F.opp_event_values(kind, card if card >= 0 else 0, pd, cards, tables.ability_costs, caster)
        if kind == F.EVT_PLAY and int(pd) & 3 and (cards.form(pub_cv) == 0):
            counts['evt_pd_form_not_in_vocab'] += 1
        tap = int(e['tap'])
        D = int(e['landing_clock'])
        if D != tap + F.DISPATCH:
            counts['evt_D_not_tap_plus_20'] += 1
        evs.append({'owner': owner, 'idx': int(e['source_index']), 'kind': kind, 'tap': tap, 'D': D, 'status': _status(e['status']), 'deck': deck, 'card': card, 'x': int(e['raw_x']), 'y': int(e['raw_y']), 'pd': pd, 'pd_src': _i(e.get('pd_src'), 0), 'cost_paid': e.get('cost_paid'), 'cgid': cgid, 'caster_name': caster, 'forced_deal': bool(e.get('forced_deal')), 'pub_cost': pub_cost, 'pub_el': pub_el, 'pub_cv': pub_cv, 'own': None})
        counts[f"pd_src_{_i(e.get('pd_src'), 0)}"] += kind == F.EVT_PLAY
    by_key = {(e['owner'], e['idx']): e for e in evs}
    if len(by_key) != len(evs):
        raise ImportFailure(tag, 'event_duplicate', 'two events share (owner, source_index)')
    forced_deals = sum((e['forced_deal'] for e in evs))
    first_forced = [min((e['tap'] for e in evs if e['owner'] == o and e['forced_deal']), default=-1) for o in (0, 1)]
    real_end = int(game['real_end_tick'])
    native_stop = int(game['native_stop_tick'])
    by_side: Dict[int, List[Mapping[str, Any]]] = {0: [], 1: []}
    for r in rows:
        by_side[int(r['owner'])].append(r)
    out_rows: List[Tuple] = []
    out_priv: List[Tuple] = []
    out_ent: List[np.ndarray] = []
    out_obj: List[np.ndarray] = []
    fm_observed = 0
    diag = {'opp_elixir_public': [0, 0, 0, 0, 0], 'opp_cycle_priv': [0, 0], 'own_fifo': [0, 0], 'spawn_unlinked': 0}
    finish_tick = (game.get('terminal') or {}).get('finish_tick')
    taps_of = defaultdict(list)
    for e in evs:
        taps_of[e['owner']].append(e)
    for side in (0, 1):
        sr = sorted(by_side[side], key=lambda r: (int(r['tick']), int(r['seq'])))
        c = ctx[side]
        hist = F.PublicHistory(c)
        ffd = first_forced[side]
        items = []
        for e in evs:
            if e['owner'] == side:
                items.append((e['tap'], 1, 0, e))
                items.append((e['tap'] + 1, 0, 1, e))
            items.append((e['D'] + 1, 0, 2, e))
        items.sort(key=lambda it: (it[0], it[1], it[2], it[3]['D'], it[3]['owner'], it[3]['idx']))
        bi = ii = 0
        row_ticks = {int(r['tick']) for r in sr if int(r['tick']) <= real_end}
        fm_before = checks.get('form_state_forced_deal', [0, 0])[1]

        def feed(upto: int, obs_now: Optional[Mapping[str, Any]], t_now: Optional[int]) -> None:
            nonlocal ii
            while ii < len(items) and items[ii][0] <= upto:
                _, _, typ, e = items[ii]
                ii += 1
                if typ == 0:
                    raw_fixed = int(obs_now['self']['elixir_fixed']) if obs_now is not None and e['tap'] == t_now else None
                    if raw_fixed is None and e['tap'] in row_ticks:
                        raise ImportFailure(tag, 'internal', 'tap row not used for own values')
                    cost, el, card, cv = F.own_event_values(e['kind'], e['deck'], e['tap'], c, hist, raw_fixed, e['caster_name'])
                    if raw_fixed is None and e['kind'] == F.EVT_PLAY:
                        counts['own_value_without_tap_row'] += 1
                    e['own'] = {'cost': cost, 'el': el, 'card_vis': cv, 'n_j': hist.slot_plays(e['deck'], e['tap']) if e['deck'] >= 0 else 0, 'prev_refused': e['deck'] >= 0 and hist.last_own_play_status(e['deck'], e['tap']) in (F.ST_REJECTED, F.ST_NOT_REACHED), 'after_mirror': any((c.deck[p.deck].key in F.MIRROR_KEYS for p in hist.own_accepted_plays(e['tap']) if p.deck >= 0))}
                elif typ == 1:
                    o = e['own']
                    hist.on_own_tap(e['tap'], e['kind'], e['deck'], e['cgid'], e['x'], e['y'], o['cost'], source_index=e['idx'], D=e['D'], card=e['card'], el=o['el'], card_vis=o['card_vis'], caster_name=e['caster_name'], pd=e['pd'])
                else:
                    own = e['owner'] == side
                    hist.on_dispatch(e['owner'], e['D'], e['kind'], e['card'] if own else e['pub_cv'], e['deck'] if own else -1, e['x'], e['y'], e['pd'], e['own']['cost'] if own else e['pub_cost'], e['status'], source_index=e['idx'], tap=e['tap'], el=e['own']['el'] if own else e['pub_el'], card_vis=e['own']['card_vis'] if own else e['pub_cv'], cgid=e['cgid'], caster_name=e['caster_name'])
        last_t = None
        for r in sr:
            t = int(r['tick'])
            if t > real_end:
                counts['post_end_rows_dropped'] += 1
                continue
            if t >= native_stop:
                raise ImportFailure(tag, 'end_guard', f'row at {t} >= native stop {native_stop}')
            obs = r['obs']
            if int(obs['tick']) != t:
                raise ImportFailure(tag, 'obs_tick', f"row {t} obs {obs['tick']}")
            if t != last_t:
                feed(t, obs, t)
                hist.advance(t)
                new = []
                while bi < len(births) and int(births[bi]['born']) <= t:
                    new.append(births[bi])
                    bi += 1
                hist.observe_births(new)
                hist.observe_objects(t, obs, contiguous=False)
                last_t = t
            res = F.row_from_obs(obs, hist, c)
            counts['ent_cap_truncations'] += res.truncated[0]
            counts['obj_cap_truncations'] += res.truncated[1]
            want = sorted((e['idx'] for e in taps_of[side] if e['tap'] < t <= e['D']))
            got = sorted((int(p['source_index']) for p in obs['self'].get('pending', [])))
            mine = sorted((e.idx for e in hist.own_pending(t)))
            _check(checks, 'pending', want == got == mine, {'tick': t, 'evt': want, 'obs': got, 'hist': mine})
            for p in obs['self'].get('pending', []):
                if p.get('kind') != 'ability':
                    continue
                pe = hist.events.get((side, int(p['source_index'])))
                ce = p.get('cost_eng')
                _check(checks, 'pending_caster', pe is not None and _i(p.get('cgid')) == pe.cgid and ((-1 if ce is None else int(ce) // F.ELIXIR_UNIT) == pe.cost), {'tick': t, 'idx': int(p['source_index']), 'obs_cgid': p.get('cgid'), 'cost_eng': ce, 'evt_cgid': None if pe is None else pe.cgid, 'evt_cost': None if pe is None else pe.cost})
            _audit_row(tag, r, obs, res, hist, c, checks, ffd)
            act = r['action']
            kind = {'wait': S.FAMILY_WAIT, 'play': S.FAMILY_PLAY, 'ability': S.FAMILY_ABILITY}[act[0]]
            lab = dict(lab_slot=-1, lab_deck=-1, lab_gx=-1, lab_gy=-1, lab_cost=-1, lab_ability_uid=-1, lab_event=-1, lab_status=-1)
            weight, stratum = (1.0, S.STRATUM_ACTION)
            if kind == S.FAMILY_WAIT:
                w = r.get('wait') or {}
                stratum = STRATUM_CODES[w.get('stratum')]
                weight = float(w.get('weight'))
                if abs(weight - WS.WEIGHT[w.get('stratum')]) > 1e-06:
                    raise ImportFailure(tag, 'wait_weight', f'{weight} at {t}')
                counts[f"rows_wait_{w.get('stratum')}"] += 1
            else:
                ev = r.get('event') or {}
                e = by_key.get((side, int(ev.get('source_index', -10 ** 9))))
                if e is None or e['tap'] != t or e['kind'] != kind:
                    raise ImportFailure(tag, 'label_event', f"row {t} event {ev.get('source_index')}")
                lab.update(lab_event=e['idx'], lab_status=e['status'])
                if kind == S.FAMILY_PLAY:
                    slot = -1 if act[1] is None else int(act[1])
                    lab.update(lab_slot=slot, lab_deck=e['deck'], lab_gx=int(act[2]), lab_gy=int(act[3]), lab_cost=e['own']['cost'])
                    gx, gy = F.tile_of(*F.to_view(e['x'], e['y'], side))
                    if (gx, gy) != (int(act[2]), int(act[3])):
                        raise ImportFailure(tag, 'label_cell', f'row {t}: {act} vs event tile {(gx, gy)}')
                    if slot < 0:
                        counts['play_label_not_in_hand'] += 1
                    elif res.row['hand_deck'][slot] != e['deck']:
                        raise ImportFailure(tag, 'label_slot', f"row {t}: slot {slot} holds {res.row['hand_deck'][slot]}")
                    elif not res.row['hand_flags'][slot] & S.HF_LEGAL:
                        counts['play_label_not_legal'] += 1
                        counts[f"play_label_not_legal_{_status_name(e['status'])}"] += 1
                        _legality_reason(counts, 'play', t, res.row['elixir'], hist.own_pending(t), deck=e['deck'], cost=res.row['hand_cost'][slot], slack=res.audit['slack'], decided=res.audit['decided'])
                    counts['rows_play'] += 1
                    counts[f"lab_play_{_status_name(e['status'])}"] += 1
                else:
                    cgid = int(act[1]) if act[1] is not None else -1
                    if cgid >= 0 and cgid in res.ready_uids:
                        lab['lab_ability_uid'] = cgid
                        if cgid not in res.legal_uids:
                            counts['ability_label_not_legal'] += 1
                            counts[f"ability_label_not_legal_{_status_name(e['status'])}"] += 1
                            _legality_reason(counts, 'ability', t, res.row['elixir'], hist.own_pending(t), uid=cgid, cost=c.ability_costs.get(str(_unit_name_at(obs, cgid, c))), slack=res.audit['slack'])
                    else:
                        counts['ability_label_not_ready'] += 1
                    counts['rows_ability'] += 1
                    counts[f"lab_ability_{_status_name(e['status'])}"] += 1
            rr = res.row
            out_rows.append((game_index, side, int(r['seq']), t, kind, stratum, weight, int(bool(r.get('threat'))), rr['elixir'], rr['opp_elixir'], rr['crowns'], rr['multiplier'], rr['hand_deck'], rr['hand_cost'], rr['hand_cost_eng'], rr['hand_flags'], rr['hand_evo'], rr['next_deck'], rr['queue'], rr['tower_hp'], rr['tower_flags'], lab['lab_slot'], lab['lab_deck'], lab['lab_gx'], lab['lab_gy'], lab['lab_cost'], lab['lab_ability_uid'], lab['lab_event'], lab['lab_status'], rr['n_ent'], rr['n_obj']))
            out_ent.append(res.ent)
            out_obj.append(res.obj)
            pv = r.get('priv') or {}
            oh = [_i(x) for x in pv.get('opp_hand') or []][:4]
            oh += [-1] * (4 - len(oh))
            oq = [_i(x) for x in pv.get('opp_queue') or []][:4]
            oq += [-1] * (4 - len(oq))
            opd = list(pv.get('opp_hand_pd') or [])[:4]
            opd += [None] * (4 - len(opd))
            out_priv.append((oh, oq, [0 if p is None else int(p) & 3 for p in opd], [0 if p is None else int(p) >> 7 & 3 for p in opd]))
            dq = diag['opp_elixir_public']
            if hist.opp_elixir_lower_bound:
                dq[2] += 1
            elif finish_tick is not None and t > int(finish_tick):
                dq[3] += 1
                dq[4] += int(hist.opp_elixir_public == rr['opp_elixir'])
            else:
                dq[0] += 1
                dq[1] += int(hist.opp_elixir_public == rr['opp_elixir'])
            _cycle_diag(diag, hist, decks, deck_ids, side, t, obs, oh, oq, first_forced, cards)
            diag['spawn_unlinked'] += res.audit['spawn_unlinked']
        feed(1 << 30, None, None)
        if checks.get('form_state_forced_deal', [0, 0])[1] > fm_before:
            fm_observed |= 1 << side
    for e in evs:
        if e['own'] is None:
            raise ImportFailure(tag, 'internal', f"event {e['idx']} has no own values")
    plays_by_owner = {o: sorted((e for e in evs if e['owner'] == o and e['kind'] == F.EVT_PLAY and (e['status'] == F.ST_ACCEPTED)), key=lambda e: (e['D'], e['idx'])) for o in (0, 1)}
    birth_p = {int(o['id']): (int(o['owner']), int(o['play_birth'])) for o in objs}
    evt_rows = []
    for e in sorted(evs, key=lambda e: (e['D'], e['owner'], e['idx'])):
        own = e['own']
        if e['kind'] == F.EVT_ABILITY:
            cv = -1
            op = birth_p.get(e['cgid'])
            if op is not None and 0 <= op[1] < len(plays_by_owner[op[0]]):
                cv = plays_by_owner[op[0]][op[1]]['own']['card_vis']
            else:
                counts['evt_ability_caster_card_unresolved'] += 1
            card_vis, el, cost = (cv, 0, own['cost'])
        else:
            card_vis, el, cost = (own['card_vis'], own['el'], own['cost'])
            ffd_o = first_forced[e['owner']]
            after_deal = ffd_o >= 0 and e['tap'] >= ffd_o
            if e['status'] == F.ST_ACCEPTED and e['pd_src'] == 0:
                cat = 'evt_evolved_forced_deal' if after_deal else 'evt_evolved_mirror' if own['after_mirror'] else 'evt_evolved_prev_refused' if own['prev_refused'] else 'evt_evolved'
                ok = el & 1 == int(e['pd']) & 1
                _check(checks, cat, ok, {'idx': e['idx'], 'owner': e['owner'], 'el': el, 'pd': e['pd']})
                if after_deal and (not ok):
                    fm_observed |= 1 << e['owner']
            if after_deal and e['pd_src'] == 2:
                _check(checks, 'evt_el_synth_forced_deal', el == e['pub_el'], {'idx': e['idx'], 'owner': e['owner'], 'el': el, 'pub_el': e['pub_el']})
                if el != e['pub_el']:
                    fm_observed |= 1 << e['owner']
            _check(checks, 'evt_el_own_vs_pub', el == e['pub_el'], None)
        _check(checks, 'evt_cost_own_vs_pub', cost == e['pub_cost'], {'idx': e['idx'], 'owner': e['owner'], 'kind': e['kind'], 'own': cost, 'pub': e['pub_cost'], 'status': e['status'], 'pd_src': e['pd_src'], 'card': e['card']})
        cp = e['cost_paid']
        if e['status'] == F.ST_ACCEPTED and cp is not None:
            _check(checks, 'public_cost_vs_cost_paid', e['pub_cost'] * F.ELIXIR_UNIT == int(cp), {'idx': e['idx'], 'pub': e['pub_cost'], 'paid': cp})
        cobj = ctx[e['owner']].object_id(e['caster_name'], 'policy') if e['caster_name'] else -1
        gx, gy = F.tile_of(e['x'], e['y'])
        evt_rows.append((game_index, e['idx'], e['owner'], e['kind'], e['tap'], e['D'], e['status'], e['deck'], e['card'], card_vis, el, cobj, e['cgid'], e['x'], e['y'], gx, gy, cost, -1 if cp is None else int(cp) // F.ELIXIR_UNIT, 0 if e['pd'] is None else int(e['pd']) & 3, e['pd_src'], int(e['forced_deal'])))
    evt = np.array(evt_rows, dtype=S.EVT_V7) if evt_rows else np.zeros(0, S.EVT_V7)
    life_rows = []
    finish = (game.get('terminal') or {}).get('finish_tick')
    for o in sorted(objs, key=lambda o: int(o['id'])):
        ow, p = (int(o['owner']), int(o['play_birth']))
        sev = plays_by_owner[ow][p]['idx'] if 0 <= p < len(plays_by_owner[ow]) else -1
        died = life_died(o, finish, native_stop)
        if died == LIFE_DIED_EXCLUDED:
            counts['life_died_excluded'] += 1
        gone = life_gone(o)
        life_rows.append((game_index, int(o['id']), ctx[0].object_id(names.get(int(o['asset_first'])), 'life'), ctx[0].object_id(names.get(int(o['asset_last'])), 'life'), ow, int(o['family']), int(o['born']), died, gone, F.half_world(o['bx']), F.half_world(o['by']), F.half_world(o['btx']), F.half_world(o['bty']), F.half_world(o['lx']), F.half_world(o['ly']), F.half_world(o['ltx']), F.half_world(o['lty']), int(o['src_birth']), int(o['tgt_last']), p, sev))
    life = np.array(life_rows, dtype=S.LIFE_V7) if life_rows else np.zeros(0, S.LIFE_V7)
    th = sorted(game['tower_hp'], key=lambda r: int(r[0]))
    towerhp = np.array([(game_index, int(r[0]), [int(x) for x in r[1:7]]) for r in th], dtype=S.TOWERHP_V7) if th else np.zeros(0, S.TOWERHP_V7)
    bur = sorted(game['burrow'], key=lambda r: (int(r[1]), int(r[0])))
    burrow = np.array([(game_index, int(r[0]), int(r[1]), int(r[2]), int(r[3]), F.half_world(r[4]), F.half_world(r[5])) for r in bur], dtype=S.BURROW_V7) if bur else np.zeros(0, S.BURROW_V7)
    rows_arr = np.array(out_rows, dtype=S.ROW_V7) if out_rows else np.zeros(0, S.ROW_V7)
    priv_arr = np.array(out_priv, dtype=S.PRIV_V7) if out_priv else np.zeros(0, S.PRIV_V7)
    _assert_tower_frames(tag, rows_arr, towerhp, tower_max, checks)
    if len(rows_arr) + counts['post_end_rows_dropped'] != len(rows):
        raise ImportFailure(tag, 'row_count', f"{len(rows_arr)} + {counts['post_end_rows_dropped']} != {len(rows)}")
    blocking = {k: v for k, v in checks.items() if k in BLOCKING and v[1]}
    if blocking:
        raise ImportBlocked(tag, 'g9_blocking', json.dumps({k: v for k, v in blocking.items()}, default=str)[:2000])
    counts.update({k: v for k, v in stats.items() if k.startswith('object_')})
    if stats['object_name_missing_policy'] or stats['object_name_missing_life']:
        raise ImportFailure(tag, 'asset_name_unknown', f"{stats['object_name_missing_policy']} snapshot units / {stats['object_name_missing_life']} LIFE assets without a name in the game's asset_names or data/asset_names_v7.json; {FREEZE_HINT}")
    fid = game['fidelity']
    result = []
    for o in (0, 1):
        rv = (game.get('result') or [0, 0])[o]
        result.append(int(rv.get('win', 0)) if isinstance(rv, dict) else int(rv))
    crowns = (game.get('truth') or {}).get('crowns') or [0, 0]
    gx = dict(replay_id=tag.encode()[:12], split=0 if _hash_split(tag) else 1, method=_enum(tag, tables, 'method', game.get('method')), caster_resolution=_enum(tag, tables, 'caster_resolution', game.get('caster_resolution')), mode_recorded=modes.mode_id(mode.get('recorded_gid'), mode.get('recorded_asset'), extend=extend_vocab), mode_native=modes.mode_id(mode.get('native_gid'), mode.get('native_asset'), extend=extend_vocab), population=population, seed=_i(game.get('seed')), n_equivalent_plans=min(255, _i(game.get('n_equivalent_plans'), 1)), six_hp_exact=bool(fid.get('six_hp_exact')), outcome_exact=bool(fid.get('outcome_exact')), tower_hp_matches=int(fid.get('tower_hp_matches') or 0), hp_l1_rel=float(fid.get('hp_l1_relative_error') or 0), hp_total_rel=float(fid.get('hp_total_relative_error') or 0), rejected=int(fid.get('rejected') or 0), not_reached=int(fid.get('not_reached') or 0), forced_deals=int(fid.get('forced_deals') or 0), first_forced_deal=first_forced, source_end=int(game['source_end_tick']), native_stop=native_stop, real_end=real_end, post_end_rows_dropped=counts['post_end_rows_dropped'], deck_card=deck_ids, deck_level=[[level] * 8, [level] * 8], deck_cost=[[d.cost for d in decks[o]] for o in (0, 1)], deck_el=[[int(c.get('deck_el_mask') or 0) for c in game['decks'][o]] for o in (0, 1)], tower_obj=tower_obj, tower_uid=tower_uid, tower_max_hp=tower_max, result=result, final_crowns=[int(crowns[0]), int(crowns[1])], plan_sha256=bytes.fromhex(game.get('plan_sha256') or '0' * 64), case_digest=bytes.fromhex(game.get('case_digest') or '0' * 64), export_revision=int(game.get('export_revision') or 0))
    form_mismatch = sum((1 << o for o in (0, 1) if first_forced[o] >= 0))
    for o in (0, 1):
        counts[f'form_mismatch_observed_side{o}'] += fm_observed >> o & 1
    gx['form_mismatch'] = form_mismatch
    if int(fid.get('forced_deals') or 0) != forced_deals:
        counts['fidelity_forced_deals_vs_events'] += 1
    ent_arr = np.concatenate(out_ent) if out_ent else np.zeros(0, S.ENT_V7)
    obj_arr = np.concatenate(out_obj) if out_obj else np.zeros(0, S.OBJ_V7)
    _count_int16_saturation(counts, {'entity': ent_arr, 'object': obj_arr, 'life': life, 'burrow': burrow})
    return GameArrays(tag=tag, game=gx, rows=rows_arr, priv=priv_arr, ent=ent_arr, obj=obj_arr, evt=evt, life=life, towerhp=towerhp, burrow=burrow, counts=counts, checks=checks, form_mismatch=form_mismatch, export_revision=int(game.get('export_revision') or 0), diag=diag)

def _count_int16_saturation(counts: Counter, arrays: Mapping[str, np.ndarray]) -> None:
    for table, fields in INT16_WATCH.items():
        a = arrays[table]
        if not len(a):
            continue
        for f in fields:
            if f not in a.dtype.names or a.dtype.fields[f][0] != np.dtype('<i2'):
                continue
            v = a[f]
            n = int((v == S.INT16_MAX).sum())
            if f not in ('tx2', 'ty2', 'btx', 'bty', 'ltx', 'lty', 'bx', 'by', 'lx', 'ly'):
                n += int((v == S.INT16_MIN).sum())
            if n:
                counts[f'int16_saturated_{table}.{f}'] += n

def life_gone(o: Mapping[str, Any]) -> int:
    return -1 if int(o['alive']) != 0 else int(o['last_seen']) + 1

def life_died(o: Mapping[str, Any], finish_tick: Optional[int], native_stop: int) -> int:
    if int(o['alive']) != 0:
        return -1
    last = int(o['last_seen'])
    if finish_tick is not None and last >= int(finish_tick):
        return LIFE_DIED_EXCLUDED
    if int(native_stop) > ARENA_CLEAR_TICK and int(o['born']) <= ARENA_CLEAR_TICK <= last:
        return LIFE_DIED_EXCLUDED
    return last + 1

def _check_table_pins(tag: str, game: Mapping[str, Any], tables: Tables) -> None:
    samp = game.get('sampling') or {}
    want = samp.get('CARD_CAST_sha256')
    have = tables.digests.get('threat_objects_v7.json')
    if want is not None and want != have:
        raise ImportFailure(tag, 'table_pin', f'export threat_objects {want[:12]} != importer {str(have)[:12]} (pass the runtime copy with --table-file threat_objects_v7.json=PATH)')
    tr = samp.get('tap_residue') or {}
    want = tr.get('sha256') if isinstance(tr, Mapping) else None
    have = tables.digests.get('tap_residue_v7.json')
    if want is not None and want != have:
        raise ImportFailure(tag, 'table_pin', f'export tap_residue {want[:12]} != importer {str(have)[:12]}')
METHOD_CODES = _repo_enum_codes('method')
CASTER_CODES = _repo_enum_codes('caster_resolution')

def _hash_split(tag: str) -> bool:
    value = int.from_bytes(hashlib.blake2b(tag.encode(), digest_size=8).digest(), 'big')
    return value % 100 < 90

def _enum(tag: str, tables: Tables, name: str, v: Any) -> int:
    codes = tables.enums[name]
    if v not in codes:
        raise ImportFailure(tag, name, f'unknown value {v!r} (extend data/enums_v7.json, r+1)')
    return codes[v]

def _audit_row(tag: str, r: Mapping[str, Any], obs: Mapping[str, Any], res: F.RowResult, hist: F.PublicHistory, ctx: F.GameContext, checks: Dict[str, List[int]], ffd: int) -> None:
    t = int(obs['tick'])
    row = res.row
    _check(checks, 'multiplier', row['multiplier'] == obs.get('multiplier'), {'tick': t})
    hand = obs['self'].get('hand', [])
    for i, h in enumerate(hand[:4]):
        d = row['hand_deck'][i]
        if d < 0:
            continue
        card = ctx.deck[d]
        if h.get('cost') is not None:
            name = 'hand_cost_mirror' if card.key in F.MIRROR_KEYS else 'hand_cost'
            _check(checks, name, row['hand_cost'][i] == int(h['cost']), {'tick': t, 'slot': i, 'card': card.key, 'derived': row['hand_cost'][i], 'engine': h['cost']})
        if h.get('affordable') is not None:
            _check(checks, 'bit0_mirror' if card.key in F.MIRROR_KEYS else 'bit0', bool(row['hand_flags'][i] & S.HF_AFFORDABLE) == bool(h['affordable']), {'tick': t, 'slot': i, 'card': card.key, 'derived_cost': row['hand_cost'][i], 'engine': h.get('cost')})
        if h.get('pd') is not None:
            _check(checks, 'hand_cost_eng', row['hand_cost_eng'][i] == int(h.get('cost') or -1), None)
            n_j = hist.slot_plays(d, t)
            derived = F.form_bits(card.form, card.evo_cycle, n_j)
            ok = derived == int(h['pd']) & 387
            after_mirror = any((ctx.deck[p.deck].key in F.MIRROR_KEYS for p in hist.own_accepted_plays(t) if p.deck >= 0))
            cat = 'form_state_forced_deal' if 0 <= ffd < t else 'form_state_mirror' if card.key in F.MIRROR_KEYS or after_mirror else 'form_state_prev_refused' if hist.last_own_play_status(d, t) in (F.ST_REJECTED, F.ST_NOT_REACHED) else 'form_state'
            _check(checks, cat, ok, {'tick': t, 'slot': i, 'card': card.key, 'derived': derived, 'pd': h['pd']})
    abilities = obs['self'].get('abilities')
    if abilities is not None:
        val = {int(a['cgid']): int(a['validation']) for a in abilities}
        for k in range(len(res.ent)):
            if not res.ent['is_self'][k]:
                continue
            uid = int(res.ent['uid'][k])
            if uid not in val:
                continue
            mine = bool(res.ent['ab'][k] & S.AB_READY)
            eng = val[uid] == 0
            cat = 'ability_ready_battle_over' if val[uid] == 12 and mine != eng else 'ability_ready'
            _check(checks, cat, mine == eng, {'tick': t, 'uid': uid, 'derived': mine, 'validation': val[uid]})
    if obs.get('crowns') is not None:
        _check(checks, 'crowns', list(row['crowns']) == list(obs['crowns']), {'tick': t, 'derived': list(row['crowns']), 'getter': obs['crowns']})

def _cycle_diag(diag, hist, decks, deck_ids, side, t, obs, oh, oq, first_forced, cards) -> None:
    opp = 1 - side
    queue, nxt, hand, known = F.opp_cycle(hist, t)
    if known and (first_forced[opp] < 0 or t < first_forced[opp]) and all((q >= 0 for q in oq)):
        truth_q = [decks[opp][q].base for q in oq]
        delay = any((h < 0 for h in oh))
        d = diag['opp_cycle_priv']
        if not delay:
            d[0] += 1
            d[1] += int(queue == truth_q)
        if hand is not None:
            n_missing = sum((1 for h in oh if h < 0))
            truth_h = {decks[opp][h].base for h in oh if h >= 0} | set(truth_q[:n_missing])
            dh = diag.setdefault('opp_hand_priv', [0, 0])
            dh[0] += 1
            dh[1] += int(set(hand) == truth_h)
    seq = [e.base for e in hist.own_accepted_plays(t)]
    q2, _, _, k2 = F.fifo_cycle(seq)
    own_q = [int(x) for x in obs['self'].get('queue') or []][:4]
    own_h = [int(h.get('deck_index') if h.get('deck_index') is not None else -1) for h in obs['self'].get('hand', [])]
    if k2 and (first_forced[side] < 0 or t < first_forced[side]) and (len(own_q) == 4) and all((x >= 0 for x in own_q)) and all((h >= 0 for h in own_h)):
        d = diag['own_fifo']
        d[0] += 1
        d[1] += int(q2 == [decks[side][x].base for x in own_q])

def _assert_tower_frames(tag: str, rows: np.ndarray, towerhp: np.ndarray, tower_max: Sequence[int], checks: Dict[str, List[int]]) -> None:
    if len(rows) == 0:
        return
    ticks = towerhp['tick'].astype(np.int64) if len(towerhp) else np.zeros(0, np.int64)
    for side in (0, 1):
        m = rows['side'] == side
        if not m.any():
            continue
        t = rows['tick'][m].astype(np.int64)
        pos = np.searchsorted(ticks, t, side='right') - 1
        state = np.where((pos >= 0)[:, None], towerhp['hp'][np.clip(pos, 0, None)] if len(towerhp) else 0, np.asarray(tower_max, np.int64)[None, :])
        perm = np.asarray(S.SELF_SLOT[side])
        ok = np.all(state[:, perm] == rows['tower_hp'][m], axis=1)
        for k in range(len(ok)):
            _check(checks, 'tower_hp_frame', bool(ok[k]), {'side': side, 'tick': int(t[k])} if not ok[k] else None)

def assemble(parts: Sequence[GameArrays]) -> Dict[str, np.ndarray]:
    games = np.zeros(len(parts), S.GAME_V7)
    tabs = {k: [] for k in ('rows', 'priv', 'entity', 'object', 'events', 'life', 'towerhp', 'burrow')}
    ranges = {'events': ('evt_lo', 'evt_hi'), 'life': ('life_lo', 'life_hi'), 'towerhp': ('thp_lo', 'thp_hi'), 'burrow': ('bur_lo', 'bur_hi')}
    off = Counter()
    for gi, p in enumerate(parts):
        for k, v in p.game.items():
            games[k][gi] = v
        rows = p.rows.copy()
        rows['game'] = gi
        for side in (0, 1):
            idx = np.nonzero(rows['side'] == side)[0]
            lo = off['rows'] + (int(idx[0]) if len(idx) else int(np.searchsorted(rows['side'], side)))
            games['row_lo'][gi, side] = lo
            games['row_hi'][gi, side] = lo + len(idx)
        for name, arr in (('events', p.evt), ('life', p.life), ('towerhp', p.towerhp), ('burrow', p.burrow)):
            a = arr.copy()
            a['game'] = gi
            games[ranges[name][0]][gi] = off[name]
            games[ranges[name][1]][gi] = off[name] + len(a)
            tabs[name].append(a)
            off[name] += len(a)
        tabs['rows'].append(rows)
        tabs['priv'].append(p.priv)
        tabs['entity'].append(p.ent)
        tabs['object'].append(p.obj)
        off['rows'] += len(rows)
    out = {'games': games}
    dt = {'rows': S.ROW_V7, 'priv': S.PRIV_V7, 'entity': S.ENT_V7, 'object': S.OBJ_V7, 'events': S.EVT_V7, 'life': S.LIFE_V7, 'towerhp': S.TOWERHP_V7, 'burrow': S.BURROW_V7}
    for k, lst in tabs.items():
        out[k] = np.concatenate(lst).astype(dt[k], copy=False) if lst else np.zeros(0, dt[k])
    return out

def manifest_for(parts: Sequence[GameArrays], arrays: Mapping[str, np.ndarray], tables: Tables, excluded: Counter, chunk_digests: Sequence[str]) -> Dict[str, Any]:
    counts: Counter = Counter()
    checks: Dict[str, List[int]] = {}
    diag = {'opp_elixir_public': [0, 0, 0, 0, 0], 'opp_cycle_priv': [0, 0], 'own_fifo': [0, 0], 'opp_hand_priv': [0, 0], 'spawn_unlinked': 0}
    for p in parts:
        counts.update(p.counts)
        for k, v in p.checks.items():
            c = checks.setdefault(k, [0, 0, []])
            c[0] += v[0]
            c[1] += v[1]
            c[2] = (c[2] + [dict(e, tag=p.tag) if isinstance(e, dict) else e for e in v[2]])[:5]
        for k in ('opp_elixir_public', 'opp_cycle_priv', 'own_fifo', 'opp_hand_priv'):
            diag[k] = [a + b for a, b in zip(diag.get(k, [0] * len(p.diag.get(k, [0, 0]))), p.diag.get(k, [0, 0]))]
        diag['spawn_unlinked'] += p.diag['spawn_unlinked']
    revisions = sorted({p.export_revision for p in parts})
    if len(revisions) > 1:
        raise RuntimeError(f'mixed export_revision {revisions} in one shard')
    r = arrays['rows']
    return {'importer': {'version': IMPORTER, 'features': F.FEATURES_VERSION, 'files': tables.code_files}, 'export_revision': revisions[0] if revisions else None, 'ability_legal_rule': ABILITY_LEGAL_RULE, 'sampling_constants': WS.constants(), 'counts': {'games': len(parts), 'rows': int(len(r)), 'rows_by_kind': {str(k): int((r['kind'] == k).sum()) for k in range(3)}, 'rows_by_stratum': {str(k): int((r['stratum'] == k).sum()) for k in range(3)}, 'post_end_rows_dropped': counts['post_end_rows_dropped'], 'cap_truncations': counts['ent_cap_truncations'] + counts['obj_cap_truncations'], 'ent_cap_truncations': counts['ent_cap_truncations'], 'obj_cap_truncations': counts['obj_cap_truncations'], 'unknown_vocab': {'objects_policy': counts['object_unknown_policy'] + counts['object_name_missing_policy'], 'objects_life': counts['object_unknown_life'], 'life_asset_name_missing': counts['object_name_missing_life']}, 'excluded': dict(excluded), 'ability_label_not_ready': counts['ability_label_not_ready'], 'ability_label_not_legal': counts['ability_label_not_legal'], 'play_label_not_in_hand': counts['play_label_not_in_hand'], 'play_label_not_legal': counts['play_label_not_legal'], 'pd_src': {str(k): counts[f'pd_src_{k}'] for k in range(3)}, 'other': {k: v for k, v in sorted(counts.items()) if not k.startswith(('pd_src_', 'rows_'))}}, 'g9': {k: {'compared': v[0], 'mismatches': v[1], 'examples': v[2], 'blocking': k in BLOCKING} for k, v in sorted(checks.items())}, 'diagnostics': {'opp_elixir_public': {'rows_exact_domain': diag['opp_elixir_public'][0], 'exact': diag['opp_elixir_public'][1], 'rows_lower_bound': diag['opp_elixir_public'][2], 'rows_after_finish': diag['opp_elixir_public'][3], 'exact_after_finish': diag['opp_elixir_public'][4]}, 'opp_cycle_vs_priv': {'compared': diag['opp_cycle_priv'][0], 'agree': diag['opp_cycle_priv'][1]}, 'opp_hand_vs_priv': {'compared': diag['opp_hand_priv'][0], 'agree': diag['opp_hand_priv'][1]}, 'own_side_fifo': {'compared': diag['own_fifo'][0], 'agree': diag['own_fifo'][1]}, 'spawn_unlinked_tokens': diag['spawn_unlinked']}, 'form_mismatch': [p.form_mismatch for p in parts], 'tags': [p.tag for p in parts], 'chunk_digests': sorted(chunk_digests)}
_POOL_TABLES: Optional[Tables] = None

def _pool_job(blob: bytes, where: str):
    game, rows = parse_game(blob, where)
    try:
        return (game['replay_id'], str(game['mode'].get('recorded_asset')), import_game(game, rows, _POOL_TABLES), None)
    except ImportFailure as err:
        return (game.get('replay_id'), None, None, err)

def _iter_imported(chunk_paths: Sequence[Path], tables: Tables, extend_vocab: bool, jobs: int, digests: List[str]) -> Iterator[Tuple[str, str, Optional[GameArrays]]]:
    global _POOL_TABLES
    if jobs <= 1:
        for cp in chunk_paths:
            reader = ChunkReader(Path(cp))
            for game, rows in reader:
                yield (game['replay_id'], str(game['mode'].get('recorded_asset')), import_game(game, rows, tables, extend_vocab=extend_vocab))
            digests.append(reader.digest)
        return
    if extend_vocab:
        raise ValueError('--extend-vocab needs --jobs 1 (vocab revisions are written by one process)')
    import multiprocessing as mp
    from collections import deque
    _POOL_TABLES = tables
    with mp.get_context('fork').Pool(jobs) as pool:
        window: deque = deque()
        for cp in chunk_paths:
            reader = ChunkReader(Path(cp))
            for k, blob in enumerate(reader.raw_games()):
                window.append(pool.apply_async(_pool_job, (blob, f'{cp}#{k}')))
                while len(window) >= 3 * jobs:
                    tag, asset, ga, err = window.popleft().get()
                    if err is not None:
                        raise err
                    yield (tag, asset, ga)
            digests.append(reader.digest)
        while window:
            tag, asset, ga, err = window.popleft().get()
            if err is not None:
                raise err
            yield (tag, asset, ga)

def _chunk_asset_misses(args: Tuple[str, Dict[int, str]]) -> Dict[str, Any]:
    path, global_names = args
    miss: Counter = Counter()
    tags: Dict[int, str] = {}
    games = 0
    for blob in ChunkReader(Path(path)).raw_games():
        game, rows = parse_game(blob, path)
        games += 1
        names = {int(k): v for k, v in (game.get('asset_names') or {}).items()}
        if not names:
            for r in rows:
                for u in list(r['obs'].get('towers', [])) + list(r['obs'].get('units', [])):
                    if u.get('asset_id') is not None and u.get('name'):
                        names.setdefault(int(u['asset_id']), u['name'])
        cols = list(game.get('object_columns') or ())
        ia, il = (cols.index('asset_first'), cols.index('asset_last')) if cols else (2, 3)
        need = [int(r[k]) for r in game.get('objects') or () for k in (ia, il)]
        for r in rows:
            for u in r['obs'].get('units', []):
                if not u.get('name'):
                    need.append(-1 if u.get('asset_id') is None else int(u['asset_id']))
        for aid in need:
            if aid not in names and aid not in global_names:
                miss[aid] += 1
                tags.setdefault(aid, str(game.get('replay_id')))
    return {'games': games, 'missing': dict(miss), 'tags': tags}

def check_asset_coverage(chunk_paths: Sequence[Path], tables: Tables, jobs: int=1) -> Dict[str, Any]:
    work = [(str(p), dict(tables.asset_names)) for p in chunk_paths]
    if jobs > 1 and len(work) > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(min(jobs, len(work))) as pool:
            res = pool.map(_chunk_asset_misses, work)
    else:
        res = [_chunk_asset_misses(w) for w in work]
    miss: Counter = Counter()
    tags: Dict[int, str] = {}
    for r in res:
        miss.update(r['missing'])
        for k, v in r['tags'].items():
            tags.setdefault(int(k), v)
    out = {'games': sum((r['games'] for r in res)), 'missing_ids': len(miss), 'missing_lookups': sum(miss.values())}
    if miss:
        top = ', '.join((f'{a} x{n} ({tags.get(a)})' for a, n in miss.most_common(8)))
        raise ImportFailure(tags.get(miss.most_common(1)[0][0], '-'), 'asset_coverage', f"{len(miss)} asset ids ({sum(miss.values())} lookups) are in neither the game's asset_names nor data/asset_names_v7.json: {top}; run {FREEZE_HINT}")
    return out

def import_chunks(chunk_paths: Sequence[Path], out_root: Path, serial: int, tables: Tables, *, extend_vocab: bool=False, max_games: int=MAX_GAMES_PER_SHARD, status_file: Optional[Path]=None, log=print, jobs: int=1, asset_check: bool=True) -> List[Tuple[str, Path]]:
    parts: List[GameArrays] = []
    digests: List[str] = []
    excluded: Counter = Counter()
    try:
        if asset_check:
            log(json.dumps({'asset_coverage': check_asset_coverage(chunk_paths, tables, jobs)}))
        for tag, asset, ga in _iter_imported(chunk_paths, tables, extend_vocab, jobs, digests):
            if ga is None:
                excluded[asset] += 1
                continue
            parts.append(ga)
    except ImportFailure as err:
        if status_file is not None:
            _write_status(status_file, err)
        raise
    if extend_vocab:
        _write_extended_vocab(tables)
    out = []
    for k in range(0, max(1, len(parts)), max_games):
        chunk = parts[k:k + max_games]
        if not chunk and k > 0:
            break
        arrays = assemble(chunk)
        man = manifest_for(chunk, arrays, tables, excluded if k == 0 else Counter(), digests)
        sid, path = ST.write_shard(out_root, serial + k // max_games, arrays, chunk_digests=digests, importer_digest=tables.importer_digest, vocab_digests=tables.digests, manifest=man)
        log(json.dumps({'shard': sid, 'games': len(chunk), 'rows': int(len(arrays['rows']))}))
        out.append((sid, path))
    return out

def _write_status(path: Path, err: ImportFailure) -> None:
    path = Path(path)
    state = {}
    if path.is_file():
        try:
            state = json.loads(path.read_text())
        except ValueError:
            state = {}
    state.update({'state': 'import_blocked' if isinstance(err, ImportBlocked) else 'import_failed', 'tag': err.tag, 'code': err.code, 'message': err.message[:2000], 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
    alerts = list(state.get('alerts') or [])
    alerts.append({'time': state['time'], 'kind': state['state'], 'tag': err.tag, 'code': err.code})
    state['alerts'] = alerts[-50:]
    tmp = path.with_name(f'.{path.name}.tmp')
    tmp.write_text(json.dumps(state, indent=1) + '\n')
    tmp.replace(path)

def _write_extended_vocab(tables: Tables) -> None:
    v = tables.vocabs
    for obj, name in ((v.cards, 'card_vocab_v7.json'), (v.modes, 'game_mode_vocab_v7.json')):
        if getattr(obj, '_dirty', False):
            p = tables.paths[name]
            p.write_text(V.dump_text(obj.to_doc()))
            tables.digests[name] = sha256_file(p)

def main(argv: Optional[Sequence[str]]=None) -> int:
    from model_core.v7 import runtime_guard
    runtime_guard.check()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('chunks', nargs='+', type=Path)
    ap.add_argument('--out-root', type=Path, required=True)
    ap.add_argument('--serial', type=int, required=True)
    ap.add_argument('--data-dir', type=Path, default=None)
    ap.add_argument('--extend-vocab', action='store_true')
    ap.add_argument('--max-games', type=int, default=MAX_GAMES_PER_SHARD)
    ap.add_argument('--status-file', type=Path, default=None)
    ap.add_argument('--publish', default=None, help='generation id to publish the new shards as')
    ap.add_argument('--table', action='append', default=[], help='load-time table NAME=PATH pinned in the generation')
    ap.add_argument('--table-file', action='append', default=[], help='importer-time table override FILE=PATH, e.g. threat_objects_v7.json=<runtime copy>')
    ap.add_argument('--jobs', type=int, default=1, help='worker processes (games in input order either way)')
    a = ap.parse_args(argv)
    chunks: List[Path] = []
    for c in a.chunks:
        chunks += sorted(c.glob('chunk-*.jsonl.gz')) if c.is_dir() else [c]
    override = {}
    for spec in a.table_file:
        name, _, path = spec.partition('=')
        if name not in TABLE_FILES and name not in OPTIONAL_TABLE_FILES:
            raise SystemExit(f'--table-file: unknown table {name!r}')
        override[name] = Path(path)
    tables = load_tables(ROOT, a.data_dir, **override)
    t0 = time.time()
    shards = import_chunks(chunks, a.out_root, a.serial, tables, extend_vocab=a.extend_vocab, max_games=a.max_games, status_file=a.status_file, jobs=a.jobs)
    print(json.dumps({'import_seconds': round(time.time() - t0, 1), 'shards': [s for s, _ in shards]}))
    if a.publish:
        tabs = dict((t.split('=', 1) for t in a.table))
        gen = ST.publish_generation(a.out_root, a.publish, [s for s, _ in shards], tables=tabs)
        print(json.dumps({'generation': str(gen)}))
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
