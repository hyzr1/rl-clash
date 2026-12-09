from __future__ import annotations
import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple
CARD_SCHEMA = 'cr-card-vocab.v2'
OBJECT_SCHEMA = 'cr-object-vocab-v7.v1'
MODE_SCHEMA = 'cr-game-mode-vocab-v7.v1'
ALIAS_SCHEMA = 'cr-object-alias-visual-v7.v1'
PAD, UNK = ('<pad>', '<unk>')
N_BASE_CARDS = 182
FORM_BASE, FORM_EVO, FORM_HERO = (0, 1, 2)
FORM_NAMES = {'base': FORM_BASE, 'evolution': FORM_EVO, 'hero': FORM_HERO}
PD_EVOLVED, PD_HERO = (1, 2)
POPULATIONS = ('NULL', 'ranked', 'ladder', 'challenge_eventdeck', 'tournament', 'friendly', 'other')
POPULATION_RULES = ({'match': 'prefix', 'pattern': 'Ranked1v1_', 'population': 'ranked'}, {'match': 'exact', 'pattern': 'Ladder', 'population': 'ladder'}, {'match': 'prefix', 'pattern': 'Challenge_', 'population': 'challenge_eventdeck'}, {'match': 'exact', 'pattern': 'Tournament', 'population': 'tournament'}, {'match': 'exact', 'pattern': 'Friendly', 'population': 'friendly'}, {'match': 'exact', 'pattern': 'Showdown_Friendly', 'population': 'friendly'})
POPULATION_DEFAULT = 'other'
EXCLUDED_ASSETS = ('Friendly_FixedDeckOrder',)

class VocabError(ValueError):
    pass

def norm_key(value: Any) -> str:
    return ''.join((ch for ch in str(value or '').casefold() if ch.isalnum()))

def canonical_bytes(doc: Mapping[str, Any]) -> bytes:
    body = {k: v for k, v in doc.items() if k != 'sha256'}
    return json.dumps(body, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')

def canonical_sha256(doc: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_bytes(doc)).hexdigest()

def seal(doc: Dict[str, Any]) -> Dict[str, Any]:
    out = {k: v for k, v in doc.items() if k != 'sha256'}
    out['sha256'] = canonical_sha256(out)
    return out

def dump_text(doc: Mapping[str, Any]) -> str:
    return json.dumps(doc, sort_keys=True, indent=1, ensure_ascii=False) + '\n'

def revision_number(rev: str) -> int:
    if not (isinstance(rev, str) and rev.startswith('r') and rev[1:].isdigit()):
        raise VocabError(f'bad revision {rev!r} (expected r<N>)')
    return int(rev[1:])

def load_verified(path: Any, schema: Optional[str]=None) -> Dict[str, Any]:
    p = Path(path)
    doc = json.loads(p.read_text(encoding='utf-8'))
    if not isinstance(doc, dict):
        raise VocabError(f'{p}: not a JSON object')
    if schema is not None and doc.get('schema') != schema:
        raise VocabError(f"{p}: schema {doc.get('schema')!r}, expected {schema!r}")
    revision_number(doc.get('revision'))
    rec = doc.get('sha256')
    got = canonical_sha256(doc)
    if rec != got:
        raise VocabError(f'{p}: recorded sha256 {rec} != canonical {got}')
    return doc

def next_revision(doc: Mapping[str, Any]) -> str:
    return f"r{revision_number(doc['revision']) + 1}"
CARD_ENTRY_KEYS = ('id', 'key', 'card_key', 'base_id', 'form', 'el', 'native_gid', 'elixir', 'is_spell', 'kind', 'evo_cycle')

class CardVocab:

    def __init__(self, doc: Dict[str, Any]):
        if doc.get('schema') != CARD_SCHEMA:
            raise VocabError(f"card vocab schema {doc.get('schema')!r}")
        self.doc = doc
        self.entries: List[Dict[str, Any]] = [dict(e) for e in doc['entries']]
        self._dirty = False
        self._index()

    def _index(self) -> None:
        self.ids: Dict[str, int] = {}
        self.by_base_form: Dict[Tuple[int, int], int] = {}
        self.base_by_gid: Dict[int, int] = {}
        for i, e in enumerate(self.entries):
            if int(e['id']) != i:
                raise VocabError(f"card ids not contiguous at {i}: {e['id']}")
            missing = [k for k in CARD_ENTRY_KEYS if k not in e]
            if missing:
                raise VocabError(f'card {i} misses {missing}')
            if e['key'] in self.ids:
                raise VocabError(f"duplicate card key {e['key']!r}")
            self.ids[e['key']] = i
            base, form = (int(e['base_id']), int(e['form']))
            if form not in (FORM_BASE, FORM_EVO, FORM_HERO):
                raise VocabError(f'card {i}: form {form}')
            if form == FORM_BASE and base != i:
                raise VocabError(f'card {i}: base entry with base_id {base}')
            if form != FORM_BASE:
                if not 2 <= base < len(self.entries) or int(self.entries[base]['form']) != FORM_BASE:
                    raise VocabError(f'card {i}: form entry whose base {base} is not a base card')
                if (base, form) in self.by_base_form:
                    raise VocabError(f'card {i}: second form {form} of base {base}')
                self.by_base_form[base, form] = i
            if form == FORM_BASE and e.get('native_gid') is not None:
                gid = int(e['native_gid'])
                if gid in self.base_by_gid:
                    raise VocabError(f'native_gid {gid} on two base cards')
                self.base_by_gid[gid] = i
        if len(self.entries) < N_BASE_CARDS or self.entries[0]['key'] != PAD or self.entries[1]['key'] != UNK:
            raise VocabError('card vocab must start with <pad>, <unk> and hold the 182 v6 ids')

    @classmethod
    def from_file(cls, path: Any) -> 'CardVocab':
        return cls(load_verified(path, CARD_SCHEMA))

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def revision(self) -> str:
        return self.doc['revision']

    def card_id(self, registry_card_id: Any, extend: bool=False, **fields: Any) -> int:
        key = norm_key(registry_card_id)
        if key in self.ids and key not in (PAD, UNK):
            return self.ids[key]
        if not key:
            raise VocabError(f'empty card key from {registry_card_id!r}')
        if not extend:
            raise VocabError(f'unknown card key {key!r} (from {registry_card_id!r}); re-freeze with --extend-vocab to write revision r+1')
        i = len(self.entries)
        entry = {k: None for k in CARD_ENTRY_KEYS}
        entry.update(id=i, key=key, base_id=i, form=FORM_BASE, el=0, is_spell=False)
        entry.update({k: v for k, v in fields.items() if k in CARD_ENTRY_KEYS and k not in ('id', 'key')})
        self.entries.append(entry)
        self._dirty = True
        self._index()
        return self.ids[key]

    def deck_card_id(self, card: Mapping[str, Any], extend: bool=False) -> int:
        cid = self.card_id(card.get('registry_card_id'), extend=extend)
        form = FORM_NAMES.get(str(card.get('form', 'base')))
        if form is None:
            raise VocabError(f"unknown deck form {card.get('form')!r}")
        if int(self.entries[cid]['form']) != form:
            raise VocabError(f"{card.get('registry_card_id')!r}: deck form {card.get('form')!r} but vocab form {self.entries[cid]['form']}")
        return cid

    def entry(self, cid: int) -> Dict[str, Any]:
        return self.entries[int(cid)]

    def base_id(self, cid: int) -> int:
        return int(self.entries[int(cid)]['base_id'])

    def form(self, cid: int) -> int:
        return int(self.entries[int(cid)]['form'])

    def elixir(self, cid: int) -> Optional[int]:
        return self.entries[self.base_id(cid)]['elixir']

    def is_spell(self, cid: int) -> bool:
        return bool(self.entries[self.base_id(cid)]['is_spell'])

    def form_id(self, base: int, form: int) -> int:
        base = int(base)
        if self.form(base) != FORM_BASE:
            raise VocabError(f'card {base} is not a base card')
        if form == FORM_BASE:
            return base
        try:
            return self.by_base_form[base, int(form)]
        except KeyError:
            raise VocabError(f"no form {form} of base card {base} ({self.entries[base]['key']})") from None

    @staticmethod
    def form_from_pd(pd: int) -> int:
        pd = int(pd)
        hero, evolved = (bool(pd & PD_HERO), bool(pd & PD_EVOLVED))
        if hero and evolved:
            raise VocabError(f'pd {pd:#x} sets both the hero and the evolved bit')
        return FORM_HERO if hero else FORM_EVO if evolved else FORM_BASE

    def visible_card_id(self, card: int, pd: int) -> int:
        return self.form_id(self.base_id(card), self.form_from_pd(pd))

    def live_card_id(self, native_gid: int, pd: int) -> int:
        try:
            base = self.base_by_gid[int(native_gid)]
        except KeyError:
            raise VocabError(f'no base card with native_gid {native_gid}') from None
        return self.form_id(base, self.form_from_pd(pd))

    def ev1_forms(self) -> List[int]:
        return [i for i, e in enumerate(self.entries) if int(e['form']) == FORM_EVO]

    def to_doc(self, **meta: Any) -> Dict[str, Any]:
        doc = copy.deepcopy(self.doc)
        doc['entries'] = copy.deepcopy(self.entries)
        doc['n_cards'] = len(self.entries)
        if self._dirty:
            doc['revision'] = next_revision(self.doc)
        doc.update(meta)
        return seal(doc)

class ObjectVocab:

    def __init__(self, doc: Dict[str, Any]):
        if doc.get('schema') != OBJECT_SCHEMA:
            raise VocabError(f"object vocab schema {doc.get('schema')!r}")
        self.doc = doc
        self.ids: Dict[str, int] = {str(k): int(v) for k, v in doc['ids'].items()}
        if sorted(self.ids.values()) != list(range(len(self.ids))):
            raise VocabError('object ids are not unique and contiguous from 0')
        if self.ids.get(PAD) != 0 or self.ids.get(UNK) != 1:
            raise VocabError('object vocab must map <pad> to 0 and <unk> to 1')
        self.names: List[str] = [''] * len(self.ids)
        for k, v in self.ids.items():
            self.names[v] = k
        self._dirty = False

    @classmethod
    def from_file(cls, path: Any) -> 'ObjectVocab':
        return cls(load_verified(path, OBJECT_SCHEMA))

    def __len__(self) -> int:
        return len(self.ids)

    @property
    def revision(self) -> str:
        return self.doc['revision']

    def object_id(self, name: str, extend: bool=False) -> int:
        name = str(name)
        if name in self.ids and name not in (PAD, UNK):
            return self.ids[name]
        if not name or name in (PAD, UNK):
            raise VocabError(f'invalid object name {name!r}')
        if not extend:
            raise VocabError(f'unknown object name {name!r}; extend the object vocab (revision r+1)')
        self.ids[name] = len(self.names)
        self.names.append(name)
        self._dirty = True
        return self.ids[name]

    def to_doc(self, **meta: Any) -> Dict[str, Any]:
        doc = copy.deepcopy(self.doc)
        doc['ids'] = dict(self.ids)
        doc['n_objects'] = len(self.ids)
        if self._dirty:
            doc['revision'] = next_revision(self.doc)
            segs = list(doc.get('segments', []))
            prev = max((s['hi'] for s in segs), default=0)
            if len(self.ids) > prev:
                segs.append({'name': f"appended-{doc['revision']}", 'lo': prev, 'hi': len(self.ids)})
            doc['segments'] = segs
        doc.update(meta)
        return seal(doc)

def population_name(recorded_asset: Optional[str]) -> str:
    if recorded_asset is None or recorded_asset == '':
        return 'NULL'
    a = str(recorded_asset)
    for r in POPULATION_RULES:
        if r['match'] == 'exact' and a == r['pattern'] or (r['match'] == 'prefix' and a.startswith(r['pattern'])):
            return r['population']
    return POPULATION_DEFAULT

class GameModeVocab:

    def __init__(self, doc: Dict[str, Any]):
        if doc.get('schema') != MODE_SCHEMA:
            raise VocabError(f"game mode vocab schema {doc.get('schema')!r}")
        self.doc = doc
        pops = [p['name'] for p in sorted(doc['populations'], key=lambda p: p['id'])]
        if pops[:len(POPULATIONS)] != list(POPULATIONS) or [p['id'] for p in doc['populations']] != list(range(len(pops))):
            raise VocabError(f'populations {pops} differ from {POPULATIONS}')
        if [dict(r) for r in doc['population_rules']] != [dict(r) for r in POPULATION_RULES]:
            raise VocabError('population_rules differ from the map in vocab.py')
        self.population_ids = {name: i for i, name in enumerate(pops)}
        self.excluded = frozenset(doc['excluded_assets'])
        self.modes: List[Dict[str, Any]] = [dict(m) for m in doc['modes']]
        self.by_gid: Dict[int, int] = {}
        for i, m in enumerate(self.modes):
            if int(m['id']) != i:
                raise VocabError(f'mode ids not contiguous at {i}')
            if i == 0:
                if m.get('gid') is not None:
                    raise VocabError('mode 0 must be NULL')
                continue
            gid = int(m['gid'])
            if gid in self.by_gid:
                raise VocabError(f'duplicate mode gid {gid}')
            self.by_gid[gid] = i
            want = None if m['asset'] in self.excluded else population_name(m['asset'])
            if m.get('population') != want:
                raise VocabError(f"mode {m['asset']!r}: population {m.get('population')!r} != rule {want!r}")
        self._dirty = False

    @classmethod
    def from_file(cls, path: Any) -> 'GameModeVocab':
        return cls(load_verified(path, MODE_SCHEMA))

    @property
    def revision(self) -> str:
        return self.doc['revision']

    def is_excluded(self, recorded_asset: Optional[str]) -> bool:
        return recorded_asset in self.excluded

    def population_id(self, recorded_asset: Optional[str]) -> int:
        if self.is_excluded(recorded_asset):
            raise VocabError(f'{recorded_asset!r} is excluded at import')
        return self.population_ids[population_name(recorded_asset)]

    def mode_id(self, gid: Optional[int], asset: Optional[str]=None, extend: bool=False) -> int:
        if gid is None:
            return 0
        gid = int(gid)
        if gid in self.by_gid:
            i = self.by_gid[gid]
            if asset is not None and self.modes[i]['asset'] != asset:
                raise VocabError(f"mode gid {gid}: asset {asset!r} != frozen {self.modes[i]['asset']!r}")
            return i
        if not extend:
            raise VocabError(f'unknown mode gid {gid} ({asset!r}); extend the mode vocab (revision r+1)')
        if asset is None:
            raise VocabError('extending the mode vocab needs the asset name')
        i = len(self.modes)
        self.modes.append({'id': i, 'gid': gid, 'asset': asset, 'population': None if asset in self.excluded else population_name(asset)})
        self.by_gid[gid] = i
        self._dirty = True
        return i

    def to_doc(self, **meta: Any) -> Dict[str, Any]:
        doc = copy.deepcopy(self.doc)
        doc['modes'] = copy.deepcopy(self.modes)
        if self._dirty:
            doc['revision'] = next_revision(self.doc)
        doc.update(meta)
        return seal(doc)

class VisualAlias:

    def __init__(self, doc: Dict[str, Any]):
        if doc.get('schema') != ALIAS_SCHEMA:
            raise VocabError(f"alias schema {doc.get('schema')!r}")
        self.doc = doc
        self.alias: Dict[str, str] = {str(k): str(v) for k, v in doc['alias'].items()}
        for k, v in self.alias.items():
            if v in self.alias:
                raise VocabError(f'alias chain {k} -> {v} -> {self.alias[v]}')
            if k == v:
                raise VocabError(f'self alias {k}')

    @classmethod
    def from_file(cls, path: Any) -> 'VisualAlias':
        return cls(load_verified(path, ALIAS_SCHEMA))

    def visible(self, name: str) -> str:
        return self.alias.get(name, name)

    def check_against(self, objects: ObjectVocab) -> None:
        bad = [(k, v) for k, v in self.alias.items() if k not in objects.ids or v not in objects.ids]
        if bad:
            raise VocabError(f'alias names missing from the object vocab: {bad}')
ASSET_NAMES_SCHEMA = 'cr-asset-names-v7.v1'
ENUMS_SCHEMA = 'cr-enums-v7.v1'

def asset_map(doc: Mapping[str, Any]) -> Dict[int, str]:
    if doc.get('schema') != ASSET_NAMES_SCHEMA:
        raise VocabError(f"schema {doc.get('schema')!r}, expected {ASSET_NAMES_SCHEMA}")
    return {int(k): str(v) for k, v in doc['names'].items()}

def _enum_entries(entries: Any) -> Dict[Any, int]:
    return {e['name']: int(e['code']) for e in entries}

def enum_codes(doc: Mapping[str, Any], name: str) -> Dict[Any, int]:
    if doc.get('schema') != ENUMS_SCHEMA:
        raise VocabError(f"schema {doc.get('schema')!r}, expected {ENUMS_SCHEMA}")
    e = doc['enums'][name]
    m: Dict[Any, int] = {}
    for x in e['entries']:
        if x['name'] in m:
            raise VocabError(f"enum {name}: {x['name']!r} twice")
        m[x['name']] = int(x['code'])
    for alias, target in (e.get('aliases') or {}).items():
        m[alias] = m[target]
    return m

def _content_changed_assets(old: Mapping[str, Any], new: Mapping[str, Any]) -> bool:
    for k, v in old['names'].items():
        if new['names'].get(k) != v:
            raise VocabError(f"asset {k}: {v!r} -> {new['names'].get(k)!r}")
    return old['names'] != new['names']

def _content_changed_enums(old: Mapping[str, Any], new: Mapping[str, Any]) -> bool:
    changed = False
    for name, oe in old['enums'].items():
        ne = new['enums'].get(name)
        if ne is None:
            raise VocabError(f'enum {name} removed')
        om, nmap = (_enum_entries(oe['entries']), _enum_entries(ne['entries']))
        for k, v in om.items():
            if k not in nmap or nmap[k] != v:
                raise VocabError(f'enum {name} value {k!r}: code {v} -> {nmap.get(k)}')
        oa, na = (oe.get('aliases') or {}, ne.get('aliases') or {})
        if oa != {k: v for k, v in na.items() if k in oa}:
            raise VocabError(f'enum {name}: alias changed')
        changed |= om != nmap or oa != na
    return changed or set(new['enums']) != set(old['enums'])

def check_append_only(old: Mapping[str, Any], new: Mapping[str, Any]) -> None:
    if old.get('schema') != new.get('schema'):
        raise VocabError(f"schema changed {old.get('schema')} -> {new.get('schema')}")
    ro, rn = (revision_number(old['revision']), revision_number(new['revision']))
    if old['schema'] in (ASSET_NAMES_SCHEMA, ENUMS_SCHEMA):
        changed = (_content_changed_assets if old['schema'] == ASSET_NAMES_SCHEMA else _content_changed_enums)(old, new)
        if changed and rn != ro + 1:
            raise VocabError(f"revision {old['revision']} -> {new['revision']}: content changed, expected r{ro + 1}")
        if not changed and rn != ro:
            raise VocabError(f"revision {old['revision']} -> {new['revision']}: content unchanged")
        return
    if canonical_sha256(old) == canonical_sha256(new):
        if ro != rn:
            raise VocabError('identical content under a new revision')
        return
    if rn != ro + 1:
        raise VocabError(f"revision {old['revision']} -> {new['revision']}: content changed, expected r{ro + 1}")
    schema = old['schema']
    if schema == CARD_SCHEMA:
        oe, ne = (old['entries'], new['entries'])
        if len(ne) < len(oe):
            raise VocabError('card entries removed')
        for a, b in zip(oe, ne):
            for k in CARD_ENTRY_KEYS:
                if a.get(k) is not None and a.get(k) != b.get(k):
                    raise VocabError(f"card {a['id']} field {k}: {a.get(k)!r} -> {b.get(k)!r}")
    elif schema == OBJECT_SCHEMA:
        for k, v in old['ids'].items():
            if new['ids'].get(k) != v:
                raise VocabError(f"object {k!r}: id {v} -> {new['ids'].get(k)}")
    elif schema == MODE_SCHEMA:
        om, nm = (old['modes'], new['modes'])
        if len(nm) < len(om):
            raise VocabError('modes removed')
        for a, b in zip(om, nm):
            for k in ('id', 'gid', 'asset', 'population'):
                if a.get(k) != b.get(k):
                    raise VocabError(f"mode {a['id']} field {k}: {a.get(k)!r} -> {b.get(k)!r}")
        if old['population_rules'] != new['population_rules'] or old['populations'] != new['populations']:
            raise VocabError('population map changed')
    elif schema == ALIAS_SCHEMA:
        for k, v in old['alias'].items():
            if new['alias'].get(k) != v:
                raise VocabError(f"alias {k!r}: {v!r} -> {new['alias'].get(k)!r}")
    else:
        raise VocabError(f'unknown schema {schema!r}')
MOTION_SCHEMA = 'cr-projectile-motion-v7.v1'
SPAWN_NAMES_SCHEMA = 'cr-spawn-names-v7.v1'
ARRIVAL_SCHEMA = 'cr-opp-cmd-arrival-v7.v1'
ARRIVAL_SCHEMA_V8 = 'cr-opp-cmd-arrival-v8.v1'
ETA_MAX_STEPS = 4096
ETA_STATIONARY_DEFINED = ('exact', 'unseen')
ETA_STATIONARY_MODEL = 'model'
ETA_STATIONARY_VALUES = ('exact', 'unseen', 'model', 'unknown')

def hash_split(tag: str, train_percent: int=90) -> str:
    value = int.from_bytes(hashlib.blake2b(str(tag).encode(), digest_size=8).digest(), 'big')
    return 'train' if value % 100 < int(train_percent) else 'val'

def _tdiv(a: int, b: int) -> int:
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q

def eta_steps(x: int, y: int, tx: int, ty: int, speed: int, max_steps: int=ETA_MAX_STEPS) -> int:
    speed = int(speed)
    if speed <= 0:
        return -1
    x, y, tx, ty = (int(x), int(y), int(tx), int(ty))
    n = 0
    while n <= max_steps:
        dx, dy = (tx - x, ty - y)
        d = math.isqrt(dx * dx + dy * dy)
        if d <= speed:
            return n
        x += _tdiv(dx * speed, d)
        y += _tdiv(dy * speed, d)
        n += 1
    return -1
STATIONARY_MODEL_WAVE = 'wave_launch'
WAVE_ANCHOR_LAST = 'last'

def _born_reader(born: Any) -> Callable[[Mapping[str, Any]], Optional[int]]:
    if born is None:

        def read(u: Mapping[str, Any]) -> Optional[int]:
            v = u.get('born')
            return None if v is None else int(v)
    elif callable(born):

        def read(u: Mapping[str, Any]) -> Optional[int]:
            v = born(u)
            return None if v is None else int(v)
    else:

        def read(u: Mapping[str, Any]) -> Optional[int]:
            if u.get('id') is None:
                return None
            v = born.get(int(u['id']))
            return None if v is None else int(v)
    return read

def snapshot_group_last_offset(unit: Mapping[str, Any], units: Any, born: Any=None) -> int:
    read = _born_reader(born)
    b = read(unit)
    if b is None or unit.get('id') is None:
        return -1
    key = (unit.get('name'), b, unit.get('side'))
    top = int(unit['id'])
    for u in units:
        if u.get('id') is not None and (u.get('name'), read(u), u.get('side')) == key:
            top = max(top, int(u['id']))
    return top - int(unit['id'])

def stationary_wait(model: Optional[Mapping[str, Any]], age: Any, group_last_offset: Any=None) -> Optional[int]:
    if not model or model.get('kind') != STATIONARY_MODEL_WAVE or age is None:
        return None
    if model.get('anchor', WAVE_ANCHOR_LAST) != WAVE_ANCHOR_LAST:
        return None
    size, launch = (int(model.get('wave_size') or 0), model.get('launch_age') or ())
    age = int(age)
    if age < 0 or size <= 0 or (not launch) or (group_last_offset is None) or (int(group_last_offset) < 0):
        return None
    w = len(launch) - 1 - int(group_last_offset) // size
    if not 0 <= w < len(launch):
        return None
    return max(0, int(launch[w]) - age)

def projectile_eta(entry: Optional[Mapping[str, Any]], x: Any, y: Any, tx: Any, ty: Any, vx: Any=None, vy: Any=None, age: Any=None, group_last_offset: Any=None) -> int:
    if not entry or entry.get('eta_model') != 'linear_exact' or (not entry.get('speed')):
        return -1
    vals = (x, y, tx, ty)
    if any((v is None or not -10 ** 7 < int(v) < 10 ** 7 for v in vals)):
        return -1
    if (int(vx or 0), int(vy or 0)) == (0, 0):
        stationary = entry.get('eta_stationary')
        if stationary == ETA_STATIONARY_MODEL:
            wait = stationary_wait(entry.get('stationary_model'), age, group_last_offset)
            if wait is None:
                return -1
            steps = eta_steps(int(x), int(y), int(tx), int(ty), int(entry['speed']))
            return -1 if steps < 0 else steps + wait
        if stationary not in ETA_STATIONARY_DEFINED or entry.get('stationary_model') is not None:
            return -1
    return eta_steps(int(x), int(y), int(tx), int(ty), int(entry['speed']))
DEFAULT_FILES = {'card_vocab': 'data/card_vocab_v7.json', 'object_vocab': 'data/object_vocab_v7.json', 'game_mode_vocab': 'data/game_mode_vocab_v7.json', 'visual_alias': 'data/object_alias_visual_v7.json'}

class Vocabs:

    def __init__(self, cards: CardVocab, objects: ObjectVocab, modes: GameModeVocab, alias: VisualAlias):
        self.cards, self.objects, self.modes, self.alias = (cards, objects, modes, alias)
        alias.check_against(objects)

    @classmethod
    def load(cls, root: Any=None, **paths: Any) -> 'Vocabs':
        root = Path(root) if root is not None else Path(__file__).resolve().parents[3]
        p = {k: Path(paths.get(k) or root / v) for k, v in DEFAULT_FILES.items()}
        return cls(CardVocab.from_file(p['card_vocab']), ObjectVocab.from_file(p['object_vocab']), GameModeVocab.from_file(p['game_mode_vocab']), VisualAlias.from_file(p['visual_alias']))

    def visual_object_id(self, name: str) -> int:
        return self.objects.object_id(self.alias.visible(name))
