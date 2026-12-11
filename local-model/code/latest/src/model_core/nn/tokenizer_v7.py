from __future__ import annotations
import hashlib
import json
import math
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from . import schema_sfnet_v1 as S
PROVISIONAL_ARRIVAL_COUNTS = {1: 1, 2: 0, 3: 5, 4: 6, 5: 4, 6: 5, 7: 3, 8: 3, 9: 3, 10: 8}
ARRIVAL_RULES = ('table', 'batched')
ARRIVAL_BLOCK = 10
ARRIVAL_J_MAX = 3

@dataclass
class TokenizerTables:
    card_base: np.ndarray
    card_form: np.ndarray
    card_is_spell: np.ndarray
    obj_family: np.ndarray
    obj_move_speed: np.ndarray
    obj_radius: np.ndarray
    obj_radius_known: np.ndarray
    obj_visual_only: np.ndarray
    obj_visual_alias: np.ndarray
    obj_has_hp: np.ndarray
    arrival_pmf: np.ndarray
    source: Dict[str, Any] = field(default_factory=dict)
    card_cell_class: Optional[np.ndarray] = None
    arrival_rule: str = 'table'
    arrival_j_cdf: Optional[np.ndarray] = None
    input_rules: str = ''
    card_min_cost3: Optional[np.ndarray] = None
    obj_ability_cost: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        if self.obj_ability_cost is None:
            self.obj_ability_cost = np.full(len(self.obj_family), -1, np.int64)
        if self.card_cell_class is None:
            self.card_cell_class = np.where(self.card_is_spell[self.card_base] > 0, S.CELL_ANY, S.CELL_OWN).astype(np.int64)
        S.input_rules(self.input_rules)
        if self.card_min_cost3 is None:
            self.card_min_cost3 = np.zeros(len(self.card_base), bool)
        if self.arrival_rule not in ARRIVAL_RULES:
            raise ValueError(f'arrival_rule must be one of {ARRIVAL_RULES}, not {self.arrival_rule!r}')
        if self.arrival_rule == 'batched':
            c = np.asarray(self.arrival_j_cdf, dtype=np.float64)
            if c.ndim != 2 or c.shape[1] != ARRIVAL_J_MAX or len(c) == 0 or (not np.allclose(c[:, -1], 1.0)) or (np.diff(c, axis=1) < 0).any() or (c < 0).any():
                raise ValueError('batched arrival: arrival_j_cdf must be a [P, 3] cumulative table ending at 1')
            self.arrival_j_cdf = c

    @property
    def card_vocab_size(self) -> int:
        return int(self.card_base.shape[0])

    @property
    def obj_vocab_size(self) -> int:
        return int(self.obj_family.shape[0])

    @property
    def arrival_cdf(self) -> np.ndarray:
        return np.cumsum(self.arrival_pmf[1:])

    @staticmethod
    def arrival_from_counts(counts: Dict[int, int], smoothing: float=1.0) -> np.ndarray:
        pmf = np.zeros(11, dtype=np.float64)
        for d in range(1, 11):
            pmf[d] = float(counts.get(d, 0)) + smoothing
        return pmf / pmf.sum()

    @classmethod
    def synthetic(cls, n_cards: int=S.CARD_VOCAB_V7, n_obj: int=S.OBJECT_VOCAB_V7, seed: int=7) -> 'TokenizerTables':
        rng = np.random.default_rng(seed)
        base = np.arange(n_cards, dtype=np.int64)
        form = np.zeros(n_cards, dtype=np.int64)
        n_forms = max(0, n_cards - 182)
        for i in range(n_forms):
            cid = 182 + i
            base[cid] = 2 + i * 7 % 180
            form[cid] = 1 if i < 44 else 2
        spell = (rng.random(n_cards) < 0.2).astype(np.float32)
        spell = spell[base]
        fam = rng.choice(np.array([3, 4, 5, 5, 5, 2], dtype=np.int64), size=n_obj)
        fam[:2] = 0
        has_hp = (fam == 5) & (rng.random(n_obj) < 0.85)
        return cls(card_base=base, card_form=form, card_is_spell=spell.astype(np.float32), obj_family=fam, obj_move_speed=rng.uniform(0, 90, n_obj).astype(np.float32), obj_radius=rng.uniform(0, 3000, n_obj).astype(np.float32), obj_radius_known=(rng.random(n_obj) < 0.9).astype(np.float32), obj_visual_only=(rng.random(n_obj) < 0.03).astype(np.float32), obj_visual_alias=np.arange(n_obj, dtype=np.int64), obj_has_hp=has_hp, arrival_pmf=cls.arrival_from_counts(PROVISIONAL_ARRIVAL_COUNTS), source={'kind': 'synthetic', 'seed': seed, 'arrival': 'provisional battles 8-9 (+1 smoothing)'})

    @classmethod
    def from_files(cls, card_vocab: str, object_vocab: Optional[str]=None, arrival: Optional[str]=None, object_catalog: Optional[str]=None, visual_alias: Optional[str]=None, n_obj_min: int=S.OBJECT_VOCAB_V7, ability_costs: Optional[str]=None) -> 'TokenizerTables':
        from model_core.v7 import vocab as V
        files: Dict[str, Dict[str, str]] = {}
        src: Dict[str, Any] = {'kind': 'files', 'files': files}
        schemas = {'card_vocab': V.CARD_SCHEMA, 'object_vocab': V.OBJECT_SCHEMA, 'arrival': V.ARRIVAL_SCHEMA, 'visual_alias': V.ALIAS_SCHEMA, 'object_catalog': 'cr-native-object-catalog.v1'}
        self_sealed = ('card_vocab', 'object_vocab', 'arrival', 'visual_alias')

        def _load(path: str, logical: str) -> Any:
            raw = Path(path).read_bytes()
            doc = json.loads(raw)
            rec: Dict[str, str] = {'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest()}
            if logical in self_sealed or (isinstance(doc, dict) and 'sha256' in doc):
                want = schemas[logical]
                if logical == 'arrival' and isinstance(doc, dict) and (doc.get('schema') == V.ARRIVAL_SCHEMA_V8):
                    want = V.ARRIVAL_SCHEMA_V8
                checked = V.load_verified(path, want)
                if checked != doc:
                    raise V.VocabError(f'{path}: file changed while it was being loaded')
                rec['self_sha256'] = str(doc['sha256'])
                rec['revision'] = str(doc.get('revision'))
            files[logical] = rec
            return doc
        cv = _load(card_vocab, 'card_vocab')
        entries = cv.get('entries', cv.get('cards', cv)) if isinstance(cv, dict) else cv
        if isinstance(entries, dict):
            entries = list(entries.values())
        n_cards = 1 + max((int(e['id']) for e in entries))
        base = np.arange(n_cards, dtype=np.int64)
        form = np.zeros(n_cards, dtype=np.int64)
        spell = np.zeros(n_cards, dtype=np.float32)
        keys: Dict[int, Any] = {}
        for e in entries:
            i = int(e['id'])
            base[i] = int(e.get('base_id', i))
            form[i] = int(e.get('form', 0))
            spell[i] = float(bool(e.get('is_spell', False)))
            keys[i] = e.get('key')
        spell = np.maximum(spell, spell[base])
        cell_class = np.array([S.card_cell_class(keys.get(int(base[i])), bool(spell[i])) for i in range(n_cards)], dtype=np.int64)
        min3 = np.array([keys.get(int(base[i])) in S.MIN_PLAY_COST_KEYS for i in range(n_cards)], dtype=bool)
        names: Dict[str, int] = {}
        if object_vocab:
            ov = _load(object_vocab, 'object_vocab')
            ids = ov.get('ids', ov) if isinstance(ov, dict) else {n: i for i, n in enumerate(ov)}
            names = {str(k): int(v) for k, v in ids.items()}
        n_obj = max(n_obj_min, 1 + max(names.values(), default=1))
        fam = np.zeros(n_obj, dtype=np.int64)
        speed = np.zeros(n_obj, dtype=np.float32)
        radius = np.zeros(n_obj, dtype=np.float32)
        rknown = np.zeros(n_obj, dtype=np.float32)
        vis_only = np.zeros(n_obj, dtype=np.float32)
        has_hp = np.zeros(n_obj, dtype=bool)
        alias = np.arange(n_obj, dtype=np.int64)
        if object_catalog:
            cat = _load(object_catalog, 'object_catalog')
            items = cat.get('objects', cat) if isinstance(cat, dict) else cat
            if isinstance(items, dict):
                items = [dict(v, name=k) for k, v in items.items()]
            kind_family = {'area': 3, 'projectile': 4, 'troop': 5, 'building': 5, 'character': 5}
            matched = 0
            for it in items:
                oid = names.get(str(it.get('name')))
                if oid is None:
                    continue
                matched += 1
                kind = it.get('kind')
                if kind in kind_family:
                    fam[oid] = kind_family[kind]
                if it.get('asset_id') is not None:
                    fam[oid] = int(it['asset_id']) // 1000000
                fam[oid] = int(it.get('family', fam[oid]))
                speed[oid] = float(it.get('move_speed', 0) or 0)
                if it.get('radius') is not None:
                    radius[oid], rknown[oid] = (float(it['radius']), 1.0)
                vis_only[oid] = float(bool(it.get('is_visual_only', it.get('visual_only', False))))
                if 'has_hp' in it or 'hp' in it:
                    has_hp[oid] = bool(it.get('has_hp', it.get('hp', 0)))
                else:
                    has_hp[oid] = kind in ('troop', 'building', 'character')
            src['catalog_matched'] = matched
            src['catalog_entries'] = len(items)
        if visual_alias:
            va = _load(visual_alias, 'visual_alias')
            for k, v in (va.get('alias', va) if isinstance(va, dict) else {}).items():
                if k in names and v in names:
                    alias[names[k]] = names[v]
        ab_cost = None
        if ability_costs:
            ac = _load(ability_costs, 'ability_costs')
            units = ac.get('units', ac) if isinstance(ac, dict) else {}
            ab_cost = np.full(n_obj, -1, np.int64)
            known = 0
            for k, v in units.items():
                e = v.get('elixir') if isinstance(v, dict) else v
                if k in names and e is not None and (int(e) >= 0):
                    ab_cost[names[k]] = int(e)
                    known += 1
            src['ability_cost_units'] = len(units)
            src['ability_cost_matched'] = known
        pmf = cls.arrival_from_counts(PROVISIONAL_ARRIVAL_COUNTS)
        rule, j_cdf = ('table', None)
        if arrival:
            arr = _load(arrival, 'arrival')
            if arr.get('schema') == V.ARRIVAL_SCHEMA_V8:
                rule, j_cdf = ('batched', arrival_j_cdf_from_doc(arr))
                src['arrival_rule'] = rule
                src['arrival_j_profiles'] = int(len(j_cdf))
            elif 'pmf' in arr:
                pmf = np.zeros(11)
                for k, v in arr['pmf'].items():
                    pmf[int(k)] = float(v)
                pmf /= pmf.sum()
            else:
                counts = {int(k): int(v) for k, v in arr.get('counts', {}).items()}
                pmf = cls.arrival_from_counts(counts, float(arr.get('smoothing', 1.0)))
        return cls(card_base=base, card_form=form, card_is_spell=spell, obj_family=fam, obj_move_speed=speed, obj_radius=radius, obj_radius_known=rknown, obj_visual_only=vis_only, obj_visual_alias=alias, obj_has_hp=has_hp, arrival_pmf=pmf, source=src, card_cell_class=cell_class, arrival_rule=rule, arrival_j_cdf=j_cdf, card_min_cost3=min3, obj_ability_cost=ab_cost)

def input_rules_of(policy: Any=None) -> str:
    if policy is None:
        return ''
    name = getattr(policy, 'input_rules', None)
    if name is None:
        for obj in (policy, getattr(policy, 'model', None), getattr(policy, 'm', None)):
            cfg = getattr(obj, 'cfg', None)
            if cfg is not None and hasattr(cfg, 'input_rules'):
                name = cfg.input_rules
                break
    name = str(name or '')
    S.input_rules(name)
    return name

def tap_rule_ok(game: np.void, rows: np.ndarray, evt: np.ndarray, tables: TokenizerTables, slack_ticks: int=0) -> np.ndarray:
    side = int(rows['side'][0])
    t = rows['tick'].astype(np.int64)
    own = evt['owner'].astype(np.int64) == side
    tap, D = (evt['tap'].astype(np.int64), evt['D'].astype(np.int64))
    cost = np.maximum(evt['cost'].astype(np.int64), 0)
    pending = own[None, :] & (tap[None, :] < t[:, None]) & (t[:, None] <= D[None, :])
    hd = rows['hand_deck'].astype(np.int64)
    hv = hd >= 0
    deck_card = game['deck_card'][side].astype(np.int64)
    card = np.where(hv, np.where(deck_card > 0, deck_card, 0)[np.clip(hd, 0, S.DECK_SLOTS - 1)], 0)
    card = np.clip(card, 0, len(tables.card_base) - 1)
    base = np.where(card > 0, tables.card_base[card], 0)
    return hv & S.tap_affordable(t, rows['elixir'], rows['hand_cost'], (pending * cost[None, :]).sum(axis=1), tables.card_min_cost3[base] & hv, int(slack_ticks))

def with_input_rules(tables: TokenizerTables, name: Optional[str]) -> TokenizerTables:
    name = name or ''
    S.input_rules(name)
    return tables if tables.input_rules == name else dataclasses.replace(tables, input_rules=name)

@dataclass
class EpisodeDraws:
    link_perm: np.ndarray
    pi: np.ndarray
    pop_null: bool
    delta: np.ndarray

def inverse_cdf(cdf: np.ndarray, u: np.ndarray) -> np.ndarray:
    return 1 + np.minimum(np.searchsorted(cdf, np.asarray(u), side='right'), len(cdf) - 1)

def _h64(person: bytes, text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode('utf-8'), digest_size=8, person=person).digest(), 'big')

def _tag_str(tag: Any) -> str:
    if isinstance(tag, (bytes, np.bytes_)):
        return bytes(tag).decode('ascii', 'replace').rstrip('\x00')
    return str(tag)

def parity_link_perm(tag: Any, side: int, tick: int, seq: int) -> np.ndarray:
    seed = _h64(b'v7lnk', f'{_tag_str(tag)}|{int(side)}|{int(tick)}|{int(seq)}')
    return np.random.Generator(np.random.PCG64(seed)).permutation(S.LINK_CODES).astype(np.int16)

def parity_pi(tag: Any, side: int) -> np.ndarray:
    seed = _h64(b'v7pi', f'{_tag_str(tag)}|{int(side)}')
    return np.random.Generator(np.random.PCG64(seed)).permutation(S.DECK_SLOTS).astype(np.int64)

def batched_delta(tap: Any, j: Any) -> np.ndarray:
    tap = np.asarray(tap, dtype=np.int64)
    first = ARRIVAL_BLOCK * -(-tap // ARRIVAL_BLOCK) + np.asarray(j, dtype=np.int64)
    return first - tap

def arrival_j(cdf_rows: np.ndarray, u: Any) -> np.ndarray:
    c = np.asarray(cdf_rows, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    k = (c <= u[..., None]).sum(-1) if c.ndim == 2 else (c[None, :] <= np.atleast_1d(u)[:, None]).sum(-1)
    j = 1 + np.minimum(k, ARRIVAL_J_MAX - 1)
    return j if c.ndim == 2 or np.ndim(u) else j[0]

def arrival_j_cdf_from_doc(doc: Dict[str, Any]) -> np.ndarray:
    if doc.get('rule') != 'batched' or int(doc.get('block', 0)) != ARRIVAL_BLOCK:
        raise ValueError("opp_cmd_arrival_v8: rule 'batched' with block 10 expected")
    rows = []
    for name in sorted(doc['j_profiles']):
        cnt = doc['j_profiles'][name]
        v = np.array([float(cnt.get(str(j), 0)) for j in range(1, ARRIVAL_J_MAX + 1)])
        if set(cnt) - {str(j) for j in range(1, ARRIVAL_J_MAX + 1)} or v.sum() <= 0:
            raise ValueError(f'opp_cmd_arrival_v8: bad j profile {name!r}: {cnt}')
        rows.append(np.cumsum(v / v.sum()))
    c = np.array(rows, dtype=np.float64)
    c[:, -1] = 1.0
    return c

def parity_j_profile(tag: Any, owner: int, tables: TokenizerTables) -> int:
    return int(_h64(b'v8jprf', f'{_tag_str(tag)}|{int(owner)}') % len(tables.arrival_j_cdf))

def parity_delta(tag: Any, owner: int, source_index: int, tables: TokenizerTables, tap: Optional[int]=None) -> int:
    if tables.arrival_rule == 'table':
        u = _h64(b'v7darr', f'{_tag_str(tag)}|{int(owner)}|{int(source_index)}') / 2.0 ** 64
        return int(inverse_cdf(tables.arrival_cdf, u))
    if tap is None:
        raise ValueError("batched arrival: parity_delta needs the command's tap")
    u = _h64(b'v8darr', f'{_tag_str(tag)}|{int(owner)}|{int(source_index)}') / 2.0 ** 64
    j = arrival_j(tables.arrival_j_cdf[parity_j_profile(tag, owner, tables)], u)
    return int(batched_delta(int(tap), int(j)))

def draw_parity(tag: Any, side: int, rows: np.ndarray, evt: np.ndarray, tables: TokenizerTables) -> EpisodeDraws:
    perm = np.stack([parity_link_perm(tag, side, int(t), int(q)) for t, q in zip(rows['tick'], rows['seq'])]) if len(rows) else np.zeros((0, S.LINK_CODES), np.int16)
    delta = np.array([parity_delta(tag, int(o), int(i), tables, tap=int(tp)) for o, i, tp in zip(evt['owner'], evt['idx'], evt['tap'])], dtype=np.int64)
    return EpisodeDraws(link_perm=perm, pi=parity_pi(tag, side), pop_null=False, delta=delta)

def draw_train(rng: np.random.Generator, n_rows: int, evt: np.ndarray, tables: TokenizerTables, pop_null_p: float=0.15) -> EpisodeDraws:
    perm = np.argsort(rng.random((n_rows, S.LINK_CODES)), axis=1).astype(np.int16)
    if tables.arrival_rule == 'table':
        delta = inverse_cdf(tables.arrival_cdf, rng.random(len(evt))).astype(np.int64)
    else:
        prof = rng.integers(0, len(tables.arrival_j_cdf), size=2)
        u = rng.random(len(evt))
        owner = np.clip(np.asarray(evt['owner'], dtype=np.int64), 0, 1)
        j = arrival_j(tables.arrival_j_cdf[prof[owner]], u)
        delta = batched_delta(evt['tap'], j).astype(np.int64)
    return EpisodeDraws(link_perm=perm, pi=rng.permutation(S.DECK_SLOTS).astype(np.int64), pop_null=bool(rng.random() < pop_null_p), delta=delta)
try:
    from numpy._core.umath import clip as _uclip
except ImportError:
    from numpy.core.umath import clip as _uclip
_SPEC_MEMO: Dict[int, Tuple[Any, Dict[Any, Any]]] = {}

def _memo(spec: S.GroupSpec) -> Dict[Any, Any]:
    ent = _SPEC_MEMO.get(id(spec))
    if ent is None or ent[0] is not spec:
        ent = (spec, {})
        _SPEC_MEMO[id(spec)] = ent
    return ent[1]

def _col_index(spec: S.GroupSpec, name: str) -> Any:
    m = _memo(spec)
    r = m.get(name)
    if r is None:
        cols = spec.columns(name)
        if not cols:
            raise KeyError(f'{spec.name} has no feature {name}')
        r = cols[0] if len(cols) == 1 else slice(cols[0], cols[-1] + 1)
        m[name] = r
    return r

def _cat_index(spec: S.GroupSpec, name: str) -> int:
    m = _memo(spec)
    key = ('cat', name)
    r = m.get(key)
    if r is None:
        r = [c for c, _ in spec.cats].index(name)
        m[key] = r
    return r

def _empty(t: int, spec: S.GroupSpec, g: int) -> Dict[str, np.ndarray]:
    return {'feat': np.zeros((t, g, spec.n_features), np.float32), 'cat': np.zeros((t, g, len(spec.cats)), np.int64), 'lnk': np.full((t, g, len(spec.roles)), S.LINK_NONE, np.int64), 'valid': np.zeros((t, g), bool)}

def _set(spec: S.GroupSpec, arr: Dict[str, np.ndarray], idx: Tuple, name: str, value: Any) -> None:
    arr['feat'][idx + (_col_index(spec, name),)] = np.asarray(value, dtype=np.float32)

def _setcat(spec: S.GroupSpec, arr: Dict[str, np.ndarray], idx: Tuple, name: str, value: Any) -> None:
    arr['cat'][idx + (_cat_index(spec, name),)] = value

def _onehot(index: np.ndarray, n: int) -> np.ndarray:
    index = np.asarray(index, dtype=np.int64)
    return (_uclip(index, 0, n - 1)[..., None] == np.arange(n)).astype(np.float32)

def _bits(v: np.ndarray, bit: int) -> np.ndarray:
    return (np.asarray(v).astype(np.int64) & bit != 0).astype(np.float32)

def _rank_select(vis: np.ndarray, cap: int, last: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    cs = vis.cumsum(axis=1)
    total = cs[:, -1:] if vis.shape[1] else np.zeros((vis.shape[0], 1), np.int64)
    if last:
        sel = vis & (cs > total - cap)
        start = np.maximum(total - cap, 0)
    else:
        sel = vis & (cs <= cap)
        start = np.zeros_like(total)
    r, c = sel.nonzero()
    slot = cs[r, c] - start[r, 0] - 1
    return (r, c, slot)

def _coord_cols(spec: S.GroupSpec, prefix: str) -> List[int]:
    m = _memo(spec)
    key = ('coord', prefix)
    r = m.get(key)
    if r is None:
        r = tuple(spec.columns(prefix + 'x') + spec.columns(prefix + 'y'))
        m[key] = r
    return list(r)

def _coord_slice(spec: S.GroupSpec, prefix: str) -> slice:
    m = _memo(spec)
    key = ('coord_slice', prefix)
    r = m.get(key)
    if r is None:
        cols = _coord_cols(spec, prefix)
        r = slice(cols[0], cols[-1] + 1)
        m[key] = r
    return r
_COORD_LO = -16384
_COORD_BITS = 16
_COORD_TAB: Dict[str, Any] = {}
_UNSET = object()

def _coord_tables() -> Optional[Tuple[np.ndarray, np.ndarray]]:
    tab = _COORD_TAB.get('xy', _UNSET)
    if tab is not _UNSET:
        return tab
    n = 1 << _COORD_BITS
    vs = np.arange(_COORD_LO, _COORD_LO + n, dtype=np.float64)
    tx = S.coord_basis(vs / S.ARENA_W, S.COORD_KX)
    ty = S.coord_basis(vs / S.ARENA_H, S.COORD_KY)
    probe = np.unique(np.concatenate([np.arange(-64, 64), np.arange(0, 18001, 97), np.arange(0, 32001, 89), np.random.default_rng(7).integers(_COORD_LO, _COORD_LO + n, 512), [_COORD_LO, _COORD_LO + n - 1, 9000, 16000, 18000, 32000]]))
    ok = True
    for v in probe.tolist():
        ref = S.coord_xy(np.array([float(v)]), np.array([float(v)]))[0]
        ok &= bool(np.array_equal(ref[:S.COORD_X_DIM].view(np.uint32), tx[v - _COORD_LO].view(np.uint32)))
        ok &= bool(np.array_equal(ref[S.COORD_X_DIM:].view(np.uint32), ty[v - _COORD_LO].view(np.uint32)))
    for t_ in (tx, ty):
        t_.setflags(write=False)
    tab = (tx, ty) if ok else None
    _COORD_TAB['xy'] = tab
    return tab

def _coord_index(v: np.ndarray) -> Optional[np.ndarray]:
    if v.dtype.kind in 'iu':
        k = v.astype(np.int64) - _COORD_LO
    else:
        if v.dtype != np.float64:
            return None
        k = v.astype(np.int64)
        if not (k.astype(np.float64).view(np.int64) == v.view(np.int64)).all():
            return None
        k -= _COORD_LO
    if (k >> _COORD_BITS).any():
        return None
    return k

def coord_xy(x: Any, y: Any) -> np.ndarray:
    x = np.asarray(x)
    y = np.asarray(y)
    tab = _coord_tables()
    if tab is not None and x.shape == y.shape:
        kx = _coord_index(x)
        ky = _coord_index(y) if kx is not None else None
        if ky is not None:
            out = np.empty(x.shape + (S.COORD_DIM,), np.float32)
            out[..., :S.COORD_X_DIM] = tab[0][kx]
            out[..., S.COORD_X_DIM:] = tab[1][ky]
            return out
    return S.coord_xy(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))

def _coords_into(spec: S.GroupSpec, arr: Dict[str, np.ndarray], idx: Tuple, prefix: str, x: np.ndarray, y: np.ndarray) -> None:
    arr['feat'][idx + (_coord_slice(spec, prefix),)] = coord_xy(x, y)
_STATIC: Dict[Any, Tuple[Tuple[Any, ...], Any]] = {}
_STATIC_MAX = 256

def _static(key: Any, keep: Tuple[Any, ...], build: Any) -> Any:
    ent = _STATIC.get(key)
    if ent is None or len(ent[0]) != len(keep) or any((a is not b for a, b in zip(ent[0], keep))):
        val = build()
        for v in val:
            v.setflags(write=False)
        if len(_STATIC) >= _STATIC_MAX:
            _STATIC.clear()
        ent = (tuple(keep), val)
        _STATIC[key] = ent
    return ent[1]

class _Rows:
    __slots__ = ('spec', 'feat', 'cat')

    def __init__(self, spec: S.GroupSpec, n: int, src: Optional[Tuple[np.ndarray, np.ndarray]]=None, rows: Optional[np.ndarray]=None):
        self.spec = spec
        if src is None:
            self.feat = np.zeros((n, spec.n_features), np.float32)
            self.cat = np.zeros((n, len(spec.cats)), np.int64)
        else:
            self.feat, self.cat = (src[0][rows], src[1][rows])

    def frozen(self) -> Tuple[np.ndarray, np.ndarray]:
        self.feat.setflags(write=False)
        self.cat.setflags(write=False)
        return (self.feat, self.cat)

    def set(self, name: str, value: Any) -> None:
        self.feat[:, _col_index(self.spec, name)] = np.asarray(value, dtype=np.float32)

    def setcat(self, name: str, value: Any) -> None:
        self.cat[:, _cat_index(self.spec, name)] = value

    def coords(self, prefix: str, x: np.ndarray, y: np.ndarray) -> None:
        self.feat[:, _coord_slice(self.spec, prefix)] = coord_xy(x, y)

    def into(self, g: Dict[str, np.ndarray], idx: Tuple) -> None:
        g['feat'][idx] = self.feat
        g['cat'][idx] = self.cat

def tokens_from_rows(game: np.void, rows: np.ndarray, ent: np.ndarray, obj: np.ndarray, evt: np.ndarray, draws: EpisodeDraws, tables: TokenizerTables, profile: str='engine', memo: Optional[Dict[str, Any]]=None) -> Dict[str, Any]:
    if profile not in ('engine', 'visual'):
        raise ValueError(f'unknown profile {profile!r}')
    visual = profile == 'visual'
    T = int(len(rows))
    if T == 0:
        raise ValueError('empty episode')
    side = int(rows['side'][0])
    if not (rows['side'] == side).all():
        raise ValueError('episode rows span both sides')
    opp = 1 - side
    t = rows['tick'].astype(np.int64)
    if (t[1:] < t[:-1]).any():
        raise ValueError('rows are not sorted by tick')
    if draws.link_perm.shape != (T, S.LINK_CODES):
        raise ValueError(f'link_perm shape {draws.link_perm.shape} != {(T, S.LINK_CODES)}')
    if len(draws.delta) != len(evt):
        raise ValueError('delta must have one entry per EVT record')
    tq = S.quantise_tick(t)
    pi = np.asarray(draws.pi, dtype=np.int64)
    deck_card = game['deck_card'][side].astype(np.int64)
    deck_level = game['deck_level'][side].astype(np.float32)
    deck_cost = game['deck_cost'][side].astype(np.float32)
    deck_card_c = np.where(deck_card > 0, deck_card, 0)
    cb, cf = (tables.card_base, tables.card_form)

    def card_cats(card: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        card = _uclip(np.asarray(card, dtype=np.int64), 0, len(cb) - 1)
        has = card > 0
        return (card, np.where(has, cb[card], 0), np.where(has, cf[card] + 1, 0))
    G: Dict[str, Dict[str, np.ndarray]] = {}
    E = int(len(evt))

    def event_static() -> Dict[str, Any]:
        ev: Dict[str, Any] = {}
        ev_owner = evt['owner'].astype(np.int64)
        own = ev_owner == side
        tap = evt['tap'].astype(np.int64)
        D = evt['D'].astype(np.int64)
        kind = evt['kind'].astype(np.int64)
        status = evt['status'].astype(np.int64)
        ev_cost = np.maximum(evt['cost'].astype(np.float32), 0.0)
        ev_x, ev_y = S.to_view(evt['raw_x'].astype(np.float64), evt['raw_y'].astype(np.float64), side)
        ev_card_vis = evt['card_vis'].astype(np.int64)
        ev_el = evt['el_vis'].astype(np.int64)
        ffd_own = S.form_mismatch_from(game, side)
        ffd_opp = S.form_mismatch_from(game, 1 - side)
        ev_masked = np.zeros(E, bool)
        if ffd_own is not None:
            ev_masked |= own & (tap >= ffd_own)
        if ffd_opp is not None:
            ev_masked |= ~own & (evt['pd_src'].astype(np.int64) == 2) & (tap >= ffd_opp)
        if ev_masked.any():
            tok_el = np.where(ev_masked, 0, ev_el)
            cvc = _uclip(ev_card_vis, 0, len(cb) - 1)
            tok_cv = np.where(ev_masked & (ev_card_vis > 0), cb[cvc], ev_card_vis)
        else:
            tok_el, tok_cv = (ev_el, ev_card_vis)
        ev_deck = evt['deck'].astype(np.int64)
        is_play = kind == 1
        ev.update(ev_owner=ev_owner, own=own, tap=tap, D=D, kind=kind, status=status, is_play=is_play, delta=np.asarray(draws.delta, dtype=np.int64), ev_cost=ev_cost, ev_x=ev_x, ev_y=ev_y, tok_el=tok_el, tok_cv=tok_cv, ev_deck=ev_deck, ev_idx=evt['idx'].astype(np.int64), ffd_own=ffd_own)
        caster_obj = np.maximum(evt['caster_obj'].astype(np.int64), 0)
        is_ab = (kind == 2).astype(np.float32)
        op_ab = kind == 2
        xy = coord_xy(ev_x, ev_y)
        cost10 = ev_cost / 10.0
        evo, hero = (_bits(tok_el, 1), _bits(tok_el, 2))
        c_card, c_base, c_form = card_cats(tok_cv)
        d = _Rows(S.EVENT_RECENT, E)
        d.set('is_self', own.astype(np.float32))
        d.set('is_ability', is_ab)
        d.feat[:, _coord_slice(S.EVENT_RECENT, 'c')] = coord_xy(S.tile_centre(ev_x), S.tile_centre(ev_y)) if visual else xy
        d.set('evolved', evo)
        d.set('hero', hero)
        d.set('status_accepted', (own & (status == 0)).astype(np.float32))
        d.set('status_rejected', (own & (status == 1)).astype(np.float32))
        d.set('cost', cost10)
        d.setcat('card', c_card)
        d.setcat('base', c_base)
        d.setcat('form', c_form)
        d.setcat('caster_obj', caster_obj)
        ev['recent'] = d.frozen()
        d = _Rows(S.PENDING, E)
        d.set('is_ability', is_ab)
        d.feat[:, _coord_slice(S.PENDING, 'c')] = xy
        d.set('cost', cost10)
        d.set('evolved', evo)
        card, base, form = card_cats(np.maximum(evt['card'].astype(np.int64), 0))
        d.setcat('card', card)
        d.setcat('base', base)
        d.setcat('form', form)
        d.setcat('caster_obj', caster_obj)
        d.setcat('dslot', np.where(ev_deck >= 0, pi[_uclip(ev_deck, 0, 7)] + 1, 0))
        ev['pending'] = d.frozen()
        d = _Rows(S.OPP_PENDING, E)
        d.set('is_ability', is_ab)
        d.feat[:, _coord_slice(S.OPP_PENDING, 'c')] = xy
        d.set('cost', cost10)
        d.set('evolved', evo)
        d.set('hero', hero)
        d.setcat('card', np.where(op_ab, 0, c_card))
        d.setcat('base', np.where(op_ab, 0, c_base))
        d.setcat('form', np.where(op_ab, 0, c_form))
        d.setcat('caster_obj', caster_obj)
        ev['opp_pending'] = d.frozen()
        pidx = (~own & is_play & (status == 0)).nonzero()[0]
        order = D[pidx].argsort(kind='stable')
        pidx = pidx[order]
        cvis = _uclip(tok_cv[pidx], 0, len(cb) - 1)
        pbase = cb[cvis]
        uniq: List[int] = []
        first_pos: List[int] = []
        for k, b in enumerate(pbase.tolist()):
            if b not in uniq and len(uniq) < S.DECK_SLOTS:
                uniq.append(b)
                first_pos.append(k)
        ub = np.array(uniq, np.int64)
        pb = pbase.astype(np.int64)
        ev.update(pidx=pidx, Dp=D[pidx], cvis=cvis, uniq=uniq, first_pos=np.array(first_pos, np.int64), ub=ub, pb=pb, hit=pb[:, None] == ub[None, :], cf_pos=cf[cvis] > 0, el_odd=tok_el[pidx] & 1 != 0)
        return ev
    src = (evt, draws.delta, draws.pi, game, tables, side, profile)
    if memo is not None and memo.get('src') is not None and all((a is b for a, b in zip(memo['src'][:5], src[:5]))) and (memo['src'][5:] == src[5:]):
        ev = memo['ev']
    else:
        ev = event_static()
        if memo is not None:
            memo.clear()
            memo['src'], memo['ev'] = (src, ev)
    ev_owner, own, tap, D, kind, status, is_play = (ev[k] for k in ('ev_owner', 'own', 'tap', 'D', 'kind', 'status', 'is_play'))
    delta, ev_cost, ev_x, ev_y, tok_el, tok_cv, ev_deck, ev_idx, ffd_own = (ev[k] for k in ('delta', 'ev_cost', 'ev_x', 'ev_y', 'tok_el', 'tok_cv', 'ev_deck', 'ev_idx', 'ffd_own'))
    tt = t[:, None]
    landed = D[None, :] < tt
    st = np.where(landed, status[None, :], -9)
    acc_landed = st == 0
    own_pend = own[None, :] & (tap[None, :] < tt) & (tt <= D[None, :])
    recent_vis = landed & (own[None, :] & ((st == 0) | (st == 1)) | ~own[None, :] & (st == 0))
    opp_pend = ~own[None, :] & (tap[None, :] + delta[None, :] <= tt) & (tt < D[None, :])
    if visual:
        opp_pend = np.zeros_like(opp_pend)
    own_play_acc = own[None, :] & is_play[None, :] & acc_landed
    opp_play_acc = ~own[None, :] & is_play[None, :] & acc_landed
    g = _empty(T, S.GLOBAL, 1)
    G['GLOBAL'] = g
    spec = S.GLOBAL
    ix = (slice(None), 0)
    import os
    clock_input = tq
    if os.environ.get('SF_LIVE_BATTLE_CLOCK') == '1':
        phase_end = np.where(tq < 3600, 3600, 6000)
        clock_input = np.minimum(tq, phase_end - 200)
    _set(spec, g, ix, 'tq', clock_input / 6000.0)
    _set(spec, g, ix, 'tq_left', np.maximum(0, 6000 - clock_input) / 6000.0)
    _set(spec, g, ix, 'mult', _onehot(rows['multiplier'].astype(np.int64) - 1, 3))
    _set(spec, g, ix, 'overtime', (tq >= 3600).astype(np.float32))
    e_self = rows['elixir'].astype(np.float64) / S.ELIXIR_MAX
    pend_cost = (own_pend * ev_cost[None, :]).sum(axis=1) / 10.0
    _set(spec, g, ix, 'e_self', e_self)
    _set(spec, g, ix, 'e_self_after_pending', e_self - pend_cost)
    _set(spec, g, ix, 'e_opp', 0.0 if visual else rows['opp_elixir'].astype(np.float64) / S.ELIXIR_MAX)
    _set(spec, g, ix, 'crowns_self', rows['crowns'][:, 0] / 3.0)
    _set(spec, g, ix, 'crowns_opp', rows['crowns'][:, 1] / 3.0)
    n_self_plays = own_play_acc.sum(axis=1)
    n_opp_plays = opp_play_acc.sum(axis=1)
    _set(spec, g, ix, 'play_count_self', S.t_log(n_self_plays, 12))
    _set(spec, g, ix, 'play_count_opp', S.t_log(n_opp_plays, 12))
    hflags = S.hand_flags_at_landing(t, rows['crowns'], rows['hand_flags'])
    _set(spec, g, ix, 'hand_known', _bits(hflags, S.HF_KNOWN).sum(axis=1) / 4.0)
    _set(spec, g, ix, 'opp_cycle_known', (n_opp_plays >= 4).astype(np.float32))
    pop = 0 if draws.pop_null else int(game['population'])
    _setcat(spec, g, ix, 'pop', pop)
    g['valid'][:] = True
    spec = S.TOWER
    g = _empty(T, spec, S.N_TOWERS)
    G['TOWER'] = g
    perm = np.asarray(S.SELF_SLOT[side])
    t_obj = game['tower_obj'][perm].astype(np.int64)
    t_uid = game['tower_uid'][perm].astype(np.int64)
    t_max = game['tower_max_hp'][perm].astype(np.float64)
    allk = (slice(None), slice(None))

    def tower_static() -> Tuple[np.ndarray, np.ndarray]:
        g1 = _empty(1, spec, S.N_TOWERS)
        _set(spec, g1, allk, 'is_self', np.broadcast_to(np.array(S.TOWER_SLOT_IS_SELF, np.float32), (1, 6)))
        tx = np.array([p[0] for p in S.TOWER_SLOT_XY], np.float64)
        ty = np.array([p[1] for p in S.TOWER_SLOT_XY], np.float64)
        _coords_into(spec, g1, allk, 'c', np.broadcast_to(tx, (1, 6)), np.broadcast_to(ty, (1, 6)))
        _set(spec, g1, allk, 'max_hp_log', np.broadcast_to(np.log1p(np.maximum(t_max, 0)) / math.log1p(20000.0), (1, 6)))
        _setcat(spec, g1, allk, 'tslot', np.broadcast_to(np.arange(1, 7), (1, 6)))
        _setcat(spec, g1, allk, 'obj', np.broadcast_to(np.clip(t_obj, 0, None), (1, 6)))
        return (g1['feat'], g1['cat'])
    tw_feat, tw_cat = _static(('TOWER', t_obj.tobytes(), t_max.tobytes()), (), tower_static)
    g['feat'][:] = tw_feat
    g['cat'][:] = tw_cat
    thp = rows['tower_hp'].astype(np.float64)
    _set(spec, g, allk, 'hp_frac', np.where(t_max > 0, thp / np.maximum(t_max, 1), 0.0))
    tfl = rows['tower_flags'].astype(np.int64)
    _set(spec, g, allk, 'present', _bits(tfl, S.TF_PRESENT))
    _set(spec, g, allk, 'destroyed', _bits(tfl, S.TF_DESTROYED))
    _set(spec, g, allk, 'activated', _bits(tfl, S.TF_ACTIVATED))
    g['valid'][:] = True
    spec = S.HAND
    g = _empty(T, spec, S.HAND_SLOTS)
    G['HAND'] = g
    hd = rows['hand_deck'].astype(np.int64)
    hv = hd >= 0
    hdc = _uclip(hd, 0, 7)
    hcard = np.where(hv, deck_card_c[hdc], 0)
    card, base, form = card_cats(hcard)
    rules = S.input_rules(tables.input_rules)
    if rules['slot_rule'] == 'tap':
        tap_ok = S.tap_affordable(t, rows['elixir'], rows['hand_cost'], (own_pend * ev_cost[None, :]).sum(axis=1), tables.card_min_cost3[base] & hv, int(rules['tap_slack_ticks']))
        tap_ok &= (t >= int(rules['deploy_open_tick']))[:, None]
        hflags = np.where(tap_ok, hflags, hflags & ~S.HF_LEGAL)
    pend_decks = np.zeros((T, S.DECK_SLOTS), bool)
    pr, pc = (own_pend & is_play[None, :] & (ev_deck[None, :] >= 0)).nonzero()
    pend_decks[pr, _uclip(ev_deck[pc], 0, 7)] = True
    hvf = hv.astype(np.float32)
    _set(spec, g, allk, 'cost', np.maximum(rows['hand_cost'].astype(np.float32), 0) / 10.0 * hvf)
    _set(spec, g, allk, 'level', deck_level[hdc] / 16.0 * hvf)
    _set(spec, g, allk, 'is_spell', tables.card_is_spell[base] * hvf)
    _set(spec, g, allk, 'affordable', _bits(hflags, S.HF_AFFORDABLE) * hvf)
    _set(spec, g, allk, 'legal', _bits(hflags, S.HF_LEGAL) * hvf)
    _set(spec, g, allk, 'known', _bits(hflags, S.HF_KNOWN))
    _set(spec, g, allk, 'evolved_if_played', _bits(hflags, S.HF_EVOLVED) * hvf)
    _set(spec, g, allk, 'hero', _bits(hflags, S.HF_HERO) * hvf)
    _set(spec, g, allk, 'evo_counter', rows['hand_evo'].astype(np.float32) / 3.0 * hvf)
    _set(spec, g, allk, 'pending_slot', pend_decks[np.arange(T)[:, None], hdc] * hvf)
    _set(spec, g, allk, 'valid', hvf)
    _setcat(spec, g, allk, 'handslot', np.arange(1, 5))
    _setcat(spec, g, allk, 'dslot', np.where(hv, pi[hdc] + 1, 0))
    _setcat(spec, g, allk, 'card', card)
    _setcat(spec, g, allk, 'base', base)
    _setcat(spec, g, allk, 'form', form)
    g['valid'][:] = True
    slot_legal = hv & (hflags & S.HF_LEGAL != 0)
    if ffd_own is not None:
        hrow = (t > ffd_own).nonzero()[0]
        if len(hrow):
            hidx = (hrow[:, None], np.arange(4)[None, :])
            for name in S.FORM_MISMATCH_COLUMNS['HAND']:
                _set(spec, g, hidx, name, 0.0)
    spec = S.NEXT
    g = _empty(T, spec, 1)
    G['NEXT'] = g
    nd = rows['next_deck'].astype(np.int64)
    nv = nd >= 0
    ndc = _uclip(nd, 0, 7)
    card, base, form = card_cats(np.where(nv, deck_card_c[ndc], 0))
    nvf = nv.astype(np.float32)
    _set(spec, g, ix, 'cost', deck_cost[ndc] / 10.0 * nvf)
    _set(spec, g, ix, 'level', deck_level[ndc] / 16.0 * nvf)
    _set(spec, g, ix, 'is_spell', tables.card_is_spell[base] * nvf)
    _set(spec, g, ix, 'valid', nvf)
    _setcat(spec, g, ix, 'dslot', np.where(nv, pi[ndc] + 1, 0))
    _setcat(spec, g, ix, 'card', card)
    _setcat(spec, g, ix, 'base', base)
    _setcat(spec, g, ix, 'form', form)
    g['valid'][:, 0] = nv
    spec = S.DECK_SELF
    g = _empty(T, spec, S.DECK_SLOTS)
    G['DECK_SELF'] = g
    j = np.arange(S.DECK_SLOTS)

    def deck_static() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        g1 = _empty(1, spec, S.DECK_SLOTS)
        card1, base1, form1 = card_cats(np.broadcast_to(deck_card_c, (1, 8)))
        _set(spec, g1, allk, 'cost', np.broadcast_to(deck_cost / 10.0, (1, 8)))
        _set(spec, g1, allk, 'level', np.broadcast_to(deck_level / 16.0, (1, 8)))
        _set(spec, g1, allk, 'is_spell', tables.card_is_spell[base1])
        _setcat(spec, g1, allk, 'dslot', np.broadcast_to(pi + 1, (1, 8)))
        _setcat(spec, g1, allk, 'card', card1)
        _setcat(spec, g1, allk, 'base', base1)
        _setcat(spec, g1, allk, 'form', form1)
        return (g1['feat'], g1['cat'], np.broadcast_to(deck_card > 0, (1, 8)).copy())
    ds_feat, ds_cat, ds_valid = _static(('DECK_SELF', id(tables), deck_card.tobytes(), deck_level.tobytes(), deck_cost.tobytes(), pi.tobytes()), (tables,), deck_static)
    g['feat'][:] = ds_feat
    g['cat'][:] = ds_cat
    hit = hd[:, :, None] == j[None, None, :]
    last_i = np.where(hit, np.arange(S.HAND_SLOTS)[None, :, None], -1).max(axis=1)
    in_hand = np.where(last_i >= 0, last_i, 4)
    queue = rows['queue'].astype(np.int64)
    qpos = np.where(queue[:, :4, None] == j[None, None, :], np.arange(4)[None, :, None], 4).min(axis=1)
    plays_j = (own_play_acc.astype(np.int64) @ (ev_deck[:, None] == j[None, :]).astype(np.int64)).astype(np.float64)
    _set(spec, g, allk, 'in_hand', _onehot(in_hand, 5))
    _set(spec, g, allk, 'queue_pos', _onehot(qpos, 5))
    _set(spec, g, allk, 'is_next', (nd[:, None] == j[None, :]).astype(np.float32))
    _set(spec, g, allk, 'plays', S.t_log(plays_j, 12))
    g['valid'][:] = ds_valid
    spec = S.DECK_OPP
    g = _empty(T, spec, S.DECK_SLOTS)
    G['DECK_OPP'] = g
    pidx, Dp, cvis, uniq, fpos, ub, pb, hit = (ev[k] for k in ('pidx', 'Dp', 'cvis', 'uniq', 'first_pos', 'ub', 'pb', 'hit'))
    P = len(pidx)
    n_t = Dp.searchsorted(t, side='left') if P else np.zeros(T, np.int64)
    M = len(uniq)
    dkey = ('deck_opp', n_t.tobytes())
    dmemo = memo.get(dkey) if memo is not None else None
    if M and dmemo is not None:
        g['feat'][:], g['cat'][:], g['valid'][:] = (dmemo[0], dmemo[1], dmemo[2])
        rl, vf = (dmemo[3], dmemo[4])
        sl = (slice(None), slice(0, M))
        _set(spec, g, sl, 'since_last', np.where(rl >= 0, S.t_lin(t[:, None] - rl, 2400), 0.0) * vf)
    elif M:
        sh = (np.arange(P)[None, :] < n_t[:, None])[:, :, None] & hit[None, :, :]
        rc = sh.sum(axis=1).astype(np.float64)
        rl = np.where(sh, Dp[None, :, None], -1).max(axis=1)
        kk = np.where(sh & ev['cf_pos'][None, :, None], np.arange(P)[None, :, None], -1).max(axis=1)
        ri = np.where(kk >= 0, cvis[np.maximum(kk, 0)], ub[None, :])
        re = (sh & ev['el_odd'][None, :, None]).any(axis=1).astype(np.float32)
        rq = np.where((n_t >= 4)[:, None], pb[_uclip(n_t[:, None] - 4 + np.arange(4)[None, :], 0, P - 1)], -1)
        valid = fpos[None, :] < n_t[:, None]
        qp = np.where(rq[:, :, None] == ub[None, None, :], np.arange(4)[None, :, None], 4).min(axis=1)
        known = (n_t >= 4)[:, None]
        dih = np.where(~known, 0, np.where(qp < 4, 1, 2))
        sl = (slice(None), slice(0, M))
        vf = valid.astype(np.float32)
        _set(spec, g, sl, 'revealed', vf)
        _set(spec, g, sl, 'plays', S.t_log(rc, 12) * vf)
        _set(spec, g, sl, 'since_last', np.where(rl >= 0, S.t_lin(t[:, None] - rl, 2400), 0.0) * vf)
        _set(spec, g, sl, 'evolved_seen', re * vf)
        _set(spec, g, sl, 'derived_in_hand', _onehot(dih, 3) * vf[..., None])
        _set(spec, g, sl, 'derived_queue_pos', _onehot(np.where(known, qp, 4), 5) * vf[..., None])
        _set(spec, g, sl, 'derived_is_next', ((rq[:, 0][:, None] == ub[None, :]) & known) * vf)
        card, base, form = card_cats(np.where(valid, ri, 0))
        _setcat(spec, g, sl, 'card', card)
        _setcat(spec, g, sl, 'base', base)
        _setcat(spec, g, sl, 'form', form)
        g['valid'][:, :M] = valid
        if memo is not None:
            memo[dkey] = (g['feat'].copy(), g['cat'].copy(), g['valid'].copy(), rl, vf)
    n_ent = rows['n_ent'].astype(np.int64)
    n_obj = rows['n_obj'].astype(np.int64)
    if (n_ent > S.ENT_CAP).any() or (n_obj > S.OBJ_CAP).any():
        raise ValueError('ENT/OBJ count above cap')
    e_off = np.concatenate([[0], n_ent.cumsum()])
    o_off = np.concatenate([[0], n_obj.cumsum()])
    if e_off[-1] != len(ent) or o_off[-1] != len(obj):
        raise ValueError(f'ragged slices do not match n_ent/n_obj ({e_off[-1]} vs {len(ent)}, {o_off[-1]} vs {len(obj)})')
    Ge, Go = (int(n_ent.max(initial=0)), int(n_obj.max(initial=0)))
    e_row = np.arange(T).repeat(n_ent)
    e_pos = np.arange(len(ent)) - e_off[e_row]
    o_row = np.arange(T).repeat(n_obj)
    o_pos = np.arange(len(obj)) - o_off[o_row]
    r_ev, c_ev, s_ev = _rank_select(recent_vis, S.EVENT_CAP, last=True)
    r_pe, c_pe, s_pe = _rank_select(own_pend, S.PENDING_CAP, last=False)
    r_op, c_op, s_op = _rank_select(opp_pend, S.OPP_PENDING_CAP, last=False)
    n_evtok = np.bincount(r_ev, minlength=T)
    n_petok = np.bincount(r_pe, minlength=T)
    n_optok = np.bincount(r_op, minlength=T)
    base_ent = np.full(T, S.N_TOWERS, np.int64)
    base_obj = base_ent + n_ent
    base_evt = base_obj + n_obj
    base_pe = base_evt + n_evtok
    base_op = base_pe + n_petok
    n_self = base_op + n_optok
    if (n_self > S.LINK_CODES).any():
        raise AssertionError('n_self > 512 link codes')
    lp = draws.link_perm.astype(np.int64)
    code_tower = lp[:, :S.N_TOWERS]
    code_ent = lp[e_row, base_ent[e_row] + e_pos]
    code_obj = lp[o_row, base_obj[o_row] + o_pos]
    code_ev = lp[r_ev, base_evt[r_ev] + s_ev]
    code_pe = lp[r_pe, base_pe[r_pe] + s_pe]
    code_op = lp[r_op, base_op[r_op] + s_op]
    UOFF = np.int64(2 ** 31)
    USH = np.int64(2 ** 33)
    uid_keys = np.concatenate([np.arange(T).repeat(6) * USH + (t_uid[None, :].repeat(T, axis=0).reshape(-1) + UOFF), e_row * USH + (ent['uid'].astype(np.int64) + UOFF), o_row * USH + (obj['uid'].astype(np.int64) + UOFF)])
    uid_codes = np.concatenate([code_tower.reshape(-1), code_ent, code_obj])
    tower_uid_ok = (t_uid >= 0)[None, :].repeat(T, axis=0).reshape(-1)
    keep = np.concatenate([tower_uid_ok, np.ones(len(ent) + len(obj), bool)])
    uid_keys, uid_codes = (uid_keys[keep], uid_codes[keep])
    so = uid_keys.argsort(kind='stable')
    uid_keys, uid_codes = (uid_keys[so], uid_codes[so])
    if len(uid_keys) > 1 and (uid_keys[1:] == uid_keys[:-1]).any():
        raise ValueError('duplicate uid among the self-linked tokens of a row')
    ESH = np.int64(2 ** 17)

    def ev_key(r: np.ndarray, owner: np.ndarray, idx: np.ndarray) -> np.ndarray:
        return r * ESH + owner * np.int64(2 ** 16) + (idx + 32768)
    evk = np.concatenate([ev_key(r_ev, ev_owner[c_ev], ev_idx[c_ev]), ev_key(r_pe, ev_owner[c_pe], ev_idx[c_pe]), ev_key(r_op, ev_owner[c_op], ev_idx[c_op])])
    evc = np.concatenate([code_ev, code_pe, code_op])
    so = evk.argsort(kind='stable')
    evk, evc = (evk[so], evc[so])

    def lookup(keys: np.ndarray, codes: np.ndarray, q: np.ndarray, ok: np.ndarray) -> np.ndarray:
        if q.size == 0:
            return np.full(q.shape, S.LINK_NONE, np.int64)
        if len(keys) == 0:
            return np.where(ok, S.LINK_ABSENT, S.LINK_NONE).astype(np.int64)
        pos = _uclip(keys.searchsorted(q), 0, len(keys) - 1)
        hit = keys[pos] == q
        return np.where(ok, np.where(hit, codes[pos], S.LINK_ABSENT), S.LINK_NONE).astype(np.int64)

    def uid_ref(r: np.ndarray, uid: np.ndarray) -> np.ndarray:
        uid = uid.astype(np.int64)
        return lookup(uid_keys, uid_codes, r * USH + (uid + UOFF), uid >= 0)

    def ev_ref(r: np.ndarray, owner: np.ndarray, idx: np.ndarray) -> np.ndarray:
        idx = idx.astype(np.int64)
        return lookup(evk, evc, ev_key(r, owner, idx), idx >= 0)
    G['TOWER']['lnk'][:, :, 0] = np.where((t_uid >= 0)[None, :], code_tower, S.LINK_NONE)
    spec = S.EVENT_RECENT
    g = _empty(T, spec, S.EVENT_CAP)
    G['EVENT_RECENT'] = g
    idx = (r_ev, s_ev)
    d = _Rows(spec, len(idx[0]), ev['recent'], c_ev)
    age = t[r_ev] - D[c_ev]
    d.set('age_lin', S.t_lin(age, 1200))
    d.set('age_log', S.t_log(age, 1200))
    d.into(g, idx)
    g['lnk'][r_ev, s_ev, 0] = code_ev
    g['lnk'][r_ev, s_ev, 1] = uid_ref(r_ev, evt['caster_uid'][c_ev])
    g['valid'][r_ev, s_ev] = True
    spec = S.PENDING
    g = _empty(T, spec, S.PENDING_CAP)
    G['PENDING'] = g
    idx = (r_pe, s_pe)
    d = _Rows(spec, len(idx[0]), ev['pending'], c_pe)
    d.set('due_in', S.t_lin(D[c_pe] - t[r_pe], 20))
    d.into(g, idx)
    g['lnk'][r_pe, s_pe, 0] = code_pe
    g['lnk'][r_pe, s_pe, 1] = uid_ref(r_pe, evt['caster_uid'][c_pe])
    g['valid'][r_pe, s_pe] = True
    spec = S.OPP_PENDING
    g = _empty(T, spec, S.OPP_PENDING_CAP)
    G['OPP_PENDING'] = g
    idx = (r_op, s_op)
    d = _Rows(spec, len(idx[0]), ev['opp_pending'], c_op)
    d.set('due_in', S.t_lin(D[c_op] - t[r_op], 20))
    d.set('since_tap', S.t_lin(t[r_op] - tap[c_op], 20))
    d.into(g, idx)
    g['lnk'][r_op, s_op, 0] = code_op
    g['lnk'][r_op, s_op, 1] = uid_ref(r_op, evt['caster_uid'][c_op])
    g['valid'][r_op, s_op] = True
    spec = S.ENTITY
    g = _empty(T, spec, Ge)
    G['ENTITY'] = g
    idx = (e_row, e_pos)
    d = _Rows(spec, len(idx[0]))
    ex = ent['x2'].astype(np.float64) * 2
    ey = ent['y2'].astype(np.float64) * 2
    if visual:
        ex, ey = (S.tile_centre(ex), S.tile_centre(ey))
    eobj = _uclip(ent['obj'].astype(np.int64), 0, tables.obj_vocab_size - 1)
    eobj_true = eobj
    if visual:
        eobj = tables.obj_visual_alias[eobj]
    mhp = ent['max_hp'].astype(np.float64)
    hp = ent['hp'].astype(np.float64)
    ab = ent['ab'].astype(np.int64)
    e_self = ent['is_self'].astype(np.float32)
    d.set('is_self', e_self)
    d.coords('c', ex, ey)
    d.set('z', S.lin_log(ent['z'], 4000.0))
    d.set('vx', ent['vx'] / 100.0)
    d.set('vy', ent['vy'] / 100.0)
    d.set('vz', S.lin_log(ent['vz'], 1000.0))
    d.set('move_speed', tables.obj_move_speed[eobj] / 1000.0)
    d.set('hp_frac', np.where(mhp > 0, np.minimum(hp / np.maximum(mhp, 1), 2.0), 0.0))
    d.set('max_hp_log', _uclip(np.log1p(np.maximum(mhp, 0)) / math.log1p(20000.0), 0, 2))
    d.set('level', ent['level'] / 16.0)
    d.set('deploy_left', S.t_lin(ent['deploy_left'], 40))
    d.set('head_x', ent['head_x'] / 256.0)
    d.set('head_y', ent['head_y'] / 256.0)
    d.set('ability_capable', _bits(ab, S.AB_BOUND))
    d.set('ability_ready', _bits(ab, S.AB_READY))
    d.set('hp_known', (mhp > 0).astype(np.float32))
    d.set('is_visual_only', tables.obj_visual_only[eobj])
    d.set('born', S.t_log(ent['born_dt'], 2400))
    d.set('shot_target_valid', (ent['shot_target_uid'] >= 0).astype(np.float32))
    d.set('spawn_root', _bits(ab, S.AB_SPAWN_ROOT))
    d.setcat('obj', eobj)
    d.setcat('family', _uclip(tables.obj_family[eobj], 0, S.FAMILY_CAP - 1) + 1)
    d.setcat('state', _uclip(ent['state'].astype(np.int64), 0, S.STATE_CAP - 1) + 1)
    e_owner = np.where(ent['is_self'] > 0, side, opp).astype(np.int64)
    d.into(g, idx)
    g['lnk'][e_row, e_pos, 0] = code_ent
    g['lnk'][e_row, e_pos, 1] = uid_ref(e_row, ent['shot_target_uid'])
    g['lnk'][e_row, e_pos, 2] = ev_ref(e_row, e_owner, ent['spawn_event'])
    g['valid'][e_row, e_pos] = True
    ent_uid = np.full((T, Ge), -1, np.int64)
    ent_uid[e_row, e_pos] = ent['uid']
    ready = np.zeros((T, S.ABILITY_POINTER), bool)
    pm = e_pos < S.ABILITY_POINTER
    ab_ok = (ent['is_self'][pm] > 0) & (ab[pm] & S.AB_READY != 0) & (ab[pm] & S.AB_LEGAL != 0)
    if rules['ability_rule'] == 'tap':
        if not (tables.obj_ability_cost >= 0).any():
            raise ValueError("input_rules ability_rule 'tap' needs the ability cost table (tables.ability_costs: native-v7/ability_costs.json)")
        pend_el = (own_pend * ev_cost[None, :]).sum(axis=1).astype(np.int64)
        ab_ok &= S.ability_tap_ok(rows['elixir'][e_row[pm]], tables.obj_ability_cost[eobj_true[pm]], pend_el[e_row[pm]])
        ab_ok &= t[e_row[pm]] >= int(rules['deploy_open_tick'])
    ready[e_row[pm], e_pos[pm]] = ab_ok
    spec = S.OBJECT
    g = _empty(T, spec, Go)
    G['OBJECT'] = g
    idx = (o_row, o_pos)
    d = _Rows(spec, len(idx[0]))
    ox = obj['x2'].astype(np.float64) * 2
    oy = obj['y2'].astype(np.float64) * 2
    oobj = _uclip(obj['obj'].astype(np.int64), 0, tables.obj_vocab_size - 1)
    if visual:
        oobj = tables.obj_visual_alias[oobj]
    fam = obj['family'].astype(np.int64)
    fam_idx = np.where(fam == 3, 0, np.where(fam == 4, 1, np.where(fam == 5, 2, 3)))
    flags = obj['flags'].astype(np.int64)
    tvalid = (obj['tx2'] != S.INT16_MIN) & (obj['ty2'] != S.INT16_MIN)
    otx = np.where(tvalid, obj['tx2'].astype(np.float64) * 2, 0.0)
    oty = np.where(tvalid, obj['ty2'].astype(np.float64) * 2, 0.0)
    tvf = tvalid.astype(np.float32)
    eta, area, cd = (obj[k].astype(np.int64) for k in ('eta', 'area_left', 'countdown'))
    d.set('is_self', obj['is_self'].astype(np.float32))
    d.set('family', _onehot(fam_idx, 4))
    d.coords('c', ox, oy)
    d.set('z', S.lin_log(obj['z'], 10000.0))
    d.set('vx', obj['vx'] / 100.0)
    d.set('vy', obj['vy'] / 100.0)
    d.set('vz', S.lin_log(obj['vz'], 1000.0))
    d.coords('t', otx, oty)
    d.feat[:, _coord_slice(spec, 't')] *= tvf[:, None]
    d.set('rel_tx', (otx - ox) / S.ARENA_W * tvf)
    d.set('rel_ty', (oty - oy) / S.ARENA_H * tvf)
    d.set('target_valid', _bits(flags, S.OF_TARGET_VALID))
    d.set('target_unchanged', _bits(flags, S.OF_TARGET_UNCHANGED))
    d.set('homing', _bits(flags, S.OF_HOMING))
    for nm, v, sc in (('eta', eta, 200), ('area', area, 400), ('cd', cd, 60)):
        ok = (v >= 0).astype(np.float32)
        d.set(f'{nm}_lin', S.t_lin(v, sc) * ok)
        d.set(f'{nm}_log', S.t_log(v, sc) * ok)
        d.set(f'{nm}_valid', ok)
    d.set('radius', tables.obj_radius[oobj] / 1000.0)
    d.set('radius_known', tables.obj_radius_known[oobj])
    d.set('born', S.t_log(obj['born_dt'], 400))
    d.set('spawn_root', _bits(flags, S.OF_SPAWN_ROOT))
    d.setcat('obj', oobj)
    d.setcat('family', _uclip(fam, 0, S.FAMILY_CAP - 1) + 1)
    o_owner = np.where(obj['is_self'] > 0, side, opp).astype(np.int64)
    d.into(g, idx)
    g['lnk'][o_row, o_pos, 0] = code_obj
    g['lnk'][o_row, o_pos, 1] = uid_ref(o_row, obj['target_uid'])
    g['lnk'][o_row, o_pos, 2] = uid_ref(o_row, obj['source_uid'])
    g['lnk'][o_row, o_pos, 3] = ev_ref(o_row, o_owner, obj['spawn_event'])
    g['valid'][o_row, o_pos] = True
    obj_uid = np.full((T, Go), -1, np.int64)
    obj_uid[o_row, o_pos] = obj['uid']
    if visual:
        for name, gs in S.GROUPS.items():
            arr = G[name]
            keepq = S.VISUAL_TILE_QUANTISED.get(name)
            zc = [i for i, f in enumerate(gs.features) if f in gs.e_features and (not (keepq and (f.startswith(keepq + 'x[') or f.startswith(keepq + 'y['))))]
            if zc:
                arr['feat'][..., zc] = 0.0
            for role in gs.e_roles:
                arr['lnk'][..., gs.roles.index(role)] = S.LINK_NONE
            if gs.engine_only:
                for k in ('feat', 'cat'):
                    arr[k][:] = 0
                arr['lnk'][:] = S.LINK_NONE
                arr['valid'][:] = False
    row = {'tick': t, 'tq': tq, 'pos': S.rope_positions(tq), 'side': np.full(T, side, np.int64), 'seq': rows['seq'].astype(np.int64), 'slot_legal': slot_legal, 'ability_ready': ready, 'ent_uid': ent_uid, 'obj_uid': obj_uid, 'n_self': n_self, 'cell_mask_id': cell_mask_ids(game, rows, evt, tables)}
    return {'groups': G, 'row': row, 'profile': profile}

def cell_mask_ids(game: np.void, rows: np.ndarray, evt: np.ndarray, tables: TokenizerTables) -> np.ndarray:
    T = len(rows)
    side = int(rows['side'][0]) if T else 0
    deck = np.asarray(game['deck_card'][side]).astype(np.int64)
    deck_cls = tables.card_cell_class[np.clip(deck, 0, None)]
    deck_cls = np.where(deck > 0, deck_cls, 0)
    hd = rows['hand_deck'].astype(np.int64)
    cls = np.where(hd >= 0, deck_cls[np.clip(hd, 0, 7)], 0)
    t = rows['tick'].astype(np.int64)
    mir = cls & S.CELL_MIRROR != 0
    if mir.any():
        ev_deck = evt['deck'].astype(np.int64)
        e_ok = (evt['owner'].astype(np.int64) == side) & (evt['kind'].astype(np.int64) == 1) & (ev_deck >= 0)
        e_cls = np.where(e_ok, deck_cls[np.clip(ev_deck, 0, 7)], 0)
        e_ok &= e_cls & S.CELL_MIRROR == 0
        e_tap = evt['tap'].astype(np.int64)
        e_D = evt['D'].astype(np.int64)
        e_rej = evt['status'].astype(np.int64) == 1
        idx = np.nonzero(e_ok)[0]
        order = idx[np.argsort(e_tap[idx], kind='stable')]
        ref = np.full(T, S.CELL_ANY, np.int64)
        for r in np.nonzero(mir.any(axis=1))[0]:
            tr = t[r]
            cand = order[(e_tap[order] < tr) & ~(e_rej[order] & (e_D[order] < tr))]
            if len(cand):
                ref[r] = e_cls[cand[-1]]
        cls = np.where(mir, ref[:, None], cls)
    bits = S.cell_tower_bits(rows['tower_flags'])
    return (cls * S.CELL_TOWER_STATES + bits[:, None]).astype(np.int16)

def labels_from_rows(game: np.void, rows: np.ndarray, toks: Dict[str, Any], fid_exact: float=1.0, fid_inexact: float=0.5) -> Dict[str, np.ndarray]:
    T = len(rows)
    kind = rows['kind'].astype(np.int64)
    ready = toks['row']['ability_ready']
    slot_legal = toks['row']['slot_legal']
    any_ready = ready.any(axis=1)
    policy_ok = ~((kind == S.FAMILY_ABILITY) & ~any_ready)
    lab_slot = rows['lab_slot'].astype(np.int64)
    gx, gy = (rows['lab_gx'].astype(np.int64), rows['lab_gy'].astype(np.int64))
    in_grid = (gx >= 0) & (gx < S.GRID_X) & (gy >= 0) & (gy < S.GRID_Y)
    slot_ok = (kind == S.FAMILY_PLAY) & (lab_slot >= 0) & (lab_slot < 4) & in_grid
    slot_ok &= slot_legal[np.arange(T), np.clip(lab_slot, 0, 3)]
    slot = np.where(slot_ok, lab_slot, -1)
    cell = np.where(slot_ok, gy * S.GRID_X + gx, -1)
    cell_legal = np.ones(T, bool)
    mid = toks['row'].get('cell_mask_id')
    if mid is not None and slot_ok.any():
        r = np.nonzero(slot_ok)[0]
        cell_legal[r] = S.cell_mask_bank()[mid[r, lab_slot[r]].astype(np.int64), cell[r]]
    uid = rows['lab_ability_uid'].astype(np.int64)
    ent_uid = toks['row']['ent_uid'][:, :S.ABILITY_POINTER]
    match = (ent_uid == uid[:, None]) & (uid[:, None] >= 0)
    if ent_uid.shape[1] < S.ABILITY_POINTER:
        match = np.pad(match, ((0, 0), (0, S.ABILITY_POINTER - ent_uid.shape[1])))
    match &= ready
    has = match.any(axis=1) & (kind == S.FAMILY_ABILITY)
    ability = np.where(has, match.argmax(axis=1), -1)
    fid = fid_exact if bool(game['six_hp_exact']) else fid_inexact
    w = rows['weight'].astype(np.float32)
    return {'family': kind, 'slot': slot, 'cell': cell, 'cell_legal': cell_legal, 'ability': ability, 'policy_ok': policy_ok, 'row_weight': w, 'fid': np.full(T, fid, np.float32), 'stratum': rows['stratum'].astype(np.int64), 'threat': rows['threat'].astype(np.int64), 'counts': np.array([int(((kind == 2) & ~has).sum()), int(((kind == 1) & (lab_slot < 0)).sum()), int(((kind == 1) & (lab_slot >= 0) & ~slot_ok).sum())], np.int64)}

def stage_s_rows(tag: Any, rows: np.ndarray, base_frac: float, threat_frac: float=1.0) -> np.ndarray:
    kind = rows['kind'].astype(np.int64)
    if threat_frac >= 1.0:
        sel = (kind == S.FAMILY_PLAY) | (rows['stratum'] == S.STRATUM_THREAT)
    elif threat_frac <= 0.0:
        sel = kind == S.FAMILY_PLAY
    else:
        tag_t = _tag_str(tag)
        side_t = int(rows['side'][0])
        ut = np.array([_h64(b'v7cellthr', f'{tag_t}|{side_t}|{int(tk)}') / 2.0 ** 64 for tk in rows['tick']])
        sel = (kind == S.FAMILY_PLAY) | (rows['stratum'] == S.STRATUM_THREAT) & (ut < threat_frac)
    if base_frac >= 1.0:
        return sel | (rows['stratum'] == S.STRATUM_BASE)
    if base_frac <= 0.0:
        return sel
    tag_s = _tag_str(tag)
    side = int(rows['side'][0])
    u = np.array([_h64(b'v7cell', f'{tag_s}|{side}|{int(tk)}') / 2.0 ** 64 for tk in rows['tick']])
    return sel | (rows['stratum'] == S.STRATUM_BASE) & (u < base_frac)

def _hp_at(ticks: np.ndarray, hps: np.ndarray, init: np.ndarray, q: np.ndarray) -> np.ndarray:
    if len(ticks) == 0:
        return np.broadcast_to(init, (len(q), 6)).astype(np.float64)
    pos = np.searchsorted(ticks, q, side='right') - 1
    out = hps[np.clip(pos, 0, None)].astype(np.float64)
    out[pos < 0] = init
    return out

def _splat(px: np.ndarray, py: np.ndarray, cx: np.ndarray, cy: np.ndarray, sigma: float=1000.0) -> np.ndarray:
    if len(px) == 0:
        return np.zeros(len(cx), np.float32)
    d2 = (cx[None, :] - px[:, None]) ** 2 + (cy[None, :] - py[:, None]) ** 2
    return np.clip(np.exp(-d2 / (2 * sigma * sigma)).sum(axis=0), 0, 1).astype(np.float32)

def life_gone(life: np.ndarray) -> np.ndarray:
    died = life['died'].astype(np.int64)
    if 'gone' in (life.dtype.names or ()):
        return life['gone'].astype(np.int64)
    return np.where(died >= 0, died, -1)

def targets_from_rows(game: np.void, rows: np.ndarray, toks: Dict[str, Any], ent: np.ndarray, obj: np.ndarray, evt: np.ndarray, draws: EpisodeDraws, life: np.ndarray, towerhp: np.ndarray, burrow: np.ndarray, priv: np.ndarray, tables: TokenizerTables, cell_rows: Optional[np.ndarray]=None, check_towers: bool=True) -> Dict[str, np.ndarray]:
    T = len(rows)
    side = int(rows['side'][0])
    opp = 1 - side
    t = rows['tick'].astype(np.int64)
    out: Dict[str, np.ndarray] = {}
    real_end = int(game['real_end'])
    res = float(np.clip(int(game['result'][side]), -1, 1))
    out['value'] = np.full(T, res, np.float32)
    luid = life['uid'].astype(np.int64)
    lo = np.argsort(luid, kind='stable')
    luid_s = luid[lo]

    def life_idx(u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if len(luid_s) == 0:
            return (np.zeros(u.shape, np.int64), np.zeros(u.shape, bool))
        p = np.clip(np.searchsorted(luid_s, u), 0, len(luid_s) - 1)
        return (lo[p], luid_s[p] == u)
    Go = toks['groups']['OBJECT']['valid'].shape[1]
    land = np.zeros((T, Go, 3), np.float32)
    land_m = np.zeros((T, Go), bool)
    n_obj = rows['n_obj'].astype(np.int64)
    o_row = np.repeat(np.arange(T), n_obj)
    o_pos = np.arange(len(obj)) - np.concatenate([[0], np.cumsum(n_obj)])[o_row]
    if len(obj):
        li, ok = life_idx(obj['uid'].astype(np.int64))
        L = life[li]
        died = L['died'].astype(np.int64)
        rem = died - t[o_row] - 1
        proj = L['family'] == 4
        tvalid = (L['ltx'] != S.INT16_MIN) & (L['lty'] != S.INT16_MIN)
        lx = np.where(proj & tvalid, L['ltx'], L['lx']).astype(np.float64) * 2
        ly = np.where(proj & tvalid, L['lty'], L['ly']).astype(np.float64) * 2
        vx, vy = S.to_view(lx, ly, side)
        px, py = (obj['x2'].astype(np.float64) * 2, obj['y2'].astype(np.float64) * 2)
        m = ok & (died >= 0) & (rem >= 0) & (rem <= 256)
        land[o_row, o_pos, 0] = (vx - px) / 1000.0
        land[o_row, o_pos, 1] = (vy - py) / 1000.0
        land[o_row, o_pos, 2] = S.t_log(rem, 256)
        land_m[o_row, o_pos] = m
        land[~land_m] = 0
    out['aux_land'], out['aux_land_mask'] = (land, land_m)
    Ge = toks['groups']['ENTITY']['valid'].shape[1]
    emerge = np.zeros((T, Ge, 3), np.float32)
    emerge_m = np.zeros((T, Ge), bool)
    n_ent = rows['n_ent'].astype(np.int64)
    e_row = np.repeat(np.arange(T), n_ent)
    e_pos = np.arange(len(ent)) - np.concatenate([[0], np.cumsum(n_ent)])[e_row]
    bur_by_uid: Dict[int, np.ndarray] = {}
    if len(burrow):
        bo = np.lexsort((burrow['tick'], burrow['uid']))
        bs = burrow[bo]
        ub, starts = np.unique(bs['uid'], return_index=True)
        ends = np.append(starts[1:], len(bs))
        bur_by_uid = {int(u): bs[a:b] for u, a, b in zip(ub, starts, ends)}
    for k in np.nonzero(ent['state'] == 6)[0] if len(ent) else []:
        r, p = (int(e_row[k]), int(e_pos[k]))
        uid = int(ent['uid'][k])
        tk = int(t[r])
        ex = ey = None
        te = None
        recs = bur_by_uid.get(uid)
        if recs is not None:
            m = (recs['tick'] > tk) & (recs['old_state'] == 6) & (recs['new_state'] != 6)
            if m.any():
                rr = recs[np.argmax(m)]
                ex, ey, te = (float(rr['x']) * 2, float(rr['y']) * 2, int(rr['tick']))
        if te is None:
            li, ok = life_idx(np.array([uid]))
            if ok[0] and life['died'][li[0]] > tk:
                LL = life[li[0]]
                ex, ey, te = (float(LL['lx']) * 2, float(LL['ly']) * 2, int(LL['died']))
        if te is None or te - tk > 256:
            continue
        vx, vy = S.to_view(ex, ey, side)
        emerge[r, p] = [(vx - float(ent['x2'][k]) * 2) / 1000.0, (vy - float(ent['y2'][k]) * 2) / 1000.0, S.t_log(te - tk, 256)]
        emerge_m[r, p] = True
    out['aux_emerge'], out['aux_emerge_mask'] = (emerge, emerge_m)
    if cell_rows is None:
        cell_rows = np.ones(T, bool)
    threat = np.zeros((T, S.N_CELLS, 2), np.float32)
    cx, cy = S.cell_centres()
    if cell_rows.any():
        enemy = life['owner'] != side
        born = life['born'].astype(np.int64)
        died = life['died'].astype(np.int64)
        gone = life_gone(life)
        fam = life['family'].astype(np.int64)
        lobj = np.clip(life['obj_first'].astype(np.int64), 0, tables.obj_vocab_size - 1)
        no_hp = ~tables.obj_has_hp[lobj]
        resol = enemy & ((fam == 4) | (fam == 5) & no_hp)
        tvalid = (life['ltx'] != S.INT16_MIN) & (life['lty'] != S.INT16_MIN)
        rx = np.where((fam == 4) & tvalid, life['ltx'], life['lx']).astype(np.float64) * 2
        ry = np.where((fam == 4) & tvalid, life['lty'], life['ly']).astype(np.float64) * 2
        rx, ry = S.to_view(rx, ry, side)
        ax, ay = S.to_view(life['bx'].astype(np.float64) * 2, life['by'].astype(np.float64) * 2, side)
        areas = enemy & (fam == 3)
        uid_owner = dict(zip(life['uid'].tolist(), life['owner'].tolist()))
        if len(burrow):
            b_enemy = np.array([uid_owner.get(int(u), side) != side for u in burrow['uid']], bool)
            b_exit = b_enemy & (burrow['old_state'] == 6) & (burrow['new_state'] != 6)
            bx, by = S.to_view(burrow['x'].astype(np.float64) * 2, burrow['y'].astype(np.float64) * 2, side)
            btick = burrow['tick'].astype(np.int64)
        e_opp_acc = (evt['owner'] == opp) & (evt['status'] == 0)
        exx, eyy = S.to_view(evt['raw_x'].astype(np.float64), evt['raw_y'].astype(np.float64), side)
        eD = evt['D'].astype(np.int64)
        for r in np.nonzero(cell_rows)[0]:
            tk = int(t[r])
            alive = (born <= tk) & ((gone < 0) | (gone > tk))
            m0 = resol & alive & (died >= 0) & (died - tk > 0) & (died - tk <= 90)
            ma = areas & alive
            pts_x = [rx[m0], ax[ma]]
            pts_y = [ry[m0], ay[ma]]
            if len(burrow):
                mb = b_exit & (btick > tk) & (btick <= tk + 90)
                pts_x.append(bx[mb])
                pts_y.append(by[mb])
            threat[r, :, 0] = _splat(np.concatenate(pts_x), np.concatenate(pts_y), cx, cy)
            m1 = e_opp_acc & (eD >= tk) & (eD <= tk + 60)
            threat[r, :, 1] = _splat(exx[m1], eyy[m1], cx, cy)
    out['aux_threat'] = threat
    out['cell_rows'] = cell_rows.astype(bool)
    th = towerhp[np.argsort(towerhp['tick'], kind='stable')] if len(towerhp) else towerhp
    init = game['tower_max_hp'].astype(np.float64)
    perm = np.asarray(S.SELF_SLOT[side])
    hp_now = _hp_at(th['tick'].astype(np.int64), th['hp'], init, t)[:, perm]
    if check_towers and (not np.array_equal(hp_now.astype(np.int64), rows['tower_hp'].astype(np.int64))):
        bad = int((hp_now.astype(np.int64) != rows['tower_hp']).any(axis=1).sum())
        raise AssertionError(f'permuted TOWERHP != R.tower_hp on {bad} rows')
    dmg = np.zeros((T, 6, 2), np.float32)
    for hi, h in enumerate((30, 90)):
        hp_h = _hp_at(th['tick'].astype(np.int64), th['hp'], init, t + h)[:, perm]
        lost = np.maximum(hp_now - hp_h, 0)
        dmg[:, :, hi] = np.clip(np.log1p(lost) / math.log1p(3000.0), 0, 1)
    out['aux_tower_dmg'] = dmg
    oe = np.nonzero(evt['owner'] == opp)[0]
    nxt = np.full(T, -1, np.int64)
    if len(oe):
        oo = oe[np.lexsort((evt['idx'][oe], evt['tap'][oe]))]
        arrive = evt['tap'][oo].astype(np.int64) + np.asarray(draws.delta)[oo]
        cv = evt['card_vis'][oo].astype(np.int64)
        for r in range(T):
            m = np.nonzero(arrive > t[r])[0]
            if len(m):
                nxt[r] = cv[m[0]]
    out['aux_opp_next'] = nxt
    ffd = int(game['first_forced_deal'][opp])
    priv_ok = ~((ffd >= 0) & (t >= ffd))
    oh = priv['opp_hand'].astype(np.int64)
    oq = priv['opp_queue'].astype(np.int64)
    odeck = game['deck_card'][opp].astype(np.int64)
    hand_cards = np.where(oh >= 0, odeck[np.clip(oh, 0, 7)], -1)
    queue_cards = np.where(oq >= 0, odeck[np.clip(oq, 0, 7)], -1)
    out['aux_opp_hand'] = np.where(priv_ok[:, None], hand_cards, -1)
    out['aux_opp_hand_mask'] = priv_ok
    pc = np.concatenate([hand_cards, queue_cards], axis=1)
    pc = np.where(priv_ok[:, None] & (pc > 0), pc, 0)
    ps = np.concatenate([(priv['opp_el'] & 1).astype(np.float32), priv['opp_evo'].astype(np.float32) / 3.0, priv_ok[:, None].astype(np.float32)], axis=1)
    ps[:, :8] *= priv_ok[:, None]
    out['priv_cards'], out['priv_scalars'] = (pc.astype(np.int64), ps.astype(np.float32))
    out['post_end'] = t > real_end
    return out

@dataclass
class EpisodeArrays:
    tag: Any
    game: np.void
    rows: np.ndarray
    ent: np.ndarray
    obj: np.ndarray
    evt: np.ndarray
    life: np.ndarray
    towerhp: np.ndarray
    burrow: np.ndarray
    priv: np.ndarray

def make_example(ep: EpisodeArrays, draws: EpisodeDraws, tables: TokenizerTables, *, profile: str='engine', stage_s_base_frac: float=1.0, fid_exact: float=1.0, fid_inexact: float=0.5, with_targets: bool=True, check_towers: bool=True, stage_s_threat_frac: float=1.0) -> Dict[str, Any]:
    toks = tokens_from_rows(ep.game, ep.rows, ep.ent, ep.obj, ep.evt, draws, tables, profile)
    ex = {'tokens': toks, 'labels': labels_from_rows(ep.game, ep.rows, toks, fid_exact, fid_inexact)}
    if with_targets:
        cell_rows = stage_s_rows(ep.tag, ep.rows, stage_s_base_frac, stage_s_threat_frac)
        ex['targets'] = targets_from_rows(ep.game, ep.rows, toks, ep.ent, ep.obj, ep.evt, draws, ep.life, ep.towerhp, ep.burrow, ep.priv, tables, cell_rows, check_towers)
    return ex

def assert_frames(ep: EpisodeArrays) -> Dict[str, int]:
    side = int(ep.rows['side'][0])
    t = ep.rows['tick'].astype(np.int64)
    th = ep.towerhp[np.argsort(ep.towerhp['tick'], kind='stable')] if len(ep.towerhp) else ep.towerhp
    hp = _hp_at(th['tick'].astype(np.int64), th['hp'], ep.game['tower_max_hp'].astype(np.float64), t)
    hp = hp[:, np.asarray(S.SELF_SLOT[side])]
    if not np.array_equal(hp.astype(np.int64), ep.rows['tower_hp'].astype(np.int64)):
        raise AssertionError('permuted TOWERHP != R.tower_hp')
    born0 = ep.obj[ep.obj['born_dt'] == 0]
    luid = ep.life['uid'].astype(np.int64)
    n_checked = 0
    for o in born0:
        k = np.nonzero(luid == int(o['uid']))[0]
        if not len(k):
            raise AssertionError(f"OBJ uid {int(o['uid'])} missing from LIFE")
        L = ep.life[k[0]]
        bx, by = (int(L['bx']), int(L['by']))
        if side == 1:
            bx, by = (S.ARENA_W // 2 - bx, S.ARENA_H // 2 - by)
        if (bx, by) != (int(o['x2']), int(o['y2'])):
            raise AssertionError(f"OBJ uid {int(o['uid'])}: to_view(LIFE b) {(bx, by)} != {(int(o['x2']), int(o['y2']))}")
        n_checked += 1
    perm = np.asarray(S.SELF_SLOT[side])
    own_uids = ep.game['tower_uid'][perm][:3]
    owner = {int(u): int(w) for u, w in zip(ep.life['uid'], ep.life['owner'])}
    for u in own_uids:
        if int(u) in owner and owner[int(u)] != side:
            raise AssertionError(f'self TOWER uid {int(u)} is not owned by side {side}')
    return {'rows': len(t), 'obj_born0': n_checked}

def _round8(n: int) -> int:
    return max(8, int(math.ceil(n / 8.0)) * 8)

def collate(examples: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    B = len(examples)
    Tm = max((len(e['tokens']['row']['tick']) for e in examples))
    out: Dict[str, Any] = {'groups': {}, 'row': {}, 'labels': {}, 'targets': {}}
    for name, spec in S.GROUPS.items():
        if spec.ragged:
            gmax = _round8(max((e['tokens']['groups'][name]['valid'].shape[1] for e in examples)))
        else:
            gmax = spec.cap
        grp: Dict[str, np.ndarray] = {}
        for key, fill in (('feat', 0.0), ('cat', 0), ('lnk', S.LINK_NONE), ('valid', False)):
            ref = examples[0]['tokens']['groups'][name][key]
            arr = np.full((B, Tm, gmax) + ref.shape[2:], fill, dtype=ref.dtype)
            for b, e in enumerate(examples):
                src = e['tokens']['groups'][name][key]
                arr[b, :src.shape[0], :src.shape[1]] = src
            grp[key] = arr
        out['groups'][name] = grp
    row_valid = np.zeros((B, Tm), bool)
    for b, e in enumerate(examples):
        row_valid[b, :len(e['tokens']['row']['tick'])] = True
    out['row']['row_valid'] = row_valid

    def pad_into(dst: Dict[str, Any], key: str, srcs: List[np.ndarray], fill: Any) -> None:
        ref = srcs[0]
        width = ref.shape[1:] if ref.ndim > 1 else ()
        if key in ('ent_uid', 'aux_emerge', 'aux_emerge_mask'):
            width = (out['groups']['ENTITY']['valid'].shape[2],) + ref.shape[2:]
        if key in ('obj_uid', 'aux_land', 'aux_land_mask'):
            width = (out['groups']['OBJECT']['valid'].shape[2],) + ref.shape[2:]
        arr = np.full((B, Tm) + tuple(width), fill, dtype=ref.dtype)
        for b, s in enumerate(srcs):
            if s.ndim == 1:
                arr[b, :s.shape[0]] = s
            else:
                arr[b, :s.shape[0], :s.shape[1]] = s
        dst[key] = arr
    for key in ('tick', 'tq', 'pos', 'side', 'seq', 'slot_legal', 'ability_ready', 'ent_uid', 'obj_uid', 'cell_mask_id'):
        if key not in examples[0]['tokens']['row']:
            continue
        fill = -1 if key in ('ent_uid', 'obj_uid') else 0
        pad_into(out['row'], key, [e['tokens']['row'][key] for e in examples], fill)
    for key in examples[0]['labels']:
        if key == 'counts':
            out['labels']['counts'] = np.sum([e['labels']['counts'] for e in examples], axis=0)
            continue
        fill = -1 if key in ('slot', 'cell', 'ability') else 0
        pad_into(out['labels'], key, [e['labels'][key] for e in examples], fill)
    if all(('targets' in e for e in examples)):
        for key in examples[0]['targets']:
            fill = -1 if key in ('aux_opp_next', 'aux_opp_hand') else 0
            pad_into(out['targets'], key, [e['targets'][key] for e in examples], fill)
    return out

def to_torch(batch: Dict[str, Any], device: Any='cpu') -> Dict[str, Any]:
    import torch

    def conv(v: Any) -> Any:
        if isinstance(v, dict):
            return {k: conv(x) for k, x in v.items()}
        if isinstance(v, np.ndarray):
            t = torch.from_numpy(np.ascontiguousarray(v))
            if t.dtype == torch.float64:
                t = t.float()
            return t.to(device, non_blocking=True)
        if isinstance(v, torch.Tensor):
            if v.dtype == torch.float64:
                v = v.float()
            return v.to(device, non_blocking=True)
        return v
    return conv(batch)
__all__ = ['TokenizerTables', 'EpisodeDraws', 'EpisodeArrays', 'tokens_from_rows', 'labels_from_rows', 'targets_from_rows', 'stage_s_rows', 'make_example', 'collate', 'to_torch', 'draw_train', 'draw_parity', 'parity_link_perm', 'parity_pi', 'parity_delta', 'inverse_cdf', 'PROVISIONAL_ARRIVAL_COUNTS', 'ARRIVAL_RULES', 'batched_delta', 'arrival_j', 'arrival_j_cdf_from_doc', 'parity_j_profile']
