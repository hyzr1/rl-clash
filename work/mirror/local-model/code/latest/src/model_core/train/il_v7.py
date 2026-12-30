from __future__ import annotations
import sys

def runtime_check() -> None:
    try:
        from model_core.v7 import runtime_guard
    except ImportError:
        runtime_guard = None
    if runtime_guard is not None:
        try:
            runtime_guard.check()
        except Exception as exc:
            raise SystemExit(f'il_v7: refusing this interpreter: {exc}')
        return
    v = tuple(sys.version_info[:2])
    if v >= (3, 14) or v < (3, 11):
        raise SystemExit(f'il_v7: refusing Python {v[0]}.{v[1]}; use /opt/sf/runtime/python (3.11)')
    try:
        import numpy
        if int(numpy.__version__.split('.')[0]) >= 2:
            raise SystemExit(f'il_v7: refusing numpy {numpy.__version__}; the pinned runtime has 1.26.x')
    except ImportError as exc:
        raise SystemExit(f'il_v7: numpy missing ({exc})')
import argparse
import collections
import contextlib
import copy
try:
    import fcntl
except ImportError:
    fcntl = None
import hashlib
import json
import math
import os
import socket
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterator, List, Optional, Sequence, Tuple
import numpy as np
TRAINER_VERSION = 'sf-net-v1-il.1'

def _scalar(v: str) -> Any:
    v = v.strip()
    if v == '' or v in ('null', '~', 'None'):
        return None
    if v in ('true', 'True'):
        return True
    if v in ('false', 'False'):
        return False
    if v == '{}':
        return {}
    if v[0] == v[-1] and v[0] in '\'"':
        return v[1:-1]
    if v.startswith('[') and v.endswith(']'):
        inner = v[1:-1].strip()
        return [] if not inner else [_scalar(x) for x in inner.split(',')]
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v

def load_yaml(text: str) -> Dict[str, Any]:
    try:
        import yaml
        return yaml.safe_load(text) or {}
    except ImportError:
        pass
    root: Dict[str, Any] = {}
    stack: List[Tuple[int, Dict[str, Any]]] = [(-1, root)]
    for raw in text.splitlines():
        line = raw.split(' #')[0].rstrip() if not raw.lstrip().startswith('#') else ''
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        key, _, rest = line.strip().partition(':')
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if rest.strip() == '':
            child: Dict[str, Any] = {}
            parent[key.strip()] = child
            stack.append((indent, child))
        else:
            parent[key.strip()] = _scalar(rest)
    return root
DEFAULT_LOSS = {'gate': 1.0, 'slot': 1.0, 'cell': 1.0, 'ability': 1.0, 'aux_land': 0.1, 'aux_emerge': 0.1, 'aux_threat': 0.1, 'aux_tower_dmg': 0.1, 'aux_opp_next': 0.1, 'aux_opp_hand': 0.1, 'value': 0.25, 'value_priv': 0.25}
AUX_OPP_HAND_REDUCE = ('class_mean', 'sum_hand')
DEFAULT_OPP_HAND_REDUCE = 'sum_hand'
RESUME_FREE_KEYS = frozenset({'num_workers', 'log_every', 'eval_every', 'eval_max_batches', 'keep_best', 'early_stop_patience', 'early_stop_min_steps', 'early_stop_min_delta', 'cuda_alloc_conf', 'name', 'pack_tokens', 'compile_mode', 'compile_dynamic', 'pack_multiple', 'cell_row_multiple', 'defer_stats', 'host_index', 'ema_foreach', 'adamw_impl', 'eval_every_early', 'eval_late_frac', 'ckpt_every', 'loader_prefetch', 'stage_p_compiled'})
ADAMW_IMPLS = ('auto', 'fused', 'foreach')
COMPILE_MODES = ('', 'default', 'max-autotune-no-cudagraphs')
RESUME_FILE = 'last.pt'
INIT_WEIGHTS = ('ema', 'model')
WARM_START_MODEL_KEYS = ('d_model', 'n_heads', 'ffn_mult', 'n_step_layers', 'n_temporal_layers', 'd_lnk', 'card_vocab', 'obj_vocab', 'n_pop', 'cell_dim', 'cell_heads', 'cell_layers', 'cell_ffn_mult', 'rope_base', 'priv_card_dim')
FRIENDLY_POPULATION = 'friendly'

@dataclass
class TrainConfig:
    name: str = 'main'
    model: Dict[str, Any] = field(default_factory=dict)
    lr: float = 0.0003
    min_lr_frac: float = 0.1
    warmup_steps: int = 1000
    max_steps: int = 200000
    weight_decay: float = 0.05
    betas: Tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    batch_rows: int = 2048
    micro_batch_rows: int = 0
    max_batch_tokens: int = 0
    max_seq_rows: int = 512
    burn_in_rows: int = 192
    loss: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_LOSS))
    fid_exact: float = 1.0
    fid_inexact: float = 0.5
    stage_s_base_frac: float = 1.0
    pop_null_p: float = 0.15
    group_drop_p: float = 0.0
    input_profile: str = 'engine'
    eval_every: int = 2000
    eval_max_batches: int = 0
    log_every: int = 50
    keep_best: int = 3
    num_workers: int = 6
    seed: int = 0
    force_fp16: bool = False
    aux_opp_hand_reduce: str = DEFAULT_OPP_HAND_REDUCE
    aux_opp_hand_prior_bias: bool = True
    early_stop_patience: int = 0
    early_stop_min_steps: int = 0
    early_stop_min_delta: float = 0.0
    val_max_games: int = 0
    max_epochs: float = 0.0
    val_games_file: str = ''
    exclude_friendly: bool = False
    exclude_games_file: str = ''
    cuda_alloc_conf: str = 'expandable_segments:True'
    tables: Dict[str, Any] = field(default_factory=dict)
    init_from: str = ''
    init_weights: str = 'ema'
    eval_at_start: bool = False
    lr_mult: Dict[str, float] = field(default_factory=dict)
    pack_tokens: bool = False
    compile_mode: str = ''
    compile_dynamic: bool = False
    pack_multiple: int = 0
    cell_row_multiple: int = 0
    defer_stats: bool = False
    host_index: bool = False
    ema_foreach: bool = False
    adamw_impl: str = 'auto'
    skill_weights_file: str = ''
    skill_weights_sha256: str = ''
    afk_tail_ticks: int = 0
    eval_skill_weights_file: str = ''
    eval_afk_tail_ticks: int = 0
    stage_s_threat_frac: float = 1.0
    eval_every_early: int = 0
    eval_late_frac: float = 0.9
    ckpt_every: int = 0
    loader_prefetch: int = 4
    stage_p_compiled: bool = False

    def __post_init__(self) -> None:
        if self.group_drop_p != 0.0:
            raise ValueError('group_drop_p must be 0')
        if self.input_profile not in ('engine', 'visual'):
            raise ValueError('input_profile must be engine or visual')
        if self.aux_opp_hand_reduce not in AUX_OPP_HAND_REDUCE:
            raise ValueError(f'aux_opp_hand_reduce must be one of {AUX_OPP_HAND_REDUCE}')
        self.aux_opp_hand_prior_bias = bool(self.aux_opp_hand_prior_bias)
        if self.early_stop_patience < 0 or self.early_stop_min_steps < 0 or self.val_max_games < 0 or (self.max_epochs < 0):
            raise ValueError('early_stop_* / val_max_games / max_epochs must be >= 0')
        self.betas = tuple(self.betas)
        loss = dict(DEFAULT_LOSS)
        loss.update(self.loss or {})
        unknown = set(loss) - set(DEFAULT_LOSS)
        if unknown:
            raise ValueError(f'unknown loss terms {sorted(unknown)}')
        self.loss = loss
        if self.micro_batch_rows < 0 or self.max_batch_tokens < 0:
            raise ValueError('micro_batch_rows / max_batch_tokens must be >= 0')
        self.tables = dict(self.tables or {})
        if self.init_weights not in INIT_WEIGHTS:
            raise ValueError(f'init_weights must be one of {INIT_WEIGHTS}')
        self.init_from = str(self.init_from or '')
        self.eval_at_start = bool(self.eval_at_start)
        self.exclude_friendly = bool(self.exclude_friendly)
        self.exclude_games_file = str(self.exclude_games_file or '')
        lm = {}
        for k, v in dict(self.lr_mult or {}).items():
            v = float(v)
            if not str(k) or not math.isfinite(v) or v < 0:
                raise ValueError(f'lr_mult: bad entry {k!r}: {v} (non-empty prefix, finite multiplier >= 0)')
            lm[str(k)] = v
        self.lr_mult = lm
        self.pack_tokens = bool(self.pack_tokens)
        self.compile_dynamic = bool(self.compile_dynamic)
        self.compile_mode = str(self.compile_mode or '')
        self.pack_multiple = int(self.pack_multiple)
        self.cell_row_multiple = int(self.cell_row_multiple)
        if self.cell_row_multiple < 0:
            raise ValueError('cell_row_multiple must be >= 0')
        if self.compile_mode not in COMPILE_MODES:
            raise ValueError(f'compile_mode must be one of {COMPILE_MODES}')
        if self.pack_multiple < 0 or (self.pack_multiple and (not self.pack_tokens)):
            raise ValueError('pack_multiple must be >= 0 and needs pack_tokens')
        if self.compile_mode and (not self.pack_tokens):
            raise ValueError('compile_mode needs pack_tokens (it compiles the packed step-encoder regions)')
        if self.compile_mode and (not self.compile_dynamic) and (not (self.pack_multiple and self.cell_row_multiple)):
            raise ValueError('static compile (compile_dynamic false) needs pack_multiple > 0 and cell_row_multiple > 0 (fixed shapes)')
        for k in ('defer_stats', 'host_index', 'ema_foreach'):
            v = getattr(self, k)
            if not isinstance(v, (bool, int)) or v not in (0, 1):
                raise ValueError(f'{k} must be true or false')
            setattr(self, k, bool(v))
        self.adamw_impl = str(self.adamw_impl or 'auto')
        if self.adamw_impl not in ADAMW_IMPLS:
            raise ValueError(f'adamw_impl must be one of {ADAMW_IMPLS}')
        self.skill_weights_file = str(self.skill_weights_file or '')
        self.eval_skill_weights_file = str(self.eval_skill_weights_file or '')
        self.skill_weights_sha256 = str(self.skill_weights_sha256 or '').lower()
        if self.skill_weights_sha256 and (len(self.skill_weights_sha256) != 64 or not self.skill_weights_file or set(self.skill_weights_sha256) - set('0123456789abcdef')):
            raise ValueError('skill_weights_sha256 must be a 64-hex sha256 and needs skill_weights_file')
        for k in ('afk_tail_ticks', 'eval_afk_tail_ticks'):
            v = getattr(self, k)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ValueError(f'{k} must be an integer >= 0 (0 = off)')
        for k in ('eval_every_early', 'ckpt_every'):
            v = getattr(self, k)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ValueError(f'{k} must be an integer >= 0 (0 = off)')
        for k in ('stage_s_threat_frac', 'eval_late_frac'):
            v = getattr(self, k)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or (not 0.0 <= float(v) <= 1.0):
                raise ValueError(f'{k} must be a number in [0, 1]')
            setattr(self, k, float(v))
        v = self.loader_prefetch
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise ValueError('loader_prefetch must be an integer >= 1')
        if not isinstance(self.stage_p_compiled, (bool, int)) or self.stage_p_compiled not in (0, 1):
            raise ValueError('stage_p_compiled must be true or false')
        self.stage_p_compiled = bool(self.stage_p_compiled)
        if self.stage_p_compiled and (self.model or {}).get('cell_fp32') != 'logit':
            raise ValueError('stage_p_compiled needs model.cell_fp32: logit')

    def evaluates_at(self, step: int, total_steps: int) -> bool:
        k = self.eval_every
        if self.eval_every_early and step < math.ceil(self.eval_late_frac * total_steps - 1e-09):
            k = self.eval_every_early
        return bool(k) and step % k == 0

    def eval_steps(self, total_steps: int) -> List[int]:
        out = [s for s in range(1, int(total_steps) + 1) if self.evaluates_at(s, total_steps)]
        if not out or out[-1] != total_steps:
            out.append(int(total_steps))
        return out

    @property
    def micro_rows(self) -> int:
        return min(self.micro_batch_rows or self.batch_rows, self.batch_rows)

    @classmethod
    def from_file(cls, path: str, overrides: Optional[Dict[str, Any]]=None) -> 'TrainConfig':
        d = load_yaml(Path(path).read_text())
        d.update(overrides or {})
        repo = Path(path).resolve().parent.parent
        tabs = dict(d.get('tables') or {})
        for k, v in tabs.items():
            if isinstance(v, str) and (not Path(v).is_absolute()) and (not Path(v).exists()) and (repo / v).exists():
                tabs[k] = str(repo / v)
        if tabs:
            d['tables'] = tabs
        for k in ('skill_weights_file', 'eval_skill_weights_file'):
            v = d.get(k)
            if isinstance(v, str) and v and (not Path(v).is_absolute()) and (not Path(v).exists()) and (repo / v).exists():
                d[k] = str(repo / v)
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f'unknown train config keys: {sorted(unknown)}')
        return cls(**d)
Episode = Tuple[int, int, int, int, int]

@dataclass
class ResolvedData:
    paths: List[str]
    generation: str
    generation_dir: Optional[str]
    shard_dirs: List[str]
    superseded: set

def resolve_data(paths: Sequence[str]) -> ResolvedData:
    dirs: List[str] = []
    superseded: set = set()
    gen_dir: Optional[str] = None
    gen_id = 'shards:' + hashlib.sha256('|'.join(sorted(map(str, paths))).encode()).hexdigest()[:12]
    for p in paths:
        pp = Path(p)
        man = pp / 'MANIFEST.json'
        if (pp / 'rows.npy').exists():
            dirs.append(str(pp))
        elif man.exists():
            m = json.loads(man.read_text())
            shard_root = pp.parent.parent / 'shards'
            for sid in m.get('shards', []):
                sid = sid['id'] if isinstance(sid, dict) else sid
                dirs.append(str(pp / sid) if (pp / sid / 'rows.npy').exists() else str(shard_root / sid))
            superseded |= {s.encode() for s in m.get('superseded', []) if isinstance(s, str)}
            gen_id = str(m.get('generation', pp.name))
            gen_dir = str(pp)
        elif (pp / 'shards').is_dir():
            dirs += [str(x) for x in sorted((pp / 'shards').iterdir()) if (x / 'rows.npy').exists()]
        else:
            raise FileNotFoundError(f'no shard or generation at {p}')
    if gen_dir is not None and len(paths) != 1:
        raise ValueError('a generation directory must be the only --data path')
    return ResolvedData(list(map(str, paths)), gen_id, gen_dir, dirs, superseded)

def _read_manifest(path: Path) -> Optional[Dict[str, Any]]:
    f = path / 'MANIFEST.json'
    return json.loads(f.read_text()) if f.exists() else None

class ShardSource:
    TABLES = ('games', 'events', 'rows', 'entity', 'object', 'life', 'towerhp', 'burrow', 'priv')

    def __init__(self, shard_dirs: Sequence[str], superseded: Optional[set]=None) -> None:
        _raise_nofile(len(shard_dirs))
        self.dirs = [Path(d) for d in shard_dirs]
        shards = []
        for d in self.dirs:
            shards.append({name: np.load(d / f'{name}.npy', mmap_mode='r', allow_pickle=False) for name in self.TABLES})
        self._setup(shards, None, None, None, superseded or set())
        self.manifests: List[Dict[str, Any]] = [m for m in (_read_manifest(d) for d in self.dirs) if m]

    def _setup(self, shards: List[Dict[str, np.ndarray]], ent_off: Optional[List[np.ndarray]], obj_off: Optional[List[np.ndarray]], episodes: Optional[Sequence[Sequence[int]]], superseded: set) -> None:
        from model_core.nn import schema_sfnet_v1 as S
        self.shards = shards
        for si, t in enumerate(shards):
            for name in self.TABLES:
                if t[name].dtype != S.SHARD_TABLES[name]:
                    raise ValueError(f'shard {si}: {name} dtype {t[name].dtype} != spec {S.SHARD_TABLES[name]}')
            if len(t['priv']) != len(t['rows']):
                raise ValueError(f'shard {si}: priv is not row-aligned')
        self.ent_off = [np.asarray(x, dtype=np.int64) for x in ent_off] if ent_off is not None else [np.concatenate([[0], np.cumsum(t['rows']['n_ent'], dtype=np.int64)]) for t in shards]
        self.obj_off = [np.asarray(x, dtype=np.int64) for x in obj_off] if obj_off is not None else [np.concatenate([[0], np.cumsum(t['rows']['n_obj'], dtype=np.int64)]) for t in shards]
        for si, t in enumerate(shards):
            if len(self.ent_off[si]) != len(t['rows']) + 1 or len(self.obj_off[si]) != len(t['rows']) + 1:
                raise ValueError(f'shard {si}: ent_off/obj_off length != rows + 1')
            if int(self.ent_off[si][-1]) != len(t['entity']) or int(self.obj_off[si][-1]) != len(t['object']):
                raise ValueError(f'shard {si}: ent_off/obj_off do not cover entity/object')
        self._n_ent: Dict[int, np.ndarray] = {}
        self._n_obj: Dict[int, np.ndarray] = {}
        if episodes is not None:
            self.episodes: List[Episode] = [tuple((int(x) for x in e)) for e in episodes]
            for e in self.episodes:
                if len(e) != 5:
                    raise ValueError('episode index entries must be (shard, game, side, row_lo, row_hi)')
            return
        self.episodes = []
        for si, t in enumerate(shards):
            g = t['games']
            for gi in range(len(g)):
                if bytes(g['replay_id'][gi]) in superseded:
                    continue
                for side in (0, 1):
                    lo, hi = (int(g['row_lo'][gi][side]), int(g['row_hi'][gi][side]))
                    if hi > lo:
                        self.episodes.append((si, gi, side, lo, hi))

    @classmethod
    def open(cls, paths: Sequence[str], resolved: Optional[ResolvedData]=None) -> Tuple['ShardSource', str]:
        rd = resolved if resolved is not None else resolve_data(paths)
        try:
            from model_core.v7 import storage
        except ImportError:
            storage = None
        if storage is not None and rd.generation_dir is not None:
            if not hasattr(storage, 'open_generation'):
                raise RuntimeError('model_core.v7.storage exists but has no open_generation(path)')
            gen = storage.open_generation(rd.generation_dir)
            return (GenerationAdapter.wrap(gen, rd), rd.generation)
        src = cls(rd.shard_dirs, rd.superseded)
        if rd.generation_dir is not None:
            gm = _read_manifest(Path(rd.generation_dir))
            if gm:
                src.manifests.insert(0, gm)
        return (src, rd.generation)

    def split_of(self, ep: Episode) -> int:
        si, gi = (ep[0], ep[1])
        return int(self.shards[si]['games']['split'][gi])

    def token_max(self, ep: Episode, lo: int, hi: int) -> Tuple[int, int]:
        si = ep[0]
        if si not in self._n_ent:
            r = self.shards[si]['rows']
            self._n_ent[si] = np.asarray(r['n_ent'], dtype=np.int64)
            self._n_obj[si] = np.asarray(r['n_obj'], dtype=np.int64)
        if hi <= lo:
            return (0, 0)
        return (int(self._n_ent[si][lo:hi].max()), int(self._n_obj[si][lo:hi].max()))

    def table_digests(self) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for m in self.manifests:
            for sec in ('vocab_digests', 'table_digests', 'vocab', 'tables'):
                d = m.get(sec)
                if not isinstance(d, dict):
                    continue
                for k, v in d.items():
                    sha = v.get('sha256') if isinstance(v, dict) else v
                    if not isinstance(sha, str) or len(sha) != 64:
                        continue
                    for alias in _table_aliases(str(k)):
                        if out.get(alias, sha) != sha:
                            raise ValueError(f'MANIFESTs pin two digests for {k}: {out[alias][:12]} vs {sha[:12]}')
                        out[alias] = sha
        return out

    @property
    def synthetic(self) -> bool:
        shard_m = [m for m in self.manifests if 'shard_id' in m or 'files' in m]
        return bool(shard_m) and len(shard_m) >= len(self.shards) and all((m.get('synthetic') for m in shard_m))

    def episode(self, ep: Episode, lo: Optional[int]=None, hi: Optional[int]=None):
        from model_core.nn.tokenizer_v7 import EpisodeArrays
        si, gi, side, row_lo, row_hi = ep
        lo = row_lo if lo is None else lo
        hi = row_hi if hi is None else hi
        t = self.shards[si]
        g = t['games'][gi]
        eo, oo = (self.ent_off[si], self.obj_off[si])
        return EpisodeArrays(tag=bytes(g['replay_id']), game=np.array(g, dtype=g.dtype)[()], rows=np.asarray(t['rows'][lo:hi]), ent=np.asarray(t['entity'][eo[lo]:eo[hi]]), obj=np.asarray(t['object'][oo[lo]:oo[hi]]), evt=np.asarray(t['events'][int(g['evt_lo']):int(g['evt_hi'])]), life=np.asarray(t['life'][int(g['life_lo']):int(g['life_hi'])]), towerhp=np.asarray(t['towerhp'][int(g['thp_lo']):int(g['thp_hi'])]), burrow=np.asarray(t['burrow'][int(g['bur_lo']):int(g['bur_hi'])]), priv=np.asarray(t['priv'][lo:hi]))

def _raise_nofile(n_shards: int) -> None:
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        want = hard if hard != resource.RLIM_INFINITY else 65536
        resource.setrlimit(resource.RLIMIT_NOFILE, (min(want, 65536), hard))
        soft = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
        if 8 * n_shards + 256 > soft:
            raise RuntimeError(f'too many shards ({n_shards}) for RLIMIT_NOFILE {soft}')
    except (ImportError, ValueError):
        pass

def _table_aliases(name: str) -> List[str]:
    base = Path(name).name
    stem = base[:-5] if base.endswith('.json') else base
    out = [base, stem]
    if stem.endswith('_v7'):
        out.append(stem[:-3])
    return list(dict.fromkeys(out))

class GenerationAdapter(ShardSource):
    REQUIRED = ('shards', 'episodes')

    @classmethod
    def wrap(cls, gen: Any, rd: ResolvedData) -> 'GenerationAdapter':
        missing = [a for a in cls.REQUIRED if not hasattr(gen, a)]
        if missing:
            raise RuntimeError(f'model_core.v7.storage.open_generation() returned {type(gen).__name__} without {missing}; il_v7 needs the loader interface (per-shard memmapped tables and the (shard, game, side, row_lo, row_hi) episode index). Update GenerationAdapter.')
        self = cls.__new__(cls)
        self.gen = gen
        shards = []
        for si, t in enumerate(gen.shards):
            tab = {}
            for name in cls.TABLES:
                try:
                    tab[name] = t[name] if hasattr(t, '__getitem__') and (not isinstance(t, np.ndarray)) else getattr(t, name)
                except (KeyError, AttributeError, TypeError, IndexError):
                    raise RuntimeError(f'open_generation(): shard {si} has no table {name!r}')
            shards.append(tab)
        _raise_nofile(len(shards))
        dirs = [Path(d) for d in getattr(gen, 'shard_dirs', None) or rd.shard_dirs]
        self.dirs = dirs
        self._setup(shards, getattr(gen, 'ent_off', None), getattr(gen, 'obj_off', None), list(gen.episodes), set())
        _check_form_mismatch(gen, shards)
        mans = getattr(gen, 'manifests', None)
        if mans is None:
            mans = [m for m in (_read_manifest(d) for d in dirs) if m]
            if rd.generation_dir is not None:
                gm = _read_manifest(Path(rd.generation_dir))
                if gm:
                    mans = [gm] + mans
        self.manifests = list(mans)
        return self

def _check_form_mismatch(gen: Any, shards: Sequence[Dict[str, np.ndarray]]) -> None:
    fm = getattr(gen, 'form_mismatch', None)
    fm = [] if fm is None else list(fm)
    if fm and len(fm) != len(shards):
        raise RuntimeError(f'open_generation(): form_mismatch covers {len(fm)} shards, generation has {len(shards)}')
    mans = getattr(gen, 'manifests', None)
    mans = [] if mans is None else list(mans)
    off = len(mans) - len(shards)
    for si, (tab, want) in enumerate(zip(shards, fm)):
        want = np.asarray(want, dtype=np.int64).reshape(-1)
        have = np.asarray(tab['games']['form_mismatch'], dtype=np.int64)
        if len(want) != len(have):
            raise RuntimeError(f'shard {si}: MANIFEST form_mismatch has {len(want)} games, games has {len(have)}')
        if np.array_equal(want, have):
            continue
        man = mans[si + off] if off in (0, 1) and isinstance(mans[si + off], dict) else None
        absent = man is None or 'form_mismatch' not in man
        if absent and (not np.any(want != 0)):
            continue
        raise RuntimeError(f'shard {si}: MANIFEST form_mismatch disagrees with games.form_mismatch')

def chunk_episodes(src: ShardSource, split: int, max_rows: int, burn_in: int) -> List[Tuple[Episode, int, int, int]]:
    out = []
    for ep in src.episodes:
        if src.split_of(ep) != split:
            continue
        lo, hi = (ep[3], ep[4])
        if hi - lo <= max_rows:
            out.append((ep, lo, lo, hi))
            continue
        if max_rows <= burn_in:
            raise ValueError('max_seq_rows must exceed burn_in_rows')
        start = lo
        while start < hi:
            a = max(lo, start - burn_in)
            b = min(hi, a + max_rows)
            out.append((ep, a, start, b))
            start = b
    return out

def _round8(n: int) -> int:
    return max(8, -(-int(n) // 8) * 8)

def fixed_tokens() -> int:
    from model_core.nn import schema_sfnet_v1 as S
    return 1 + sum((g.cap for g in S.GROUPS.values() if not g.ragged))

def micro_cost(rows: int, max_ent: int, max_obj: int) -> int:
    return int(rows) * (fixed_tokens() + _round8(max_ent) + _round8(max_obj))

class EpisodeBatches:

    def __init__(self, src: ShardSource, items, tables, cfg: TrainConfig, *, train: bool, epoch: int=0, parity: bool=False, weighting: Optional['RowWeighting']=None) -> None:
        self.src, self.items, self.tables, self.cfg = (src, list(items), tables, cfg)
        self.train, self.parity = (train, parity)
        self.weighting = weighting
        self.tok = [src.token_max(it[0], it[1], it[3]) for it in self.items]
        self.set_epoch(epoch)

    def _fits(self, micro: List[int]) -> bool:
        if len(micro) <= 1:
            return True
        rows = sum((self.items[i][3] - self.items[i][1] for i in micro))
        if rows > self.cfg.micro_rows:
            return False
        cap = self.cfg.max_batch_tokens
        return not cap or micro_cost(rows, max((self.tok[i][0] for i in micro)), max((self.tok[i][1] for i in micro))) <= cap

    def _split(self, step: List[int]) -> List[List[int]]:
        n_rows = {i: self.items[i][3] - self.items[i][1] for i in step}
        pos = {i: k for k, i in enumerate(step)}
        by_size = sorted(step, key=lambda i: (-n_rows[i], pos[i]))
        m = max(1, -(-sum(n_rows.values()) // self.cfg.micro_rows))
        while True:
            bins: List[List[int]] = [[] for _ in range(m)]
            load = [0] * m
            for i in by_size:
                j = min(range(m), key=lambda k: (load[k], k))
                bins[j].append(i)
                load[j] += n_rows[i]
            bins = [sorted(b, key=pos.__getitem__) for b in bins if b]
            if m >= len(step) or all((self._fits(b) for b in bins)):
                return sorted(bins, key=lambda b: pos[b[0]])
            m += 1

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        order = np.arange(len(self.items))
        if self.train:
            np.random.default_rng((self.cfg.seed, epoch)).shuffle(order)
        steps, cur, rows = ([], [], 0)
        for i in order:
            n = self.items[i][3] - self.items[i][1]
            if cur and rows + n > self.cfg.batch_rows:
                steps.append(cur)
                cur, rows = ([], 0)
            cur.append(int(i))
            rows += n
        if cur:
            steps.append(cur)
        self.batches = [self._split(s) for s in steps]

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, b: int) -> List[Dict[str, Any]]:
        from model_core.nn import tokenizer_v7 as TK
        rng = np.random.default_rng((self.cfg.seed, self.epoch, b, 1 if self.train else 2))
        out = []
        for micro in self.batches[b]:
            examples = []
            for i in micro:
                ep, lo, loss_lo, hi = self.items[i]
                arr = self.src.episode(ep, lo, hi)
                if self.train and (not self.parity):
                    draws = TK.draw_train(rng, len(arr.rows), arr.evt, self.tables, self.cfg.pop_null_p)
                else:
                    draws = TK.draw_parity(arr.tag, int(arr.rows['side'][0]), arr.rows, arr.evt, self.tables)
                ex = TK.make_example(arr, draws, self.tables, profile=self.cfg.input_profile, stage_s_base_frac=self.cfg.stage_s_base_frac, fid_exact=self.cfg.fid_exact, fid_inexact=self.cfg.fid_inexact, stage_s_threat_frac=self.cfg.stage_s_threat_frac)
                lm = np.ones(hi - lo, bool)
                lm[:loss_lo - lo] = False
                ex['labels']['loss_mask'] = lm
                if self.weighting is not None:
                    self.weighting.apply(ex['labels'], ep, lo, hi, eval_mode=not self.train)
                if (self.cfg.model or {}).get('cell_mask') and 'cell_legal' in ex['labels']:
                    lab = ex['labels']
                    lab['cell'] = np.where(lab['cell_legal'], lab['cell'], -1)
                examples.append(ex)
            c = TK.collate(examples)
            if self.train and self.cfg.host_index:
                c['host_index'] = host_index(c)
            out.append(c)
        return out

def _row_sel(batch: Dict[str, Any]):
    hx = batch.get('host_index')
    return batch['row']['row_valid'] if hx is None else hx['rv']

def _rows(x, sel):
    from model_core.nn.sf_net import take_rows
    return take_rows(x, sel)

def _flat(batch: Dict[str, Any], section: str, key: str):
    return _rows(batch[section][key], _row_sel(batch))

def _up(x):
    import torch
    return x if x.dtype == torch.float64 else x.float()

def loss_indices(batch: Dict[str, Any]):
    import torch
    hx = batch.get('host_index')
    if hx is not None:
        return (hx['ridx'], hx['pidx'])
    rv = batch['row']['row_valid'].bool()
    cell_rows, play_slot = cell_and_slot(batch)
    ridx = cell_rows[rv].bool().nonzero(as_tuple=True)[0]
    ps = play_slot[rv][ridx].long()
    pidx = ridx[(ps >= 0).nonzero(as_tuple=True)[0]]
    return (ridx, pidx)

def loss_weights(batch: Dict[str, Any], ridx=None, pidx=None) -> Dict[str, Any]:
    import torch
    lab = batch['labels']
    tg = batch.get('targets') or {}
    rv = _row_sel(batch)
    fid = _up(_rows(lab['fid'], rv))
    lm = _up(_rows(lab['loss_mask'], rv)) if 'loss_mask' in lab else torch.ones_like(fid)
    if 'loss_scale' in lab:
        lm = lm * _up(_rows(lab['loss_scale'], rv))
    ok = _up(_rows(lab['policy_ok'], rv)) * lm
    if ridx is None or pidx is None:
        ridx, pidx = loss_indices(batch)
    w: Dict[str, Any] = {}
    w['gate'] = _up(_rows(lab['row_weight'], rv)) * fid * ok
    m_slot = _up(_rows(lab['slot'], rv) >= 0) * ok
    w['slot'] = fid * m_slot
    w['cell'] = (fid * m_slot * _up(_rows(lab['cell'], rv) >= 0))[pidx]
    w['ability'] = fid * _up(_rows(lab['ability'], rv) >= 0) * ok
    if 'value' in tg:
        w['value'] = _up(_rows(lab['row_weight'], rv)) * fid * lm
        w['value_priv'] = w['value']
    if 'aux_opp_next' in tg:
        w['aux_opp_next'] = _up(_rows(tg['aux_opp_next'], rv) >= 0) * fid * lm
    if 'aux_opp_hand' in tg:
        w['aux_opp_hand'] = _up(_rows(tg['aux_opp_hand_mask'], rv)) * fid * lm
    if 'aux_tower_dmg' in tg:
        w['aux_tower_dmg'] = fid * lm
    for key, mkey in (('aux_land', 'aux_land_mask'), ('aux_emerge', 'aux_emerge_mask')):
        if key in tg:
            w[key] = _up(_rows(tg[mkey], rv)) * (fid * lm).unsqueeze(-1)
    if 'aux_threat' in tg:
        w['aux_threat'] = (fid * lm)[ridx]
    return w

def loss_denominators(batch: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v.sum() for k, v in loss_weights(batch).items()}

def compute_losses(out: Dict[str, Any], batch: Dict[str, Any], loss_w: Dict[str, float], dens: Optional[Dict[str, Any]]=None, opp_hand_reduce: str=DEFAULT_OPP_HAND_REDUCE, deferred_checks: Optional[List[Any]]=None) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F
    lab = batch['labels']
    tg = batch.get('targets') or {}
    rv = _row_sel(batch)
    ridx, pidx = loss_indices(batch)
    if dens is not None:
        for key, ref in (('cell_row_index', ridx), ('cell_play_index', pidx)):
            if key not in out or out[key] is ref:
                continue
            if deferred_checks is not None and out[key].shape == ref.shape:
                deferred_checks.append((out[key] != ref).any())
            elif deferred_checks is not None or not torch.equal(out[key], ref):
                raise RuntimeError(f'model {key} differs from loss_indices(batch)')
    ridx = out.get('cell_row_index', ridx)
    pidx = out.get('cell_play_index', pidx)
    W = loss_weights(batch, ridx, pidx)
    eps = 1e-08
    nums: Dict[str, Any] = {}
    zero = _up(out['family']).sum() * 0.0
    fam = _rows(lab['family'], rv).long()
    fam_safe = torch.where(W['gate'] > 0, fam, torch.zeros_like(fam))
    nums['gate'] = (W['gate'] * F.cross_entropy(_up(out['family']), fam_safe, reduction='none')).sum()
    slot = _rows(lab['slot'], rv).long()
    nums['slot'] = (W['slot'] * F.cross_entropy(_up(out['slot']), slot.clamp_min(0), reduction='none')).sum()
    if 'cells' in out and pidx.numel():
        cell = _rows(lab['cell'], rv).long()[pidx]
        nums['cell'] = (W['cell'] * F.cross_entropy(_up(out['cells']), cell.clamp_min(0), reduction='none')).sum()
    else:
        nums['cell'] = zero
    ab = _rows(lab['ability'], rv).long()
    nums['ability'] = (W['ability'] * F.cross_entropy(_up(out['ability']), ab.clamp_min(0), reduction='none')).sum()
    if 'value' in W:
        y = _up(_rows(tg['value'], rv))
        nums['value'] = (W['value'] * (_up(out['value']) - y) ** 2).sum()
        if 'value_priv' in out:
            nums['value_priv'] = (W['value_priv'] * (_up(out['value_priv']) - y) ** 2).sum()
    if 'aux_opp_next' in out and 'aux_opp_next' in W:
        y = _rows(tg['aux_opp_next'], rv).long()
        nums['aux_opp_next'] = (W['aux_opp_next'] * F.cross_entropy(_up(out['aux_opp_next']), y.clamp_min(0), reduction='none')).sum()
    if 'aux_opp_hand' in out and 'aux_opp_hand' in W:
        idx = _rows(tg['aux_opp_hand'], rv).long()
        logits = _up(out['aux_opp_hand'])
        v = logits.shape[-1]
        target = torch.zeros(idx.shape[0], v + 1, device=idx.device, dtype=logits.dtype)
        target.scatter_(1, torch.where(idx >= 0, idx, torch.full_like(idx, v)), 1.0)
        target = target[:, :v]
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
        if opp_hand_reduce == 'class_mean':
            per_row = bce.mean(-1)
        elif opp_hand_reduce == 'sum_hand':
            from model_core.nn import schema_sfnet_v1 as S
            per_row = bce.sum(-1) / S.HAND_SLOTS
        else:
            raise ValueError(f'unknown opp_hand_reduce {opp_hand_reduce!r}')
        nums['aux_opp_hand'] = (W['aux_opp_hand'] * per_row).sum()
    if 'aux_tower_dmg' in out and 'aux_tower_dmg' in W:
        y = _up(_rows(tg['aux_tower_dmg'], rv))
        bce = F.binary_cross_entropy_with_logits(_up(out['aux_tower_dmg']), y, reduction='none').mean((-1, -2))
        nums['aux_tower_dmg'] = (W['aux_tower_dmg'] * bce).sum()
    for key in ('aux_land', 'aux_emerge'):
        if key in out and key in W:
            g = out[key].shape[1]
            y = _up(_rows(tg[key], rv))[:, :g]
            if W[key].shape[1] != g:
                raise RuntimeError(f'{key}: target width {W[key].shape[1]} != output width {g}')
            err = F.smooth_l1_loss(_up(out[key]), y, reduction='none').mean(-1)
            nums[key] = (W[key] * err).sum()
    if 'aux_threat' in out and 'aux_threat' in W:
        ridx = out['cell_row_index']
        y = _up(_rows(tg['aux_threat'], rv)[ridx])
        bce = F.binary_cross_entropy_with_logits(_up(out['aux_threat']), y, reduction='none').mean((-1, -2))
        nums['aux_threat'] = (W['aux_threat'] * bce).sum()
    terms: Dict[str, Any] = {}
    sums: Dict[str, Any] = {}
    for k, num in nums.items():
        den_local = W[k].sum()
        sums[k] = (num, den_local)
        den = dens[k] if dens is not None else den_local
        terms[k] = num / den.clamp_min(eps)
    for k in ('gate', 'slot', 'cell', 'ability'):
        sums.setdefault(k, (zero, zero))
    total = sum((loss_w[k] * v for k, v in terms.items() if loss_w.get(k, 0.0) != 0.0))
    return {'total': total, 'terms': terms, 'sums': sums}

def selection_value(sums: Dict[str, Tuple[float, float]]) -> float:
    total = 0.0
    for k in ('gate', 'slot', 'cell', 'ability'):
        num, den = sums.get(k, (0.0, 0.0))
        total += float(num) / max(float(den), 1e-08)
    return total

class EMA:

    def __init__(self, model, decay: float, foreach: bool=False) -> None:
        import torch
        self.decay = decay
        self.foreach = bool(foreach)
        self.shadow = {k: v.detach().clone().float() if v.is_floating_point() else v.detach().clone() for k, v in model.state_dict().items()}
        self.steps = 0

    def update(self, model) -> None:
        import torch
        self.steps += 1
        d = self.decay
        with torch.no_grad():
            if self.foreach:
                fs, fv = ([], [])
                for k, v in model.state_dict().items():
                    s = self.shadow[k]
                    if v.is_floating_point():
                        fs.append(s)
                        fv.append(v.detach().float())
                    else:
                        s.copy_(v)
                if fs:
                    torch._foreach_mul_(fs, d)
                    torch._foreach_add_(fs, fv, alpha=1.0 - d)
                return
            for k, v in model.state_dict().items():
                s = self.shadow[k]
                if v.is_floating_point():
                    s.mul_(d).add_(v.detach().float(), alpha=1.0 - d)
                else:
                    s.copy_(v)

    def copy_to(self, model) -> None:
        cur = model.state_dict()
        sd = {k: v.to(cur[k].dtype) for k, v in self.shadow.items()}
        model.load_state_dict(sd)

    def state_dict(self) -> Dict[str, Any]:
        return {'decay': self.decay, 'steps': self.steps, 'shadow': self.shadow}

def save_checkpoint(path: Path, model, ema: EMA, cfg: TrainConfig, step: int, metrics: Dict[str, Any], optimizer=None, scaler=None, generation: str='', tables_record: Optional[Dict[str, Any]]=None, resume: Optional[Dict[str, Any]]=None, init: Optional[Dict[str, Any]]=None) -> None:
    import torch
    from model_core.nn import schema_sfnet_v1 as S
    payload = {'format': 'sf-net-v1-ckpt.1', 'schema': S.SCHEMA_ID, 'trainer': TRAINER_VERSION, 'model_config': model.cfg.to_dict(), 'train_config': asdict(cfg), 'step': step, 'metrics': metrics, 'generation': generation, 'model_ema': {k: v.clone() for k, v in ema.shadow.items()}, 'model_raw': model.state_dict(), 'optimizer': optimizer.state_dict() if optimizer is not None else None, 'scaler': scaler.state_dict() if scaler is not None else None, 'schema_describe': S.describe(), 'tables': tables_record, 'python': sys.version, 'numpy': np.__version__, 'torch': torch.__version__, 'resume': resume, 'init': init}
    tmp = path.with_suffix('.tmp')
    torch.save(payload, tmp)
    os.replace(tmp, path)

def load_policy(path: str, device: Any='cpu', packed: bool=False):
    import torch
    from model_core.nn.sf_net import SFNet, SFNetConfig
    ck = torch.load(path, map_location=device, weights_only=False)
    model = SFNet(SFNetConfig.from_dict(ck['model_config']))
    model.load_state_dict({k: v for k, v in ck['model_ema'].items()})
    model.step_encoder.packed = bool(packed)
    return model.to(device).eval()

def apply_speed_settings(model, cfg: 'TrainConfig') -> None:
    se, cd = (model.step_encoder, model.cells)
    se.packed = bool(cfg.pack_tokens)
    se.pad_multiple = int(cfg.pack_multiple) if cfg.pack_tokens else 0
    cd.pad_rows = int(cfg.cell_row_multiple)
    se.compiled = cd.compiled = None
    if cfg.compile_mode:
        from model_core.nn.sf_net import compile_regions
        se.compiled = cd.compiled = compile_regions(cfg.compile_mode, True if cfg.compile_dynamic else False)
    if hasattr(cd, 'p_regions'):
        cd.p_regions = bool(cfg.stage_p_compiled)

def compile_counters() -> Dict[str, int]:
    try:
        from torch._dynamo.utils import counters
        return {'unique_graphs': int(counters['stats'].get('unique_graphs', 0)), 'calls_captured': int(counters['stats'].get('calls_captured', 0))}
    except Exception:
        return {}

def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 22), b''):
            h.update(blk)
    return h.hexdigest()

def _tables_digest_map(rec: Optional[Dict[str, Any]]) -> Optional[Dict[str, str]]:
    if not isinstance(rec, dict):
        return None
    if rec.get('kind') == 'synthetic':
        return {'synthetic': 'synthetic'}
    files = rec.get('files')
    if not isinstance(files, dict):
        return None
    out = {}
    for k, v in files.items():
        sha = v.get('sha256') if isinstance(v, dict) else None
        if not isinstance(sha, str):
            return None
        out[str(k)] = sha
    return out

def warm_start(model, cfg: TrainConfig, tables_record: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    import torch
    from model_core.nn import schema_sfnet_v1 as S
    from model_core.nn.sf_net import SFNetConfig
    path = cfg.init_from
    if not Path(path).is_file():
        raise FileNotFoundError(f'init_from: {path} is not a file')
    sha = file_sha256(path)
    ck = torch.load(path, map_location='cpu', weights_only=False)
    key = {'ema': 'model_ema', 'model': 'model_raw'}[cfg.init_weights]
    if not isinstance(ck, dict) or not isinstance(ck.get(key), dict) or 'model_config' not in ck:
        raise ValueError(f'init_from {path}: not an il_v7 checkpoint with {key!r} and model_config')
    want = model.cfg.to_dict()
    have = SFNetConfig.from_dict(dict(ck['model_config'])).to_dict()
    bad_cfg = [k for k in WARM_START_MODEL_KEYS if want.get(k) != have.get(k)]
    if bad_cfg:
        raise ValueError('init_from: model config differs from the checkpoint in shape/function keys ' + ', '.join((f'{k}: run {want.get(k)!r} vs checkpoint {have.get(k)!r}' for k in bad_cfg)))
    ck_tab, run_tab = (_tables_digest_map(ck.get('tables')), _tables_digest_map(tables_record))
    if ck_tab is None or run_tab is None or ck_tab != run_tab:
        diff = sorted((k for k in set(ck_tab or {}) | set(run_tab or {}) if (ck_tab or {}).get(k) != (run_tab or {}).get(k)))
        raise ValueError(f"init_from: tokenizer-table digests of the checkpoint differ from the run's tables ({(diff if ck_tab is not None else 'checkpoint records no tables')}); the weights were trained on other vocab/table ids")
    sd = ck[key]
    cur = model.state_dict()
    missing = sorted(set(cur) - set(sd))
    unexpected = sorted(set(sd) - set(cur))
    shape = sorted((k for k in set(cur) & set(sd) if tuple(cur[k].shape) != tuple(sd[k].shape)))
    if missing or unexpected or shape:
        raise ValueError(f"init_from {path} ({key}): state dict does not match the model: missing {missing[:8]}{('...' if len(missing) > 8 else '')} ({len(missing)}), unexpected {unexpected[:8]}{('...' if len(unexpected) > 8 else '')} ({len(unexpected)}), shape mismatch {shape[:8]} ({len(shape)})")
    model.load_state_dict({k: v.to(cur[k].dtype) for k, v in sd.items()}, strict=True)
    tolerated = {k: {'run': want.get(k), 'checkpoint': have.get(k)} for k in sorted(set(want) | set(have)) if want.get(k) != have.get(k)}
    return {'path': str(Path(path).resolve()), 'sha256': sha, 'weights': cfg.init_weights, 'source_step': ck.get('step'), 'source_generation': ck.get('generation'), 'source_trainer': ck.get('trainer'), 'source_schema': ck.get('schema'), 'schema': S.SCHEMA_ID, 'source_selection_nll': (ck.get('metrics') or {}).get('selection_nll'), 'model_config_differences': tolerated}

class TrainingLock:

    def __init__(self, data_paths: Sequence[str], generation: str) -> None:
        p = Path(data_paths[0]).resolve()
        if (p / 'MANIFEST.json').exists() and (not (p / 'rows.npy').exists()):
            lock_dir = p.parent
        elif (p / 'rows.npy').exists():
            lock_dir = p.parent
        else:
            lock_dir = p
        self.lock_path = lock_dir / '.training.lock'
        self.holder_dir = lock_dir / '.training.holders'
        self.generation = generation
        self.fh = None
        self.holder: Optional[Path] = None

    def __enter__(self) -> 'TrainingLock':
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.lock_path, 'a+')
        fcntl.flock(self.fh, fcntl.LOCK_SH)
        self.holder_dir.mkdir(exist_ok=True)
        self.holder = self.holder_dir / f'{socket.gethostname()}-{os.getpid()}.json'
        self.holder.write_text(json.dumps({'generation': self.generation, 'pid': os.getpid(), 'host': socket.gethostname(), 'started': time.time()}))
        return self

    def __exit__(self, *exc: Any) -> None:
        if self.holder is not None:
            with contextlib.suppress(FileNotFoundError):
                self.holder.unlink()
        if self.fh is not None:
            fcntl.flock(self.fh, fcntl.LOCK_UN)
            self.fh.close()

def device_setup(force_fp16: bool=False):
    import torch
    if torch.cuda.is_available():
        dev = torch.device('cuda')
        cap = torch.cuda.get_device_capability()
        if cap >= (8, 0) and (not force_fp16):
            return (dev, torch.bfloat16, False)
        return (dev, torch.float16, True)
    return (torch.device('cpu'), torch.float32, False)
REQUIRED_TABLES = ('card_vocab', 'object_vocab', 'object_catalog', 'arrival')

def build_tables(cfg: TrainConfig):
    from model_core.nn.tokenizer_v7 import TokenizerTables, with_input_rules
    t = dict(cfg.tables or {})
    rules = str((cfg.model or {}).get('input_rules', '') or '')
    synthetic = bool(t.pop('synthetic', False))
    known = set(REQUIRED_TABLES) | {'visual_alias', 'ability_costs'}
    unknown = set(t) - known
    if unknown:
        raise ValueError(f'unknown tables keys {sorted(unknown)}')
    if synthetic:
        return with_input_rules(TokenizerTables.synthetic(), rules)
    missing = [k for k in REQUIRED_TABLES if not t.get(k)]
    if cfg.input_profile == 'visual' and (not t.get('visual_alias')):
        missing.append('visual_alias')
    from model_core.nn import schema_sfnet_v1 as _S
    if _S.input_rules(rules)['ability_rule'] == 'tap' and (not t.get('ability_costs')):
        missing.append('ability_costs')
    if missing:
        raise ValueError(f"config tables: {missing} not set. Real training needs the frozen part D files (data/card_vocab_v7.json, object_vocab_v7.json, the object catalog, opp_cmd_arrival_v7.json;). 'tables: {{synthetic: true}}' is for smoke runs on synthetic shards only.")
    return with_input_rules(TokenizerTables.from_files(t['card_vocab'], t['object_vocab'], t['arrival'], t['object_catalog'], t.get('visual_alias'), ability_costs=t.get('ability_costs')), rules)

def verify_tables(tables, src: 'ShardSource') -> Dict[str, Any]:
    pins = src.table_digests()
    kind = tables.source.get('kind')
    if kind == 'synthetic':
        if not src.synthetic or pins:
            raise ValueError("synthetic tokenizer tables on non-synthetic shards (MANIFESTs without 'synthetic': true, or pinning vocab digests); set the part D table files")
        return {'kind': 'synthetic', 'source': dict(tables.source)}
    files = tables.source.get('files', {})
    bad, unpinned = ([], [])
    for logical, rec in files.items():
        sha = rec['sha256']
        want = None
        for alias in [logical] + _table_aliases(rec['path']):
            if alias in pins:
                want = pins[alias]
                break
        if want is None and logical == 'arrival' and (getattr(tables, 'arrival_rule', 'table') == 'batched'):
            unpinned.append(logical)
        elif want is None:
            bad.append(f"{logical} ({Path(rec['path']).name}): not pinned by any MANIFEST")
        elif want != sha:
            bad.append(f"{logical} ({Path(rec['path']).name}): sha256 {sha[:12]} != MANIFEST {want[:12]}")
    if bad:
        raise ValueError('tokenizer tables do not match the data: ' + '; '.join(bad))
    if unpinned:
        return {'kind': 'files', 'files': files, 'unpinned': unpinned}
    return {'kind': 'files', 'files': files}

def cell_and_slot(batch: Dict[str, Any]):
    import torch
    lab = batch['labels']
    tg = batch.get('targets') or {}
    ok = lab['policy_ok'].bool()
    if 'loss_mask' in lab:
        ok = ok & lab['loss_mask'].bool()
    play_slot = torch.where(ok & (lab['slot'] >= 0), lab['slot'], torch.full_like(lab['slot'], -1))
    cell_rows = tg.get('cell_rows')
    if cell_rows is None:
        cell_rows = lab['family'] == 1
    cell_rows = cell_rows.bool() | (play_slot >= 0)
    return (cell_rows, play_slot)

def evaluate(model, loader, device, amp_dtype, loss_w: Dict[str, float], max_batches: int=0, opp_hand_reduce: str=DEFAULT_OPP_HAND_REDUCE) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from model_core.nn import tokenizer_v7 as TK
    from model_core.nn import schema_sfnet_v1 as S
    model.eval()
    acc: Dict[str, List[float]] = {k: [0.0, 0.0] for k in ('gate', 'slot', 'cell', 'ability')}
    strata = {s: {'gate': [0.0, 0.0]} for s in ('action', 'base', 'threat')}
    calib = {s: {'pred': 0.0, 'obs': 0.0} for s in ('base', 'threat')}
    diag = {'slot_top1': [0, 0], 'cell_top1': [0, 0], 'ability_top1': [0, 0], 'joint_top1': [0, 0]}
    auc_scores, auc_labels, auc_w = ([], [], [])
    gate_acc = [0.0, 0.0]
    aux_terms: Dict[str, List[float]] = {}
    n_batches = 0
    acc_w: Dict[str, List[float]] = {k: [0.0, 0.0] for k in acc}
    n_weighted = 0

    def micro_batches():
        for item in loader:
            for nb in item if isinstance(item, (list, tuple)) else [item]:
                yield nb
    with torch.no_grad():
        for nb in micro_batches():
            batch = TK.to_torch(nb, device)
            cell_rows, play_slot = cell_and_slot(batch)
            ctx = torch.autocast(device_type=device.type, dtype=amp_dtype) if amp_dtype != torch.float32 else contextlib.nullcontext()
            with ctx:
                out = model(batch, cell_rows=cell_rows, play_slot=play_slot)
            res = compute_losses(out, batch, loss_w, opp_hand_reduce=opp_hand_reduce)
            for k in acc:
                acc[k][0] += float(res['sums'][k][0])
                acc[k][1] += float(res['sums'][k][1])
            if 'eval_scale' in batch['labels']:
                lab_w = {k: v for k, v in batch['labels'].items() if k != 'eval_scale'}
                lab_w['loss_scale'] = batch['labels']['eval_scale']
                res_w = compute_losses(out, {**batch, 'labels': lab_w}, loss_w, opp_hand_reduce=opp_hand_reduce)
                for k in acc_w:
                    acc_w[k][0] += float(res_w['sums'][k][0])
                    acc_w[k][1] += float(res_w['sums'][k][1])
                n_weighted += 1
            for k, v in res['terms'].items():
                aux_terms.setdefault(k, []).append(float(v))
            lab = batch['labels']
            rv = batch['row']['row_valid']
            fam = lab['family'][rv]
            fid = lab['fid'][rv].float()
            lm = lab.get('loss_mask', torch.ones_like(lab['fid']).bool())[rv].float()
            okr = lab['policy_ok'][rv].float() * lm
            w = lab['row_weight'][rv].float() * fid * okr
            ce = F.cross_entropy(out['family'].float(), torch.where(okr > 0, fam, torch.zeros_like(fam)), reduction='none')
            stratum = lab['stratum'][rv]
            for si, sn in ((0, 'action'), (1, 'base'), (2, 'threat')):
                m = (stratum == si).float() * w
                strata[sn]['gate'][0] += float((m * ce).sum())
                strata[sn]['gate'][1] += float(m.sum())
            lf = out['family'].double()
            odds = torch.exp(lf[:, 1] - lf[:, 0]) + torch.where(out['ability_avail'], torch.exp(lf[:, 2] - lf[:, 0]), torch.zeros_like(lf[:, 0]))
            threat = lab['threat'][rv]
            is_wait = fam == 0
            for tv, sn in ((0, 'base'), (1, 'threat')):
                mw = is_wait & (threat == tv) & (okr > 0)
                calib[sn]['pred'] += float((w.double()[mw] * odds[mw]).sum())
                ma = ~is_wait & (threat == tv) & (okr > 0)
                calib[sn]['obs'] += float((fid * lm)[ma].sum())
            p_act = 1.0 - F.softmax(out['family'].float(), -1)[:, 0]
            auc_scores.append(p_act.cpu().numpy())
            auc_labels.append((fam != 0).cpu().numpy())
            auc_w.append(w.cpu().numpy())
            pred = out['family'].argmax(-1)
            gate_acc[0] += float((w * (pred == fam).float()).sum())
            gate_acc[1] += float(w.sum())
            slot = lab['slot'][rv]
            ms = slot >= 0
            diag['slot_top1'][0] += int((out['slot'].argmax(-1)[ms] == slot[ms]).sum())
            diag['slot_top1'][1] += int(ms.sum())
            if 'cells' in out and out['cell_play_index'].numel():
                ci = out['cell_play_index']
                cl = lab['cell'][rv][ci]
                hit = out['cells'].argmax(-1) == cl
                diag['cell_top1'][0] += int(hit.sum())
                diag['cell_top1'][1] += int(ci.numel())
                sh = out['slot'].argmax(-1)[ci] == slot[ci]
                diag['joint_top1'][0] += int((hit & sh).sum())
                diag['joint_top1'][1] += int(ci.numel())
            ab = lab['ability'][rv]
            ma = ab >= 0
            diag['ability_top1'][0] += int((out['ability'].argmax(-1)[ma] == ab[ma]).sum())
            diag['ability_top1'][1] += int(ma.sum())
            n_batches += 1
            if max_batches and n_batches >= max_batches:
                break
    sel = selection_value({k: (v[0], v[1]) for k, v in acc.items()})
    s = np.concatenate(auc_scores) if auc_scores else np.zeros(0)
    y = np.concatenate(auc_labels) if auc_labels else np.zeros(0, bool)
    ww = np.concatenate(auc_w) if auc_w else np.zeros(0)
    report = {'selection_nll': sel, 'terms': {k: v[0] / max(v[1], 1e-08) for k, v in acc.items()}, 'gate_nll_by_stratum': {k: v['gate'][0] / max(v['gate'][1], 1e-08) for k, v in strata.items()}, 'calibration': {k: {'pred': v['pred'], 'obs': v['obs'], 'ratio': v['pred'] / v['obs'] if v['obs'] > 0 else float('nan'), 'flag': bool(v['obs'] > 0 and abs(v['pred'] / v['obs'] - 1.0) > 0.05)} for k, v in calib.items()}, 'gate_auc': weighted_auc(s, y, ww), 'gate_acc': gate_acc[0] / max(gate_acc[1], 1e-08), 'diag': {k: v[0] / max(v[1], 1) for k, v in diag.items()}, 'aux_terms': {k: float(np.mean(v)) for k, v in aux_terms.items()}, 'batches': n_batches}
    if n_weighted:
        report['weighted'] = {'selection_nll': selection_value({k: (v[0], v[1]) for k, v in acc_w.items()}), 'terms': {k: v[0] / max(v[1], 1e-08) for k, v in acc_w.items()}, 'micro_batches': n_weighted}
    return report

def gate_bias_from_calibration(calibration: Dict[str, Dict[str, float]], current: Optional[Sequence[Sequence[float]]]=None) -> List[List[float]]:
    out = [list(map(float, r)) for r in (current if current is not None else [[0.0] * 3, [0.0] * 3])]
    for si, sn in ((0, 'base'), (1, 'threat')):
        c = calibration.get(sn) or {}
        pred, obs = (float(c.get('pred', 0.0)), float(c.get('obs', 0.0)))
        if pred > 0 and obs > 0 and math.isfinite(pred) and math.isfinite(obs):
            d = math.log(obs / pred)
            out[si][1] += d
            out[si][2] += d
    return out

def fit_gate_bias(family_logits: np.ndarray, family: np.ndarray, threat: np.ndarray, weight: np.ndarray, obs_weight: np.ndarray, ability_avail: np.ndarray) -> List[List[float]]:
    lf = np.asarray(family_logits, np.float64)
    fam = np.asarray(family).astype(np.int64)
    thr = np.asarray(threat).astype(np.int64)
    w = np.asarray(weight, np.float64)
    wo = np.asarray(obs_weight, np.float64)
    odds = np.exp(lf[:, 1] - lf[:, 0]) + np.where(np.asarray(ability_avail, bool), np.exp(lf[:, 2] - lf[:, 0]), 0.0)
    cal = {}
    for tv, sn in ((0, 'base'), (1, 'threat')):
        mw = (fam == 0) & (thr == tv) & (w > 0)
        ma = (fam != 0) & (thr == tv) & (w > 0)
        cal[sn] = {'pred': float((w[mw] * odds[mw]).sum()), 'obs': float(wo[ma].sum())}
    return gate_bias_from_calibration(cal)

def fit_gate_bias_on_loader(model, loader, device, amp_dtype, loss_w: Dict[str, float], max_batches: int=0) -> Dict[str, Any]:
    before = evaluate(model, loader, device, amp_dtype, loss_w, max_batches=max_batches)
    bias = gate_bias_from_calibration(before['calibration'], model.cfg.gate_bias)
    model.cfg.gate_bias = bias
    after = evaluate(model, loader, device, amp_dtype, loss_w, max_batches=max_batches)
    return {'gate_bias': bias, 'before': before['calibration'], 'after': after['calibration'], 'gate_nll_before': before['gate_nll_by_stratum'], 'gate_nll_after': after['gate_nll_by_stratum']}

def set_gate_bias(ckpt_in: str, bias: Optional[Sequence[Sequence[float]]], ckpt_out: str) -> Dict[str, Any]:
    import torch
    from model_core.nn.sf_net import SFNetConfig
    ck = torch.load(ckpt_in, map_location='cpu', weights_only=False)
    mc = dict(ck['model_config'])
    mc['gate_bias'] = None if bias is None else [list(map(float, r)) for r in bias]
    SFNetConfig.from_dict(mc)
    ck['model_config'] = mc
    ck.setdefault('history_gate_bias', []).append(mc['gate_bias'])
    tmp = Path(ckpt_out).with_suffix('.tmp')
    torch.save(ck, tmp)
    os.replace(tmp, ckpt_out)
    return mc

def weighted_auc(score: np.ndarray, label: np.ndarray, w: np.ndarray) -> float:
    if len(score) == 0 or label.all() or (~label).all():
        return float('nan')
    o = np.argsort(score, kind='stable')
    s, y, ww = (score[o], label[o], w[o])
    wn = np.where(~y, ww, 0.0)
    wp = np.where(y, ww, 0.0)
    cum_neg = np.cumsum(wn) - wn
    return float((wp * (cum_neg + 0.5 * wn)).sum() / max(wp.sum() * wn.sum(), 1e-12))

def lr_at(step: int, cfg: TrainConfig, total_steps: Optional[int]=None) -> float:
    total = int(total_steps) if total_steps else cfg.max_steps
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    prog = min(1.0, (step - cfg.warmup_steps) / max(1, total - cfg.warmup_steps))
    return cfg.lr * (cfg.min_lr_frac + (1 - cfg.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * prog)))

def _loader_worker_init(_worker_id: int) -> None:
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)

def make_loader(ds, num_workers: int, start: int=0, prefetch: int=4):
    import torch
    return torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=num_workers, sampler=range(int(start), len(ds)), generator=torch.Generator().manual_seed(0), worker_init_fn=_loader_worker_init if num_workers else None, pin_memory=torch.cuda.is_available(), persistent_workers=False, prefetch_factor=int(prefetch) if num_workers else None)

def cap_val_items(src: 'ShardSource', items, max_games: int):
    if not max_games:
        return list(items)

    def key(si: int, gi: int) -> bytes:
        try:
            tag = bytes(src.shards[si]['games']['replay_id'][gi])
        except (AttributeError, KeyError, IndexError, TypeError, ValueError):
            tag = f'{si}:{gi}'.encode()
        return hashlib.sha256(tag).digest()
    games = sorted({(it[0][0], it[0][1]) for it in items}, key=lambda g: (key(*g), g))
    keep = set(games[:int(max_games)])
    return [it for it in items if (it[0][0], it[0][1]) in keep]

def _tag_text(src: 'ShardSource', si: int, gi: int) -> str:
    return bytes(src.shards[si]['games']['replay_id'][gi]).rstrip(b'\x00').decode('ascii', 'replace').strip()

def pinned_val_items(src: 'ShardSource', items, games_file: str, max_games: int=0):
    raw = Path(games_file).read_bytes()
    want = {ln.split('#')[0].strip() for ln in raw.decode('ascii').splitlines()} - {''}
    if max_games and len(want) > int(max_games):
        raise ValueError(f'val_games_file lists {len(want)} games > val_max_games {max_games}')
    tag = {}
    for it in items:
        g = (it[0][0], it[0][1])
        if g not in tag:
            tag[g] = _tag_text(src, *g)
    found = {t for t in tag.values() if t in want}
    if found != want:
        miss = sorted(want - found)
        raise ValueError(f'val_games_file: {len(miss)} listed games are not val games of this generation (first {miss[:3]})')
    keep = {g for g, t in tag.items() if t in want}
    return ([it for it in items if (it[0][0], it[0][1]) in keep], hashlib.sha256(raw).hexdigest())

def friendly_population_ids() -> FrozenSet[int]:
    from model_core.v7 import vocab as V
    ids = frozenset((i for i, name in enumerate(V.POPULATIONS) if name == FRIENDLY_POPULATION))
    if not ids or FRIENDLY_POPULATION not in {r['population'] for r in V.POPULATION_RULES}:
        raise RuntimeError(f'vocab has no {FRIENDLY_POPULATION!r} population')
    return ids

def friendly_games(src: 'ShardSource') -> set:
    from model_core.v7 import vocab as V
    ids = np.asarray(sorted(friendly_population_ids()), dtype=np.int64)
    out = set()
    for si, t in enumerate(src.shards):
        pop = np.asarray(t['games']['population'], dtype=np.int64)
        if pop.size and (int(pop.min()) < 0 or int(pop.max()) >= len(V.POPULATIONS)):
            raise ValueError(f'shard {si}: GAME.population outside 0..{len(V.POPULATIONS) - 1}')
        out.update(((si, int(gi)) for gi in np.flatnonzero(np.isin(pop, ids))))
    return out

def listed_games(src: 'ShardSource', games_file: str) -> Tuple[set, int, str]:
    raw = Path(games_file).read_bytes()
    want = {ln.split('#')[0].strip() for ln in raw.decode('ascii').splitlines()} - {''}
    out = set()
    for si, t in enumerate(src.shards):
        for gi in range(len(t['games']['replay_id'])):
            if _tag_text(src, si, gi) in want:
                out.add((si, gi))
    return (out, len(want), hashlib.sha256(raw).hexdigest())

def drop_games(items, games: set) -> Tuple[List[Any], Dict[str, int]]:
    kept, gone, n_items, n_rows = ([], set(), 0, 0)
    for it in items:
        g = (it[0][0], it[0][1])
        if g in games:
            gone.add(g)
            n_items += 1
            n_rows += int(it[3] - it[2])
        else:
            kept.append(it)
    return (kept, {'games': len(gone), 'items': n_items, 'rows': n_rows})
SKILL_WEIGHTS_SCHEMA = 'il-v7-skill-weights'

def load_skill_weights(path: str, sha256_pin: str='') -> Tuple[Dict[bytes, Tuple[float, float]], Dict[str, Any]]:
    p = Path(path)
    sha = file_sha256(str(p))
    if sha256_pin and sha != sha256_pin:
        raise ValueError(f'skill_weights_file {p}: sha256 {sha[:12]} != pinned skill_weights_sha256 {sha256_pin[:12]}')
    doc = json.loads(p.read_text())
    if doc.get('schema') != SKILL_WEIGHTS_SCHEMA:
        raise ValueError(f"skill_weights_file {p}: schema {doc.get('schema')!r} != {SKILL_WEIGHTS_SCHEMA!r}")
    out: Dict[bytes, Tuple[float, float]] = {}
    for rid, w in doc['sides'].items():
        if len(w) != 2:
            raise ValueError(f'skill_weights_file {p}: {rid}: want 2 side weights, got {w!r}')
        a, b = (float(w[0]), float(w[1]))
        if not (math.isfinite(a) and math.isfinite(b) and (a >= 0) and (b >= 0)):
            raise ValueError(f'skill_weights_file {p}: {rid}: weights must be finite and >= 0: {w!r}')
        out[str(rid).encode()] = (a, b)
    prov = doc.get('provenance') or {}
    return (out, {'file': str(p.resolve()), 'sha256': sha, 'games_in_file': len(out), 'generation_of_file': prov.get('generation'), 'db_sha256': prov.get('db_sha256'), 'tier_weights': prov.get('tier_weights')})

def afk_tail_starts(kind: np.ndarray, tick: np.ndarray, row_lo: np.ndarray, row_hi: np.ndarray, real_end: np.ndarray, min_ticks: int) -> np.ndarray:
    kind = np.asarray(kind)
    tick = np.asarray(tick, dtype=np.int64)
    lo = np.asarray(row_lo, dtype=np.int64)
    hi = np.asarray(row_hi, dtype=np.int64)
    re = np.asarray(real_end, dtype=np.int64)[:, None]
    n = len(kind)
    act = (kind == 1) | (kind == 2)
    pm = np.maximum.accumulate(np.where(act, np.arange(n, dtype=np.int64), -1)) if n else np.zeros(0, np.int64)
    nonempty = hi > lo
    last = np.where(nonempty, pm[np.clip(hi - 1, 0, max(n - 1, 0))] if n else -1, -1)
    has = nonempty & (last >= lo)
    ref = np.where(has, tick[np.clip(last, 0, max(n - 1, 0))] if n else 0, 0)
    tail = nonempty & (re > 0) & (re - ref >= int(min_ticks))
    return np.where(tail, np.where(has, last + 1, lo), hi)

class RowWeighting:

    def __init__(self, src: 'ShardSource', skill_file: str='', afk_tail_ticks: int=0, sha256_pin: str='') -> None:
        self.afk_tail_ticks = int(afk_tail_ticks)
        self.skill: Optional[Dict[str, Any]] = None
        self.side_w: Optional[List[np.ndarray]] = None
        self.found: Optional[List[np.ndarray]] = None
        self.tail_lo: Optional[List[np.ndarray]] = None
        if skill_file:
            table, self.skill = load_skill_weights(skill_file, sha256_pin)
            self.side_w, self.found = ([], [])
            for t in src.shards:
                rid = t['games']['replay_id']
                w = np.ones((len(rid), 2), np.float32)
                f = np.zeros(len(rid), bool)
                for gi in range(len(rid)):
                    v = table.get(bytes(rid[gi]))
                    if v is not None:
                        w[gi] = v
                        f[gi] = True
                self.side_w.append(w)
                self.found.append(f)
        if self.afk_tail_ticks:
            self.tail_lo = []
            for t in src.shards:
                r, g = (t['rows'], t['games'])
                self.tail_lo.append(afk_tail_starts(np.asarray(r['kind']), np.asarray(r['tick']), np.asarray(g['row_lo']), np.asarray(g['row_hi']), np.asarray(g['real_end']), self.afk_tail_ticks))

    @classmethod
    def build(cls, src: 'ShardSource', skill_file: str='', afk_tail_ticks: int=0, sha256_pin: str='') -> Optional['RowWeighting']:
        return cls(src, skill_file, afk_tail_ticks, sha256_pin) if skill_file or afk_tail_ticks else None

    def side_weight(self, ep: Episode) -> float:
        return 1.0 if self.side_w is None else float(self.side_w[ep[0]][ep[1], ep[2]])

    def tail_start(self, ep: Episode) -> int:
        return int(ep[4]) if self.tail_lo is None else int(self.tail_lo[ep[0]][ep[1], ep[2]])

    def apply(self, labels: Dict[str, np.ndarray], ep: Episode, lo: int, hi: int, eval_mode: bool) -> None:
        n = hi - lo
        k = min(max(self.tail_start(ep) - lo, 0), n)
        if eval_mode:
            sc = np.full(n, self.side_weight(ep), np.float32)
            sc[k:] = 0.0
            labels['eval_scale'] = sc
            return
        if k < n:
            lm = labels['loss_mask'].copy()
            lm[k:] = False
            labels['loss_mask'] = lm
        if self.side_w is not None:
            labels['loss_scale'] = np.full(n, self.side_weight(ep), np.float32)

    def record(self, items) -> Dict[str, Any]:
        rec: Dict[str, Any] = {}
        games = {(it[0][0], it[0][1]) for it in items}
        if self.skill is not None:
            miss = {g for g in games if not self.found[g[0]][g[1]]}
            rows_w: Dict[str, int] = collections.Counter()
            tot = wsum = 0.0
            for it in items:
                w = self.side_weight(it[0])
                n = int(it[3] - it[2])
                rows_w[repr(round(w, 6))] += n
                tot += n
                wsum += w * n
            rec['skill_weights'] = {**self.skill, 'games': len(games), 'games_missing': len(miss), 'games_missing_weight': 1.0, 'loss_rows': int(tot), 'mean_row_weight': wsum / tot if tot else None, 'loss_rows_by_weight': dict(sorted(rows_w.items()))}
        if self.tail_lo is not None:
            eps = {it[0] for it in items}
            tail_eps = sum((1 for e in eps if self.tail_start(e) < e[4]))
            no_act = sum((1 for e in eps if self.tail_start(e) == e[3] and e[4] > e[3]))
            zeroed = sum((max(0, int(it[3]) - max(int(it[2]), self.tail_start(it[0]))) for it in items))
            rows = sum((int(it[3] - it[2]) for it in items))
            rec['afk_tail'] = {'ticks': self.afk_tail_ticks, 'episodes': len(eps), 'tail_episodes': tail_eps, 'no_action_episodes': no_act, 'loss_rows': rows, 'loss_rows_zeroed': zeroed, 'zeroed_frac': zeroed / rows if rows else None}
        return rec

def _grad_stats(gns: Sequence[float], clip: float) -> Dict[str, Any]:
    a = np.asarray(gns, dtype=np.float64)
    fin = a[np.isfinite(a)]
    if not len(fin):
        return {'n': int(len(a)), 'nonfinite': int(len(a))}
    return {'n': int(len(a)), 'median': float(np.median(fin)), 'p90': float(np.percentile(fin, 90)), 'clipped_frac': float((fin > clip).mean()) if clip and clip > 0 else 0.0, 'nonfinite': int(len(a) - len(fin))}

def cuda_alloc_setup(cfg: TrainConfig) -> Dict[str, Any]:
    import torch
    before = bool(torch.cuda.is_available() and torch.cuda.is_initialized())
    if cfg.cuda_alloc_conf:
        os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', cfg.cuda_alloc_conf)
    return {'PYTORCH_CUDA_ALLOC_CONF': os.environ.get('PYTORCH_CUDA_ALLOC_CONF', ''), 'initialised_before': before}

def _expandable_active() -> Optional[bool]:
    import torch
    if not torch.cuda.is_available():
        return None
    try:
        segs = torch.cuda.memory_snapshot()
        flags = [s.get('is_expandable') for s in segs if 'is_expandable' in s]
        return bool(flags) and all(flags)
    except Exception:
        return None

def make_optimizer(model, cfg: TrainConfig, device):
    import torch
    groups = model.param_groups(cfg.weight_decay, cfg.lr_mult or None)
    if cfg.adamw_impl == 'fused':
        kw: Dict[str, Any] = {'fused': True}
    elif cfg.adamw_impl == 'foreach':
        kw = {'foreach': True, 'fused': False}
    else:
        kw = {'fused': device.type == 'cuda'}
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=cfg.betas, **kw)

def host_index(batch: Dict[str, Any]) -> Dict[str, Any]:
    import torch
    from model_core.nn import tokenizer_v7 as TK
    from model_core.nn.sf_net import StepEncoder
    lab, tg = (batch['labels'], batch.get('targets') or {})
    sub = TK.to_torch({'row': {'row_valid': batch['row']['row_valid']}, 'labels': {k: lab[k] for k in ('policy_ok', 'loss_mask', 'slot', 'family') if k in lab}, 'targets': {k: tg[k] for k in ('cell_rows',) if k in tg}, 'groups': {n: {'valid': g['valid']} for n, g in batch['groups'].items()}}, 'cpu')
    rv = sub['row']['row_valid'].bool()
    ridx, pidx = loss_indices(sub)
    cell_rows, play_slot = cell_and_slot(sub)
    ps = play_slot[rv][ridx].long()
    pidx_local = (ps >= 0).nonzero(as_tuple=True)[0]
    return {'rv': rv.reshape(-1).nonzero(as_tuple=True)[0], 'ridx': ridx, 'pidx': ridx[pidx_local], 'pidx_local': pidx_local, 'step': StepEncoder.host_index({n: g['valid'][rv] for n, g in sub['groups'].items()})}

def total_train_steps(cfg: TrainConfig, steps_per_epoch: int) -> int:
    if cfg.max_epochs and cfg.max_epochs > 0:
        return max(1, int(math.ceil(cfg.max_epochs * steps_per_epoch - 1e-09)))
    return int(cfg.max_steps)

def _config_diff(a: Dict[str, Any], b: Dict[str, Any]) -> List[str]:
    skip = set(RESUME_FREE_KEYS) | {'tables'}
    keys = (set(a) | set(b)) - skip
    norm = lambda v: json.loads(json.dumps(v, default=str))
    dflt = asdict(TrainConfig())
    get = lambda d, k: d[k] if k in d else dflt.get(k)
    return sorted((k for k in keys if norm(get(a, k)) != norm(get(b, k))))

class _StopFlag:

    def __init__(self) -> None:
        self.signum: Optional[int] = None
        self._old: Dict[int, Any] = {}

    def _handle(self, signum, _frame) -> None:
        import signal
        if self.signum is not None and signum == signal.SIGINT:
            raise KeyboardInterrupt
        self.signum = int(signum)

    def __enter__(self) -> '_StopFlag':
        import signal
        import threading
        if threading.current_thread() is threading.main_thread():
            for s in (signal.SIGINT, signal.SIGTERM):
                self._old[s] = signal.signal(s, self._handle)
        return self

    def __exit__(self, *exc: Any) -> None:
        import signal
        for s, h in self._old.items():
            signal.signal(s, h)

def _link_replace(src: Path, dst: Path) -> None:
    tmp = dst.with_name(dst.name + '.lnk')
    with contextlib.suppress(FileNotFoundError):
        tmp.unlink()
    os.link(src, tmp)
    os.replace(tmp, dst)

def train(cfg: TrainConfig, data: Sequence[str], out_dir: str, *, log=print, benchmark_steps: int=0, resume: bool=False) -> Dict[str, Any]:
    import torch
    from model_core.nn import tokenizer_v7 as TK
    from model_core.nn.sf_net import SFNet, SFNetConfig, count_parameters
    alloc = cuda_alloc_setup(cfg)
    tables = build_tables(cfg)
    rd = resolve_data(data)
    out = Path(out_dir)
    with TrainingLock(data, rd.generation) as lock, _StopFlag() as stop:
        src, gen_id = ShardSource.open(data, rd)
        tables_record = verify_tables(tables, src)
        out.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        device, amp_dtype, use_scaler = device_setup(cfg.force_fp16)
        mcfg = SFNetConfig.from_dict(cfg.model)
        model = SFNet(mcfg).to(device)
        apply_speed_settings(model, cfg)
        if not cfg.aux_opp_hand_prior_bias:
            with torch.no_grad():
                model.aux_opp_hand[-1].bias.zero_()
        n_params = count_parameters(model)
        init_record: Optional[Dict[str, Any]] = None
        if cfg.init_from and (not resume):
            init_record = warm_start(model, cfg, tables_record)
        opt = make_optimizer(model, cfg, device)
        scaler = torch.amp.GradScaler('cuda') if use_scaler else None
        ema = EMA(model, cfg.ema_decay, foreach=cfg.ema_foreach)
        train_items = chunk_episodes(src, 0, cfg.max_seq_rows, cfg.burn_in_rows)
        val_all = val_listed = chunk_episodes(src, 1, cfg.max_seq_rows, cfg.burn_in_rows)
        friendly_record: Optional[Dict[str, Any]] = None
        fr: set = set()
        if cfg.exclude_friendly:
            fr = friendly_games(src)
            train_items, d_train = drop_games(train_items, fr)
            val_all, d_val = drop_games(val_all, fr)
            friendly_record = {'population': FRIENDLY_POPULATION, 'population_ids': sorted(friendly_population_ids()), 'games_in_source': len(fr), 'train': d_train, 'val': d_val}
        excl_record: Optional[Dict[str, Any]] = None
        ex: set = set()
        if cfg.exclude_games_file:
            ex, ex_listed, ex_sha = listed_games(src, cfg.exclude_games_file)
            train_items, d_train = drop_games(train_items, ex)
            val_all, d_val = drop_games(val_all, ex)
            excl_record = {'file': cfg.exclude_games_file, 'sha256': ex_sha, 'listed': ex_listed, 'games_in_source': len(ex), 'train': d_train, 'val': d_val}
        val_pin = None
        if cfg.val_games_file:
            val_items, val_pin = pinned_val_items(src, val_listed, cfg.val_games_file, cfg.val_max_games)
            if friendly_record is not None:
                n_listed = len({(it[0][0], it[0][1]) for it in val_items})
                val_items, d_pin = drop_games(val_items, fr)
                friendly_record['val_games_file'] = {'listed': n_listed, 'dropped': d_pin['games'], 'kept': n_listed - d_pin['games']}
            if excl_record is not None:
                n_listed = len({(it[0][0], it[0][1]) for it in val_items})
                val_items, d_pin = drop_games(val_items, ex)
                excl_record['val_games_file'] = {'listed': n_listed, 'dropped': d_pin['games'], 'kept': n_listed - d_pin['games']}
        else:
            val_items = cap_val_items(src, val_all, cfg.val_max_games)
        train_w = RowWeighting.build(src, cfg.skill_weights_file, cfg.afk_tail_ticks, cfg.skill_weights_sha256)
        if (cfg.eval_skill_weights_file, cfg.eval_afk_tail_ticks) == (cfg.skill_weights_file, cfg.afk_tail_ticks):
            eval_w = train_w
        else:
            eval_w = RowWeighting.build(src, cfg.eval_skill_weights_file, cfg.eval_afk_tail_ticks)
        train_ds = EpisodeBatches(src, train_items, tables, cfg, train=True, weighting=train_w)
        val_ds = EpisodeBatches(src, val_items, tables, cfg, train=False, weighting=eval_w)
        steps_per_epoch = len(train_ds)
        total_steps = total_train_steps(cfg, steps_per_epoch)
        run_steps = int(benchmark_steps) if benchmark_steps else total_steps
        n_micro = [len(b) for b in train_ds.batches]
        over = 0
        if cfg.max_batch_tokens:
            for stp in train_ds.batches:
                for m in stp:
                    rows = sum((train_items[i][3] - train_items[i][1] for i in m))
                    if micro_cost(rows, max((train_ds.tok[i][0] for i in m)), max((train_ds.tok[i][1] for i in m))) > cfg.max_batch_tokens:
                        over += 1
        info = {'params': n_params, 'device': str(device), 'amp': str(amp_dtype), 'scaler': use_scaler, 'train_items': len(train_items), 'val_items': len(val_items), 'val_items_all': len(val_all), 'val_games': len({(it[0][0], it[0][1]) for it in val_items}), 'train_rows': int(sum((it[3] - it[2] for it in train_items))), 'steps_per_epoch': steps_per_epoch, 'total_steps': total_steps, 'run_steps': run_steps, 'generation': gen_id, 'lock': str(lock.lock_path), 'cuda_alloc': alloc, 'batch_rows': cfg.batch_rows, 'micro_batch_rows': cfg.micro_rows, 'max_batch_tokens': cfg.max_batch_tokens, 'over_token_cap_micro': over, 'micro_per_step': {'mean': float(np.mean(n_micro)) if n_micro else 0.0, 'max': int(max(n_micro, default=0))}, 'tables': tables_record, 'val_games_file': cfg.val_games_file or None, 'val_games_file_sha256': val_pin}
        if friendly_record is not None:
            info['exclude_friendly'] = friendly_record
        if excl_record is not None:
            info['exclude_games'] = excl_record
        if train_w is not None:
            info['row_weighting'] = train_w.record(train_items)
        if eval_w is not None:
            info['eval_row_weighting'] = eval_w.record(val_items)
        if cfg.lr_mult:
            info['lr_mult_groups'] = [{'lr_mult': g['lr_mult'], 'weight_decay': g['weight_decay'], 'params': len(g['params']), 'numel': int(sum((p.numel() for p in g['params'])))} for g in opt.param_groups]
        st: Dict[str, Any] = {'step': 0, 'epoch': 0, 'pos': 0, 'best': [], 'history': [], 'es_best': None, 'es_best_step': None, 'es_bad': 0, 'train_s': 0.0, 'eval_s': 0.0, 'rows': 0, 'gn': [], 'resumes': []}
        last_path = out / RESUME_FILE
        if resume:
            if not last_path.exists():
                raise FileNotFoundError(f'--resume: {last_path} does not exist')
            ck = torch.load(last_path, map_location='cpu', weights_only=False)
            if not ck.get('resume'):
                raise ValueError(f'{last_path} holds no resume state')
            diff = _config_diff(asdict(cfg), ck['train_config'])
            if diff:
                raise ValueError(f'--resume: config differs from the checkpoint in {diff}')
            if ck.get('generation') != gen_id:
                raise ValueError(f"--resume: generation {gen_id} != checkpoint {ck.get('generation')}")
            if json.dumps(ck.get('tables'), sort_keys=True, default=str) != json.dumps(tables_record, sort_keys=True, default=str):
                raise ValueError('--resume: table digests differ from the checkpoint')
            model.load_state_dict(ck['model_raw'])
            ema.shadow = {k: v.to(device) for k, v in ck['model_ema'].items()}
            opt.load_state_dict(ck['optimizer'])
            if scaler is not None and ck.get('scaler') is not None:
                scaler.load_state_dict(ck['scaler'])
            r = ck['resume']
            if int(r['total_steps']) != total_steps:
                raise ValueError(f"--resume: total steps {total_steps} != checkpoint {r['total_steps']}")
            st.update({k: r[k] for k in st if k in r})
            ema.steps = int(r.get('ema_steps', st['step']))
            torch.set_rng_state(r['rng_torch'])
            if device.type == 'cuda' and r.get('rng_cuda') is not None:
                torch.cuda.set_rng_state_all(r['rng_cuda'])
            np.random.set_state(r['rng_numpy'])
            st['resumes'] = list(st['resumes']) + [int(st['step'])]
            init_record = ck.get('init')
            del ck
        info['resumed_from'] = st['resumes'][-1] if st['resumes'] else None
        info['init'] = init_record
        log(json.dumps({'event': 'start', **info}, default=str))
        (out / ('run.json' if not resume else f"run-resume-{st['step']:07d}.json")).write_text(json.dumps({'config': asdict(cfg), 'info': info}, indent=1, default=str))

        def resume_state() -> Dict[str, Any]:
            return {**{k: st[k] for k in st}, 'total_steps': total_steps, 'ema_steps': ema.steps, 'rng_torch': torch.get_rng_state(), 'rng_cuda': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None, 'rng_numpy': np.random.get_state()}
        if cfg.eval_at_start and (not resume) and (not benchmark_steps) and (st['step'] == 0) and len(val_ds):
            _eval_and_save(model, ema, val_ds, cfg, device, amp_dtype, 0, out, st, opt, scaler, gen_id, log, tables_record, resume_state, init_record)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        t_bench0 = None
        rows_bench = 0
        stop_reason: Optional[str] = None
        t_last = time.time()
        eval_in_iv = 0.0
        rows_since = 0
        gn_buf: List[Any] = []
        defer = cfg.defer_stats
        pend_bad: List[Tuple[int, Any]] = []
        pend_chk: List[Any] = []

        def flush_checks() -> None:
            if not pend_bad and (not pend_chk):
                return
            flags = torch.stack([f for _, f in pend_bad] + pend_chk).cpu().tolist()
            bad = [stp for (stp, _), f in zip(pend_bad, flags) if f]
            chk = any(flags[len(pend_bad):])
            pend_bad.clear()
            pend_chk.clear()
            if bad:
                raise FloatingPointError(f"non-finite loss at step {bad[0]} (defer_stats: detected at step {st['step']})")
            if chk:
                raise RuntimeError('model cell_row_index / cell_play_index differs from loss_indices(batch)')
        while st['step'] < run_steps and stop_reason is None:
            train_ds.set_epoch(st['epoch'])
            loader = make_loader(train_ds, cfg.num_workers, start=st['pos'], prefetch=cfg.loader_prefetch)
            for micro in loader:
                model.train()
                step = st['step']
                micro = micro if isinstance(micro, (list, tuple)) else [micro]
                batches = [TK.to_torch(nb, device) for nb in micro]
                dens: Dict[str, Any] = {}
                for b in batches:
                    for k, v in loss_denominators(b).items():
                        dens[k] = dens[k] + v if k in dens else v
                lr_now = lr_at(step, cfg, total_steps)
                for gp in opt.param_groups:
                    gp['lr'] = lr_now * gp['lr_mult'] if 'lr_mult' in gp else lr_now
                opt.zero_grad(set_to_none=True)
                loss_total = 0.0
                terms_total: Dict[str, float] = {}
                n_rows = 0
                will_log = (step + 1) % cfg.log_every == 0 or step + 1 == 1 or step + 1 >= run_steps
                kept: List[Tuple[Any, List[Tuple[str, Any]]]] = []
                for b, nb in zip(batches, micro):
                    cell_rows, play_slot = cell_and_slot(b)
                    ctx = torch.autocast(device_type=device.type, dtype=amp_dtype) if amp_dtype != torch.float32 else contextlib.nullcontext()
                    with ctx:
                        o = model(b, cell_rows=cell_rows, play_slot=play_slot)
                    res = compute_losses(o, b, cfg.loss, dens=dens, opp_hand_reduce=cfg.aux_opp_hand_reduce, deferred_checks=pend_chk if defer else None)
                    loss = res['total']
                    if defer:
                        pend_bad.append((step, ~torch.isfinite(loss.detach())))
                    elif not torch.isfinite(loss):
                        raise FloatingPointError(f"non-finite loss at step {step}: { {k: float(v) for k, v in res['terms'].items()}}")
                    if scaler is not None:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    if defer:
                        if will_log:
                            kept.append((loss.detach(), [(k, v.detach()) for k, v in res['terms'].items()]))
                        n_rows += int(nb['row']['row_valid'].sum())
                    else:
                        loss_total += float(loss)
                        for k, v in res['terms'].items():
                            terms_total[k] = terms_total.get(k, 0.0) + float(v)
                        n_rows += int(b['row']['row_valid'].sum())
                    del o, res, loss
                if defer and kept:
                    vals = iter(torch.stack([t.double() for lt, tt in kept for t in [lt] + [v for _, v in tt]]).cpu().tolist())
                    for _, tt in kept:
                        loss_total += next(vals)
                        for k, _ in tt:
                            terms_total[k] = terms_total.get(k, 0.0) + next(vals)
                    kept = []
                if scaler is not None:
                    scaler.unscale_(opt)
                    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                    scaler.step(opt)
                    scaler.update()
                else:
                    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                    opt.step()
                ema.update(model)
                gn_buf.append(gn.detach())
                rows_since += n_rows
                if benchmark_steps:
                    if step == min(10, benchmark_steps // 4):
                        if device.type == 'cuda':
                            torch.cuda.synchronize()
                        t_bench0 = time.time()
                        rows_bench = 0
                    elif t_bench0 is not None:
                        rows_bench += n_rows
                st['step'] = step = step + 1
                st['pos'] += 1
                ev_now = not benchmark_steps and cfg.evaluates_at(step, total_steps)
                ck_now = bool(not benchmark_steps and cfg.ckpt_every and (step % cfg.ckpt_every == 0) and (not (ev_now and len(val_ds))) and (not (step >= run_steps and len(val_ds))))
                if defer and (will_log or stop.signum is not None or ev_now or ck_now):
                    flush_checks()
                if step % cfg.log_every == 0 or step == 1 or step >= run_steps:
                    gns = torch.stack(gn_buf).float().cpu().numpy().tolist()
                    gn_buf = []
                    st['gn'].extend(gns)
                    now = time.time()
                    dt = max(now - t_last - eval_in_iv, 1e-09)
                    st['train_s'] += dt
                    st['rows'] += rows_since
                    gs = _grad_stats(gns, cfg.grad_clip)
                    rec = {'step': step, 'epoch': st['epoch'], 'loss': loss_total, 'lr': lr_at(step, cfg, total_steps), 'gn': gns[-1], 'gn_median': gs.get('median'), 'gn_p90': gs.get('p90'), 'clipped_frac': gs.get('clipped_frac'), 'gn_nonfinite': gs['nonfinite'], 'rows_s': rows_since / dt, 'micro': len(batches), **terms_total}
                    if scaler is not None:
                        rec['scale'] = float(scaler.get_scale())
                    if cfg.compile_mode:
                        rec['compile'] = compile_counters()
                    if device.type == 'cuda':
                        rec['peak_mb'] = torch.cuda.max_memory_allocated() / 2 ** 20
                    st['history'].append(rec)
                    log(json.dumps(rec))
                    t_last, rows_since, eval_in_iv = (now, 0, 0.0)
                if ev_now and len(val_ds):
                    rep, es = _eval_and_save(model, ema, val_ds, cfg, device, amp_dtype, step, out, st, opt, scaler, gen_id, log, tables_record, resume_state, init_record)
                    eval_in_iv += rep['eval_seconds']
                    if es:
                        stop_reason = 'early_stop'
                        log(json.dumps({'event': 'early_stop', 'step': step, 'best_step': st['es_best_step'], 'best_selection_nll': st['es_best'], 'bad_evals': st['es_bad']}))
                if ck_now and stop.signum is None and (stop_reason is None):
                    _save_resume_only(model, ema, cfg, step, out, opt, scaler, gen_id, log, tables_record, resume_state, init_record)
                if stop.signum is not None and stop_reason is None:
                    stop_reason = 'signal'
                if stop_reason is not None or step >= run_steps:
                    break
            del loader
            if st['pos'] >= len(train_ds):
                st['epoch'] += 1
                st['pos'] = 0
        if stop_reason is None:
            stop_reason = 'benchmark' if benchmark_steps else 'total_steps'
        flush_checks()
        if gn_buf:
            st['gn'].extend(torch.stack(gn_buf).float().cpu().numpy().tolist())
            gn_buf = []
            st['train_s'] += max(time.time() - t_last - eval_in_iv, 0.0)
            st['rows'] += rows_since
        info['cuda_expandable_active'] = _expandable_active()
        step = st['step']
        if stop_reason == 'signal':
            save_checkpoint(last_path, model, ema, cfg, step, {'stop': 'signal'}, opt, scaler, gen_id, tables_record, resume_state(), init_record)
            log(json.dumps({'event': 'signal_stop', 'signal': stop.signum, 'step': step, 'checkpoint': str(last_path)}))
        elif not benchmark_steps and len(val_ds) and (not cfg.evaluates_at(step, total_steps)):
            _eval_and_save(model, ema, val_ds, cfg, device, amp_dtype, step, out, st, opt, scaler, gen_id, log, tables_record, resume_state, init_record)
        result: Dict[str, Any] = {'info': info, 'steps': step, 'stop_reason': stop_reason, 'signal': stop.signum, 'epochs_done': st['epoch'] + st['pos'] / max(1, len(train_ds)), 'history': st['history'], 'resumes': st['resumes']}
        result['timing'] = {'train_seconds': st['train_s'], 'eval_seconds': st['eval_s'], 'rows': st['rows'], 'rows_per_s': st['rows'] / max(st['train_s'], 1e-09)}
        result['grad_norm'] = _grad_stats(st['gn'], cfg.grad_clip)
        if benchmark_steps and t_bench0 is not None:
            if device.type == 'cuda':
                torch.cuda.synchronize()
            el = time.time() - t_bench0
            result['benchmark'] = {'rows_per_s': rows_bench / max(el, 1e-09), 'seconds': el, 'rows': rows_bench, 'peak_mem_mb': torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == 'cuda' else None, 'peak_reserved_mb': torch.cuda.max_memory_reserved() / 2 ** 20 if device.type == 'cuda' else None}
        result['best'] = st['best']
        if st['best']:
            result['best_step'], result['best_selection_nll'] = (st['best'][0][1], st['best'][0][0])
            result['best_ckpt'] = st['best'][0][2]
        result['early_stop'] = {'patience': cfg.early_stop_patience, 'min_steps': cfg.early_stop_min_steps, 'min_delta': cfg.early_stop_min_delta, 'best': st['es_best'], 'best_step': st['es_best_step'], 'bad_evals': st['es_bad']}
        tmp = out / 'result.json.tmp'
        tmp.write_text(json.dumps(result, indent=1, default=str))
        os.replace(tmp, out / 'result.json')
        return result

def _early_stop(cfg: TrainConfig, st: Dict[str, Any], rep: Dict[str, Any], step: int) -> bool:
    sel = float(rep['selection_nll'])
    if st['es_best'] is None or sel < float(st['es_best']) - cfg.early_stop_min_delta:
        st['es_best'], st['es_best_step'], st['es_bad'] = (sel, step, 0)
        return False
    if step >= cfg.early_stop_min_steps:
        st['es_bad'] += 1
    return bool(cfg.early_stop_patience and st['es_bad'] >= cfg.early_stop_patience)

def _eval_and_save(model, ema, val_ds, cfg, device, amp_dtype, step, out, st, opt, scaler, gen_id, log, tables_record=None, resume_state=None, init_record=None):
    t0 = time.time()
    eval_model = copy.deepcopy(model)
    ema.copy_to(eval_model)
    rep = evaluate(eval_model, make_loader(val_ds, min(cfg.num_workers, 4), prefetch=cfg.loader_prefetch), device, amp_dtype, cfg.loss, cfg.eval_max_batches, opp_hand_reduce=cfg.aux_opp_hand_reduce)
    del eval_model
    rep['step'] = step
    rep['eval_seconds'] = time.time() - t0
    st['eval_s'] += rep['eval_seconds']
    log(json.dumps({'event': 'eval', **rep}, default=str))
    st['history'].append({'eval': rep})
    path = out / f'ckpt-{step:07d}.pt'
    es = _early_stop(cfg, st, rep, step)
    best = sorted([b for b in st['best'] if b[2] != str(path)] + [[rep['selection_nll'], step, str(path)]])
    keep, drop = (best[:cfg.keep_best], best[cfg.keep_best:])
    st['best'] = keep
    save_checkpoint(path, model, ema, cfg, step, rep, opt, scaler, gen_id, tables_record, resume_state() if resume_state else None, init_record)
    for _, _, p in drop:
        with contextlib.suppress(FileNotFoundError):
            Path(p).unlink()
    if Path(path).exists():
        _link_replace(path, out / RESUME_FILE)
    if keep and Path(keep[0][2]).exists():
        _link_replace(Path(keep[0][2]), out / 'best.pt')
    (out / 'best.json').write_text(json.dumps(keep, indent=1))
    return (rep, es)
RESUME_ONLY_KEEP = 2

def _save_resume_only(model, ema, cfg, step, out, opt, scaler, gen_id, log, tables_record=None, resume_state=None, init_record=None) -> Path:
    t0 = time.time()
    path = out / f'resume-{step:07d}.pt'
    save_checkpoint(path, model, ema, cfg, step, {'resume_only': True, 'step': step}, opt, scaler, gen_id, tables_record, resume_state() if resume_state else None, init_record)
    _link_replace(path, out / RESUME_FILE)
    old = sorted((p for p in out.glob('resume-*.pt') if p.name[7:-3].isdigit()))[:-RESUME_ONLY_KEEP]
    for p in old:
        with contextlib.suppress(FileNotFoundError):
            p.unlink()
    log(json.dumps({'event': 'resume_checkpoint', 'step': step, 'checkpoint': str(path), 'seconds': time.time() - t0, 'pruned': [p.name for p in old]}))
    return path
SET_SECTIONS = ('model.', 'tables.', 'loss.', 'lr_mult.')

def parse_set_overrides(base: Dict[str, Any], items: Sequence[str]) -> Dict[str, Any]:
    ov: Dict[str, Any] = {}
    for item in items:
        k, _, v = item.partition('=')
        if k.startswith(SET_SECTIONS):
            sec, _, sub = k.partition('.')
            m = dict(ov.get(sec, base.get(sec, {}) or {}))
            m[sub] = _scalar(v)
            ov[sec] = m
        else:
            ov[k] = _scalar(v)
    return ov

def main(argv: Optional[List[str]]=None) -> int:
    runtime_check()
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--config', required=True)
    ap.add_argument('--data', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-steps', type=int)
    ap.add_argument('--batch-rows', type=int)
    ap.add_argument('--num-workers', type=int)
    ap.add_argument('--eval-every', type=int)
    ap.add_argument('--benchmark', type=int, default=0, help='run N steps and report rows/s + peak memory')
    ap.add_argument('--resume', action='store_true', help='continue from <out>/last.pt (same config except the resume-free keys)')
    ap.add_argument('--init-from', help='warm start: checkpoint whose weights initialise the run (init_from)')
    ap.add_argument('--init-weights', choices=INIT_WEIGHTS, help='ema (default) | model (init_weights)')
    ap.add_argument('--eval-at-start', action='store_true', default=None, help='evaluate the selection subset before the first step (eval_at_start)')
    ap.add_argument('--set', nargs='*', action='append', default=[], help='config overrides key=value (model.key=value, tables.key=value, loss.term=w, lr_mult.<prefix>=m); repeatable')
    a = ap.parse_args(argv)
    base = load_yaml(Path(a.config).read_text())
    ov = parse_set_overrides(base, [x for group in a.set for x in group])
    for k in ('max_steps', 'batch_rows', 'num_workers', 'eval_every', 'init_from', 'init_weights', 'eval_at_start'):
        v = getattr(a, k)
        if v is not None:
            ov[k] = v
    cfg = TrainConfig.from_file(a.config, ov)
    if cfg.cuda_alloc_conf:
        os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', cfg.cuda_alloc_conf)
    res = train(cfg, a.data, a.out, benchmark_steps=a.benchmark, resume=a.resume, log=lambda m: print(m, flush=True))
    print(json.dumps({'done': True, 'steps': res['steps'], 'stop_reason': res['stop_reason'], 'benchmark': res.get('benchmark'), 'best': res.get('best')}, default=str), flush=True)
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
