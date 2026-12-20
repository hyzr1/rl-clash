from __future__ import annotations
import errno
try:
    import fcntl
except ImportError:
    fcntl = None
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple
import numpy as np
from model_core.nn import schema_sfnet_v1 as S
SCHEMA = S.SHARD_SCHEMA
GENERATION_SCHEMA = 'cr-il-v7-generation'
ABILITY_LEGAL_RULE = 2
TABLES = tuple(S.SHARD_TABLES)
FDS_PER_SHARD = len(TABLES)
FD_RESERVE = 256
NOFILE_TARGET = 65536
TRAINING_LOCK = '.training.lock'

class StorageError(RuntimeError):
    pass

class PublishBusy(StorageError):
    pass

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

def dtype_descr(dt: np.dtype) -> Any:
    return np.lib.format.dtype_to_descr(dt)

def shard_sha16(chunk_digests: Iterable[str], importer_digest: str, vocab_digests: Mapping[str, str]) -> str:
    h = hashlib.sha256()
    for d in sorted(chunk_digests):
        h.update(d.encode())
    h.update(b'|')
    h.update(importer_digest.encode())
    h.update(b'|')
    for k in sorted(vocab_digests):
        h.update(f'{k}={vocab_digests[k]};'.encode())
    return h.hexdigest()[:16]

def shard_id(serial: int, sha16: str) -> str:
    return f's{int(serial):05d}-{sha16}'

def check_arrays(arrays: Mapping[str, np.ndarray]) -> Dict[str, int]:
    for name in TABLES:
        if name not in arrays:
            raise StorageError(f'table {name} missing')
        if arrays[name].dtype != S.SHARD_TABLES[name]:
            raise StorageError(f'{name}: dtype {arrays[name].dtype} != schema {S.SHARD_TABLES[name]}')
    g, r = (arrays['games'], arrays['rows'])
    if len(arrays['priv']) != len(r):
        raise StorageError('priv is not row-aligned')
    n_ent = int(r['n_ent'].astype(np.int64).sum())
    n_obj = int(r['n_obj'].astype(np.int64).sum())
    if n_ent != len(arrays['entity']) or n_obj != len(arrays['object']):
        raise StorageError(f"ragged totals {n_ent}/{n_obj} != entity {len(arrays['entity'])} / object {len(arrays['object'])}")
    if len(r) > 1:
        key = np.lexsort((r['seq'], r['tick'], r['side'], r['game']))
        if not np.array_equal(key, np.arange(len(r))):
            raise StorageError('rows are not sorted by (game, side, tick, seq)')
    ev = arrays['events']
    if len(ev) > 1:
        key = np.lexsort((ev['idx'], ev['owner'], ev['D'], ev['game']))
        if not np.array_equal(key, np.arange(len(ev))):
            raise StorageError('events are not sorted by (game, D, owner, idx)')
    for gi in range(len(g)):
        for side in (0, 1):
            lo, hi = (int(g['row_lo'][gi][side]), int(g['row_hi'][gi][side]))
            if not 0 <= lo <= hi <= len(r):
                raise StorageError(f'game {gi} side {side}: row range {lo}..{hi}')
            if hi > lo and (np.any(r['game'][lo:hi] != gi) or np.any(r['side'][lo:hi] != side)):
                raise StorageError(f'game {gi} side {side}: rows of another game/side inside its range')
        for t, lo_k, hi_k in (('events', 'evt_lo', 'evt_hi'), ('life', 'life_lo', 'life_hi'), ('towerhp', 'thp_lo', 'thp_hi'), ('burrow', 'bur_lo', 'bur_hi')):
            lo, hi = (int(g[lo_k][gi]), int(g[hi_k][gi]))
            if not 0 <= lo <= hi <= len(arrays[t]) or (hi > lo and np.any(arrays[t]['game'][lo:hi] != gi)):
                raise StorageError(f'game {gi}: bad {t} range {lo}..{hi}')
    return {'games': len(g), 'rows': len(r), 'entity': n_ent, 'object': n_obj, 'events': len(ev)}

def write_shard(root: Path, serial: int, arrays: Mapping[str, np.ndarray], *, chunk_digests: Sequence[str], importer_digest: str, vocab_digests: Mapping[str, str], manifest: Optional[Mapping[str, Any]]=None) -> Tuple[str, Path]:
    root = Path(root)
    counts = check_arrays(arrays)
    sid = shard_id(serial, shard_sha16(chunk_digests, importer_digest, vocab_digests))
    shards = root / 'shards'
    shards.mkdir(parents=True, exist_ok=True)
    final = shards / sid
    tmp = Path(tempfile.mkdtemp(prefix=f'.{sid}.', dir=shards))
    try:
        files = {}
        for name in TABLES:
            arr = np.ascontiguousarray(arrays[name])
            if not arr.dtype.isnative and arr.dtype.byteorder not in ('<', '|', '='):
                raise StorageError(f'{name}: not little-endian')
            with open(tmp / f'{name}.npy', 'wb') as fh:
                np.lib.format.write_array(fh, arr, allow_pickle=False)
                fh.flush()
                os.fsync(fh.fileno())
            files[name] = sha256_file(tmp / f'{name}.npy')
        man = {'schema': SCHEMA, 'shard_id': sid, 'serial': int(serial), 'synthetic': False, 'created': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'dtypes': {k: dtype_descr(v) for k, v in S.SHARD_TABLES.items()}, 'files': files, 'chunk_digests': sorted(chunk_digests), 'importer_digest': importer_digest, 'vocab_digests': dict(sorted(vocab_digests.items())), 'provenance': {'python': sys.version.split()[0], 'numpy': np.__version__, 'torch': _torch_version()}, 'structure': counts}
        man.update(dict(manifest or {}))
        man['schema'], man['shard_id'] = (SCHEMA, sid)
        (tmp / 'MANIFEST.json').write_text(json.dumps(man, indent=1, sort_keys=True, default=_json_default) + '\n')
        os.chmod(tmp, 493)
        if final.exists():
            old = json.loads((final / 'MANIFEST.json').read_text())
            if old.get('files') != files:
                raise StorageError(f'shard {sid} exists with different content')
            shutil.rmtree(tmp)
            return (sid, final)
        os.rename(tmp, final)
        return (sid, final)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)

def _torch_version() -> Optional[str]:
    mod = sys.modules.get('torch')
    if mod is not None:
        return getattr(mod, '__version__', None)
    try:
        from importlib.metadata import version
        return version('torch')
    except Exception:
        return None

def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    raise TypeError(type(o))

def read_shard_manifest(path: Path) -> Dict[str, Any]:
    return json.loads((Path(path) / 'MANIFEST.json').read_text())

def verify_shard(path: Path) -> Dict[str, Any]:
    path = Path(path)
    man = read_shard_manifest(path)
    bad = {n: (sha256_file(path / f'{n}.npy'), d) for n, d in man['files'].items() if sha256_file(path / f'{n}.npy') != d}
    if bad:
        raise StorageError(f'{path.name}: file digests differ {sorted(bad)}')
    return man

@contextmanager
def publish_lock(generations_dir: Path) -> Iterator[None]:
    generations_dir = Path(generations_dir)
    generations_dir.mkdir(parents=True, exist_ok=True)
    with open(generations_dir / TRAINING_LOCK, 'a+') as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            if e.errno in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                raise PublishBusy(f'{generations_dir / TRAINING_LOCK} is held by a trainer') from None
            raise
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)

def training_holders(generations_dir: Path) -> List[str]:
    d = Path(generations_dir) / '.training.holders'
    out = []
    for f in sorted(d.glob('*.json')) if d.is_dir() else []:
        try:
            out.append(str(json.loads(f.read_text()).get('generation')))
        except (OSError, ValueError):
            continue
    return out

def publish_generation(root: Path, gen_id: str, shard_ids: Sequence[str], *, superseded: Iterable[str]=(), tables: Optional[Mapping[str, Path]]=None, extra: Optional[Mapping[str, Any]]=None, hardlink: bool=True, candidate: bool=True) -> Path:
    root = Path(root)
    gens = root / 'generations'
    gen_dir = gens / gen_id
    with publish_lock(gens):
        if gen_dir.exists():
            raise StorageError(f'generation {gen_id} exists')
        mans = []
        for sid in shard_ids:
            sd = root / 'shards' / sid
            mans.append(verify_shard(sd))
        digests = {m.get('importer_digest') for m in mans}
        revisions = {m.get('export_revision') for m in mans}
        if len(digests) > 1:
            raise StorageError(f'mixed importer digests {sorted(map(str, digests))}')
        if len(revisions) > 1:
            raise StorageError(f'mixed export_revision {sorted(map(str, revisions))}')
        vocab = {}
        for m in mans:
            for k, v in (m.get('vocab_digests') or {}).items():
                if vocab.setdefault(k, v) != v:
                    raise StorageError(f'shards pin two digests for {k}')
        tdig = {}
        for name, p in (tables or {}).items():
            p = Path(p)
            tdig[p.name] = sha256_file(p)
            if name != p.name:
                tdig[name] = tdig[p.name]
        tmp = Path(tempfile.mkdtemp(prefix=f'.{gen_id}.', dir=gens))
        try:
            if hardlink:
                for sid in shard_ids:
                    src = root / 'shards' / sid
                    dst = tmp / sid
                    dst.mkdir()
                    for f in sorted(src.iterdir()):
                        os.link(f, dst / f.name)
            man = {'schema': GENERATION_SCHEMA, 'generation': gen_id, 'shards': list(shard_ids), 'shard_files': {m['shard_id']: m['files'] for m in mans}, 'superseded': sorted(set(superseded)), 'importer_digest': next(iter(digests)) if digests else None, 'export_revision': next(iter(revisions)) if revisions else None, 'vocab_digests': vocab, 'table_digests': tdig, 'candidate': bool(candidate), 'created': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
            man.update(dict(extra or {}))
            (tmp / 'MANIFEST.json').write_text(json.dumps(man, indent=1, sort_keys=True, default=_json_default) + '\n')
            os.rename(tmp, gen_dir)
        finally:
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
    return gen_dir

@dataclass
class Generation:
    path: Path
    generation: str
    shards: List[Dict[str, np.ndarray]]
    shard_dirs: List[Path]
    ent_off: List[np.ndarray]
    obj_off: List[np.ndarray]
    episodes: List[Tuple[int, int, int, int, int]]
    manifests: List[Dict[str, Any]]
    superseded: frozenset
    form_mismatch: List[np.ndarray] = field(default_factory=list)

    @property
    def n_games(self) -> int:
        return int(sum((len(t['games']) for t in self.shards)))

    def close(self) -> None:
        for t in self.shards:
            for a in t.values():
                mm = getattr(a, '_mmap', None)
                if mm is not None:
                    mm.close()
        self.shards = []

def raise_nofile(n_shards: int) -> Tuple[int, int]:
    import resource
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    want = NOFILE_TARGET if hard == resource.RLIM_INFINITY else min(hard, NOFILE_TARGET)
    if soft < want:
        resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
        soft = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    need = FDS_PER_SHARD * int(n_shards) + FD_RESERVE
    if need > soft:
        raise StorageError(f'open_generation: {n_shards} shards need {need} file descriptors ({FDS_PER_SHARD} memmaps per shard + {FD_RESERVE}), but RLIMIT_NOFILE is {soft} (hard {hard}). Raise the hard limit (LimitNOFILE= in the unit, or ulimit -Hn) or compact the generation.')
    return (soft, hard)

def _shard_dir(gen_dir: Path, sid: str) -> Path:
    local = gen_dir / sid
    if (local / 'rows.npy').exists():
        return local
    return gen_dir.parent.parent / 'shards' / sid

def open_generation(path: Any, *, verify_files: bool=False) -> Generation:
    path = Path(path)
    if (path / 'rows.npy').exists():
        gm = {'schema': GENERATION_SCHEMA, 'generation': path.name, 'shards': [path.name], 'superseded': []}
        dirs = [path]
    else:
        gm = json.loads((path / 'MANIFEST.json').read_text())
        if gm.get('schema') not in (GENERATION_SCHEMA, SCHEMA):
            raise StorageError(f"{path}: generation schema {gm.get('schema')!r}")
        dirs = [_shard_dir(path, sid['id'] if isinstance(sid, dict) else str(sid)) for sid in gm.get('shards', [])]
    raise_nofile(len(dirs))
    superseded = frozenset((s.encode() if isinstance(s, str) else bytes(s) for s in gm.get('superseded', [])))
    shards: List[Dict[str, np.ndarray]] = []
    mans: List[Dict[str, Any]] = [gm] if (path / 'MANIFEST.json').exists() and (not (path / 'rows.npy').exists()) else []
    ent_off, obj_off, episodes, fm = ([], [], [], [])
    digests, revisions = (set(), set())
    for si, d in enumerate(dirs):
        m = read_shard_manifest(d)
        if m.get('schema') != SCHEMA:
            raise StorageError(f"{d}: shard schema {m.get('schema')!r}")
        if int(m.get('ability_legal_rule') or 0) < ABILITY_LEGAL_RULE:
            raise StorageError(f"{d.name}: MANIFEST ability_legal_rule {m.get('ability_legal_rule')!r} < {ABILITY_LEGAL_RULE} (imported before the WAVE-4 legality rules; re-import the samples)")
        want = {k: dtype_descr(v) for k, v in S.SHARD_TABLES.items()}
        got = m.get('dtypes')
        if got is not None and json.loads(json.dumps(got)) != json.loads(json.dumps(want)):
            raise StorageError(f'{d.name}: MANIFEST dtypes differ from schema_sfnet_v1')
        if verify_files:
            verify_shard(d)
        digests.add(m.get('importer_digest'))
        revisions.add(m.get('export_revision'))
        tab = {}
        for name in TABLES:
            a = np.load(d / f'{name}.npy', mmap_mode='r', allow_pickle=False)
            if a.dtype != S.SHARD_TABLES[name]:
                raise StorageError(f'{d.name}/{name}.npy: dtype {a.dtype} != {S.SHARD_TABLES[name]}')
            tab[name] = a
        r = tab['rows']
        if len(tab['priv']) != len(r):
            raise StorageError(f'{d.name}: priv is not row-aligned')
        eo = np.zeros(len(r) + 1, np.int64)
        oo = np.zeros(len(r) + 1, np.int64)
        np.cumsum(r['n_ent'], dtype=np.int64, out=eo[1:])
        np.cumsum(r['n_obj'], dtype=np.int64, out=oo[1:])
        if int(eo[-1]) != len(tab['entity']) or int(oo[-1]) != len(tab['object']):
            raise StorageError(f'{d.name}: n_ent/n_obj sums do not cover entity/object')
        g = tab['games']
        for gi in range(len(g)):
            if bytes(g['replay_id'][gi]) in superseded:
                continue
            for side in (0, 1):
                lo, hi = (int(g['row_lo'][gi][side]), int(g['row_hi'][gi][side]))
                if hi > lo:
                    episodes.append((si, gi, side, lo, hi))
        fmm = m.get('form_mismatch')
        fm_arr = np.asarray(fmm if fmm is not None else np.zeros(len(g)), dtype=np.uint8)
        if 'form_mismatch' in g.dtype.names:
            have = np.asarray(g['form_mismatch'], dtype=np.uint8)
            if fmm is not None and (len(fm_arr) != len(have) or not np.array_equal(fm_arr, have)):
                raise StorageError(f'{d.name}: MANIFEST form_mismatch differs from games.form_mismatch')
            fm_arr = have
        fm.append(fm_arr)
        shards.append(tab)
        ent_off.append(eo)
        obj_off.append(oo)
        mans.append(m)
    if len(digests) > 1:
        raise StorageError(f'generation mixes importer digests {sorted(map(str, digests))}')
    if len(revisions) > 1:
        raise StorageError(f'generation mixes export_revision {sorted(map(str, revisions))}')
    return Generation(path=path, generation=str(gm.get('generation', path.name)), shards=shards, shard_dirs=dirs, ent_off=ent_off, obj_off=obj_off, episodes=episodes, manifests=mans, superseded=superseded, form_mismatch=fm)
__all__ = ['SCHEMA', 'GENERATION_SCHEMA', 'TABLES', 'StorageError', 'PublishBusy', 'Generation', 'write_shard', 'check_arrays', 'verify_shard', 'publish_generation', 'publish_lock', 'training_holders', 'open_generation', 'raise_nofile', 'shard_sha16', 'shard_id', 'sha256_file']
