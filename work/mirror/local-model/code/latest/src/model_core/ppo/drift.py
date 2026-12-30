from __future__ import annotations
import dataclasses
import hashlib
import json
import math
import os
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
import torch
from model_core.train import il_v7 as IL
DRIFT_SCHEMA = 'ppo-v7-drift.1'
HEADS: Tuple[str, ...] = ('gate', 'slot', 'cell', 'ability')
STRATA: Tuple[str, ...] = ('base', 'threat')

def _num(x: Any) -> Optional[float]:
    if x is None or isinstance(x, bool):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None

def selection_items(src: Any, train_cfg: Any, *, max_games: int, exclude_friendly: bool=True, games_file: Optional[str]=None) -> Tuple[List[Any], Dict[str, Any]]:
    items = IL.chunk_episodes(src, 1, train_cfg.max_seq_rows, train_cfg.burn_in_rows)
    rec: Dict[str, Any] = {'max_games': int(max_games), 'exclude_friendly': bool(exclude_friendly)}
    fr = IL.friendly_games(src) if exclude_friendly else set()
    if games_file:
        items, rec['games_file_sha256'] = IL.pinned_val_items(src, items, games_file, max_games)
        if fr:
            items, rec['friendly_dropped'] = IL.drop_games(items, fr)
    else:
        if fr:
            items, rec['friendly_dropped'] = IL.drop_games(items, fr)
        items = IL.cap_val_items(src, items, max_games)
    return (items, rec)

def subset_digest(src: Any, items: Sequence[Any]) -> str:
    keys = sorted({json.dumps([IL._tag_text(src, it[0][0], it[0][1]), int(it[0][2]), int(it[1]) - int(it[0][3]), int(it[2]) - int(it[0][3]), int(it[3]) - int(it[0][3])]) for it in items})
    return hashlib.sha256('\n'.join(keys).encode('utf-8')).hexdigest()

def judge(cfg: Any, reference: Mapping[str, Any], report: Mapping[str, Any]) -> Tuple[Tuple[str, ...], Dict[str, Optional[float]]]:
    dc = cfg.drift
    reasons: List[str] = []
    deltas: Dict[str, Optional[float]] = {}
    for h in HEADS:
        ref, got = (_num(reference['terms'].get(h)), _num(report['terms'].get(h)))
        lim = float(dc.nll_increase_max[h])
        if ref is None:
            deltas[f'nll_delta/{h}'] = None
            continue
        if got is None:
            deltas[f'nll_delta/{h}'] = None
            reasons.append(f'{h} NLL not finite (IL {ref:.4f})')
            continue
        d = got - ref
        deltas[f'nll_delta/{h}'] = d
        if d > lim:
            reasons.append(f'{h} NLL +{d:.4f} over IL (limit {lim})')
    ref, got = (_num(reference.get('gate_auc')), _num(report.get('gate_auc')))
    deltas['gate_auc_drop'] = None
    if ref is not None:
        if got is None:
            reasons.append(f'gate AUC not finite (IL {ref:.4f})')
        else:
            deltas['gate_auc_drop'] = ref - got
            if ref - got > float(dc.gate_auc_drop_max):
                reasons.append(f'gate AUC {got:.4f} is {ref - got:.4f} below IL (limit {dc.gate_auc_drop_max})')
    lo, hi = (float(x) for x in dc.calibration_ratio_band)
    for s in STRATA:
        r0 = _num(((reference.get('calibration') or {}).get(s) or {}).get('ratio'))
        r = _num(((report.get('calibration') or {}).get(s) or {}).get('ratio'))
        deltas[f'calibration_rel/{s}'] = None
        if r0 is None or r0 <= 0.0:
            continue
        if r is None:
            reasons.append(f'{s} calibration not finite (IL ratio {r0:.4f})')
            continue
        q = r / r0
        deltas[f'calibration_rel/{s}'] = q
        if not lo <= q <= hi:
            reasons.append(f'{s} plays calibration {q:.3f}x IL outside [{lo}, {hi}]')
    return (tuple(reasons), deltas)

@dataclass(frozen=True)
class DriftResult:
    update: int
    reasons: Tuple[str, ...]
    deltas: Dict[str, Optional[float]]
    report: Dict[str, Any]
    subset_digest: str
    n_games: int
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def alarm(self) -> bool:
        return bool(self.reasons)

    def metrics(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {'drift_alarm': list(self.reasons)}
        out.update({f'drift/{k}': float('nan') if v is None else float(v) for k, v in self.deltas.items()})
        out['drift/selection_nll'] = float(self.report.get('selection_nll', float('nan')))
        return out

def drift_due(cfg: Any, update: int) -> bool:
    every = int(cfg.monitor.drift_every)
    return every > 0 and int(update) % every == 0

class DriftEvaluator:

    def __init__(self, cfg: Any, train_cfg: Any, src: Any, tables: Any, *, items: Optional[Sequence[Any]]=None, games_file: Optional[str]=None, device: Any='cpu', amp_dtype: torch.dtype=torch.float32, reference: Optional[Mapping[str, Any]]=None) -> None:
        self.cfg, self.train_cfg, self.src, self.tables = (cfg, train_cfg, src, tables)
        if items is None:
            items, rec = selection_items(src, train_cfg, max_games=int(cfg.drift.subset_games), exclude_friendly=bool(cfg.drift.exclude_friendly), games_file=games_file)
        else:
            items, rec = (list(items), {'given': True})
        if not items:
            raise ValueError('drift: the selection subset is empty')
        self.items = list(items)
        self.selection = rec
        self.n_games = len({(it[0][0], it[0][1]) for it in self.items})
        self.digest = subset_digest(src, self.items)
        self.device = torch.device(device)
        self.amp_dtype = amp_dtype
        self.reference: Optional[Dict[str, Any]] = None
        if reference is not None:
            self.load_state_dict(reference)

    @classmethod
    def open(cls, cfg: Any, train_cfg: Any, data: Sequence[str], **kw: Any) -> 'DriftEvaluator':
        src, _ = IL.ShardSource.open(list(data))
        tables = build_tables_at_root(train_cfg)
        IL.verify_tables(tables, src)
        return cls(cfg, train_cfg, src, tables, **kw)

    def evaluate(self, model: torch.nn.Module) -> Dict[str, Any]:
        ds = IL.EpisodeBatches(self.src, self.items, self.tables, self.train_cfg, train=False)
        was = model.training
        try:
            return IL.evaluate(model, IL.make_loader(ds, 0), self.device, self.amp_dtype, self.train_cfg.loss, 0, opp_hand_reduce=self.train_cfg.aux_opp_hand_reduce)
        finally:
            model.train(was)

    @staticmethod
    def _require_unbiased(model: torch.nn.Module, what: str) -> None:
        gb = getattr(getattr(model, 'cfg', None), 'gate_bias', None)
        if gb is not None:
            raise ValueError(f'drift: the {what} has gate_bias {gb!r}; evaluate it with gate_bias None (learner.make_reference strips it)')

    def set_reference(self, model: torch.nn.Module) -> Dict[str, Any]:
        self._require_unbiased(model, 'IL reference')
        self.reference = self.evaluate(model)
        return self.reference

    def due(self, update: int) -> bool:
        return drift_due(self.cfg, update)

    def check(self, model: torch.nn.Module, update: int) -> DriftResult:
        if self.reference is None:
            raise RuntimeError('drift: set_reference(IL v4) first')
        self._require_unbiased(model, 'policy')
        rep = self.evaluate(model)
        reasons, deltas = judge(self.cfg, self.reference, rep)
        return DriftResult(update=int(update), reasons=reasons, deltas=deltas, report=rep, subset_digest=self.digest, n_games=self.n_games)

    def state_dict(self) -> Dict[str, Any]:
        return {'schema': DRIFT_SCHEMA, 'subset_digest': self.digest, 'n_games': self.n_games, 'reference': self.reference}

    def load_state_dict(self, d: Mapping[str, Any]) -> None:
        if d.get('schema') != DRIFT_SCHEMA or d.get('subset_digest') != self.digest:
            raise ValueError(f"drift state is for another subset ({str(d.get('subset_digest'))[:12]} != {self.digest[:12]}) or schema")
        self.reference = None if d.get('reference') is None else dict(d['reference'])
DRIFT_RUN_SCHEMA = 'ppo-v7-drift-run.1'
DRIFT_CHECK_SCHEMA = 'ppo-v7-drift-check.1'
DRIFT_AMP: Dict[str, torch.dtype] = {'bf16': torch.bfloat16, 'fp32': torch.float32}
REFERENCE_NAME = 'reference.json'
RELOAD_KEYS: Tuple[str, ...] = ('il_sha256', 'amp', 'train_config_sha256', 'games_file_sha256', 'deck_sides_sha256', 'generation')
OFFLINE_PREFIX = 'offline-'

class DriftSetupError(ValueError):
    pass

def _file_sha(path: Optional[str]) -> Optional[str]:
    return None if not path else hashlib.sha256(Path(path).read_bytes()).hexdigest()

def _atomic_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.tmp', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(obj, f, sort_keys=True, indent=1, default=str)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise

def read_sides(path: str) -> List[Tuple[str, int]]:
    out: List[Tuple[str, int]] = []
    for n, ln in enumerate(Path(path).read_text(encoding='ascii').splitlines(), 1):
        ln = ln.split('#')[0].strip()
        if not ln:
            continue
        parts = ln.split()
        if len(parts) != 2 or parts[1] not in ('0', '1'):
            raise DriftSetupError(f"{path}:{n}: expected 'replay_id side' (side 0 or 1), got {ln!r}")
        out.append((parts[0], int(parts[1])))
    return out

def side_items(src: Any, train_cfg: Any, sides: Iterable[Tuple[str, int]], *, exclude_friendly: bool=True) -> Tuple[List[Any], Dict[str, Any]]:
    want = {(str(r), int(s)) for r, s in sides}
    items = IL.chunk_episodes(src, 1, train_cfg.max_seq_rows, train_cfg.burn_in_rows)
    tags: Dict[Tuple[int, int], str] = {}
    keep = []
    for it in items:
        g = (it[0][0], it[0][1])
        if g not in tags:
            tags[g] = IL._tag_text(src, *g)
        if (tags[g], int(it[0][2])) in want:
            keep.append(it)
    rec: Dict[str, Any] = {'listed': len(want), 'exclude_friendly': bool(exclude_friendly)}
    if exclude_friendly and keep:
        fr = IL.friendly_games(src)
        if fr:
            keep, rec['friendly_dropped'] = IL.drop_games(keep, fr)
    found = {(tags[it[0][0], it[0][1]], int(it[0][2])) for it in keep}
    rec['found_sides'], rec['missing_sides'] = (len(found), len(want - found))
    return (keep, rec)

def deck_sides(src: Any, deck_ids: Sequence[int], *, split: int=1, exclude_friendly: bool=True) -> Tuple[List[Tuple[str, int]], Dict[str, Any]]:
    want = tuple(sorted((int(x) for x in deck_ids)))
    if len(want) != 8 or len(set(want)) != 8:
        raise DriftSetupError(f'drift-deck: an exact deck is 8 distinct card ids, got {list(deck_ids)}')
    fr = IL.friendly_games(src) if exclude_friendly else set()
    out = set()
    friendly = set()
    games = set()
    for ep in src.episodes:
        si, gi, side = (int(ep[0]), int(ep[1]), int(ep[2]))
        if src.split_of(ep) != int(split):
            continue
        g = src.shards[si]['games'][gi]
        if tuple(sorted((int(x) for x in g['deck_card'][side]))) != want:
            continue
        if (si, gi) in fr:
            friendly.add((si, gi, side))
            continue
        out.add((IL._tag_text(src, si, gi), side))
        games.add((si, gi))
    rec = {'deck_ids': list(want), 'split': int(split), 'exclude_friendly': bool(exclude_friendly), 'sides': len(out), 'games': len(games), 'friendly_sides_dropped': len(friendly)}
    return (sorted(out), rec)

@dataclass(frozen=True)
class DriftSpec:
    data: Tuple[str, ...]
    train_config: Optional[str] = None
    games_file: Optional[str] = None
    deck_sides: Optional[str] = None
    amp: str = 'bf16'

    def __post_init__(self) -> None:
        object.__setattr__(self, 'data', tuple((str(x) for x in self.data or ())))
        if not self.data:
            raise DriftSetupError('drift: --drift-data names no IL generation')
        if self.amp not in DRIFT_AMP:
            raise DriftSetupError(f'drift: amp {self.amp!r} not in {sorted(DRIFT_AMP)}')

    def to_dict(self) -> Dict[str, Any]:
        return {'data': list(self.data), 'train_config': self.train_config, 'games_file': self.games_file, 'deck_sides': self.deck_sides, 'amp': self.amp}

    def missing(self) -> List[str]:
        out = [f'--drift-data {p}' for p in self.data if not Path(p).exists()]
        for opt, p in (('--drift-train-config', self.train_config), ('--drift-games-file', self.games_file), ('--drift-deck-sides', self.deck_sides)):
            if p and (not Path(p).is_file()):
                out.append(f'{opt} {p}')
        return out
CODE_ROOT = Path(__file__).resolve().parents[3]

def build_tables_at_root(train_cfg: Any, root: Optional[Path]=None) -> Any:
    root = Path(root) if root is not None else CODE_ROOT
    t = dict(getattr(train_cfg, 'tables', None) or {})
    fixed = {k: str(root / v) if isinstance(v, str) and v and (not Path(v).is_absolute()) else v for k, v in t.items()}
    return IL.build_tables(dataclasses.replace(train_cfg, tables=fixed) if fixed != t else train_cfg)

def _cuda_empty_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

class DriftRun:

    def __init__(self, cfg: Any, spec: DriftSpec, root: Path):
        self.cfg, self.spec, self.root = (cfg, spec, Path(root))
        self.main: Optional[DriftEvaluator] = None
        self.deck: Optional[DriftEvaluator] = None
        self.record: Dict[str, Any] = {}

    @property
    def reference_path(self) -> Path:
        return self.root / REFERENCE_NAME

    def check_path(self, update: int, *, offline: bool=False) -> Path:
        return self.root / f"{(OFFLINE_PREFIX if offline else '')}u{int(update):06d}.json"

    def _train_config(self, ck: Mapping[str, Any]) -> Tuple[Any, str]:
        if self.spec.train_config:
            return (IL.TrainConfig.from_file(self.spec.train_config), str(self.spec.train_config))
        d = ck.get('train_config')
        if not isinstance(d, dict):
            raise DriftSetupError('drift: the base IL checkpoint has no train_config; pass --drift-train-config')
        names = {f for f in IL.TrainConfig.__dataclass_fields__}
        unknown = set(d) - names
        if unknown:
            raise DriftSetupError(f"drift: the IL checkpoint's train_config has unknown keys {sorted(unknown)}; pass --drift-train-config")
        return (IL.TrainConfig(**d), 'il_checkpoint')

    def setup(self, *, il_checkpoint: str, il_sha256: Optional[str], tables_digest: Optional[str], device: Any, load_model: Optional[Callable[[str, Any], torch.nn.Module]]=None) -> Dict[str, Any]:
        from model_core.ppo import config as CF
        from model_core.ppo import learner as LR
        t_open = time.monotonic()
        path = Path(str(il_checkpoint))
        if not path.is_file():
            raise DriftSetupError(f'drift: base IL checkpoint {path} not found')
        sha = IL.file_sha256(str(path))
        if il_sha256 and sha != il_sha256:
            raise DriftSetupError(f'drift: il_sha256: {path} is {sha[:12]}, the run state says {str(il_sha256)[:12]}')
        ck = torch.load(str(path), map_location='cpu', weights_only=False)
        tc, tc_src = self._train_config(ck)
        tc_sha = hashlib.sha256(json.dumps(asdict(tc), sort_keys=True, default=str).encode()).hexdigest()
        src, gen = IL.ShardSource.open(list(self.spec.data))
        tables = build_tables_at_root(tc)
        trec = IL.verify_tables(tables, src)
        td = CF.model_tables_digest(IL._tables_digest_map(trec))
        flags: List[str] = []
        if tables_digest is None:
            flags.append('drift_tables_unchecked')
        elif td != tables_digest:
            raise DriftSetupError(f"drift: tables: the generation's tables digest {str(td)[:12]} != the learner's {str(tables_digest)[:12]} (the policy would be scored on another tokenisation)")
        games_file = self.spec.games_file or (getattr(tc, 'val_games_file', '') or None)
        il_gen = ck.get('generation')
        if not (il_gen and gen):
            flags.append('drift_generation_unchecked')
        elif str(gen) != str(il_gen) and (not games_file):
            raise DriftSetupError(f'drift: generation: --drift-data is {gen}, the base IL trained on {il_gen}; without a games file the subset would not be the IL selection subset')
        amp = DRIFT_AMP[self.spec.amp]
        try:
            self.main = DriftEvaluator(self.cfg, tc, src, tables, games_file=games_file, device=device, amp_dtype=amp)
        except ValueError as e:
            raise DriftSetupError(f'drift: main subset: {e}') from e
        deck_rec: Optional[Dict[str, Any]] = None
        if self.spec.deck_sides:
            items, deck_rec = side_items(src, tc, read_sides(self.spec.deck_sides), exclude_friendly=bool(self.cfg.drift.exclude_friendly))
            if items:
                self.deck = DriftEvaluator(self.cfg, tc, src, tables, items=items, device=device, amp_dtype=amp)
            else:
                flags.append('drift_deck_empty')
        else:
            flags.append('drift_deck_absent')
        expect = {'il_sha256': sha, 'amp': self.spec.amp, 'train_config_sha256': tc_sha, 'games_file_sha256': _file_sha(games_file), 'deck_sides_sha256': _file_sha(self.spec.deck_sides), 'generation': gen}
        open_s = time.monotonic() - t_open
        ref_s = None
        if self.reference_path.exists():
            d = json.loads(self.reference_path.read_text())
            if d.get('schema') != DRIFT_RUN_SCHEMA:
                raise DriftSetupError(f"drift: {self.reference_path} schema {d.get('schema')!r} != {DRIFT_RUN_SCHEMA}")
            for k in RELOAD_KEYS:
                if d.get(k) != expect[k]:
                    raise DriftSetupError(f'drift: {k}: {self.reference_path} has {str(d.get(k))[:16]}, this block has {str(expect[k])[:16]} (the reference is fixed for the run)')
            try:
                self.main.load_state_dict(d.get('main') or {})
                if self.deck is not None:
                    if not d.get('deck'):
                        raise ValueError('the reference has no deck subset')
                    self.deck.load_state_dict(d['deck'])
                elif d.get('deck'):
                    raise ValueError('the reference has a deck subset this block does not')
            except ValueError as e:
                raise DriftSetupError(f'drift: subset: {e}') from e
            evaluated = False
        else:
            t0 = time.monotonic()
            if load_model is not None:
                model = load_model(str(path), device)
            else:
                model = LR.load_source_policy(str(path), device=device)[0]
            ref = LR.make_reference(model)
            self.main.set_reference(ref)
            if self.deck is not None:
                self.deck.set_reference(ref)
            del model, ref
            _cuda_empty_cache()
            ref_s = time.monotonic() - t0
            _atomic_json(self.reference_path, dict(expect, schema=DRIFT_RUN_SCHEMA, main=self.main.state_dict(), deck=None if self.deck is None else self.deck.state_dict(), il_checkpoint=str(path), data=list(self.spec.data), il_generation=il_gen, train_config_source=tc_src, games_file=games_file, deck_sides=self.spec.deck_sides, selection=self.main.selection, deck_selection=deck_rec, n_games=self.main.n_games, deck_n_games=None if self.deck is None else self.deck.n_games, reference_eval_s=ref_s, created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
            evaluated = True
        self.record = {'reference': str(self.reference_path), 'spec': self.spec.to_dict(), 'subset_digest': self.main.digest, 'n_games': self.main.n_games, 'deck_subset_digest': None if self.deck is None else self.deck.digest, 'deck_n_games': 0 if self.deck is None else self.deck.n_games, 'flags': flags, 'generation': gen, 'games_file': games_file, 'reference_evaluated': evaluated, 'reference_eval_s': ref_s, 'open_s': open_s}
        return dict(self.record)

    def check(self, model: torch.nn.Module, update: int, *, policy_digest: Optional[str]=None, offline: Optional[Mapping[str, Any]]=None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        if self.main is None:
            raise RuntimeError('drift: setup() first')
        t0 = time.monotonic()
        cuda = torch.cuda.is_available() and self.main.device.type == 'cuda'
        if cuda:
            torch.cuda.reset_peak_memory_stats(self.main.device)
        r = self.main.check(model, update)
        metrics = r.metrics()
        reasons = list(r.reasons)
        rec: Dict[str, Any] = {'schema': DRIFT_CHECK_SCHEMA, 'update': int(update), 'policy_digest': policy_digest, 'main': {'reasons': list(r.reasons), 'deltas': r.deltas, 'report': r.report, 'subset_digest': r.subset_digest, 'n_games': r.n_games}}
        if self.deck is not None:
            rd = self.deck.check(model, update)
            reasons += [f'deck: {x}' for x in rd.reasons]
            md = rd.metrics()
            metrics.update({f"drift/deck/{k[len('drift/'):]}": v for k, v in md.items() if k.startswith('drift/')})
            rec['deck'] = {'reasons': list(rd.reasons), 'deltas': rd.deltas, 'report': rd.report, 'subset_digest': rd.subset_digest, 'n_games': rd.n_games}
        metrics['drift_alarm'] = reasons
        rec['reasons'] = reasons
        rec['seconds'] = time.monotonic() - t0
        rec['peak_gb'] = torch.cuda.max_memory_allocated(self.main.device) / 2 ** 30 if cuda else None
        if offline is not None:
            rec['offline'] = dict(offline)
        _atomic_json(self.check_path(update, offline=offline is not None), rec)
        return (metrics, rec)
__all__ = ['DRIFT_SCHEMA', 'HEADS', 'STRATA', 'selection_items', 'subset_digest', 'judge', 'DriftResult', 'drift_due', 'DriftEvaluator', 'DRIFT_RUN_SCHEMA', 'DRIFT_CHECK_SCHEMA', 'DRIFT_AMP', 'DriftSetupError', 'read_sides', 'side_items', 'deck_sides', 'DriftSpec', 'DriftRun', 'OFFLINE_PREFIX']
