from __future__ import annotations
import contextlib
import copy
import dataclasses
import hashlib
import heapq
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union
import numpy as np
import torch
from torch import nn
from model_core.nn import schema_sfnet_v1 as S
from model_core.nn import tokenizer_v7 as TK
from model_core.nn.sf_net import SFNet, SFNetConfig, StepEncoder, take_rows
from model_core.ppo import buffer as B
from model_core.ppo import client_mask as CM
from model_core.ppo import config as C
from model_core.ppo import gae as G
from model_core.ppo import logprob as LP
from model_core.ppo import losses as L
from model_core.ppo import monitor as M
from model_core.ppo import phase_rules as PR
from model_core.train import il_v7 as IL
from model_core.v7 import sampling as SMP
ROOT = Path(__file__).resolve().parents[3]
COMPILE_MAX_GRAPHS = 64
COMPILE_HALF_GRAD_RTOL = 0.05
LEARNER_VERSION = 'ppo-v7-learner.1'
CKPT_FORMAT = 'sf-net-v1-ckpt.1'
COMPAT_SCHEMA = 'ppo-v7-compat.1'
COMPAT_FILES: Tuple[str, ...] = ('src/model_core/nn/tokenizer_v7.py', 'src/model_core/nn/schema_sfnet_v1.py', 'src/model_core/v7/features.py', 'src/model_core/v7/sampling.py', 'src/model_core/v7/obs.py', 'tools/env_adapter.py')
MAX_MICRO_ROWS = 1024
KL_MASK = {'kl_family': 'mask_family', 'kl_slot': 'mask_slot', 'kl_cell': 'mask_cell', 'kl_ability': 'mask_ability'}
ENT_MASK = {'ent_family': 'mask_family', 'ent_slot': 'mask_slot', 'ent_cell': 'mask_cell', 'ent_ability': 'mask_ability'}
OUT_ROW_KEYS = ('family', 'slot', 'ability', 'ability_avail')
PROBE_ROW_KEYS: Tuple[str, ...] = ('family', 'cell', 'ability', 'play_blocked', 'dt', 'card')
LEARNER_KEYS: Tuple[str, ...] = ('clip_frac', 'play_clip_frac', 'kl_ref_total', 'ev_overall', 'ev_last_third', 'early_stopped', 'mask_recompute_mismatch', 'drop_rate')
POST_STEP_KEYS: Tuple[str, ...] = ('clip_frac', 'play_clip_frac', 'kl_ref_total')
POST_STEP_TRACK_B_KEYS: Tuple[str, ...] = ('tiny_ratio_share/play', 'tiny_ratio_share/wait', 'probe_flip/slot', 'probe_flip/cell')
SHARED_KEYS: Tuple[str, ...] = ('drop_rate', 'drop_by_reason')
OWNED_KEYS: Tuple[str, ...] = tuple((k for k in LEARNER_KEYS if k not in SHARED_KEYS)) + ('joint_k3', 'play_k3', 'gate_kl', 'ratio_mean', 'ratio_min', 'ratio_max', 'ratio_p01', 'ratio_p99', 'weight_sum', 'play_weight_sum', 'dual_clip_frac', 'entropy', 'update', 'steps', 'skipped_minibatches', 'grad_clip', 'grad_clipped_frac', 'grad_norm_max', 'lr', 'beta', 'backbone', 'epochs_done', 'policy_digest_before', 'policy_digest_after', 'learner_invalid_rows', 'extra_ignored', 'prestep_stop', 'micro_rows', 'micro_token_cap', 'micro_batches', 'micro_rows_max', 'micro_tokens_max', 'micro_over_token_cap', 'peak_mem_bytes', 'peak_mem_source', 'kl_grad_check', 'cell_entropy_by_card')
OWNED_PREFIXES: Tuple[str, ...] = ('entropy/', 'kl_grad_ratio/', 'last_epoch/', 'mu_dlogp_max/', 'critic_', 'effective/', 'tiny_ratio_', 'gate_trend/', 'entropy_theta/', 'entropy_ref/', 'entropy_vs_ref/', 'cell_entropy_vs_ref/', 'entropy_vs_il/', 'cell_entropy_vs_il/', 'probe_', 'is/')
PRESTEP_STOP_MONITORS: Tuple[str, ...] = ('mask_illegal_cell', 'mask_legal_refused', 'mask_recompute', 'drop_rate')

class IdentityError(AssertionError):
    pass

class EffectiveValueError(IdentityError):
    pass
EFFECTIVE_RTOL = 1e-09

def _close(a: float, b: float, rtol: float=EFFECTIVE_RTOL) -> bool:
    a, b = (float(a), float(b))
    return math.isfinite(a) and math.isfinite(b) and (abs(a - b) <= rtol * max(abs(a), abs(b)) + 1e-300)

def state_dict_digest(sd: Mapping[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode('utf-8') + b'\x00' + str(t.dtype).encode() + b'\x00' + repr(tuple(t.shape)).encode() + b'\x00')
        if t.dtype == torch.bfloat16:
            t = t.view(torch.int16)
        h.update(t.numpy().tobytes())
    return h.hexdigest()

def _file_sha(path: Path) -> str:
    return IL.file_sha256(str(path))

def compat_record(*, hazard_dt: Optional[str], tables_digest: Optional[str]=None, root: Union[str, Path]=ROOT) -> Dict[str, Any]:
    root = Path(root)
    files = {}
    for rel in COMPAT_FILES:
        p = root / rel
        if not p.is_file():
            raise FileNotFoundError(f'compat_record: {p} is missing')
        files[rel] = _file_sha(p)
    return {'schema': COMPAT_SCHEMA, 'files': files, 'schema_describe': S.describe(), 'play_landing_rule': int(S.PLAY_LANDING_RULE), 'sampling': SMP.constants(), 'hazard_dt': hazard_dt, 'tables_digest': tables_digest}

def compat_digest(rec: Mapping[str, Any]) -> str:
    blob = json.dumps(rec, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(blob.encode('ascii')).hexdigest()
POLICY_PARAM_HEADS: Tuple[str, ...] = ('slot', 'cell', 'ability')
GATE_STREAMS: Tuple[str, ...] = ('shared', 'separate')
NEUTRAL_POLICY_PARAMS: Dict[str, Any] = {'temperature': {h: 1.0 for h in POLICY_PARAM_HEADS}, 'greedy': {h: False for h in POLICY_PARAM_HEADS}, 'gate_stream': 'shared'}
MAX_POLICY_TEMPERATURE = 100.0

class PolicyParamsError(ValueError):
    pass

def canonical_policy_params(pp: Any) -> Dict[str, Any]:
    if pp is None:
        return copy.deepcopy(NEUTRAL_POLICY_PARAMS)
    if not isinstance(pp, Mapping):
        raise PolicyParamsError(f'policy_params must be a mapping or None, not {type(pp).__name__}')
    unknown = sorted(set(pp) - {'temperature', 'greedy', 'gate_stream'})
    if unknown:
        raise PolicyParamsError(f'unknown policy_params keys {unknown}')

    def per_head(v: Any, default: Any, name: str) -> Dict[str, Any]:
        if v is None:
            return {h: default for h in POLICY_PARAM_HEADS}
        if isinstance(v, Mapping):
            bad = sorted(set(v) - set(POLICY_PARAM_HEADS))
            if bad:
                raise PolicyParamsError(f'unknown policy_params {name} heads {bad}')
            return {h: v.get(h, default) for h in POLICY_PARAM_HEADS}
        if isinstance(v, (list, tuple)):
            raise PolicyParamsError(f'policy_params {name}: one value or a mapping over {POLICY_PARAM_HEADS}')
        return {h: v for h in POLICY_PARAM_HEADS}
    temp = per_head(pp.get('temperature'), 1.0, 'temperature')
    for h, t in temp.items():
        if isinstance(t, (bool, np.bool_)) or not isinstance(t, (int, float, np.integer, np.floating)) or (not (math.isfinite(float(t)) and 0.0 < float(t) <= MAX_POLICY_TEMPERATURE)):
            raise PolicyParamsError(f'policy_params temperature.{h} must be in (0, {MAX_POLICY_TEMPERATURE}], got {t!r}')
        temp[h] = float(t)
    greedy = per_head(pp.get('greedy'), False, 'greedy')
    for h, g in greedy.items():
        if not isinstance(g, (bool, np.bool_)):
            raise PolicyParamsError(f'policy_params greedy.{h} must be true or false, got {g!r}')
        greedy[h] = bool(g)
    gs = pp.get('gate_stream', 'shared')
    if gs not in GATE_STREAMS:
        raise PolicyParamsError(f'policy_params gate_stream must be one of {GATE_STREAMS}, got {gs!r}')
    return {'temperature': temp, 'greedy': greedy, 'gate_stream': gs}

def is_neutral_policy_params(pp: Any) -> bool:
    return canonical_policy_params(pp) == NEUTRAL_POLICY_PARAMS

def policy_params_temperature(pp: Any) -> float:
    c = canonical_policy_params(pp)
    if c['gate_stream'] != 'shared':
        raise PolicyParamsError("policy_params gate_stream 'separate' has no OpponentSpec equivalent")
    g = [c['greedy'][h] for h in POLICY_PARAM_HEADS]
    t = [c['temperature'][h] for h in POLICY_PARAM_HEADS]
    if all(g):
        return 0.0
    if any(g):
        raise PolicyParamsError(f"policy_params greedy on some heads only ({c['greedy']}) has no OpponentSpec form")
    if len(set(t)) != 1:
        raise PolicyParamsError(f"policy_params per-head temperatures {c['temperature']} have no OpponentSpec form")
    if not LP.T_MIN <= t[0] <= 1.0:
        raise PolicyParamsError(f'policy_params temperature {t[0]} outside the OpponentSpec range [{LP.T_MIN}, 1]')
    return float(t[0])

def split_policy_params(model_config: Mapping[str, Any], *, convert: bool=False) -> Tuple[Dict[str, Any], Optional[float]]:
    d = dict(model_config)
    pp = d.pop('policy_params', None)
    if is_neutral_policy_params(pp):
        return (d, None)
    if not convert:
        raise PolicyParamsError(f'checkpoint model_config has non-default policy_params {canonical_policy_params(pp)}: in PPO the OpponentSpec temperature is the only tempering, so theta, the reference and the critic need the neutral default. For a frozen opponent convert it (learner.convert_policy_params writes a copy without it and returns the temperature for opponents.temperature); for theta use the IL weights without policy_params')
    return (d, policy_params_temperature(pp))

def _sfnet_config(d: Mapping[str, Any]) -> SFNetConfig:
    d = dict(d)
    if 'policy_params' in {f.name for f in dataclasses.fields(SFNetConfig)}:
        d['policy_params'] = None
    return SFNetConfig.from_dict(d)

def check_model_policy_params(model: nn.Module, what: str) -> None:
    pp = getattr(getattr(model, 'cfg', None), 'policy_params', None)
    if not is_neutral_policy_params(pp):
        raise PolicyParamsError(f'the {what} carries non-default policy_params {canonical_policy_params(pp)}; PPO tempers only through the OpponentSpec temperature')

def opponent_model_config(model_config: Mapping[str, Any], temperature: Optional[float]) -> Dict[str, Any]:
    d, t = split_policy_params(model_config, convert=True)
    if t is not None and (temperature is None or abs(float(temperature) - t) > 1e-12):
        raise PolicyParamsError(f'opponent checkpoint policy_params is temperature {t}, but its OpponentSpec temperature is {temperature!r}: set opponents.temperature to {t} or convert it')
    return d

def convert_policy_params(ckpt_in: Union[str, Path], ckpt_out: Union[str, Path]) -> Dict[str, Any]:
    if os.path.realpath(str(ckpt_in)) == os.path.realpath(str(ckpt_out)):
        raise ValueError('convert_policy_params writes a copy: ckpt_out must differ from ckpt_in')
    ck = torch.load(str(ckpt_in), map_location='cpu', weights_only=False)
    if not isinstance(ck, dict) or 'model_config' not in ck:
        raise ValueError(f'{ckpt_in}: not a checkpoint with model_config')
    pp = dict(ck['model_config']).get('policy_params')
    t = policy_params_temperature(pp)
    ck['model_config'] = split_policy_params(ck['model_config'], convert=True)[0]
    ck.setdefault('history_policy_params', []).append({'converted_to_opponent_temperature': t, 'policy_params': canonical_policy_params(pp)})
    out = Path(ckpt_out)
    tmp = out.with_name(out.name + '.tmp')
    with open(tmp, 'wb') as fh:
        torch.save(ck, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, out)
    return {'temperature': t, 'policy_params': canonical_policy_params(pp), 'sha256': IL.file_sha256(str(out)), 'path': str(out.resolve())}

class PinError(ValueError):
    pass

def verify_pin(path: Union[str, Path], sha256: Optional[str], *, what: str='checkpoint') -> str:
    got = IL.file_sha256(str(path))
    if sha256 is not None and got != sha256:
        raise PinError(f'{what} {path}: sha256 {got[:12]} != pinned {str(sha256)[:12]} (opponents.checkpoint_sha256; the live best.pt was rewritten? pin a copy)')
    return got

def verify_pinned_checkpoints(cfg: Any, models: Optional[Sequence[str]]=None) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for model, pin in cfg.checkpoint_pins().items():
        if models is not None and model not in models or pin['path'] is None:
            continue
        out[model] = verify_pin(pin['path'], pin['sha256'], what=f'opponents.checkpoint.{model}')
    return out

def verify_shard_pins(data: B.UpdateData, cfg: Any, *, snapshot_sha256: Optional[Mapping[str, str]]=None, require: bool=False) -> Dict[str, int]:
    pins = cfg.opponent_pins()
    snaps = dict(snapshot_sha256 or {})
    counts = {'verified': 0, 'unrecorded': 0, 'unpinned': 0}
    for g in list(data.games) + list(data.dropped):
        kind = str(g.opp_kind)
        if kind in ('self_seat', 'mirror'):
            continue
        st = dict(g.opp_settings or {})
        got = st.get('checkpoint_sha256')
        want = snaps.get(str(st.get('server') or st.get('name'))) if kind == 'snapshot' else pins.get(kind)
        if got is None:
            if require:
                raise PinError(f'game {g.game_id} ({kind}): no checkpoint_sha256 in opp_settings')
            counts['unrecorded'] += 1
            continue
        if want is None:
            if require:
                raise PinError(f'game {g.game_id} ({kind}): recorded {str(got)[:12]} but no pin to compare')
            counts['unpinned'] += 1
            continue
        if got != want:
            raise PinError(f'game {g.game_id} ({kind}): opponent checkpoint {str(got)[:12]} != pinned {str(want)[:12]}')
        counts['verified'] += 1
    return counts

def item_tokens(example: Mapping[str, Any]) -> Tuple[int, int]:
    g = example['tokens']['groups']
    return tuple((int(np.asarray(g[name]['valid']).sum(-1).max(initial=0)) for name in ('ENTITY', 'OBJECT')))

def _micro_fits(b: Sequence[Any], micro_rows: int, max_tokens: int) -> bool:
    if len(b) <= 1:
        return True
    rows = sum((int(it.n) for it in b))
    if rows > micro_rows:
        return False
    if not max_tokens:
        return True
    toks = [getattr(it, 'tok', (0, 0)) for it in b]
    return IL.micro_cost(rows, max((t[0] for t in toks)), max((t[1] for t in toks))) <= max_tokens

def split_micro(items: Sequence[Any], micro_rows: int, max_tokens: int=0) -> List[List[Any]]:
    groups: Dict[Tuple[float, float, float], List[Any]] = {}
    for it in items:
        groups.setdefault(tuple(it.temperature), []).append(it)
    out: List[List[Any]] = []
    for grp in groups.values():
        n = [int(it.n) for it in grp]
        by_size = sorted(range(len(grp)), key=lambda i: (-n[i], i))
        big = [x for x in n if x > micro_rows]
        m = max(1, len(big) + -(-(sum(n) - sum(big)) // int(micro_rows)))
        while True:
            heap = [(0, k) for k in range(m)]
            bins: List[List[int]] = [[] for _ in range(m)]
            for i in by_size:
                load, k = heapq.heappop(heap)
                bins[k].append(i)
                heapq.heappush(heap, (load + n[i], k))
            got = sorted((sorted(b) for b in bins if b), key=lambda b: b[0])
            if m >= len(grp) or all((_micro_fits([grp[i] for i in b], micro_rows, max_tokens) for b in got)):
                out.extend(([grp[i] for i in b] for b in got))
                break
            m += 1
    return out

def peak_memory(device: Any) -> Tuple[Optional[int], str]:
    dev = torch.device(device)
    if dev.type == 'cuda' and torch.cuda.is_available():
        return (int(torch.cuda.max_memory_allocated(dev)), 'cuda_max_memory_allocated')
    try:
        import resource
        r = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except (ImportError, OSError, ValueError):
        return (None, 'unavailable')
    return (r if sys.platform == 'darwin' else r * 1024, 'process_peak_rss')

def _reset_peak(device: torch.device) -> None:
    if device.type == 'cuda' and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

def ppo_config(model_config: Mapping[str, Any]) -> SFNetConfig:
    d, _ = split_policy_params(model_config)
    d['dropout'] = 0.0
    d['gate_bias'] = None
    return _sfnet_config(d)

def model_from_state(model_config: Mapping[str, Any], state: Mapping[str, torch.Tensor], *, device: Any='cpu', dtype: Optional[torch.dtype]=None) -> SFNet:
    model = SFNet(ppo_config(model_config))
    if dtype is None:
        dtype = next((v.dtype for v in state.values() if torch.is_tensor(v) and v.is_floating_point()), torch.float32)
    model = model.to(dtype)
    model.load_state_dict(dict(state), strict=True)
    return model.to(device)

def load_source_policy(path: Union[str, Path], *, device: Any='cpu', dtype: Optional[torch.dtype]=None) -> Tuple[SFNet, Dict[str, Any]]:
    ck = torch.load(str(path), map_location='cpu', weights_only=False)
    if not isinstance(ck, dict) or not isinstance(ck.get('model_ema'), dict) or 'model_config' not in ck:
        raise ValueError(f'{path}: not an il_v7 checkpoint with model_ema and model_config')
    model = model_from_state(ck['model_config'], ck['model_ema'], device=device, dtype=dtype)
    rec = {'path': str(Path(path).resolve()), 'sha256': IL.file_sha256(str(path)), 'step': ck.get('step'), 'generation': ck.get('generation'), 'trainer': ck.get('trainer'), 'schema': ck.get('schema'), 'source_gate_bias': dict(ck['model_config']).get('gate_bias'), 'source_dropout': dict(ck['model_config']).get('dropout'), 'tables': ck.get('tables'), 'source_policy_params': dict(ck['model_config']).get('policy_params')}
    return (model, rec)

def freeze(module: nn.Module) -> nn.Module:
    for p in module.parameters():
        p.requires_grad_(False)
    return module.eval()

def module_copy(module: nn.Module) -> nn.Module:
    out = copy.deepcopy(module)
    for sub in out.modules():
        sub.__dict__.pop('forward', None)
    return out

def make_reference(policy: SFNet) -> SFNet:
    ref = module_copy(policy)
    ref.cfg = dataclasses.replace(ref.cfg, gate_bias=None)
    return freeze(ref)

def policy_unused_prefixes() -> Tuple[str, ...]:
    hp = SFNet.HEAD_PREFIXES
    return tuple(hp['value']) + tuple(hp['aux'])

def set_policy_trainable(policy: SFNet, scope: str='full') -> None:
    if scope not in ('full', 'freeze_step_encoder'):
        raise ValueError(f'train_scope must be full | freeze_step_encoder, not {scope!r}')
    unused = policy_unused_prefixes()
    for name, p in policy.named_parameters():
        frozen = name.startswith(unused) or (scope == 'freeze_step_encoder' and name.startswith('step_encoder.'))
        p.requires_grad_(not frozen)

class Critic(nn.Module):

    def __init__(self, source: SFNet) -> None:
        super().__init__()
        self.cfg = source.cfg
        self.step_encoder = freeze(copy.deepcopy(source.step_encoder))
        self.temporal = copy.deepcopy(source.temporal)
        self.value_head = copy.deepcopy(source.value_head)
        for mod in (self.temporal, self.value_head):
            for p in mod.parameters():
                p.requires_grad_(True)
        self.__dict__['_ppo_compiled_temporal'] = None

    def train(self, mode: bool=True) -> 'Critic':
        super().train(mode)
        self.step_encoder.eval()
        return self

    def trainable_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def set_compiled_temporal(self, fn: Any) -> None:
        self.__dict__['_ppo_compiled_temporal'] = fn

    @torch.no_grad()
    def step_features(self, batch: Mapping[str, Any]) -> torch.Tensor:
        hx = batch_host_index(batch)
        if hx is not None:
            return self.step_encoder(SFNet.flatten_groups(batch['groups'], hx['rv']), hx['step']).z_step.detach()
        rv = batch['row']['row_valid'].bool()
        return self.step_encoder(SFNet.flatten_groups(batch['groups'], rv)).z_step.detach()

    def values_from_steps(self, z_step: torch.Tensor, row_valid: torch.Tensor, pos: torch.Tensor, tq: torch.Tensor, sel: Optional[torch.Tensor]=None) -> torch.Tensor:
        rv = row_valid.bool()
        b, t = rv.shape
        if sel is None:
            zs = z_step.new_zeros(b, t, z_step.shape[-1])
            zs[rv] = z_step
        else:
            zs = z_step.new_zeros(b * t, z_step.shape[-1]).index_copy(0, sel, z_step).view(b, t, z_step.shape[-1])
        p = pos.to(torch.float64 if zs.dtype == torch.float64 else torch.float32)
        temporal = self.__dict__.get('_ppo_compiled_temporal')
        if temporal is None:
            temporal = self.temporal
        zt = temporal(zs, p, tq.long(), rv)
        z = zt[rv] if sel is None else take_rows(zt, sel)
        v = self.value_head(z)
        if v.dtype in (torch.float16, torch.bfloat16):
            v = v.float()
        return torch.tanh(v.squeeze(-1))

    def forward(self, batch: Mapping[str, Any]) -> torch.Tensor:
        row = batch['row']
        return self.values_from_steps(self.step_features(batch), row['row_valid'], row['pos'], row['tq'], sel=batch_row_sel(batch))

@dataclass
class SeatItem:
    index: int
    sg: B.SeatGame
    held: Optional[Dict[str, Any]]
    n: int
    temperature: Tuple[float, float, float]
    action: Dict[str, torch.Tensor]
    dt: torch.Tensor
    mu: torch.Tensor
    row_type: torch.Tensor
    play: torch.Tensor
    card: np.ndarray
    logp_prox: Optional[torch.Tensor] = None
    prox_out: Optional[Dict[str, torch.Tensor]] = None
    ref_out: Optional[Dict[str, torch.Tensor]] = None
    critic_z: Optional[torch.Tensor] = None
    value_old: Optional[np.ndarray] = None
    valid: Optional[torch.Tensor] = None
    w_policy: Optional[torch.Tensor] = None
    w_value: Optional[torch.Tensor] = None
    adv: Optional[torch.Tensor] = None
    ret: Optional[torch.Tensor] = None
    wp_sum: float = 0.0
    wv_sum: float = 0.0
    tok: Tuple[int, int] = (0, 0)
    client_ok: Optional[np.ndarray] = None
    is_w: Optional[torch.Tensor] = None
    ov_mu: Optional[np.ndarray] = None
    ov_head_prox: Optional[np.ndarray] = None
    ov_head_mu: Optional[np.ndarray] = None
    row_pos: Optional[np.ndarray] = None
    row_tq: Optional[np.ndarray] = None
    play_host: Optional[np.ndarray] = None
    slot_host: Optional[np.ndarray] = None

    @property
    def example(self) -> Dict[str, Any]:
        return self.held if self.held is not None else self.sg.example()

def _client_ok(it: SeatItem) -> np.ndarray:
    if it.client_ok is not None:
        return np.asarray(it.client_ok, dtype=bool)
    if it.sg is not None:
        return np.asarray(it.sg.rows['client_slot_ok'], dtype=bool)
    return np.ones((int(it.n), S.HAND_SLOTS), bool)

@dataclass
class OverlapCtx:
    lag: int
    own_digest: str
    parent: Optional[SFNet] = None
    parent_digest: Optional[str] = None
    mu_override: Optional[str] = None
    rho_bar: float = 2.0
    c_bar: float = 1.0

@dataclass
class PreparedUpdate:
    data: B.UpdateData
    items: List[SeatItem]
    adv_mean: float
    adv_std: float
    metrics: Dict[str, Any]
    identity: Dict[str, Any]

@dataclass
class MinibatchStats:
    denom: float
    loss: float
    finite: bool
    rows: Dict[str, Any]
    kl_sum: float
    kl_grad_ratio: Dict[str, float] = field(default_factory=dict)
    beta_used: Dict[str, float] = field(default_factory=dict)

@dataclass
class UpdateResult:
    update: int
    metrics: Dict[str, Any]
    actions: List[M.Action]
    identity: Optional[Dict[str, Any]]
    steps: int
    skipped_minibatches: int
    early_stopped: Tuple[str, ...]
    stopped: bool

def _to_torch(batch: Any, device: torch.device, fdtype: torch.dtype) -> Any:
    if isinstance(batch, dict):
        return {k: _to_torch(v, device, fdtype) for k, v in batch.items()}
    if isinstance(batch, np.ndarray):
        t = torch.from_numpy(np.ascontiguousarray(batch))
        if t.is_floating_point():
            t = t.to(fdtype)
        return t.to(device)
    return batch
HOST_INDEX_KEY, HOST_ROWS_KEY = ('host_index', 'host_index_rows')

def host_index_of(c: Mapping[str, Any], items: Sequence[SeatItem]) -> Dict[str, Any]:
    rv = torch.from_numpy(np.ascontiguousarray(c['row']['row_valid'])).bool()
    hx: Dict[str, Any] = {'rv': rv.reshape(-1).nonzero(as_tuple=True)[0], 'step': StepEncoder.host_index({n: torch.from_numpy(np.ascontiguousarray(g['valid']))[rv] for n, g in c['groups'].items()})}
    if all((getattr(it, 'play_host', None) is not None for it in items)):
        bsz, tm = rv.shape
        cell_rows = torch.zeros(bsz, tm, dtype=torch.bool)
        play_slot = torch.full((bsz, tm), -1, dtype=torch.long)
        for bi, it in enumerate(items):
            cell_rows[bi, :it.n] = torch.from_numpy(it.play_host)
            play_slot[bi, :it.n] = torch.from_numpy(it.slot_host)
        ridx = cell_rows[rv].nonzero(as_tuple=True)[0]
        pidx_local = (play_slot[rv][ridx] >= 0).nonzero(as_tuple=True)[0]
        hx.update(ridx=ridx, pidx=ridx[pidx_local], pidx_local=pidx_local)
    return hx

def _hx_to(o: Any, device: torch.device) -> Any:
    if isinstance(o, dict):
        return {k: _hx_to(v, device) for k, v in o.items()}
    return o.to(device) if isinstance(o, torch.Tensor) else o

def batch_host_index(batch: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    hx = batch.get(HOST_INDEX_KEY)
    return hx if hx is not None else batch.get(HOST_ROWS_KEY)

def batch_row_sel(batch: Mapping[str, Any]) -> Optional[torch.Tensor]:
    hx = batch_host_index(batch)
    return None if hx is None else hx['rv']

def _cat(items: Sequence[SeatItem], attr: str) -> torch.Tensor:
    return torch.cat([getattr(it, attr) for it in items])

def _cat_action(items: Sequence[SeatItem]) -> Dict[str, torch.Tensor]:
    return {k: torch.cat([it.action[k] for it in items]) for k in items[0].action}

def _split_out(out: Mapping[str, torch.Tensor], lengths: Sequence[int]) -> List[Dict[str, torch.Tensor]]:
    idx = out.get('cell_play_index')
    cells = out.get('cells')
    pieces, off = ([], 0)
    for n in lengths:
        p = {k: out[k][off:off + n].detach() for k in OUT_ROW_KEYS}
        if idx is not None and cells is not None:
            sel = (idx >= off) & (idx < off + n)
            p['cells'] = cells[sel].detach()
            p['cell_play_index'] = (idx[sel] - off).detach()
        pieces.append(p)
        off += n
    return pieces

def _join_out(pieces: Sequence[Mapping[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    out = {k: torch.cat([p[k] for p in pieces]) for k in OUT_ROW_KEYS}
    cells, idx, off = ([], [], 0)
    for p in pieces:
        if 'cells' in p and p['cells'].shape[0]:
            cells.append(p['cells'])
            idx.append(p['cell_play_index'] + off)
        off += int(p['family'].shape[0])
    if cells:
        out['cells'] = torch.cat(cells)
        out['cell_play_index'] = torch.cat(idx)
    return out

def _head_rows(per_row: Mapping[str, torch.Tensor], w: torch.Tensor, names: Mapping[str, str]) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    return {k: (per_row[k], w * per_row[m].to(w.dtype)) for k, m in names.items() if k in per_row}

def _add_grads(acc: Dict[str, List[Optional[torch.Tensor]]], key: str, loss: torch.Tensor, params: Sequence[torch.Tensor]) -> None:
    cur = acc.setdefault(key, [None] * len(params))
    if not loss.requires_grad:
        return
    for i, g in enumerate(torch.autograd.grad(loss, list(params), retain_graph=True, allow_unused=True)):
        if g is not None:
            cur[i] = g.detach().clone() if cur[i] is None else cur[i].add_(g.detach())

def _grad_ratios(acc: Mapping[str, Sequence[Optional[torch.Tensor]]], surr_key: str) -> Dict[str, float]:

    def norm(gs: Sequence[Optional[torch.Tensor]]) -> float:
        return math.sqrt(sum((float(g.double().pow(2).sum()) for g in gs if g is not None)))

    def ratio(g_h: float, g_s: float) -> float:
        return g_h / g_s if g_s > 0 else math.inf if g_h > 0 else 0.0
    g_s = norm(acc.get(surr_key, ()))
    out: Dict[str, float] = {}
    total: List[Optional[torch.Tensor]] = []
    for h, gs in acc.items():
        if h == surr_key:
            continue
        out[h] = ratio(norm(gs), g_s)
        if not total:
            total = [None] * len(gs)
        for i, g in enumerate(gs):
            if g is not None:
                total[i] = g.double().clone() if total[i] is None else total[i] + g.double()
    if len(out):
        out['total'] = ratio(norm(total), g_s)
    return out

def _finite(x: Any) -> Optional[float]:
    if x is None or isinstance(x, (bool, str, bytes)):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None

def _baselines_dict(b: M.Baselines) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for f in dataclasses.fields(b):
        v = getattr(b, f.name)
        out[f.name] = dict(v) if isinstance(v, Mapping) else list(v) if isinstance(v, tuple) else v
    return out

def _jsonable(x: Any) -> Any:
    if isinstance(x, Mapping):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if torch.is_tensor(x):
        return x.tolist()
    return x

def ev_by_phase(sgs: Sequence[B.SeatGame], values: np.ndarray, weights: Optional[np.ndarray]=None) -> Dict[str, Any]:
    lengths = np.array([sg.n for sg in sgs], np.int64)
    ticks = np.concatenate([sg.rows['tick'] for sg in sgs]).astype(np.int64)
    if weights is None:
        weights = np.concatenate([G.row_weights(sg.rows['stratum'], sg.rows['forced'], sg.weight, family=sg.rows['family']).value for sg in sgs])
    outcomes = np.repeat([sg.outcome for sg in sgs], lengths)
    end_ticks = np.repeat([int(sg.game.end_tick) for sg in sgs], lengths)
    groups = np.repeat([str(sg.game.opp_kind) for sg in sgs], lengths)
    return G.explained_variance_by_phase(np.asarray(values, np.float64), outcomes, ticks, end_ticks, weights=weights, groups=groups)

def calibration_by_phase(sgs: Sequence[B.SeatGame], values: np.ndarray, weights: Optional[np.ndarray]=None, bins: int=10) -> Dict[str, Any]:
    lengths = np.array([sg.n for sg in sgs], np.int64)
    ticks = np.concatenate([sg.rows['tick'] for sg in sgs]).astype(np.int64)
    if weights is None:
        weights = np.concatenate([G.row_weights(sg.rows['stratum'], sg.rows['forced'], sg.weight, family=sg.rows['family']).value for sg in sgs])
    outcomes = np.repeat([sg.outcome for sg in sgs], lengths)
    end_ticks = np.repeat([int(sg.game.end_tick) for sg in sgs], lengths)
    return G.value_calibration(np.asarray(values, np.float64), outcomes, ticks, end_ticks, weights=weights, bins=bins)
TREND_ALL = 'all'
_ND = '__ndarray__'

def pack_arrays(x: Any) -> Any:
    if isinstance(x, Mapping):
        return {k: pack_arrays(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [pack_arrays(v) for v in x]
    if isinstance(x, np.ndarray):
        if x.dtype.hasobject:
            raise TypeError('pack_arrays: object arrays cannot be stored')
        a = np.ascontiguousarray(x)
        return {_ND: torch.from_numpy(np.frombuffer(a.tobytes(), np.uint8).copy()), 'dtype': a.dtype.str, 'shape': list(a.shape)}
    if isinstance(x, np.generic):
        return x.item()
    return x

def unpack_arrays(x: Any) -> Any:
    if isinstance(x, Mapping):
        if _ND in x:
            return np.frombuffer(x[_ND].numpy().tobytes(), np.dtype(x['dtype'])).reshape(x['shape']).copy()
        return {k: unpack_arrays(v) for k, v in x.items()}
    if isinstance(x, list):
        return [unpack_arrays(v) for v in x]
    return x

def gate_trend_metrics(seats: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    kinds = sorted({str(s['kind']) for s in seats})
    out: Dict[str, Any] = {}
    for suffix in ('', '_behind'):
        num: Dict[str, float] = {}
        den: Dict[str, float] = {}
        gaps: Dict[str, Dict[str, List[float]]] = {}
        for s in seats:
            fam = np.asarray(s['family'])
            live = np.asarray(s['live'], bool)
            if suffix:
                live = live & (np.asarray(s['phi'], np.float64) < 0.0)
            ht = np.asarray(s['ht'], np.float64)
            adv = np.asarray(s['adv'], np.float64)
            act = fam != S.FAMILY_WAIT
            wp = ht * (live & (fam == S.FAMILY_PLAY))
            ww = ht * (live & (fam == S.FAMILY_WAIT))
            gap = None
            if wp.sum() > 0 and ww.sum() > 0:
                gap = float((wp * adv).sum() / wp.sum() - (ww * adv).sum() / ww.sum())
            for g in (str(s['kind']), TREND_ALL):
                num[g] = num.get(g, 0.0) + float((ht * (live & act)).sum())
                den[g] = den.get(g, 0.0) + float((ht * live).sum())
                if gap is not None:
                    gaps.setdefault(g, {}).setdefault(str(s['game']), []).append(gap)
        for g in kinds + [TREND_ALL]:
            d = den.get(g, 0.0)
            out[f'gate_trend/act_rate{suffix}/{g}'] = num.get(g, 0.0) / d if d > 0 else float('nan')
            per_game = np.array([float(np.mean(v)) for v in (gaps.get(g) or {}).values()], np.float64)
            n = int(per_game.size)
            out[f'gate_trend/adv_gap{suffix}/{g}'] = float(per_game.mean()) if n else float('nan')
            out[f'gate_trend/adv_gap{suffix}_se/{g}'] = float(per_game.std(ddof=1) / math.sqrt(n)) if n >= 2 else float('nan')
            out[f'gate_trend/adv_gap{suffix}_games/{g}'] = n
    return out

def argmax_flips(prev: Optional[Mapping[str, np.ndarray]], cur: Mapping[str, np.ndarray]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for h in ('slot', 'cell'):
        m = np.asarray(cur[f'{h}_rows'], bool)
        out[f'probe_rows/{h}'] = float(m.sum())
        if prev is None or np.asarray(prev[f'{h}_rows']).shape != m.shape:
            out[f'probe_flip/{h}'] = float('nan')
            continue
        both = m & np.asarray(prev[f'{h}_rows'], bool)
        n = int(both.sum())
        diff = np.asarray(prev[h])[both] != np.asarray(cur[h])[both]
        out[f'probe_flip/{h}'] = float(diff.sum()) / n if n else float('nan')
    return out

def entropy_vs_baseline(cur: Mapping[str, np.ndarray], base: Mapping[str, np.ndarray], cards: np.ndarray) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    cards = np.asarray(cards, np.int64)
    for h in sorted(set(cur) & set(base)):
        x, y = (np.asarray(cur[h], np.float64), np.asarray(base[h], np.float64))
        if x.shape != y.shape:
            continue
        sel = np.isfinite(x) & np.isfinite(y)
        n = int(sel.sum())
        sx, sy = (float(x[sel].sum()), float(y[sel].sum()))
        out[f'probe_entropy/{h}'] = sx / n if n else float('nan')
        out[f'probe_entropy_il/{h}'] = sy / n if n else float('nan')
        out[f'entropy_vs_il/{h}'] = sx / sy if n and sy > 0 else float('nan')
        if h == 'cells' and cards.shape == x.shape:
            for c in sorted({int(v) for v in cards[sel & (cards >= 0)]}):
                m = sel & (cards == c)
                sy_c = float(y[m].sum())
                out[f'cell_entropy_vs_il/{c}'] = float(x[m].sum()) / sy_c if sy_c > 0 else float('nan')
    return out

def _rows_sha(sg: B.SeatGame) -> str:
    h = hashlib.sha256()
    for k, dt in (('tick', np.int64), ('family', np.int64), ('mu', np.float64)):
        h.update(k.encode() + b'\x00' + np.ascontiguousarray(np.asarray(sg.rows[k], dt)).tobytes())
    return h.hexdigest()

@dataclass
class WarmupResult:
    update: int
    metrics: Dict[str, Any]
    ev_fixed: Dict[str, Any]
    status: PR.WarmupStatus

class FixedSetEV:

    def __init__(self, learner: 'Learner', data: Sequence[B.UpdateData], *, expect_games: Optional[int]=-1, chunk: int=64) -> None:
        self.learner = learner
        self.data = list(data)
        if not self.data:
            raise ValueError('fixed set: no recorded data')
        want_digest = learner.policy_digest()
        bad = sorted({str(d.policy_digest) for d in self.data if str(d.policy_digest) != want_digest})
        if bad:
            raise ValueError(f"fixed set: recorded by policy {[b[:12] for b in bad]}, not the learner's acting weights {want_digest[:12]}")
        n_games = sum((len(d.games) for d in self.data))
        want = learner.cfg.critic.warmup.fixed_set_games if expect_games == -1 else expect_games
        if want is not None and n_games != int(want):
            raise ValueError(f'fixed set: {n_games} kept games, expected {want} (critic.warmup.fixed_set_games)')
        self.n_games = n_games
        self.chunk = int(chunk)
        ident = [[int(d.update), str(d.rollout_id), str(d.policy_digest), str(sg.game.game_id), int(sg.side), int(sg.n), float(sg.outcome), int(sg.game.end_tick), _rows_sha(sg)] for d in self.data for sg in d.seat_games()]
        self.digest = hashlib.sha256(json.dumps(sorted(ident), separators=(',', ':')).encode()).hexdigest()

    def __call__(self) -> Dict[str, Any]:
        sgs = [sg for d in self.data for sg in d.seat_games()]
        values = self.learner.critic_values(sgs, chunk=self.chunk)
        ev = ev_by_phase(sgs, values)
        ev['n_games'] = self.n_games
        ev['fixed_set_digest'] = self.digest
        return ev

class Learner:
    SCALER_FORCE = False
    hold_examples = False
    host_index = False

    def __init__(self, cfg: Any, policy: SFNet, reference: SFNet, critic: Critic, *, device: Any='cpu', monitor: Optional[M.Monitor]=None, seed: int=0, first_update: int=1, max_micro_rows: Optional[int]=None, max_micro_tokens: Optional[int]=None, tables_digest: Optional[str]=None, source: Optional[Mapping[str, Any]]=None, allow_failed_warmup: bool=False) -> None:
        for what, bad in (('bc.weight', cfg.bc.weight != 0.0), ('reward.shaping', cfg.reward.shaping != 'none'), ('policy.aux_heads', bool(cfg.policy.aux_heads)), ('policy.advantage_norm', cfg.policy.advantage_norm != 'per_update'), ('critic.value_priv', bool(cfg.critic.value_priv)), ('policy.lr_schedule', cfg.policy.lr_schedule != 'constant')):
            if bad:
                raise NotImplementedError(f'learner: {what} is not supported in P1 (plan default only)')
        self.cfg = cfg
        self.device = torch.device(device)
        self.precision = cfg.policy.backbone_dtype
        self.thresholds = M.Thresholds.from_mapping(cfg.monitor_thresholds())
        if self.precision == 'bf16' and self.device.type not in ('cuda', 'cpu'):
            raise ValueError(f'bf16 autocast needs a cuda or cpu device, not {self.device}')
        if self.precision == 'fp16' and self.device.type != 'cuda':
            raise ValueError(f'fp16 autocast needs a cuda device, not {self.device}')
        if float(policy.cfg.dropout) != 0.0 or policy.cfg.gate_bias is not None:
            raise ValueError('the PPO policy needs dropout 0 and gate_bias None (build it with ppo_config)')
        if reference.cfg.gate_bias is not None:
            raise ValueError('the KL reference needs gate_bias None')
        for what, mod in (('policy', policy), ('reference', reference), ('critic', critic)):
            check_model_policy_params(mod, what)
        self.policy = policy.to(self.device).train()
        self.reference = freeze(reference.to(self.device))
        self.critic = critic.to(self.device).train()
        set_policy_trainable(self.policy, cfg.policy.train_scope)
        p = cfg.policy
        self.opt = torch.optim.AdamW(self.policy.param_groups(p.weight_decay), lr=p.lr, betas=tuple(p.betas), eps=p.adam_eps, weight_decay=p.weight_decay)
        c = cfg.critic
        self.critic_opt = torch.optim.Adam(self.critic.trainable_parameters(), lr=c.lr, betas=tuple(c.betas), eps=c.adam_eps)
        amp_scale = self.precision == 'fp16' or bool(self.SCALER_FORCE)
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=amp_scale)
        self.critic_scaler = torch.amp.GradScaler(self.device.type, enabled=amp_scale)
        self._scaler_pending = False
        if monitor is not None:
            got = (float(monitor.base_lr), float(monitor.base_beta))
            if got != (float(p.lr), float(cfg.kl.beta)) or monitor.th != self.thresholds:
                raise ValueError(f'monitor (base_lr, base_beta) {got} or thresholds differ from the config ({p.lr}, {cfg.kl.beta}); build it from cfg (handoff)')
        self.monitor = monitor if monitor is not None else M.Monitor(thresholds=self.thresholds, base_lr=p.lr, base_beta=cfg.kl.beta)
        self.seed = int(seed)
        self.next_update = int(first_update)
        self.steps_total = 0
        self.max_micro_rows = int(p.micro_rows if max_micro_rows is None else max_micro_rows)
        self.max_micro_tokens = int(p.max_micro_tokens if max_micro_tokens is None else max_micro_tokens)
        if self.max_micro_rows < 1 or self.max_micro_tokens < 0:
            raise ValueError('max_micro_rows must be >= 1 and max_micro_tokens >= 0')
        self.grad_clip = float(p.grad_clip)
        self.grad_clip_raised = False
        self.clipped_frac_history: List[float] = []
        self.compat = compat_record(hazard_dt=cfg.rollout.hazard_dt, tables_digest=tables_digest)
        self.compat_digest = compat_digest(self.compat)
        self.config_digest = cfg.digest()
        self.source = dict(source or {})
        self.last_metrics: Dict[str, Any] = {}
        self._fdtype = next(self.policy.parameters()).dtype
        self.config_changes: List[Dict[str, Any]] = []
        self.warmup: Dict[str, Any] = {'done': 0, 'history': [], 'fixed_set_digest': None, 'status': None}
        self.critic_warmup: Optional[Dict[str, Any]] = None
        self.last_pin_check: Dict[str, int] = {}
        self.allow_failed_warmup = bool(allow_failed_warmup)
        self.effective_last: Dict[str, Any] = self._effective_mark()
        self._eff_monitor = self.monitor
        self.probe: Optional[Dict[str, Any]] = None
        self.probe_prev: Optional[Dict[str, np.ndarray]] = None
        self.probe_prev_digest: Optional[str] = None
        self._ref_digest: Optional[Tuple[Any, str]] = None
        self._lag1_prev: Optional[Tuple[Dict[str, torch.Tensor], str, str]] = None
        self._lag2_prev: Optional[Tuple[Dict[str, torch.Tensor], str, str]] = None
        self._parent_mod: Optional[SFNet] = None
        lc = getattr(cfg, 'learner', None)
        self.compile_mode = str(getattr(lc, 'compile_mode', '') or '')
        self.compile_dynamic = bool(getattr(lc, 'compile_dynamic', False))
        self.compile_requested = bool(self.compile_mode)
        self.compile_status: Dict[str, Any] = {'requested': self.compile_requested, 'mode': self.compile_mode, 'dynamic': self.compile_dynamic, 'active': False, 'smoke': 'pending' if self.compile_requested else 'off', 'backend': None, 'error': None, 'graphs': 0, 'recompiles': 0}
        self.__dict__['_compiled_policy'] = None
        self.__dict__['_compiled_reference'] = None
        self.__dict__['_compile_decided'] = not self.compile_requested
        self.__dict__['_compile_graph_base'] = 0
        self.__dict__['_compile_backups'] = []
        self.__dict__['_compile_methods'] = []

    @classmethod
    def from_il(cls, cfg: Any, path: Union[str, Path], *, device: Any='cpu', dtype: Optional[torch.dtype]=None, critic_from: Optional[Union[str, Path]]=None, require_warmup_pass: bool=True, allow_compat_change: bool=False, require_pin: bool=False, require_warmup: bool=False, **kw: Any) -> 'Learner':
        if require_warmup and critic_from is None:
            raise ValueError('require_warmup: the PPO run starts from a passed P3 critic warm-up (critic_from=, plan, P3)')
        pin = cfg.opponents.checkpoint_sha256.get('il_v4')
        if pin is None and require_pin:
            raise PinError('opponents.checkpoint_sha256.il_v4 is not set (pin the IL v4 copy before the run)')
        if pin is not None:
            got = IL.file_sha256(str(path))
            if got != pin:
                raise PinError(f'{path}: sha256 {got[:12]} != opponents.checkpoint_sha256.il_v4 {pin[:12]}')
        policy, rec = load_source_policy(path, device=device, dtype=dtype)
        if pin is not None and rec['sha256'] != pin:
            raise PinError(f"{path}: sha256 {rec['sha256'][:12]} != opponents.checkpoint_sha256.il_v4 {pin[:12]}")
        kw.setdefault('tables_digest', C.model_tables_digest(IL._tables_digest_map(rec.get('tables'))))
        rec.pop('tables', None)
        lr = cls(cfg, policy, make_reference(policy), Critic(policy), device=device, source=rec, **kw)
        if critic_from is not None:
            lr._load_warmup_critic(critic_from, require_pass=require_warmup_pass, allow_compat_change=allow_compat_change)
        return lr

    def _load_warmup_critic(self, path: Union[str, Path], *, require_pass: bool, allow_compat_change: bool) -> None:
        ck = torch.load(str(path), map_location='cpu', weights_only=False)
        ppo = ck.get('ppo') if isinstance(ck, dict) else None
        if not isinstance(ppo, dict) or ppo.get('version') != LEARNER_VERSION:
            raise ValueError(f'{path}: not a {LEARNER_VERSION} checkpoint')
        wu = ppo.get('warmup') or {}
        if int(ppo.get('steps_total', -1)) != 0 or int(ppo.get('next_update', 0)) != 1:
            raise ValueError(f"{path}: not a warm-up checkpoint (policy steps {ppo.get('steps_total')}, next update {ppo.get('next_update')})")
        if int(wu.get('done', 0)) < 1:
            raise ValueError(f'{path}: no warm-up update was run')
        if ppo['policy_digest'] != self.policy_digest():
            raise ValueError(f"{path}: warm-up acting weights {str(ppo['policy_digest'])[:12]} != this IL checkpoint {self.policy_digest()[:12]} (the critic's frozen step encoder must be the same)")
        if ppo['compat_digest'] != self.compat_digest and (not allow_compat_change):
            diff = sorted((k for k in set(self.compat) | set(ppo['compat']) if self.compat.get(k) != ppo['compat'].get(k)))
            raise ValueError(f'{path}: PPO compatibility digest changed since the warm-up ({diff}; N6)')
        status = wu.get('status') or {}
        if require_pass and status.get('passed') is not True:
            raise ValueError(f"{path}: the critic warm-up did not pass ({status.get('reason')}, {status.get('failures')}); F1 before any policy step")
        state = ppo['critic']
        se = {k[len('step_encoder.'):]: v for k, v in state.items() if k.startswith('step_encoder.')}
        own = self.critic.step_encoder.state_dict()
        if set(se) != set(own) or any((not torch.equal(se[k].to(own[k].device, own[k].dtype), own[k]) for k in own)):
            raise ValueError(f"{path}: the warm-up critic's frozen step encoder differs from this IL checkpoint's")
        self.critic.load_state_dict(state, strict=True)
        self.critic_opt.load_state_dict(ppo['critic_optimizer'])
        self._apply_critic_hparams()
        self.critic_warmup = {'path': str(Path(path).resolve()), 'sha256': IL.file_sha256(str(path)), 'updates': int(wu['done']), 'fixed_set_digest': wu.get('fixed_set_digest'), 'ev_warmup_end': status.get('ev_warmup_end'), 'passed': status.get('passed'), 'reason': status.get('reason'), 'config_digest': ppo.get('config_digest'), 'compat_digest': ppo['compat_digest']}
        self.source['critic_warmup'] = dict(self.critic_warmup)

    @classmethod
    def from_checkpoint(cls, path: Union[str, Path], cfg: Any, *, device: Any='cpu', monitor: Optional[M.Monitor]=None, baselines: Optional[M.Baselines]=None, allow_compat_change: bool=False, config_change: Optional[Mapping[str, Any]]=None, **kw: Any) -> 'Learner':
        ck = torch.load(str(path), map_location='cpu', weights_only=False)
        ppo = ck.get('ppo') if isinstance(ck, dict) else None
        if not isinstance(ppo, dict) or ppo.get('version') != LEARNER_VERSION:
            raise ValueError(f'{path}: not a {LEARNER_VERSION} checkpoint')
        pending: Optional[Dict[str, Any]] = None
        if cfg.digest() != ppo['config_digest']:
            if config_change is None:
                raise ValueError(f"config digest {cfg.digest()} != checkpoint {ppo['config_digest']} (a mid-run change needs config_change=config.config_change(old, new, ...))")
            if not isinstance(ppo.get('config'), Mapping):
                raise ValueError(f'{path}: the checkpoint has no stored config to check a change against')
            old = C.from_dict(json.loads(json.dumps(ppo['config'])))
            if old.digest() != ppo['config_digest']:
                raise ValueError(f'{path}: the stored config does not rebuild to the stored digest')
            C.check_config_change(config_change, old, cfg)
            if int(config_change['update']) != int(ppo['next_update']):
                raise ValueError(f"config change applies from update {config_change['update']}, the checkpoint continues with update {ppo['next_update']}")
            pending = json.loads(json.dumps(dict(config_change)))
        elif config_change is not None:
            raise ValueError("config_change given but the config digest already equals the checkpoint's")
        pin = cfg.opponents.checkpoint_sha256.get('il_v4')
        src_sha = (ppo.get('source') or {}).get('sha256')
        if pin is not None and src_sha != pin:
            raise PinError(f"{path}: the run started from {(str(src_sha)[:12] if src_sha else 'an unrecorded file')}, not the pinned IL v4 {pin[:12]}")
        ema = ck['model_ema']
        d_ema = state_dict_digest(ema)
        if d_ema != ppo['policy_digest']:
            raise ValueError(f"{path}: model_ema digest {d_ema[:12]} != stored policy digest {str(ppo['policy_digest'])[:12]}")
        raw = ck.get('model_raw')
        if raw is not None and raw is not ema and (state_dict_digest(raw) != d_ema):
            raise ValueError(f'{path}: model_raw differs from model_ema (the PPO learner saves them equal)')
        policy = model_from_state(ck['model_config'], ema, device=device)
        ref = model_from_state(ppo['reference']['model_config'], ppo['reference']['state'], device=device)
        d_ref = state_dict_digest(ref.state_dict())
        if d_ref != ppo['reference'].get('digest'):
            raise ValueError(f"{path}: reference digest {d_ref[:12]} != stored {str(ppo['reference'].get('digest'))[:12]}")
        critic = Critic(model_from_state(ck['model_config'], ema, device=device))
        critic.load_state_dict(ppo['critic'], strict=True)
        restored = monitor is None
        if monitor is None:
            if baselines is None and ppo.get('monitor_baselines') is not None:
                baselines = M.Baselines.from_mapping(ppo['monitor_baselines'])
            mkw: Dict[str, Any] = {}
            if ppo.get('monitor_dashboard'):
                mkw['dashboard_path'] = ppo['monitor_dashboard']
            if pending is not None:
                mkw.update(base_lr=float(cfg.policy.lr), base_beta=float(cfg.kl.beta))
            monitor = M.Monitor.from_state(ppo['monitor'], baselines, M.Thresholds.from_mapping(cfg.monitor_thresholds()), **mkw)
        kw.setdefault('tables_digest', ppo['compat'].get('tables_digest'))
        kw.setdefault('seed', ppo['seed'])
        kw.setdefault('first_update', ppo['next_update'])
        kw.setdefault('source', ppo.get('source'))
        lr = cls(cfg, policy, ref, critic, device=device, monitor=monitor, **kw)
        if lr.policy_digest() != d_ema:
            raise ValueError(f'{path}: rebuilt policy digest {lr.policy_digest()[:12]} != {d_ema[:12]}')
        if lr.compat_digest != ppo['compat_digest'] and (not allow_compat_change):
            diff = sorted((k for k in set(lr.compat) | set(ppo['compat']) if lr.compat.get(k) != ppo['compat'].get(k)))
            raise ValueError(f'PPO compatibility digest changed ({diff}); re-check before continuing')
        lr.opt.load_state_dict(ck['optimizer'])
        lr.critic_opt.load_state_dict(ppo['critic_optimizer'])
        if lr.scaler.is_enabled() and ck.get('scaler'):
            lr.scaler.load_state_dict(ck['scaler'])
        if lr.critic_scaler.is_enabled() and ppo.get('critic_scaler'):
            lr.critic_scaler.load_state_dict(ppo['critic_scaler'])
        lr._apply_critic_hparams()
        lr.steps_total = int(ppo['steps_total'])
        lr.grad_clip = float(ppo['grad_clip'])
        lr.grad_clip_raised = bool(ppo['grad_clip_raised'])
        lr.clipped_frac_history = [float(x) for x in ppo['clipped_frac_history']]
        lr.last_metrics = dict(ck.get('metrics') or {})
        lr.config_changes = [dict(r) for r in ppo.get('config_changes') or []]
        if pending is not None:
            lr.config_changes.append(pending)
        if ppo.get('warmup') is not None:
            lr.warmup = copy.deepcopy(ppo['warmup'])
        lr.critic_warmup = copy.deepcopy(ppo.get('critic_warmup'))
        if ppo.get('effective_last') is not None and pending is None and restored:
            lr.effective_last = dict(ppo['effective_last'])
        if ppo.get('probe') is not None:
            lr.probe = unpack_arrays(ppo['probe'])
            lr.probe_prev = unpack_arrays(ppo.get('probe_prev'))
            lr.probe_prev_digest = ppo.get('probe_prev_digest')
        return lr

    def adopt(self, other: 'Learner') -> None:
        if type(other) is not type(self):
            raise ValueError(f'cannot adopt a {type(other).__name__}')
        if other.config_digest != self.config_digest or other.compat_digest != self.compat_digest:
            raise ValueError('cannot adopt a learner of another config or compatibility digest')
        if other.device != self.device:
            raise ValueError(f'cannot adopt a learner on {other.device} (this one is on {self.device})')
        state = dict(other.__dict__)
        self.__dict__.clear()
        self.__dict__.update(state)

    def change_config(self, new_cfg: Any, *, reason: str, update: Optional[int]=None) -> Dict[str, Any]:
        u = self.next_update if update is None else int(update)
        if u != self.next_update:
            raise ValueError(f'a config change applies from the next update {self.next_update}, not {u}')
        new_lc = getattr(new_cfg, 'learner', None)
        new_mode = str(getattr(new_lc, 'compile_mode', '') or '')
        new_dynamic = bool(getattr(new_lc, 'compile_dynamic', False))
        if (new_mode, new_dynamic) != (getattr(self, 'compile_mode', ''), getattr(self, 'compile_dynamic', False)):
            if self.__dict__.get('_compile_decided', True):
                raise ValueError('learner compile settings are fixed at block start; start a new block')
            self.compile_mode, self.compile_dynamic = (new_mode, new_dynamic)
            self.compile_requested = bool(new_mode)
            self.compile_status.update({'requested': self.compile_requested, 'mode': new_mode, 'dynamic': new_dynamic, 'smoke': 'pending' if new_mode else 'off'})
        rec = C.config_change(self.cfg, new_cfg, update=u, reason=reason)
        th = M.Thresholds.from_mapping(new_cfg.monitor_thresholds())
        if th != self.thresholds:
            self.monitor.apply_thresholds(th, update=u, reason=reason)
            self.thresholds = th
        self.cfg = new_cfg
        self.config_digest = new_cfg.digest()
        self.monitor.base_lr = float(new_cfg.policy.lr)
        self.monitor.base_beta = float(new_cfg.kl.beta)
        self.config_changes.append(rec)
        self.effective_last = self._effective_mark()
        if int(new_cfg.policy.rollout_lag) < 1:
            self._lag1_prev = None
        if int(new_cfg.policy.rollout_lag) < 2:
            self._lag2_prev = None
        return rec

    def _effective_mark(self) -> Dict[str, Any]:
        return {'lr': float(self.monitor.lr), 'beta': float(self.monitor.beta), 'seq': int(self.monitor.scale_seq)}

    def _set_lr(self, lr: float) -> List[float]:
        for g in self.opt.param_groups:
            g['lr'] = lr * float(g.get('lr_mult', 1.0))
        return self._read_lr()

    def _read_lr(self) -> List[float]:
        return [float(g['lr']) / float(g.get('lr_mult', 1.0)) for g in self.opt.param_groups]

    def _effective_start(self, u: int) -> Dict[str, Any]:
        lr, beta = (float(self.monitor.lr), float(self.monitor.beta))
        rec: Dict[str, Any] = {'effective/lr_planned': lr, 'effective/beta_planned': beta, 'effective/lr_config': float(self.cfg.policy.lr), 'effective/beta_config': float(self.cfg.kl.beta)}
        fails: List[str] = []
        last = self.effective_last
        got = None
        if self._eff_monitor is not self.monitor or int(last['seq']) > int(self.monitor.scale_seq):
            rec['effective/chain'] = 'rebased (the monitor was replaced since the last read-back)'
        else:
            got = self.monitor.planned_since(int(last['seq']), float(last['lr']), float(last['beta']))
            if got is None:
                rec['effective/chain'] = 'unverifiable (factor log trimmed)'
        if got is not None:
            elr, ebeta, entries = got
            rec['effective/chain'] = 'ok'
            rec['effective/chain_factors'] = len(entries)
            if not _close(elr, lr):
                fails.append(f"planned lr {lr!r} != last read-back {last['lr']!r} x logged factors = {elr!r}")
            if not _close(ebeta, beta):
                fails.append(f"planned beta {beta!r} != last read-back {last['beta']!r} x logged factors = {ebeta!r}")
        found = self._read_lr()
        rec['effective/lr_groups_found_min'], rec['effective/lr_groups_found_max'] = (min(found), max(found))
        groups = self._set_lr(lr)
        rec['effective/lr_groups_min'], rec['effective/lr_groups_max'] = (min(groups), max(groups))
        if not all((_close(x, lr) for x in groups)):
            fails.append(f'policy param groups hold lr {sorted(set(groups))}, planned {lr!r}')
        crit = [float(g['lr']) for g in self.critic_opt.param_groups]
        rec['effective/critic_lr'] = crit[0] if len(set(crit)) == 1 else crit
        if not all((_close(x, self.cfg.critic.lr) for x in crit)):
            fails.append(f'critic param groups hold lr {sorted(set(crit))}, config {self.cfg.critic.lr!r}')
        if fails:
            rec['effective/failures'] = fails
            self._monitor_stop('effective_values', '; '.join(fails), u, rec)
            raise EffectiveValueError(f"update {u}: effective lr / beta differ from the plan: {'; '.join(fails)}")
        return rec

    def _effective_end(self, u: int, rec: Dict[str, Any], lr: float, beta: float, actions: Sequence[M.Action]) -> List[M.Action]:
        elr, ebeta = (float(lr), float(beta))
        for a in actions:
            if a.kind == 'lr_scale':
                elr *= float(a.value)
            elif a.kind == 'beta_scale':
                ebeta *= float(a.value)
        nlr, nbeta = (float(self.monitor.lr), float(self.monitor.beta))
        groups = self._set_lr(nlr)
        rec.update({'effective/next_lr_planned': nlr, 'effective/next_beta_planned': nbeta, 'effective/next_lr_groups_min': min(groups), 'effective/next_lr_groups_max': max(groups)})
        fails = []
        if not _close(elr, nlr):
            fails.append(f'lr after the actions {nlr!r} != {lr!r} x action factors = {elr!r}')
        if not _close(ebeta, nbeta):
            fails.append(f'beta after the actions {nbeta!r} != {beta!r} x action factors = {ebeta!r}')
        if not all((_close(x, nlr) for x in groups)):
            fails.append(f'policy param groups hold lr {sorted(set(groups))} after the actions, planned {nlr!r}')
        self.effective_last = {'lr': nlr, 'beta': nbeta, 'seq': int(self.monitor.scale_seq)}
        self._eff_monitor = self.monitor
        if not fails or self.monitor.stopped:
            return []
        rec['effective/failures'] = fails
        return self._monitor_stop('effective_values', '; '.join(fails), u, {'failures': fails})

    def _probe_items(self) -> List[SeatItem]:
        pr = self.probe or {}
        dev = self.device
        full = all((k in pr for k in PROBE_ROW_KEYS))
        out = []
        for i, (ex, n, play, slot, temp, tok) in enumerate(zip(pr['examples'], pr['n'], pr['play'], pr['slot'], pr['temperature'], pr['tok'])):
            action = {'slot': torch.from_numpy(np.asarray(slot, np.int64)).to(dev)}
            dt = torch.empty(0)
            if full:
                for k in ('family', 'cell', 'ability'):
                    action[k] = torch.from_numpy(np.asarray(pr[k][i], np.int64)).to(dev)
                action['play_blocked'] = torch.from_numpy(np.asarray(pr['play_blocked'][i], bool)).to(dev)
                dt = torch.from_numpy(np.asarray(pr['dt'][i], np.float64)).to(dev)
            ok = pr['client_slot_ok'][i] if pr.get('client_slot_ok') is not None else None
            out.append(SeatItem(index=i, sg=None, held=ex, n=int(n), temperature=tuple(temp), action=action, dt=dt, mu=torch.empty(0), row_type=torch.empty(0), play=torch.from_numpy(np.asarray(play, bool)).to(dev), card=np.empty(0), tok=tuple(tok), client_ok=None if ok is None else np.asarray(ok, bool)))
        return out

    def _make_probe(self, items: Sequence[SeatItem], update: int) -> None:
        cap = int(self.cfg.monitor.probe_rows)
        if cap <= 0 or self.probe is not None:
            return
        chosen, rows = ([], 0)
        for it in sorted(items, key=lambda x: (str(x.sg.game.game_id), int(x.sg.side))):
            if rows >= cap:
                break
            chosen.append(it)
            rows += it.n
        self.probe = {'update': int(update), 'rows': rows, 'ids': [[str(it.sg.game.game_id), int(it.sg.side)] for it in chosen], 'examples': [copy.deepcopy(it.example) for it in chosen], 'n': [int(it.n) for it in chosen], 'play': [it.play.cpu().numpy().astype(bool) for it in chosen], 'slot': [it.action['slot'].cpu().numpy().astype(np.int64) for it in chosen], 'temperature': [list(it.temperature) for it in chosen], 'tok': [list(it.tok) for it in chosen], 'family': [it.action['family'].cpu().numpy().astype(np.int64) for it in chosen], 'cell': [it.action['cell'].cpu().numpy().astype(np.int64) for it in chosen], 'ability': [it.action['ability'].cpu().numpy().astype(np.int64) for it in chosen], 'play_blocked': [it.action['play_blocked'].cpu().numpy().astype(bool) for it in chosen], 'dt': [it.dt.cpu().numpy().astype(np.float64) for it in chosen], 'card': [np.asarray(it.card, np.int64) for it in chosen], 'client_slot_ok': [_client_ok(it).copy() for it in chosen], 'il_entropy': None, 'il_digest': None}

    @torch.no_grad()
    def probe_argmax(self) -> Optional[Dict[str, np.ndarray]]:
        return self._probe_eval(entropy=False)[0]

    @torch.no_grad()
    def _probe_eval(self, *, entropy: bool) -> Tuple[Optional[Dict[str, np.ndarray]], Optional[Dict[str, np.ndarray]]]:
        if not self.probe:
            return (None, None)
        items = self._probe_items()
        entropy = bool(entropy) and all((k in self.probe for k in PROBE_ROW_KEYS))
        res: Dict[int, Tuple[np.ndarray, ...]] = {}
        ents: Dict[int, Dict[str, np.ndarray]] = {}
        for micro in self._micro(items):
            b = self._batch(micro)
            out = self._forward(self.policy, b, self._cell_args(b, micro), micro)
            sl = out['slot'].detach()
            sleg = LP.legal(sl)
            s_rows = sleg.sum(-1) >= 2
            s_arg = torch.where(sleg, sl.double(), torch.full_like(sl, -math.inf, dtype=torch.float64)).argmax(-1)
            cells = LP.row_cells(out)
            if cells is None:
                c_rows = torch.zeros_like(s_rows)
                c_arg = torch.full_like(s_arg, -1)
            else:
                cells = cells.detach()
                cleg = LP.legal(cells)
                play = torch.cat([it.play for it in micro])
                c_rows = play & (cleg.sum(-1) >= 2)
                c_arg = torch.where(cleg, cells.double(), torch.full_like(cells, -math.inf, dtype=torch.float64)).argmax(-1)
            ent_rows: Dict[str, np.ndarray] = {}
            if entropy:
                ent = LP.head_entropy(out, _cat(micro, 'dt'), _cat_action(micro))
                for k, mk in ENT_MASK.items():
                    if k in ent:
                        x = ent[k].detach().double()
                        x = torch.where(ent[mk].bool() & torch.isfinite(x), x, torch.full_like(x, math.nan))
                        ent_rows[L.canonical_head(k)] = x.cpu().numpy()
            off = 0
            for it in micro:
                sl_ = slice(off, off + it.n)
                res[it.index] = tuple((x[sl_].cpu().numpy() for x in (s_arg, s_rows, c_arg, c_rows)))
                ents[it.index] = {h: v[sl_] for h, v in ent_rows.items()}
                off += it.n
        parts = [res[i] for i in range(len(items))]
        s_rows = np.concatenate([p[1] for p in parts]).astype(bool)
        c_rows = np.concatenate([p[3] for p in parts]).astype(bool)
        arg = {'slot': np.where(s_rows, np.concatenate([p[0] for p in parts]), -1).astype(np.int64), 'slot_rows': s_rows, 'cell': np.where(c_rows, np.concatenate([p[2] for p in parts]), -1).astype(np.int64), 'cell_rows': c_rows}
        if not entropy:
            return (arg, None)
        heads = sorted(ents[0]) if ents else []
        return (arg, {h: np.concatenate([ents[i][h] for i in range(len(items))]).astype(np.float64) for h in heads})

    def set_reference(self, model: SFNet) -> None:
        check_model_policy_params(model, 'reference')
        self.reference = make_reference(model).to(self.device)
        self._ref_digest = None
        if self.compile_requested and self.compile_status.get('active'):
            se, cd = (self.reference.step_encoder, self.reference.cells)
            se.packed = True
            se.pad_multiple = 0 if self.compile_dynamic else 4096
            se.compiled = cd.compiled = self.policy.step_encoder.compiled
            cd.pad_rows = 0 if self.compile_dynamic else 64
            cd.p_regions = True
            temporal = self.reference.temporal
            kw = dict(self.__dict__['_compile_kwargs'])
            self.__dict__['_compile_methods'].append((temporal, temporal.forward))
            temporal.forward = torch.compile(temporal.forward, **kw)

    def _apply_critic_hparams(self) -> None:
        c = self.cfg.critic
        for g in self.critic_opt.param_groups:
            g['lr'] = float(c.lr)
            g['betas'] = tuple((float(b) for b in c.betas))
            g['eps'] = float(c.adam_eps)

    def _warmup_gate(self) -> None:
        if self.steps_total != 0 or self.allow_failed_warmup or int(self.warmup.get('done', 0)) < 1:
            return
        st = self.warmup.get('status') or {}
        if not (st.get('stop') and st.get('passed') is True):
            state = 'did not pass' if st.get('stop') else 'has not finished'
            raise RuntimeError(f"the critic warm-up {state} ({st.get('reason')}, {st.get('failures')}): no policy step before a passed warm-up")

    def policy_digest(self) -> str:
        return state_dict_digest(self.policy.state_dict())

    def reference_digest(self) -> str:
        return state_dict_digest(self.reference.state_dict())

    def _reference_digest_cached(self) -> str:
        c = self._ref_digest
        if c is None or c[0] is not self.reference:
            c = self._ref_digest = (self.reference, self.reference_digest())
        return c[1]

    def load(self, root: Union[str, Path], update: int, *, expect_games: Optional[int]=None, expect_workers: Optional[int]=None, expect_rollout_id: Optional[str]=None, expect_config_digest: Optional[str]=None, expect_code_digest: Optional[str]=None, snapshot_sha256: Optional[Mapping[str, str]]=None, require_pins: bool=False, expect_policy_digest: Optional[str]=None) -> B.UpdateData:
        if expect_policy_digest is None:
            data = B.load_update(root, update, expect_workers=expect_workers, expect_games=expect_games, expect_policy_digest=self.policy_digest(), expect_rollout_id=expect_rollout_id, expect_config_digest=expect_config_digest, expect_code_digest=expect_code_digest)
        else:
            from model_core.ppo import overlap as OV
            own, par = (self.policy_digest(), self.lag1_digest())
            ok = {own} | ({par} if par is not None else set()) | set(self.lag_digests())
            if str(expect_policy_digest) not in ok:
                raise OV.LagError(f"O1: round played by {str(expect_policy_digest)[:12]}; the learner accepts its own {own[:12]} or its lag-1 parent {(str(par)[:12] if par else 'none')}" + (f' (or {[d[:12] for d in self.lag_digests()[1:]]})' if self._lag2_prev else ''))
            data = B.load_update(root, update, expect_workers=expect_workers, expect_games=expect_games, expect_policy_digest=str(expect_policy_digest), expect_rollout_id=expect_rollout_id, expect_config_digest=expect_config_digest, expect_code_digest=expect_code_digest)
        self.last_pin_check = verify_shard_pins(data, self.cfg, snapshot_sha256=snapshot_sha256, require=require_pins)
        return data

    def _amp(self) -> contextlib.AbstractContextManager:
        if self.precision == 'bf16':
            return torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
        if self.precision == 'fp16':
            return torch.autocast(device_type=self.device.type, dtype=torch.float16)
        return contextlib.nullcontext()

    def _compile_metrics(self) -> Dict[str, Any]:
        if not self.compile_requested:
            return {}
        out = dict(self.compile_status)
        out['compile_mode'] = out.pop('mode', self.compile_mode)
        out['compile_dynamic'] = bool(out.pop('dynamic', self.compile_dynamic))
        return {f'learner_compile/{k}': v for k, v in out.items()}

    def _compile_counter(self) -> int:
        from torch._dynamo.utils import counters
        return int(counters['stats'].get('unique_graphs', 0))

    def _compile_smoke_pass(self, it: SeatItem, b: Mapping[str, Any], ca: Mapping[str, Any]) -> Tuple[Dict[str, torch.Tensor], Tuple[Any, ...]]:
        with torch.enable_grad():
            out = self._forward(self.policy, b, ca, [it])
            loss = out['z'].square().mean() + out['family'].square().mean()
            params = [p for p in self.policy.parameters() if p.requires_grad]
            grads = torch.autograd.grad(loss, params, allow_unused=True)
            z = self.critic.step_features(b)
            rb = self._row_batch([it])
            with self._amp():
                values = self.critic.values_from_steps(z, rb['row_valid'], rb['pos'], rb['tq'])
            cg = torch.autograd.grad(values.square().mean(), self.critic.trainable_parameters(), allow_unused=True)
        result = {'policy/' + k: v.detach() for k, v in out.items() if torch.is_tensor(v)}
        result['critic'] = values.detach()
        with torch.no_grad():
            ref = self._forward(self.reference, b, ca, [it])
        result.update({'reference/' + k: v.detach() for k, v in ref.items() if torch.is_tensor(v)})
        return (result, tuple((None if g is None else g.detach() for g in grads + cg)))

    def _compile_configure(self, regions: Mapping[str, Any]) -> None:
        for model in (self.policy, self.reference):
            se, cd = (model.step_encoder, model.cells)
            self.__dict__['_compile_backups'].append((se, cd, se.packed, se.pad_multiple, se.compiled, cd.compiled, cd.pad_rows, cd.p_regions))
            se.packed = True
            se.pad_multiple = 0 if self.compile_dynamic else 4096
            se.compiled = regions
            cd.compiled = regions
            cd.pad_rows = 0 if self.compile_dynamic else 64
            cd.p_regions = True
        se = self.critic.step_encoder
        self.__dict__['_compile_backups'].append((se, None, se.packed, se.pad_multiple, se.compiled, None, None, None))
        se.packed = True
        se.pad_multiple = 0 if self.compile_dynamic else 4096
        se.compiled = regions

    def _compile_restore(self) -> None:
        for se, cd, packed, pad_multiple, compiled, cd_compiled, cd_pad_rows, p_regions in self.__dict__.get('_compile_backups', []):
            se.packed, se.pad_multiple, se.compiled = (packed, pad_multiple, compiled)
            if cd is not None:
                cd.compiled, cd.pad_rows, cd.p_regions = (cd_compiled, cd_pad_rows, p_regions)
        self.__dict__['_compile_backups'] = []
        for module, fn in self.__dict__.get('_compile_methods', []):
            module.forward = fn
        self.__dict__['_compile_methods'] = []
        self.__dict__['_compiled_policy'] = None
        self.__dict__['_compiled_reference'] = None
        self.critic.set_compiled_temporal(None)

    def _compile_decide(self, data: B.UpdateData) -> None:
        if self.__dict__.get('_compile_decided', True):
            return
        self.__dict__['_compile_decided'] = True
        start = time.perf_counter()
        devices = [self.device.index or 0] if self.device.type == 'cuda' else []
        try:
            it = self._item(0, next(iter(data.seat_games())))
            b = self._batch([it])
            ca = self._cell_args(b, [it])
            with torch.random.fork_rng(devices=devices):
                baseline, baseline_grad = self._compile_smoke_pass(it, b, ca)
                from model_core.nn.sf_net import compile_regions
                try:
                    import torch._functorch.config as _fconf
                    if hasattr(_fconf, 'donated_buffer'):
                        _fconf.donated_buffer = False
                except Exception:
                    pass
                backend = os.environ.get('PPO_LEARNER_COMPILE_BACKEND', '').strip() or None
                self.__dict__['_compile_graph_base'] = self._compile_counter()
                regions = compile_regions(self.compile_mode, self.compile_dynamic, backend=backend)
                self._compile_configure(regions)
                kw: Dict[str, Any] = {'dynamic': self.compile_dynamic}
                if backend:
                    kw['backend'] = backend
                elif self.compile_mode != 'default':
                    kw['mode'] = self.compile_mode
                self.__dict__['_compile_kwargs'] = dict(kw)
                for model in (self.policy, self.reference):
                    temporal = model.temporal
                    self.__dict__['_compile_methods'].append((temporal, temporal.forward))
                    temporal.forward = torch.compile(temporal.forward, **kw)
                self.critic.set_compiled_temporal(torch.compile(self.critic.temporal, **kw))
                got, got_grad = self._compile_smoke_pass(it, b, ca)
                half = str(getattr(self.cfg.policy, 'backbone_dtype', 'fp32')) in ('fp16', 'bf16')
                tol = {'atol': 1e-09, 'rtol': 1e-09} if self._fdtype == torch.float64 else {'atol': 0.02, 'rtol': 0.02} if half else {'atol': 1e-05, 'rtol': 0.0001}
                for key in baseline:
                    torch.testing.assert_close(got[key], baseline[key], **tol, msg=lambda m: f'{key}: {m}')
                for i, (a, b_) in enumerate(zip(baseline_grad, got_grad)):
                    if a is None or b_ is None:
                        nonempty = a if a is not None else b_
                        if nonempty is not None and bool(torch.count_nonzero(nonempty)):
                            raise RuntimeError(f'smoke gradient {i}: nonzero / None mismatch')
                        continue
                    if half and self._fdtype != torch.float64:
                        num, den = (float((b_.double() - a.double()).norm()), float(a.double().norm()))
                        if not num <= COMPILE_HALF_GRAD_RTOL * den + 1e-12:
                            raise RuntimeError(f'smoke gradient {i}: relative error {num / max(den, 1e-30):.3g} > {COMPILE_HALF_GRAD_RTOL} (half-precision backbone)')
                        continue
                    torch.testing.assert_close(b_, a, **tol)
            graphs = self._compile_counter() - self.__dict__['_compile_graph_base']
            if graphs > COMPILE_MAX_GRAPHS:
                raise RuntimeError(f'torch.compile produced {graphs} graphs during smoke (limit {COMPILE_MAX_GRAPHS})')
            self.__dict__['_compile_smoke_graphs'] = graphs
            self.compile_status.update({'active': True, 'smoke': 'pass', 'backend': backend or 'inductor', 'graphs': int(graphs), 'recompiles': 0, 'error': None})
        except Exception as exc:
            self._compile_restore()
            self.compile_status.update({'active': False, 'smoke': 'fallback', 'backend': None, 'error': f'{type(exc).__name__}: {exc}'[:2000]})
        self.compile_status['warmup_seconds'] = time.perf_counter() - start

    def _compile_check_budget(self) -> None:
        if not self.compile_requested or not self.compile_status.get('active'):
            return
        graphs = self._compile_counter() - self.__dict__.get('_compile_graph_base', 0)
        if graphs > COMPILE_MAX_GRAPHS:
            raise RuntimeError(f'torch.compile graph budget exceeded: {graphs} > {COMPILE_MAX_GRAPHS}')
        self.compile_status['graphs'] = int(graphs)
        self.compile_status['recompiles'] = max(0, int(graphs) - self.__dict__.get('_compile_smoke_graphs', 0))

    def _item(self, i: int, sg: B.SeatGame) -> SeatItem:
        dev = self.device
        r = sg.rows
        act = {k: torch.from_numpy(r[k].astype(np.int64)).to(dev) for k in ('family', 'slot', 'cell', 'ability')}
        act['play_blocked'] = torch.from_numpy(r['play_blocked'].astype(bool)).to(dev)
        fam = act['family']
        ex = sg.example()
        row = ex['tokens']['row']
        play_h = r['family'].astype(np.int64) == S.FAMILY_PLAY
        return SeatItem(index=i, sg=sg, held=ex if self.hold_examples else None, n=sg.n, temperature=sg.temperature, action=act, dt=torch.from_numpy(r['dt'].astype(np.float64)).to(dev), mu=torch.from_numpy(r['mu'].astype(np.float64)).to(dev), row_type=fam, play=fam == S.FAMILY_PLAY, card=r['card'].astype(np.int64), tok=item_tokens(ex), row_pos=np.array(row['pos'], copy=True), row_tq=np.array(row['tq'], copy=True), play_host=play_h, slot_host=np.where(play_h, r['slot'].astype(np.int64), -1))

    def _micro(self, items: Sequence[SeatItem]) -> List[List[SeatItem]]:
        return split_micro(items, self.max_micro_rows, self.max_micro_tokens)

    def micro_stats(self, items: Sequence[SeatItem]) -> Dict[str, Any]:
        mic = self._micro(items)
        cost = [IL.micro_cost(sum((it.n for it in m)), max((getattr(it, 'tok', (0, 0))[0] for it in m)), max((getattr(it, 'tok', (0, 0))[1] for it in m))) for m in mic]
        cap = self.max_micro_tokens
        return {'micro_rows': self.max_micro_rows, 'micro_token_cap': cap, 'micro_batches': len(mic), 'micro_rows_max': max((sum((it.n for it in m)) for m in mic), default=0), 'micro_tokens_max': max(cost, default=0), 'micro_over_token_cap': int(sum((1 for c in cost if cap and c > cap)))}

    def _batch(self, items: Sequence[SeatItem], host_index: Optional[bool]=None) -> Dict[str, Any]:
        c = TK.collate([it.example for it in items])
        b = _to_torch(c, self.device, self._fdtype)
        if self.host_index if host_index is None else host_index:
            hx = host_index_of(c, items)
            b[HOST_INDEX_KEY if 'ridx' in hx else HOST_ROWS_KEY] = _hx_to(hx, self.device)
        return b

    def _host_index_decide(self, items: Sequence[SeatItem]) -> None:
        if not self.host_index or self.__dict__.get('_host_index_decided'):
            return
        self.__dict__['_host_index_decided'] = True
        status: Dict[str, Any] = {'active': False, 'check': 'not run'}
        devices = [self.device.index or 0] if self.device.type == 'cuda' else []
        try:
            micro = self._micro(items)[0]
            outs = []
            with torch.no_grad(), torch.random.fork_rng(devices=devices):
                for hx in (False, True):
                    b = self._batch(micro, host_index=hx)
                    torch.manual_seed(20261113)
                    o = self._forward(self.policy, b, self._cell_args(b, micro), micro)
                    with self._amp():
                        v = self.critic.values_from_steps(self.critic.step_features(b), b['row']['row_valid'], b['row']['pos'], b['row']['tq'], sel=batch_row_sel(b) if hx else None)
                    outs.append((o, v))
            (o0, v0), (o1, v1) = outs
            bad = [k for k in OUT_ROW_KEYS + ('cells', 'cell_play_index') if (k in o0) != (k in o1) or (k in o0 and (not torch.equal(o0[k], o1[k])))]
            if not torch.equal(v0, v1):
                bad.append('critic')
            status = {'active': not bad, 'check': 'equal' if not bad else 'differs: ' + ', '.join(bad)}
        except Exception as e:
            status = {'active': False, 'check': f'error: {type(e).__name__}: {e}'[:300]}
        self.__dict__['host_index_status'] = status
        if not status['active']:
            self.host_index = False
            print(f"learner: host index off ({status['check']})", file=sys.stderr, flush=True)

    def _host_index_metrics(self) -> Dict[str, Any]:
        st = self.__dict__.get('host_index_status')
        return {} if not st else {'learner_host_index/active': bool(st['active']), 'learner_host_index/check': str(st['check'])}

    def _cell_args(self, b: Mapping[str, Any], items: Sequence[SeatItem]) -> Dict[str, torch.Tensor]:
        rv = b['row']['row_valid']
        cell_rows = torch.zeros_like(rv, dtype=torch.bool)
        play_slot = torch.full(rv.shape, -1, dtype=torch.long, device=rv.device)
        for bi, it in enumerate(items):
            cell_rows[bi, :it.n] = it.play
            play_slot[bi, :it.n] = torch.where(it.play, it.action['slot'], torch.full_like(it.action['slot'], -1))
        return {'cell_rows': cell_rows, 'play_slot': play_slot}

    def _forward(self, model: SFNet, b: Mapping[str, Any], ca: Mapping[str, torch.Tensor], micro: Optional[Sequence[SeatItem]]=None) -> Dict[str, torch.Tensor]:
        with self._amp():
            compiled = self.__dict__.get('_compiled_policy') if model is self.policy else self.__dict__.get('_compiled_reference') if model is self.reference else None
            fn = compiled if compiled is not None else model
            out = fn(b, cell_rows=ca['cell_rows'], play_slot=ca['play_slot'], with_aux=False)
        self._compile_check_budget()
        if micro is None:
            return out
        ok = np.concatenate([_client_ok(it) for it in micro])
        return CM.apply_slot_mask(out, torch.from_numpy(ok).to(out['slot'].device))

    def _row_batch(self, items: Sequence[SeatItem]) -> Dict[str, torch.Tensor]:
        tm = max((it.n for it in items))
        rv = torch.zeros(len(items), tm, dtype=torch.bool)
        pos = torch.zeros(len(items), tm, dtype=self._fdtype)
        tq = torch.zeros(len(items), tm, dtype=torch.long)
        for bi, it in enumerate(items):
            if it.row_pos is not None:
                row = {'pos': it.row_pos, 'tq': it.row_tq}
            else:
                row = it.example['tokens']['row']
            rv[bi, :it.n] = True
            pos[bi, :it.n] = torch.from_numpy(np.asarray(row['pos'])).to(self._fdtype)
            tq[bi, :it.n] = torch.from_numpy(np.asarray(row['tq']).astype(np.int64))
        out = {'row_valid': rv.to(self.device), 'pos': pos.to(self.device), 'tq': tq.to(self.device)}
        if self.host_index:
            out['sel'] = rv.reshape(-1).nonzero(as_tuple=True)[0].to(self.device)
        return out

    def _check_input_rules(self, items: Sequence[SeatItem]) -> None:
        from model_core.nn import tokenizer_v7 as TKN
        want = TKN.input_rules_of(self.policy)
        for it in items:
            rec = (it.sg.game.extra or {}).get('input_rules') or {}
            got = str(rec.get(str(it.sg.side), '') or '')
            if got != want:
                raise ValueError(f'game {it.sg.game.game_id} seat {it.sg.side}: rows tokenized with input_rules {got!r}, the policy carries {want!r}')

    def _check_seat_weights(self, items: Sequence[SeatItem]) -> None:
        seat_table = {'ours': self.cfg.weights.seat_ours, 'opponent': self.cfg.weights.seat_theta_opp, 'mirror': self.cfg.weights.seat_mirror}
        for it in items:
            if abs(it.sg.weight - seat_table[it.sg.role]) > 1e-12:
                raise ValueError(f'seat weight {it.sg.weight} of role {it.sg.role} != config {seat_table[it.sg.role]}')

    @torch.no_grad()
    def prepare(self, data: B.UpdateData, *, identity: bool=False, lambda_tick: Optional[float]=None, overlap: Optional[OverlapCtx]=None) -> PreparedUpdate:
        self._compile_decide(data)
        ov = overlap
        if ov is not None and ov.lag >= 1:
            from model_core.ppo import overlap as OV
            if ov.parent is None or data.policy_digest != ov.parent_digest:
                raise OV.LagError(f'update {data.update}: lag-1 shards played by {data.policy_digest[:12]}, the parent is {str(ov.parent_digest)[:12]}')
            if identity:
                raise OV.LagError(f'update {data.update}: a lag-1 update can never be the identity update')
        elif data.policy_digest != self.policy_digest():
            raise ValueError(f'update {data.update}: shards were played by policy {data.policy_digest[:12]}, the learner holds {self.policy_digest()[:12]} (lag 0 only,)')
        items = [self._item(i, sg) for i, sg in enumerate(data.seat_games())]
        if not items:
            raise ValueError(f'update {data.update}: no kept seat-games')
        self._check_seat_weights(items)
        self._check_input_rules(items)
        mismatch = sum((B.mask_recompute_mismatch(it.sg) for it in items))
        invalid_rows = 0
        dlogp = {name: 0.0 for name in L.ROW_TYPE_NAMES.values()}
        ref_kl0 = {h: 0.0 for h in L.HEADS}
        min_cell: Dict[str, float] = {}
        ent_sum: Dict[str, List[float]] = {L.canonical_head(k): [0.0, 0.0, 0.0] for k in ENT_MASK}
        card_ent: Dict[str, List[float]] = {}
        self.policy.train()
        self.critic.train()
        self._host_index_decide(items)
        micros = self._micro(items)
        o2_every = max(1, int(getattr(self, 'o2_guard_every', 1) or 1))
        o2_off = int(data.update) % o2_every if len(micros) >= o2_every else 0
        o2_rows = 0
        for mi, micro in enumerate(micros):
            b = self._batch(micro)
            ca = self._cell_args(b, micro)
            out = self._forward(self.policy, b, ca, micro)
            ref = self._forward(self.reference, b, ca, micro)
            outT = LP.apply_temperature(out, *micro[0].temperature)
            act, dt = (_cat_action(micro), _cat(micro, 'dt'))
            terms = LP.executed_logp_terms(outT, dt, act)
            o2 = ov is not None and ov.lag >= 1 and (o2_every == 1 or mi % o2_every == o2_off)
            if o2:
                par = self._forward(ov.parent, b, ca, micro)
                pterms = LP.executed_logp_terms(LP.apply_temperature(par, *micro[0].temperature), dt, act)
                o2_rows += int(sum((it.n for it in micro)))
            lens = [it.n for it in micro]
            lm = LP.legal_masks(out)
            stored_slots = torch.from_numpy(np.concatenate([it.sg.rows['legal_slots'] for it in micro])).to(self.device)
            stored_forced = torch.from_numpy(np.concatenate([it.sg.rows['forced'] for it in micro])).to(self.device)
            stored_avail = torch.from_numpy(np.concatenate([it.sg.rows['ability_avail'] for it in micro])).to(self.device)
            bad = (lm['slot_legal'] != stored_slots).any(-1) | (lm['forced'] != stored_forced) | (lm['ability_avail'] != stored_avail)
            mismatch += int(bad.sum())
            ent = LP.head_entropy(out, dt, act)
            if 'ent_cell' in ent:
                cards = np.concatenate([it.card for it in micro])
                hc = ent['ent_cell'].double().cpu().numpy()
                for i in np.nonzero(ent['mask_cell'].cpu().numpy() & (cards >= 0))[0]:
                    key = str(int(cards[i]))
                    min_cell[key] = min(min_cell.get(key, math.inf), float(hc[i]))
            self._entropy_vs_ref(ent, LP.head_entropy(ref, dt, act), terms['valid'], np.concatenate([it.card for it in micro]), ent_sum, card_ent)
            rt = terms['executed_family']
            if ov is None:
                d = (terms['total'] - _cat(micro, 'mu')).abs()
            else:
                mu_eff = terms['total'].detach() if ov.mu_override == 'prox' else _cat(micro, 'mu')
                d = None if ov.lag >= 1 and (not o2) else ((pterms['total'] if ov.lag >= 1 else terms['total']) - mu_eff).abs()
            for code, name in L.ROW_TYPE_NAMES.items() if d is not None else ():
                sel = rt == code
                if bool(sel.any()):
                    x = float(d[sel].max())
                    dlogp[name] = x if not math.isfinite(x) else max(dlogp[name], x)
            if identity:
                kl = LP.head_kl(out, ref, dt, act)
                for k, m in KL_MASK.items():
                    if k in kl and bool(kl[m].any()):
                        h = L.canonical_head(k)
                        ref_kl0[h] = max(ref_kl0[h], float(kl[k][kl[m]].max()))
            z = self.critic.step_features(b)
            with self._amp():
                v = self.critic.values_from_steps(z, b['row']['row_valid'], b['row']['pos'], b['row']['tq'], sel=batch_row_sel(b))
            off = 0
            for it, po, rf in zip(micro, _split_out(out, lens), _split_out(ref, lens)):
                sl = slice(off, off + it.n)
                it.logp_prox = terms['total'][sl].detach()
                it.valid = terms['valid'][sl].detach()
                it.prox_out = {k: po[k] for k in OUT_ROW_KEYS}
                it.ref_out = rf
                it.critic_z = z[sl].clone()
                it.value_old = v[sl].double().cpu().numpy()
                if o2:
                    invalid_rows += int((~(it.valid & pterms['valid'][sl])).sum())
                else:
                    invalid_rows += int((~it.valid).sum())
                if ov is not None:
                    it.ov_mu = mu_eff[sl].double().cpu().numpy()
                    it.ov_head_prox = torch.stack([terms[k][sl] for k in ('family', 'slot', 'cell', 'ability')], -1).double().cpu().numpy()
                    it.ov_head_mu = it.ov_head_prox.copy() if ov.mu_override == 'prox' else np.asarray(it.sg.rows['mu_terms'], np.float64)
                off += it.n
        lengths = np.array([it.n for it in items], np.int64)
        values = np.concatenate([it.value_old for it in items])
        rewards = np.concatenate([G.episode_rewards(it.n, it.sg.outcome) for it in items])
        ticks = np.concatenate([it.sg.rows['tick'] for it in items]).astype(np.int64)
        lam = self.cfg.gae.lambda_tick if lambda_tick is None else float(lambda_tick)
        res = G.gae_ragged(rewards, values, ticks, lengths, gamma_tick=self.cfg.gae.gamma, lambda_tick=lam)
        ovg: Optional[Dict[str, Any]] = None
        if ov is not None:
            res, ovg = self._overlap_gae(ov, items, res, rewards, values, ticks, lengths, lam)
        w_pol, w_val = ([], [])
        for it in items:
            r = it.sg.rows
            rw = G.row_weights(r['stratum'], r['forced'], it.sg.weight, family=r['family'])
            wp = np.where(it.valid.cpu().numpy(), rw.policy, 0.0)
            w_pol.append(wp)
            w_val.append(rw.value)
        wp_all, wv_all = (np.concatenate(w_pol), np.concatenate(w_val))
        adv, a_mean, a_std = G.normalize_advantages(res.advantages, wp_all)
        off = 0
        for it, wp, wv in zip(items, w_pol, w_val):
            sl = slice(off, off + it.n)
            it.w_policy = torch.from_numpy(wp).to(self.device)
            it.w_value = torch.from_numpy(wv).to(self.device)
            it.wp_sum, it.wv_sum = (float(wp.sum()), float(wv.sum()))
            it.adv = torch.from_numpy(adv[sl].copy()).to(self.device)
            it.ret = torch.from_numpy(res.returns[sl].copy()).to(self.device)
            off += it.n
        trend = gate_trend_metrics([{'game': it.sg.game.game_id, 'kind': it.sg.game.opp_kind, 'family': it.sg.rows['family'], 'live': wp > 0, 'phi': it.sg.rows['phi'], 'adv': adv[o:o + it.n], 'ht': G.row_weights(it.sg.rows['stratum'], it.sg.rows['forced'], it.sg.weight, family=it.sg.rows['family']).ht} for it, wp, o in zip(items, w_pol, np.concatenate([[0], np.cumsum(lengths)[:-1]]))])
        ev = ev_by_phase([it.sg for it in items], values, wv_all)
        v_err = float((wv_all * (values - res.returns) ** 2).sum() / wv_all.sum())
        dc = data.drop_counter(self.cfg.monitor.drop_rate_warn, self.cfg.monitor.drop_rate_stop)
        metrics: Dict[str, Any] = {'ev_overall': ev['ev_overall'], 'ev_last_third': ev['ev_last_third'], 'ev_first_third': ev['ev_first_third'], 'ev_middle_third': ev['ev_middle_third'], 'ev_by_opponent': ev['ev_by_group'], 'critic_mse_before': v_err, 'mask_recompute_mismatch': int(mismatch), 'learner_invalid_rows': int(invalid_rows), 'drop_rate': dc.rate(), 'drop_by_reason': dc.summary()['by_reason'], 'adv_mean': a_mean, 'adv_std': a_std, 'rows': int(lengths.sum()), 'seat_games': len(items), 'games_kept': len(data.games), 'games_dropped': len(data.dropped), 'policy_weight_sum': float(wp_all.sum()), 'min_cell_entropy': min_cell}
        metrics.update({f'mu_dlogp_max/{k}': v for k, v in dlogp.items()})
        if ov is not None and ov.lag >= 1 and (o2_every > 1):
            metrics['is/o2_guard_every'] = int(o2_every)
            metrics['is/o2_guard_rows_share'] = float(o2_rows) / float(max(1, sum((it.n for it in items))))
        metrics.update(self.micro_stats(items))
        metrics.update(trend)
        for h, (s_t, s_r, n) in ent_sum.items():
            metrics[f'entropy_theta/{h}'] = s_t / n if n else float('nan')
            metrics[f'entropy_ref/{h}'] = s_r / n if n else float('nan')
            metrics[f'entropy_vs_ref/{h}'] = s_t / s_r if n and s_r > 0 else float('nan')
        metrics['cell_entropy_by_card'] = {c: {'theta': s_t / n, 'ref': s_r / n, 'rows': int(n)} for c, (s_t, s_r, n) in sorted(card_ent.items())}
        for c, (s_t, s_r, n) in sorted(card_ent.items()):
            metrics[f'cell_entropy_vs_ref/{c}'] = s_t / s_r if s_r > 0 else float('nan')
        if ovg is not None:
            metrics.update(self._overlap_metrics(ov, ovg, items, wp_all, wv_all, lengths, lam, data.policy_digest))
        metrics.update(self._compile_metrics())
        metrics.update(self._host_index_metrics())
        return PreparedUpdate(data=data, items=items, adv_mean=a_mean, adv_std=a_std, metrics=metrics, identity={'logp_max_abs_diff': dlogp, 'kl_ref_per_head': ref_kl0})

    def _overlap_gae(self, ov: OverlapCtx, items: Sequence[SeatItem], res: G.GaeResult, rewards: np.ndarray, values: np.ndarray, ticks: np.ndarray, lengths: np.ndarray, lam: float) -> Tuple[G.GaeResult, Dict[str, Any]]:
        from model_core.ppo import overlap as OV
        prox = np.concatenate([it.logp_prox.double().cpu().numpy() for it in items])
        mu = np.concatenate([it.ov_mu for it in items])
        forced = np.concatenate([np.asarray(it.sg.rows['forced'], bool) for it in items])
        valid = np.concatenate([it.valid.cpu().numpy() for it in items])
        w, rho, c = OV.is_weights(prox, mu, forced, rho_bar=ov.rho_bar, c_bar=ov.c_bar, neutral=~valid)
        out = {'w': w, 'rho': rho, 'c': c, 'prox': prox, 'mu': mu, 'valid': valid, 'plain': res}
        if ov.lag < 1:
            return (res, out)
        vt = OV.gae_vtrace_ragged(rewards, values, ticks, lengths, c, gamma_tick=self.cfg.gae.gamma, lambda_tick=lam)
        off = 0
        for it in items:
            it.is_w = torch.from_numpy(rho[off:off + it.n].copy()).to(self.device)
            off += it.n
        out['vt'] = vt
        return (G.GaeResult(vt.advantages, vt.targets), out)

    def _overlap_metrics(self, ov: OverlapCtx, g: Mapping[str, Any], items: Sequence[SeatItem], wp_all: np.ndarray, wv_all: np.ndarray, lengths: np.ndarray, lam: float, behaviour: str) -> Dict[str, Any]:
        from model_core.ppo import overlap as OV
        dt = np.concatenate([G.tick_intervals(it.sg.rows['tick']) for it in items])
        rt = np.concatenate([np.asarray(it.sg.rows['family'], np.int64) for it in items])
        plain: G.GaeResult = g['plain']
        if ov.lag >= 1:
            adv_vt, tgt_vt = (g['vt'].advantages, g['vt'].targets)
        else:
            adv_vt, tgt_vt = (plain.advantages, plain.returns)
        m = OV.is_metrics(w=g['w'], rho=g['rho'], c=g['c'], weight=wp_all, value_weight=wv_all, row_type=rt, valid=g['valid'], logp_prox=g['prox'], mu=g['mu'], dt=dt, lengths=[int(n) for n in lengths], lambda_tick=lam, rho_bar=ov.rho_bar, c_bar=ov.c_bar, adv_vt=adv_vt, adv_plain=plain.advantages, tgt_vt=tgt_vt, tgt_plain=plain.returns, head_prox=np.concatenate([it.ov_head_prox for it in items]), head_mu=np.concatenate([it.ov_head_mu for it in items]))
        m['is/lag'] = int(ov.lag)
        m['is/behaviour_digest'] = str(behaviour)
        m['is/rho_bar'], m['is/c_bar'] = (float(ov.rho_bar), float(ov.c_bar))
        if ov.mu_override is not None:
            m['is/mu_override'] = ov.mu_override
        return m

    @staticmethod
    def _entropy_vs_ref(ent: Mapping[str, torch.Tensor], ent_ref: Mapping[str, torch.Tensor], valid: torch.Tensor, cards: np.ndarray, ent_sum: Dict[str, List[float]], card_ent: Dict[str, List[float]]) -> None:
        v = valid.detach().bool()
        for k, mk in ENT_MASK.items():
            if k not in ent or k not in ent_ref:
                continue
            x, y = (ent[k].detach().double(), ent_ref[k].detach().double())
            sel = ent[mk].bool() & v & torch.isfinite(x) & torch.isfinite(y)
            acc = ent_sum[L.canonical_head(k)]
            acc[0] += float(x[sel].sum())
            acc[1] += float(y[sel].sum())
            acc[2] += float(sel.sum())
            if k == 'ent_cell':
                idx = np.nonzero(sel.cpu().numpy() & (cards >= 0))[0]
                xs, ys = (x.cpu().numpy(), y.cpu().numpy())
                for i in idx:
                    a = card_ent.setdefault(str(int(cards[i])), [0.0, 0.0, 0.0])
                    a[0] += float(xs[i])
                    a[1] += float(ys[i])
                    a[2] += 1.0

    @torch.no_grad()
    def critic_values(self, sgs: Sequence[B.SeatGame], *, chunk: int=64) -> np.ndarray:
        self.critic.eval()
        out: List[np.ndarray] = []
        try:
            for s0 in range(0, len(sgs), int(chunk)):
                lite = []
                for i, sg in enumerate(sgs[s0:s0 + int(chunk)]):
                    ex = sg.example()
                    lite.append(SeatItem(index=i, sg=sg, held=ex, n=sg.n, temperature=sg.temperature, action={}, dt=torch.empty(0), mu=torch.empty(0), row_type=torch.empty(0), play=torch.empty(0), card=np.empty(0), tok=item_tokens(ex)))
                vals: Dict[int, np.ndarray] = {}
                for micro in self._micro(lite):
                    b = self._batch(micro)
                    z = self.critic.step_features(b)
                    with self._amp():
                        v = self.critic.values_from_steps(z, b['row']['row_valid'], b['row']['pos'], b['row']['tq'], sel=batch_row_sel(b))
                    v = v.double().cpu().numpy()
                    off = 0
                    for it in micro:
                        vals[it.index] = v[off:off + it.n]
                        off += it.n
                out.extend((vals[i] for i in range(len(lite))))
        finally:
            self.critic.train()
        return np.concatenate(out) if out else np.zeros(0)

    @torch.no_grad()
    def prepare_critic(self, data: B.UpdateData, *, lambda_tick: Optional[float]=None) -> PreparedUpdate:
        self._compile_decide(data)
        if data.policy_digest != self.policy_digest():
            raise ValueError(f'update {data.update}: shards were played by policy {data.policy_digest[:12]}, the learner holds {self.policy_digest()[:12]} (lag 0 only,)')
        items = [self._item(i, sg) for i, sg in enumerate(data.seat_games())]
        if not items:
            raise ValueError(f'update {data.update}: no kept seat-games')
        self._check_seat_weights(items)
        self._check_input_rules(items)
        self.critic.train()
        for micro in self._micro(items):
            b = self._batch(micro)
            z = self.critic.step_features(b)
            with self._amp():
                v = self.critic.values_from_steps(z, b['row']['row_valid'], b['row']['pos'], b['row']['tq'], sel=batch_row_sel(b))
            off = 0
            for it in micro:
                sl = slice(off, off + it.n)
                it.critic_z = z[sl].clone()
                it.value_old = v[sl].double().cpu().numpy()
                it.valid = torch.ones(it.n, dtype=torch.bool, device=self.device)
                off += it.n
        lengths = np.array([it.n for it in items], np.int64)
        values = np.concatenate([it.value_old for it in items])
        rewards = np.concatenate([G.episode_rewards(it.n, it.sg.outcome) for it in items])
        ticks = np.concatenate([it.sg.rows['tick'] for it in items]).astype(np.int64)
        lam = self.cfg.gae.lambda_tick if lambda_tick is None else float(lambda_tick)
        res = G.gae_ragged(rewards, values, ticks, lengths, gamma_tick=self.cfg.gae.gamma, lambda_tick=lam)
        w_val = [G.row_weights(it.sg.rows['stratum'], it.sg.rows['forced'], it.sg.weight, family=it.sg.rows['family']).value for it in items]
        off = 0
        for it, wv in zip(items, w_val):
            sl = slice(off, off + it.n)
            it.w_value = torch.from_numpy(wv).to(self.device)
            it.wv_sum = float(wv.sum())
            it.w_policy = torch.zeros(it.n, dtype=torch.float64, device=self.device)
            it.adv = torch.zeros(it.n, dtype=torch.float64, device=self.device)
            it.ret = torch.from_numpy(res.returns[sl].copy()).to(self.device)
            off += it.n
        wv_all = np.concatenate(w_val)
        ev = ev_by_phase([it.sg for it in items], values, wv_all)
        metrics: Dict[str, Any] = {'ev_overall': ev['ev_overall'], 'ev_last_third': ev['ev_last_third'], 'ev_first_third': ev['ev_first_third'], 'ev_middle_third': ev['ev_middle_third'], 'ev_by_opponent': ev['ev_by_group'], 'critic_mse_before': float((wv_all * (values - res.returns) ** 2).sum() / wv_all.sum()), 'rows': int(lengths.sum()), 'seat_games': len(items), 'games_kept': len(data.games), 'games_dropped': len(data.dropped), 'lambda_tick': lam}
        metrics.update(self.micro_stats(items))
        metrics.update(self._compile_metrics())
        metrics.update(self._host_index_metrics())
        return PreparedUpdate(data=data, items=items, adv_mean=0.0, adv_std=0.0, metrics=metrics, identity={})

    def warmup_update(self, data: B.UpdateData, fixed_set: FixedSetEV, *, lambda_tick: Optional[float]=None) -> WarmupResult:
        if self.steps_total != 0 or self.next_update != 1:
            raise RuntimeError('the critic warm-up runs before any policy update')
        st = self.warmup.get('status') or {}
        if st.get('stop'):
            raise RuntimeError(f"the critic warm-up already stopped: {st.get('reason')}")
        u = int(data.update)
        if u != int(self.warmup['done']) + 1:
            raise ValueError(f"warm-up update {u} given, expected {int(self.warmup['done']) + 1}")
        if self.warmup['fixed_set_digest'] not in (None, fixed_set.digest):
            raise ValueError('the fixed EV set changed during the warm-up')
        if fixed_set.learner is not self:
            raise ValueError('fixed_set was built for another learner')
        _reset_peak(self.device)
        prep = self.prepare_critic(data, lambda_tick=lambda_tick)
        crit = self.train_critic(prep)
        ev = fixed_set()
        self.warmup['done'] = u
        self.warmup['fixed_set_digest'] = fixed_set.digest
        self.warmup['history'].append({k: _finite(ev[k]) for k in ('ev_overall', 'ev_first_third', 'ev_middle_third', 'ev_last_third')})
        status = PR.critic_warmup_status(self.cfg, self.warmup['history'])
        early = getattr(self.cfg.critic.warmup, 'early_stop_min_updates', None)
        if not status.stop and early is not None:
            status = PR.critic_warmup_early_status(self.cfg, self.warmup['history'], min_updates=int(early), why=f'critic.warmup.early_stop_min_updates = {int(early)}') or status
        if not status.stop:
            status = PR.critic_warmup_plateau_status(self.cfg, self.warmup['history']) or status
        self.warmup['status'] = _jsonable(dataclasses.asdict(status))
        rec: Dict[str, Any] = dict(prep.metrics)
        rec.update(crit)
        rec.update({f'fixed/{k}': ev[k] for k in ('ev_overall', 'ev_first_third', 'ev_middle_third', 'ev_last_third')})
        rec['fixed/ev_by_opponent'] = ev['ev_by_group']
        rec.update({'warmup_update': u, 'fixed_set_digest': fixed_set.digest, 'warmup_stop': status.stop, 'warmup_passed': status.passed, 'warmup_reason': status.reason})
        rec['peak_mem_bytes'], rec['peak_mem_source'] = peak_memory(self.device)
        self.last_metrics = rec
        return WarmupResult(update=u, metrics=rec, ev_fixed=ev, status=status)

    def warmup_early_stop(self, why: str) -> Optional[Any]:
        st = self.warmup.get('status') or {}
        if st.get('stop') or not self.warmup.get('history'):
            return None
        status = PR.critic_warmup_early_status(self.cfg, self.warmup['history'], why=str(why))
        if status is not None:
            self.warmup['status'] = _jsonable(dataclasses.asdict(status))
        return status

    def _scaler_flush(self) -> None:
        if self._scaler_pending:
            self.scaler.update()
            self._scaler_pending = False

    def _opt_step(self) -> None:
        if self.scaler.is_enabled():
            self.scaler.step(self.opt)
            self.scaler.update()
            self._scaler_pending = False
        else:
            self.opt.step()

    def accumulate_gradients(self, items: Sequence[SeatItem], *, beta: float, coef: Union[float, Mapping[str, float]]=0.0, cell_cards: Sequence[str]=(), kl_grad_ratio: bool=False) -> Optional[MinibatchStats]:
        D = float(sum((it.wp_sum for it in items)))
        if not D > 0.0:
            return None
        self._scaler_flush()
        self.opt.zero_grad(set_to_none=True)
        params = [p for p in self.policy.parameters() if p.requires_grad]
        p = self.cfg.policy
        coef_all_zero = not isinstance(coef, Mapping) and float(coef) == 0.0 or (isinstance(coef, Mapping) and all((float(v) == 0.0 for v in coef.values())))
        cards = {str(c) for c in cell_cards}
        rows: Dict[str, List[Any]] = {k: [] for k in ('logp', 'prox', 'w', 'play', 'adv', 'gate_kl', 'row_type')}
        ent_rows: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]] = {k: [] for k in ENT_MASK}
        loss_sum, kl_sum = (0.0, 0.0)
        beta_used: Dict[str, float] = {}
        grads: Optional[Dict[str, List[Optional[torch.Tensor]]]] = {} if kl_grad_ratio else None
        surr_key = '\x00surrogate'
        Dt = torch.tensor(D, dtype=torch.float64, device=self.device)
        for micro in self._micro(items):
            b = self._batch(micro)
            ca = self._cell_args(b, micro)
            out = self._forward(self.policy, b, ca, micro)
            act, dt = (_cat_action(micro), _cat(micro, 'dt'))
            w, A, prox = (_cat(micro, 'w_policy'), _cat(micro, 'adv'), _cat(micro, 'logp_prox'))
            logp = LP.executed_logp(LP.apply_temperature(out, *micro[0].temperature), dt, act)
            if micro[0].is_w is None:
                surr = L.clipped_surrogate(logp, prox, A, w, denom=Dt, eps=p.clip_eps, dual_clip=p.dual_clip)
            else:
                if any((it.is_w is None for it in micro)):
                    raise ValueError('lag-1 minibatch with rows lacking an IS weight')
                rho = _cat(micro, 'is_w')
                surr = L.clipped_surrogate(logp, prox, A, w, denom=Dt, eps=p.clip_eps, dual_clip=p.dual_clip, is_weight=rho)
                rows.setdefault('rho', []).append(rho)
            kl = LP.head_kl(out, _join_out([it.ref_out for it in micro]), dt, act)
            pen = L.kl_penalty(_head_rows(kl, w, KL_MASK), Dt, beta=beta)
            for h, b_ in pen.beta.items():
                beta_used[h] = b_ if beta_used.get(h, b_) == b_ else math.nan
            ent = LP.head_entropy(out, dt, act)
            er = _head_rows(ent, w, ENT_MASK)
            loss = surr + pen.loss
            if not coef_all_zero:
                bonus_rows = dict(er)
                if cards and 'ent_cell' in bonus_rows:
                    keep = torch.from_numpy(np.isin(np.concatenate([it.card for it in micro]).astype(str), sorted(cards))).to(self.device)
                    x, wc = bonus_rows['ent_cell']
                    bonus_rows['ent_cell'] = (x, torch.where(keep, wc, torch.zeros_like(wc)))
                loss = loss + L.entropy_bonus(bonus_rows, Dt, coef=coef)
            if grads is not None:
                _add_grads(grads, surr_key, surr, params)
                for h, t in pen.terms.items():
                    _add_grads(grads, h, t, params)
            self.scaler.scale(loss).backward()
            loss_sum += float(loss.detach())
            kl_sum += float(sum((float(pen.own_row_mean[h] * pen.own_weight_sum[h]) for h in pen.terms)))
            with torch.no_grad():
                gk = LP.head_kl(out, _join_out([it.prox_out for it in micro]), dt, act)['kl_family']
            rows['logp'].append(logp.detach())
            rows['prox'].append(prox)
            rows['w'].append(w)
            rows['play'].append(_cat(micro, 'play'))
            rows['adv'].append(A)
            rows['gate_kl'].append(gk.detach())
            rows['row_type'].append(_cat(micro, 'row_type'))
            for k in ENT_MASK:
                if k in er:
                    ent_rows[k].append((er[k][0].detach(), er[k][1].detach()))
                else:
                    z = torch.zeros_like(w)
                    ent_rows[k].append((z, z))
        cat = {k: torch.cat(v) for k, v in rows.items()}
        cat['entropy'] = {k: (torch.cat([x for x, _ in v]), torch.cat([y for _, y in v])) for k, v in ent_rows.items()}
        if self.scaler.is_enabled():
            self.scaler.unscale_(self.opt)
            self._scaler_pending = True
        finite = math.isfinite(loss_sum) and all((bool(torch.isfinite(q.grad).all()) for q in params if q.grad is not None))
        ratios = _grad_ratios(grads, surr_key) if grads is not None else {}
        return MinibatchStats(denom=D, loss=loss_sum, finite=finite, rows=cat, kl_sum=kl_sum, kl_grad_ratio=ratios, beta_used=beta_used)

    def _identity(self, prep: PreparedUpdate, first: MinibatchStats, replay_bitwise_ok: Optional[bool]) -> Dict[str, Any]:
        th = self.thresholds
        r = first.rows
        live = r['w'] > 0
        rep = L.identity_check(r['logp'], r['prox'], r['row_type'], prep.identity['kl_ref_per_head'], mask=live, ratio_tol=th.identity_ratio_tol, kl_tol=th.identity_kl_tol)
        fails = list(rep.failures)
        for name, v in prep.identity['logp_max_abs_diff'].items():
            tol = th.identity_logp_tol.get(name, 0.0001)
            if not (math.isfinite(v) and v < tol):
                fails.append(f'logp/{name}')
        report = {'logp_max_abs_diff': dict(prep.identity['logp_max_abs_diff']), 'ratio_max_abs_dev': rep.max_abs_ratio_dev, 'kl_ref_per_head': rep.max_ref_kl, 'replay_bitwise_ok': replay_bitwise_ok, 'backbone': self.precision, 'rows': rep.rows, 'failures': fails}
        acts = self.monitor.check_identity(report)
        report['monitor_actions'] = [a.to_json() for a in acts]
        if fails or self.monitor.stopped:
            raise IdentityError(f'PPO update-0 identity failed: {fails or self.monitor.stop_reason}; {report}')
        return report

    def _check_extra(self, extra: Mapping[str, Any], prep_keys: Iterable[str]=()) -> None:
        owned = set(OWNED_KEYS) | set(prep_keys) - set(SHARED_KEYS)
        bad = sorted((k for k in extra if k in owned or str(k).startswith(OWNED_PREFIXES)))
        if bad:
            raise ValueError(f'extra_metrics may not set learner-produced keys: {bad}')

    def _merge_extra(self, rec: Dict[str, Any], extra: Mapping[str, Any], data: B.UpdateData) -> None:
        x = dict(extra)
        if 'drop_rate' in x:
            a, b = (_finite(x['drop_rate']), _finite(rec.get('drop_rate')))
            if a is None or b is None or abs(a - b) > 1e-12:
                raise ValueError(f"extra drop_rate {x['drop_rate']!r} != the learner's {rec.get('drop_rate')!r}")
            x.pop('drop_rate')
        ignored = [k for k in ('drop_by_reason',) if k in x]
        for k in ignored:
            x.pop(k)
        c = data.counters
        if 'refusals_code19' in c:
            v = c['refusals_code19']
            if 'refusals_code19' in x and _finite(x['refusals_code19']) is not None:
                v = max(float(v), float(x['refusals_code19']))
            x['refusals_code19'] = v
        if 'forced_fraction' not in x:
            ours = (c.get('by_role') or {}).get('ours') or {}
            if ours.get('queries'):
                x['forced_fraction'] = (float(ours.get('forced', 0)) + float(ours.get('skipped', 0))) / float(ours['queries'])
        rec.update(x)
        if ignored:
            rec['extra_ignored'] = ignored

    @staticmethod
    def _post_step_placeholders(value: float) -> Dict[str, Any]:
        d: Dict[str, Any] = {k: value for k in POST_STEP_KEYS + POST_STEP_TRACK_B_KEYS}
        d.update({f'entropy/{h}': value for h in L.HEADS})
        d['early_stopped'] = ()
        return d

    def _preflight(self, update: int, rec: Mapping[str, Any], late_keys: Sequence[str]=()) -> None:
        if not self.monitor.strict:
            return
        probe = dict(rec)
        probe.update(self._post_step_placeholders(0.0))
        probe.update({k: False for k in late_keys if k not in probe})
        probe['update'] = update
        missing = self.monitor.missing_update_keys(probe)
        if missing:
            raise M.MetricsMissingError(update, missing)

    def _monitor_stop(self, name: str, reason: str, update: int, detail: Mapping[str, Any]) -> List[M.Action]:
        return self.monitor.stop(name, reason, update, **_jsonable(dict(detail)))

    def _actor_guard(self, u: int, prep: PreparedUpdate, identity: bool) -> None:
        th = self.thresholds
        fails: List[str] = []
        d = {k[len('mu_dlogp_max/'):]: v for k, v in prep.metrics.items() if k.startswith('mu_dlogp_max/')}
        if not identity:
            for name, v in d.items():
                tol = th.identity_logp_tol.get(name, 0.0001)
                if not (math.isfinite(v) and v < tol):
                    fails.append(f'logp/{name}={v:.3g} >= {tol:g}')
        n_bad = int(prep.metrics.get('learner_invalid_rows', 0))
        if n_bad > 0:
            fails.append(f'learner_invalid_rows={n_bad}')
        if fails:
            detail = {'mu_dlogp_max': d, 'learner_invalid_rows': n_bad, 'failures': fails, 'policy_digest': prep.data.policy_digest}
            self._monitor_stop('actor_learner_mismatch', '; '.join(fails), u, detail)
            raise IdentityError(f"update {u}: actor and learner disagree ({'; '.join(fails)}); the shards are not theta_k's on-policy data (stale server or served gate bias?,)")

    def _prestep_stop(self, u: int, rec: Mapping[str, Any]) -> bool:
        probe = copy.deepcopy(self.monitor)
        probe.dashboard_path = None
        probe.strict = False
        r = dict(rec)
        r.update(self._post_step_placeholders(float('nan')))
        r['update'] = u
        acts = probe.observe_update(r)
        return any((a.kind == 'stop' and a.monitor in PRESTEP_STOP_MONITORS for a in acts))

    def _observe(self, rec: Mapping[str, Any]) -> List[M.Action]:
        strict = self.monitor.strict
        self.monitor.strict = False
        try:
            return self.monitor.observe_update(rec)
        finally:
            self.monitor.strict = strict

    def update(self, data: B.UpdateData, *, replay_bitwise_ok: Optional[bool]=None, extra_metrics: Optional[Mapping[str, Any]]=None, cell_bonus: Optional[PR.CellBonus]=None, identity: Optional[bool]=None, lambda_tick: Optional[float]=None, actor_guard: bool=True, late_metrics: Optional[Callable[[], Mapping[str, Any]]]=None, late_keys: Sequence[str]=()) -> UpdateResult:
        kw = dict(replay_bitwise_ok=replay_bitwise_ok, extra_metrics=extra_metrics, cell_bonus=cell_bonus, identity=identity, lambda_tick=lambda_tick, actor_guard=actor_guard)
        if late_metrics is not None:
            kw.update(late_metrics=late_metrics, late_keys=tuple(late_keys))
        cfg_lag = int(self.cfg.policy.rollout_lag)
        if cfg_lag < 1:
            return self._update_impl(data, lag=0, parent_state=None, mu_override=None, **kw)
        from model_core.ppo import overlap as OV
        own = self.policy_digest()
        prev = self._lag1_prev
        prev2 = self._lag2_prev if cfg_lag >= 2 and prev is not None else None
        if prev2 is None:
            lag = OV.lag_of(data.policy_digest, own, prev[1] if prev else None, prev[2] if prev else None)
        else:
            lag = OV.lag_of_chain(data.policy_digest, own, [(prev[1], prev[2]), (prev2[1], prev2[2])])
        parent_state = None if lag == 0 else prev[0] if lag == 1 else prev2[0]
        snap = {k: v.detach().to('cpu', copy=True) for k, v in self.policy.state_dict().items()}
        keep2 = prev if cfg_lag >= 2 and prev is not None and (prev[2] == own) else None
        self._lag1_prev = None
        self._lag2_prev = None
        try:
            res = self._update_impl(data, lag=lag, parent_state=parent_state, mu_override=None, own_digest=own, **kw)
        except M.MetricsMissingError as e:
            r = getattr(e, 'result', None)
            if r is not None:
                self._lag1_prev = (snap, own, str(r.metrics['policy_digest_after']))
                self._lag2_prev = keep2
            raise
        self._lag1_prev = (snap, own, str(res.metrics['policy_digest_after']))
        self._lag2_prev = keep2
        return res

    def lag1_digest(self) -> Optional[str]:
        prev = self._lag1_prev
        if prev is None or self.policy_digest() != prev[2]:
            return None
        return prev[1]

    def lag_digests(self) -> List[str]:
        prev, own = (self._lag1_prev, self.policy_digest())
        if prev is None or own != prev[2]:
            return []
        out = [prev[1]]
        prev2 = self._lag2_prev
        if int(self.cfg.policy.rollout_lag) >= 2 and prev2 is not None and (prev2[2] == prev[1]):
            out.append(prev2[1])
        return out

    def lag_of(self, data_digest: str) -> int:
        from model_core.ppo import overlap as OV
        prev = self._lag1_prev
        prev2 = self._lag2_prev if int(self.cfg.policy.rollout_lag) >= 2 and prev is not None else None
        if prev2 is None:
            return OV.lag_of(str(data_digest), self.policy_digest(), prev[1] if prev else None, prev[2] if prev else None)
        return OV.lag_of_chain(str(data_digest), self.policy_digest(), [(prev[1], prev[2]), (prev2[1], prev2[2])])

    def lag1_state(self) -> Optional[Tuple[Dict[str, torch.Tensor], str, str]]:
        return self._lag1_prev

    def set_lag1_state(self, snap: Mapping[str, torch.Tensor], own: str, end: str) -> None:
        self._lag1_prev = ({k: v.detach().to('cpu') for k, v in snap.items()}, str(own), str(end))
        self._lag2_prev = None

    def drop_parent(self) -> None:
        self._lag1_prev = None
        self._lag2_prev = None

    def _overlap_ctx(self, lag: int, parent_state: Optional[Mapping[str, torch.Tensor]], mu_override: Optional[str], own: Optional[str]) -> OverlapCtx:
        from model_core.ppo import overlap as OV
        if int(lag) not in (0, 1, 2):
            raise OV.LagError(f'O5: lag {lag} (only 0, 1 or 2)')
        if mu_override not in (None, 'prox'):
            raise ValueError(f"mu_override must be None or 'prox', got {mu_override!r}")
        own = self.policy_digest() if own is None else str(own)
        parent, pd = (None, None)
        if int(lag) >= 1:
            if parent_state is None:
                raise OV.LagError('a lagged update needs the weights that played its round')
            if self._parent_mod is None:
                self._parent_mod = module_copy(self.policy)
                for q in self._parent_mod.parameters():
                    q.requires_grad_(False)
                    q.grad = None
            self._parent_mod.load_state_dict(dict(parent_state), strict=True)
            self._parent_mod.train(self.policy.training)
            parent, pd = (self._parent_mod, state_dict_digest(self._parent_mod.state_dict()))
        p = self.cfg.policy
        return OverlapCtx(lag=int(lag), own_digest=own, parent=parent, parent_digest=pd, mu_override=mu_override, rho_bar=float(p.is_ratio_cap_lag1), c_bar=float(p.gae_trace_cap_lag1))

    @staticmethod
    def _k3_isw(rows: Sequence[Mapping[str, Any]]) -> float:
        lr_ = torch.cat([r['logp'] for r in rows]).double() - torch.cat([r['prox'] for r in rows]).double()
        w = torch.cat([r['w'] for r in rows]).double()
        if all(('rho' in r for r in rows)):
            w = w * torch.cat([r['rho'] for r in rows]).double()
        live = w > 0
        x = torch.where(live, lr_, torch.zeros_like(lr_))
        return float(L.weighted_mean(L.k3(x), w))

    def _stop_metrics(self, rows: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
        m = self._metrics(rows)
        if rows and all(('rho' in r for r in rows)):
            m = dict(m)
            m['joint_k3'] = self._k3_isw(rows)
        return m

    def _update_impl(self, data: B.UpdateData, *, lag: int, parent_state: Optional[Mapping[str, torch.Tensor]]=None, mu_override: Optional[str]=None, replay_bitwise_ok: Optional[bool]=None, extra_metrics: Optional[Mapping[str, Any]]=None, cell_bonus: Optional[PR.CellBonus]=None, identity: Optional[bool]=None, lambda_tick: Optional[float]=None, actor_guard: bool=True, own_digest: Optional[str]=None, late_metrics: Optional[Callable[[], Mapping[str, Any]]]=None, late_keys: Sequence[str]=()) -> UpdateResult:
        u = int(data.update)
        if u != self.next_update:
            raise ValueError(f'update {u} given, the learner expects update {self.next_update}')
        if self.monitor.stopped:
            raise RuntimeError(f'monitor stopped: {self.monitor.stop_reason}')
        self._warmup_gate()
        extra = dict(extra_metrics or {})
        self._check_extra(extra)
        _reset_peak(self.device)
        eff = self._effective_start(u)
        ov: Optional[OverlapCtx] = None
        if lag != 0 or parent_state is not None or mu_override is not None or (int(self.cfg.policy.rollout_lag) >= 1):
            ov = self._overlap_ctx(lag, parent_state, mu_override, own_digest)
        beh = str(data.policy_digest) if ov is None or ov.lag == 0 else ov.own_digest
        theta_is_ref = beh == self._reference_digest_cached()
        identity = self.steps_total == 0 if identity is None else bool(identity)
        _t_prep0 = time.perf_counter()
        prep = self.prepare(data, identity=identity, lambda_tick=lambda_tick, overlap=ov)
        _t_prep1 = time.perf_counter()
        self._check_extra(extra, prep.metrics)
        if actor_guard:
            self._actor_guard(u, prep, identity)
        base: Dict[str, Any] = dict(prep.metrics)
        self._merge_extra(base, extra, data)
        self._preflight(u, base, late_keys)
        cfg, p = (self.cfg, self.cfg.policy)
        beta, lr = (self.monitor.beta, self.monitor.lr)
        if ov is not None:
            from model_core.ppo import overlap as OV
            ov_alarms, ov_stop = OV.check_learner(base)
            base['is/alarms'] = list(ov_alarms)
            base['is/prestep_stop'] = ov_stop is not None
            if ov_stop is not None:
                detail = {k: v for k, v in base.items() if str(k).startswith(('is/trunc', 'is/ess', 'is/lag'))}
                detail['lag_fallback'] = 'no optimiser step; the block ends without a barrier for this update and the next block re-collects it at lag 0 (the run continues)'
                stop_acts = self._monitor_stop(OV.STOP_NAME, ov_stop, u, detail)
                rec = dict(base)
                rec.update(self._post_step_placeholders(float('nan')))
                rec.update({'update': u, 'steps': 0, 'skipped_minibatches': 0, 'grad_clip': self.grad_clip, 'grad_clipped_frac': float('nan'), 'grad_norm_max': float('nan'), 'lr': lr, 'beta': beta, 'backbone': self.precision, 'epochs_done': 0, 'policy_digest_before': beh, 'prestep_stop': True})
                rec.update(eff)
                actions = list(stop_acts) + list(self._observe(rec))
                actions = actions + self._effective_end(u, rec, lr, beta, actions)
                return self._finish_update(u, rec, actions, None, 0, 0, (), float('nan'))
        if self._prestep_stop(u, base):
            rec = dict(base)
            rec.update(self._post_step_placeholders(float('nan')))
            rec.update({'update': u, 'steps': 0, 'skipped_minibatches': 0, 'grad_clip': self.grad_clip, 'grad_clipped_frac': float('nan'), 'grad_norm_max': float('nan'), 'lr': lr, 'beta': beta, 'backbone': self.precision, 'epochs_done': 0, 'policy_digest_before': beh, 'prestep_stop': True})
            rec.update(eff)
            actions = self._observe(rec)
            actions = list(actions) + self._effective_end(u, rec, lr, beta, actions)
            return self._finish_update(u, rec, actions, None, 0, 0, (), float('nan'))
        self._make_probe(prep.items, u)
        probe_rec = self._probe_start(beh, theta_is_ref)
        coef: Union[float, Mapping[str, float]] = dict(cfg.entropy.coef)
        cards: Sequence[str] = ()
        if cell_bonus is not None:
            coef, cards = (dict(cell_bonus.coef), tuple(cell_bonus.cards))
        thresholds = {'joint_k3': cfg.early_stop.joint_k3, 'play_k3': cfg.early_stop.play_k3, 'gate_kl': cfg.early_stop.gate_kl}
        items = prep.items
        mbs = int(p.minibatch_seat_games)
        steps = skipped = clipped = 0
        early: Tuple[str, ...] = ()
        id_report: Optional[Dict[str, Any]] = None
        all_rows: List[Dict[str, Any]] = []
        epoch_metrics: List[Dict[str, float]] = []
        kl_num = kl_den = 0.0
        ratios: Dict[str, float] = {}
        grad_norms: List[float] = []
        lr_read: List[float] = []
        beta_read: List[float] = []
        kl_check = 'not measured'
        guard_actions: List[M.Action] = []
        last_ep_rows: List[Dict[str, Any]] = []
        self.policy.train()
        stop = False
        for epoch in range(int(p.epochs)):
            order = np.random.default_rng([self.seed, u, 1, epoch]).permutation(len(items))
            ep_rows: List[Dict[str, Any]] = []
            for s in range(0, len(items), mbs):
                mb = [items[i] for i in order[s:s + mbs]]
                st = self.accumulate_gradients(mb, beta=beta, coef=coef, cell_cards=cards, kl_grad_ratio=steps == 0 and skipped == 0)
                if st is None:
                    continue
                if identity and id_report is None:
                    try:
                        id_report = self._identity(prep, st, replay_bitwise_ok)
                    except IdentityError:
                        self.opt.zero_grad(set_to_none=True)
                        raise
                self.monitor.observe_minibatch(u, st.finite)
                if not st.finite:
                    self.opt.zero_grad(set_to_none=True)
                    skipped += 1
                    if self.monitor.stopped:
                        stop = True
                        break
                    continue
                beta_read.extend(st.beta_used.values())
                if st.kl_grad_ratio:
                    ratios = st.kl_grad_ratio
                    kl_check = self._kl_grad_check(beta, ratios, theta_is_ref)
                    if kl_check.startswith('fail'):
                        self.opt.zero_grad(set_to_none=True)
                        guard_actions = self._monitor_stop('kl_grad_ratio', kl_check, u, {'kl_grad_ratio': dict(ratios), 'beta': beta})
                        stop = True
                        break
                kl_num += st.kl_sum
                kl_den += st.denom
                ep_rows.append(st.rows)
                all_rows.append(st.rows)
                tripped = L.early_stop(self._stop_metrics(ep_rows), thresholds)
                if tripped:
                    self.opt.zero_grad(set_to_none=True)
                    early = tripped
                    break
                params = [q for q in self.policy.parameters() if q.requires_grad]
                gn = float(torch.nn.utils.clip_grad_norm_(params, self.grad_clip))
                grad_norms.append(gn)
                clipped += int(gn > self.grad_clip)
                lr_read.extend(self._set_lr(lr))
                self._opt_step()
                steps += 1
                self.steps_total += 1
            if ep_rows:
                epoch_metrics.append(self._metrics(ep_rows))
                last_ep_rows = ep_rows
            if early or stop:
                break
        self._scaler_flush()
        self.opt.zero_grad(set_to_none=True)
        _t_pol1 = time.perf_counter()
        critic = self.train_critic(prep) if not stop else {}
        if os.environ.get('PPO_LEARNER_TIMING'):
            print(json.dumps({'learner_timing': {'update': int(u), 'prepare_s': round(_t_prep1 - _t_prep0, 2), 'policy_s': round(_t_pol1 - _t_prep1, 2), 'critic_s': round(time.perf_counter() - _t_pol1, 2), 'steps': int(steps), 'seat_games': len(items)}}), file=sys.stderr, flush=True)
        flips: Dict[str, Any] = dict(probe_rec)
        if self.probe is not None and (not stop):
            il = self.probe.get('il_entropy')
            cur, ent = self._probe_eval(entropy=il is not None)
            flips.update(argmax_flips(self.probe_prev, cur))
            if il is not None and ent is not None:
                flips.update(entropy_vs_baseline(ent, il, np.concatenate(self.probe['card'])))
            self.probe_prev = cur
            self.probe_prev_digest = None
        if late_metrics is not None:
            late = dict(late_metrics())
            self._check_extra(late, prep.metrics)
            base.update(late)
        rec: Dict[str, Any] = dict(base)
        if all_rows:
            rec.update(self._metrics(all_rows))
        else:
            rec.update({'clip_frac': float('nan'), 'play_clip_frac': float('nan')})
        if ov is not None:
            rec['is/joint_k3_isw'] = self._k3_isw(all_rows) if all_rows else float('nan')
        if epoch_metrics:
            last = epoch_metrics[-1]
            rec.update({f'last_epoch/{k}': v for k, v in last.items()})
        rec['kl_ref_total'] = kl_num / kl_den if kl_den > 0 else float('nan')
        rec.update({f'kl_grad_ratio/{h}': v for h, v in ratios.items()})
        rec['early_stopped'] = early
        rec.update(critic)
        frac = clipped / steps if steps else float('nan')
        rec.update({'update': u, 'steps': steps, 'skipped_minibatches': skipped, 'grad_clip': self.grad_clip, 'grad_clipped_frac': frac, 'grad_norm_max': max(grad_norms) if grad_norms else float('nan'), 'lr': lr, 'beta': beta, 'backbone': self.precision, 'epochs_done': len(epoch_metrics), 'policy_digest_before': beh})
        rec.update(eff)
        step_fails = self._effective_steps(rec, lr, beta, lr_read, beta_read)
        rec['kl_grad_check'] = kl_check
        if all_rows:
            rec.update(self._tiny(all_rows))
        if last_ep_rows:
            rec.update({f'last_epoch/{k}': v for k, v in self._tiny(last_ep_rows).items()})
        rec.update(flips)
        missing: List[str] = []
        if stop:
            actions: List[M.Action] = list(guard_actions)
        else:
            if self.monitor.strict and (not self.monitor.stopped):
                missing = self.monitor.missing_update_keys(rec)
            actions = self._observe(rec) if missing else self.monitor.observe_update(rec)
        actions = list(actions) + self._effective_end(u, rec, lr, beta, actions)
        if step_fails and (not self.monitor.stopped):
            actions += self._monitor_stop('effective_values', '; '.join(step_fails), u, {'failures': step_fails})
        res = self._finish_update(u, rec, actions, id_report, steps, skipped, early, frac)
        if self.probe is not None and (not stop):
            self.probe_prev_digest = str(rec['policy_digest_after'])
        if missing:
            err = M.MetricsMissingError(u, missing)
            err.result = res
            raise err
        return res

    def _finish_update(self, u: int, rec: Dict[str, Any], actions: Sequence[M.Action], id_report: Optional[Dict[str, Any]], steps: int, skipped: int, early: Tuple[str, ...], frac: float) -> UpdateResult:
        self.clipped_frac_history.append(frac)
        raised = PR.grad_clip_raise(self.cfg, self.clipped_frac_history, self.grad_clip_raised)
        if raised is not None:
            self.grad_clip, self.grad_clip_raised = (float(raised), True)
        rec['policy_digest_after'] = self.policy_digest()
        rec['peak_mem_bytes'], rec['peak_mem_source'] = peak_memory(self.device)
        self.next_update = u + 1
        self.last_metrics = rec
        return UpdateResult(update=u, metrics=rec, actions=list(actions), identity=id_report, steps=steps, skipped_minibatches=skipped, early_stopped=early, stopped=self.monitor.stopped)

    def _probe_start(self, digest: str, theta_is_ref: bool) -> Dict[str, Any]:
        if self.probe is None:
            return {}
        rebased = self.probe_prev is not None and self.probe_prev_digest != str(digest)
        if self.probe_prev is not None and (not rebased):
            return {'probe_rebased': False, 'probe_il_baseline': self.probe.get('il_entropy') is not None}
        want_il = self.probe.get('il_entropy') is None and self.steps_total == 0 and theta_is_ref and all((k in self.probe for k in PROBE_ROW_KEYS))
        self.probe_prev, ent = self._probe_eval(entropy=want_il)
        self.probe_prev_digest = str(digest)
        if want_il and ent is not None:
            self.probe['il_entropy'], self.probe['il_digest'] = (ent, str(digest))
        return {'probe_rebased': rebased, 'probe_il_baseline': self.probe.get('il_entropy') is not None}

    def _kl_grad_check(self, beta: float, ratios: Mapping[str, float], theta_is_ref: bool) -> str:
        if not beta > 0.0:
            return 'skipped: beta is 0'
        if theta_is_ref:
            return 'skipped: theta == reference (KL gradient 0 by construction)'
        r = ratios.get('total')
        lim = float(self.thresholds.kl_grad_ratio_min)
        if r is None or not float(r) > lim:
            return f'fail: KL / surrogate gradient-norm ratio {r!r} <= {lim:g} with beta {beta:g} (KL anchor dead)'
        return 'pass'

    def _effective_steps(self, rec: Dict[str, Any], lr: float, beta: float, lr_read: Sequence[float], beta_read: Sequence[float]) -> List[str]:
        fails = []
        if lr_read:
            rec['effective/lr_steps_min'], rec['effective/lr_steps_max'] = (min(lr_read), max(lr_read))
            if not all((_close(x, lr) for x in lr_read)):
                fails.append(f'steps used lr {sorted(set(lr_read))}, planned {lr!r}')
        if beta_read:
            rec['effective/beta_used_min'], rec['effective/beta_used_max'] = (min(beta_read), max(beta_read))
            if not all((_close(x, beta) for x in beta_read)):
                fails.append(f'KL terms used beta {sorted(set(beta_read))}, planned {beta!r}')
        if fails:
            rec['effective/step_failures'] = fails
        return fails

    def _tiny(self, rows: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
        cat = {k: torch.cat([r[k] for r in rows]) for k in ('logp', 'prox', 'w', 'row_type')}
        return L.tiny_ratio_shares(cat['logp'], cat['prox'], cat['w'], cat['row_type'], cut=float(self.cfg.monitor.tiny_log_ratio))

    def _metrics(self, rows: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
        cat = {k: torch.cat([r[k] for r in rows]) for k in ('logp', 'prox', 'w', 'play', 'adv', 'gate_kl')}
        ent = {k: (torch.cat([r['entropy'][k][0] for r in rows]), torch.cat([r['entropy'][k][1] for r in rows])) for k in ENT_MASK}
        p = self.cfg.policy
        return L.update_metrics(cat['logp'], cat['prox'], cat['w'], cat['play'], advantage=cat['adv'], gate_kl=cat['gate_kl'], entropy=ent, eps=p.clip_eps, dual_clip=p.dual_clip)

    def train_critic(self, prep: PreparedUpdate) -> Dict[str, float]:
        c, p = (self.cfg.critic, self.cfg.policy)
        items = prep.items
        params = self.critic.trainable_parameters()
        self._apply_critic_hparams()
        self.critic.train()
        losses, skipped, steps = ([], 0, 0)
        for epoch in range(int(c.epochs)):
            order = np.random.default_rng([self.seed, prep.data.update, 2, epoch]).permutation(len(items))
            for s in range(0, len(items), int(p.minibatch_seat_games)):
                mb = [items[i] for i in order[s:s + int(p.minibatch_seat_games)]]
                Dv = float(sum((it.wv_sum for it in mb)))
                if not Dv > 0:
                    continue
                Dt = torch.tensor(Dv, dtype=torch.float64, device=self.device)
                self.critic_opt.zero_grad(set_to_none=True)
                tot = 0.0
                for micro in self._micro(mb):
                    rb = self._row_batch(micro)
                    with self._amp():
                        v = self.critic.values_from_steps(_cat(micro, 'critic_z'), rb['row_valid'], rb['pos'], rb['tq'], sel=rb.get('sel'))
                    loss = L.value_loss(v, _cat(micro, 'ret'), _cat(micro, 'w_value'), denom=Dt)
                    self.critic_scaler.scale(loss).backward()
                    tot += float(loss.detach())
                scaled = self.critic_scaler.is_enabled()
                if scaled:
                    self.critic_scaler.unscale_(self.critic_opt)
                ok = math.isfinite(tot) and all((bool(torch.isfinite(q.grad).all()) for q in params if q.grad is not None))
                if not ok:
                    self.critic_opt.zero_grad(set_to_none=True)
                    if scaled:
                        self.critic_scaler.update()
                    skipped += 1
                    continue
                torch.nn.utils.clip_grad_norm_(params, float(c.grad_clip))
                if scaled:
                    self.critic_scaler.step(self.critic_opt)
                    self.critic_scaler.update()
                else:
                    self.critic_opt.step()
                steps += 1
                losses.append(tot)
        self.critic_opt.zero_grad(set_to_none=True)
        num = den = 0.0
        with torch.no_grad():
            for micro in self._micro(items):
                rb = self._row_batch(micro)
                with self._amp():
                    v = self.critic.values_from_steps(_cat(micro, 'critic_z'), rb['row_valid'], rb['pos'], rb['tq'], sel=rb.get('sel'))
                wv = _cat(micro, 'w_value')
                num += float((wv * (v.double() - _cat(micro, 'ret')) ** 2).sum())
                den += float(wv.sum())
        return {'critic_loss_first': losses[0] if losses else float('nan'), 'critic_loss_last': losses[-1] if losses else float('nan'), 'critic_mse_after': num / den if den > 0 else float('nan'), 'critic_steps': steps, 'critic_skipped': skipped}

    @torch.no_grad()
    def kl_to_reference(self, prep: PreparedUpdate) -> Dict[str, float]:
        num = {h: 0.0 for h in L.HEADS}
        D = float(sum((it.wp_sum for it in prep.items)))
        for micro in self._micro(prep.items):
            b = self._batch(micro)
            out = self._forward(self.policy, b, self._cell_args(b, micro), micro)
            kl = LP.head_kl(out, _join_out([it.ref_out for it in micro]), _cat(micro, 'dt'), _cat_action(micro))
            for k, (x, w) in _head_rows(kl, _cat(micro, 'w_policy'), KL_MASK).items():
                num[L.canonical_head(k)] += float((w * x).sum())
        res = {h: v / D for h, v in num.items()}
        res['total'] = sum(res.values())
        return res

    def save(self, path: Union[str, Path], *, monitor_path: Optional[Union[str, Path]]=None) -> Path:
        path = Path(path)
        sd = {k: v.detach().cpu().clone() for k, v in self.policy.state_dict().items()}
        payload = {'format': CKPT_FORMAT, 'schema': S.SCHEMA_ID, 'trainer': LEARNER_VERSION, 'model_config': self.policy.cfg.to_dict(), 'train_config': None, 'step': self.steps_total, 'metrics': _jsonable(self.last_metrics), 'generation': f'ppo-u{self.next_update - 1:06d}', 'model_ema': sd, 'model_raw': sd, 'optimizer': self.opt.state_dict(), 'scaler': self.scaler.state_dict() if self.scaler.is_enabled() else None, 'schema_describe': S.describe(), 'tables': None, 'resume': None, 'init': self.source or None, 'ppo': {'version': LEARNER_VERSION, 'next_update': self.next_update, 'steps_total': self.steps_total, 'seed': self.seed, 'policy_digest': state_dict_digest(sd), 'reference': {'model_config': self.reference.cfg.to_dict(), 'state': {k: v.detach().cpu().clone() for k, v in self.reference.state_dict().items()}, 'digest': self.reference_digest()}, 'critic': {k: v.detach().cpu().clone() for k, v in self.critic.state_dict().items()}, 'critic_optimizer': self.critic_opt.state_dict(), 'monitor': self.monitor.state_dict(), 'monitor_baselines': _baselines_dict(self.monitor.base), 'monitor_dashboard': None if self.monitor.dashboard_path is None else str(self.monitor.dashboard_path), 'config_digest': self.config_digest, 'compat': self.compat, 'compat_digest': self.compat_digest, 'grad_clip': self.grad_clip, 'grad_clip_raised': self.grad_clip_raised, 'clipped_frac_history': list(self.clipped_frac_history), 'precision': self.precision, 'source': self.source, 'config': self.cfg.to_dict(), 'config_changes': list(self.config_changes), 'warmup': copy.deepcopy(self.warmup), 'critic_warmup': copy.deepcopy(self.critic_warmup), 'micro': {'micro_rows': self.max_micro_rows, 'micro_token_cap': self.max_micro_tokens}, 'effective_last': dict(self.effective_last), 'probe': pack_arrays(self.probe), 'probe_prev': pack_arrays(self.probe_prev), 'probe_prev_digest': self.probe_prev_digest}}
        if self.compile_requested:
            payload['ppo']['compile'] = dict(self.compile_status)
        if self.critic_scaler.is_enabled():
            payload['ppo']['critic_scaler'] = self.critic_scaler.state_dict()
        tmp = path.with_name(path.name + '.tmp')
        with open(tmp, 'wb') as fh:
            torch.save(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        if monitor_path is not None:
            self.monitor.save(monitor_path)
        return path
__all__ = ['LEARNER_VERSION', 'CKPT_FORMAT', 'COMPAT_SCHEMA', 'COMPAT_FILES', 'MAX_MICRO_ROWS', 'LEARNER_KEYS', 'POST_STEP_KEYS', 'SHARED_KEYS', 'OWNED_KEYS', 'OWNED_PREFIXES', 'PRESTEP_STOP_MONITORS', 'IdentityError', 'state_dict_digest', 'compat_record', 'compat_digest', 'ppo_config', 'model_from_state', 'load_source_policy', 'freeze', 'make_reference', 'policy_unused_prefixes', 'set_policy_trainable', 'Critic', 'SeatItem', 'PreparedUpdate', 'MinibatchStats', 'UpdateResult', 'Learner', 'PolicyParamsError', 'NEUTRAL_POLICY_PARAMS', 'canonical_policy_params', 'is_neutral_policy_params', 'policy_params_temperature', 'split_policy_params', 'check_model_policy_params', 'opponent_model_config', 'convert_policy_params', 'PinError', 'verify_pin', 'verify_pinned_checkpoints', 'verify_shard_pins', 'item_tokens', 'split_micro', 'peak_memory', 'ev_by_phase', 'calibration_by_phase', 'WarmupResult', 'FixedSetEV', 'EffectiveValueError', 'EFFECTIVE_RTOL', 'gate_trend_metrics', 'argmax_flips', 'TREND_ALL', 'POST_STEP_TRACK_B_KEYS', 'PROBE_ROW_KEYS', 'entropy_vs_baseline']
