from __future__ import annotations
import contextlib
import math
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn
from . import schema_sfnet_v1 as S
MASK_FILL = -1000000000.0

@dataclass
class SFNetConfig:
    d_model: int = 256
    n_heads: int = 8
    ffn_mult: int = 4
    n_step_layers: int = 4
    n_temporal_layers: int = 4
    dropout: float = 0.1
    d_lnk: int = 32
    card_vocab: int = 256
    obj_vocab: int = 1024
    n_pop: int = S.N_POPULATIONS
    cell_dim: int = 128
    cell_heads: int = 4
    cell_layers: int = 2
    cell_ffn_mult: int = 2
    cell_fp32: str = 'auto'
    window_ticks: int = S.WINDOW_TICKS
    window_rows: int = S.WINDOW_ROWS
    rope_base: float = 10000.0
    priv_card_dim: int = 16
    group_drop_p: float = 0.0
    checkpoint_cells: bool = False
    checkpoint_step: bool = False
    cell_mask: bool = False
    gate_bias: Optional[List[List[float]]] = None
    population_input: bool = True
    policy_params: Optional[Dict[str, Any]] = None
    same_block_mask: bool = False
    input_rules: str = ''

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads or self.d_model // self.n_heads % 2:
            raise ValueError('d_model / n_heads must be an even integer (RoPE)')
        if self.cell_dim % self.cell_heads:
            raise ValueError('cell_dim must be divisible by cell_heads')
        if self.group_drop_p != 0.0:
            raise ValueError('group_drop_p must be 0')
        if self.card_vocab < S.CARD_VOCAB_V7 or self.obj_vocab < S.OBJECT_VOCAB_V7:
            raise ValueError('card/object tables smaller than the v7 vocabularies')
        if self.cell_fp32 not in ('logit', 'stage_p', 'auto'):
            raise ValueError('cell_fp32 must be logit | stage_p | auto')
        if self.gate_bias is not None:
            gb = np.asarray(self.gate_bias, dtype=np.float64)
            if gb.shape != (2, S.N_FAMILIES) or not np.isfinite(gb).all():
                raise ValueError(f'gate_bias must be a finite [2, {S.N_FAMILIES}] list (base, threat)')
            self.gate_bias = gb.tolist()
        if not isinstance(self.population_input, bool):
            raise ValueError('population_input must be true or false')
        if not isinstance(self.same_block_mask, bool):
            raise ValueError('same_block_mask must be true or false')
        S.input_rules(self.input_rules)
        if self.policy_params is not None:
            pp = PolicyParams.from_dict(self.policy_params)
            self.policy_params = None if pp.is_default() else pp.to_dict()

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'SFNetConfig':
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f'unknown model config keys: {sorted(unknown)}')
        return cls(**d)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if d['population_input']:
            del d['population_input']
        if d['policy_params'] is None:
            del d['policy_params']
        if not d['same_block_mask']:
            del d['same_block_mask']
        if not d['input_rules']:
            del d['input_rules']
        return d
POLICY_HEADS = ('slot', 'cell', 'ability')
GATE_STREAMS = ('shared', 'separate')
MAX_TEMPERATURE = 100.0

@dataclass(frozen=True)
class PolicyParams:
    temperature: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    greedy: Tuple[bool, bool, bool] = (False, False, False)
    gate_stream: str = 'shared'

    def __post_init__(self) -> None:
        for x in self.temperature:
            if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
                raise ValueError(f'policy_params temperature must be a number, not {x!r}')
        t = tuple((float(x) for x in self.temperature))
        g = tuple(self.greedy)
        if len(t) != 3 or len(g) != 3:
            raise ValueError('policy_params: one temperature and one greedy flag per head (slot, cell, ability)')
        for x in t:
            if not (math.isfinite(x) and 0.0 < x <= MAX_TEMPERATURE):
                raise ValueError(f'policy_params temperature must be in (0, {MAX_TEMPERATURE}], not {x!r} (use greedy for the argmax)')
        for x in g:
            if not isinstance(x, (bool, np.bool_)):
                raise ValueError(f'policy_params greedy flags must be true or false, not {x!r}')
        if self.gate_stream not in GATE_STREAMS:
            raise ValueError(f'policy_params gate_stream must be one of {GATE_STREAMS}, not {self.gate_stream!r}')
        object.__setattr__(self, 'temperature', t)
        object.__setattr__(self, 'greedy', tuple((bool(x) for x in g)))

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> 'PolicyParams':
        if d is None:
            return cls()
        if not isinstance(d, dict):
            raise ValueError(f'policy_params must be a dict, not {type(d).__name__}')
        unknown = set(d) - {'temperature', 'greedy', 'gate_stream'}
        if unknown:
            raise ValueError(f'unknown policy_params keys: {sorted(unknown)}')

        def per_head(v: Any, default: Any, name: str) -> tuple:
            if v is None:
                return (default,) * 3
            if isinstance(v, dict):
                bad = set(v) - set(POLICY_HEADS)
                if bad:
                    raise ValueError(f'unknown policy_params {name} heads: {sorted(bad)} (have {POLICY_HEADS})')
                return tuple((v.get(h, default) for h in POLICY_HEADS))
            if isinstance(v, (list, tuple)):
                raise ValueError(f'policy_params {name}: a value or a dict over {POLICY_HEADS}, not a list')
            return (v,) * 3
        return cls(temperature=per_head(d.get('temperature'), 1.0, 'temperature'), greedy=per_head(d.get('greedy'), False, 'greedy'), gate_stream=d.get('gate_stream', 'shared'))

    def to_dict(self) -> Dict[str, Any]:
        return {'temperature': dict(zip(POLICY_HEADS, self.temperature)), 'greedy': dict(zip(POLICY_HEADS, self.greedy)), 'gate_stream': self.gate_stream}

    def is_default(self) -> bool:
        return self == PolicyParams()

    @classmethod
    def of(cls, src: Any=None) -> 'PolicyParams':
        if src is None:
            return cls()
        if isinstance(src, PolicyParams):
            return src
        if isinstance(src, dict):
            return cls.from_dict(src)
        if isinstance(src, SFNetConfig):
            return cls.from_dict(src.policy_params)
        cfg = getattr(src, 'cfg', None)
        if isinstance(cfg, SFNetConfig):
            return cls.from_dict(cfg.policy_params)
        if hasattr(src, 'policy_params'):
            return cls.of(src.policy_params)
        return cls()

    def with_greedy(self, greedy: Optional[bool]) -> 'PolicyParams':
        if greedy is None:
            return self
        return PolicyParams(self.temperature, (bool(greedy),) * 3, self.gate_stream)
_GATE_SALT = 7640891576956012809

def _splitmix64(x: int) -> int:
    x = x + 11400714819323198485 & 18446744073709551615
    x = (x ^ x >> 30) * 13787848793156543929 & 18446744073709551615
    x = (x ^ x >> 27) * 10723151780598845931 & 18446744073709551615
    return x ^ x >> 31

def gate_generator_for(generator: 'torch.Generator') -> 'torch.Generator':
    seed = _splitmix64(int(generator.initial_seed()) ^ _GATE_SALT) & (1 << 63) - 1
    return torch.Generator(device=generator.device).manual_seed(seed)

def fp32_region(t: torch.Tensor) -> contextlib.AbstractContextManager:
    if t.device.type in ('cuda', 'cpu'):
        return torch.autocast(device_type=t.device.type, enabled=False)
    return contextlib.nullcontext()

def _hp(x: torch.Tensor) -> torch.Tensor:
    return x if x.dtype == torch.float64 else x.float()

def _autocast_dtype(t: torch.Tensor) -> Optional[torch.dtype]:
    dev = t.device.type
    if dev not in ('cuda', 'cpu'):
        return None
    try:
        on = torch.is_autocast_enabled(dev)
        return torch.get_autocast_dtype(dev) if on else None
    except TypeError:
        if dev == 'cuda':
            return torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else None
        return torch.get_autocast_cpu_dtype() if torch.is_autocast_cpu_enabled() else None

class RotaryEmbedding(nn.Module):

    def __init__(self, head_dim: int, base: float) -> None:
        super().__init__()
        inv = 1.0 / base ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
        self.register_buffer('inv_freq', inv.float(), persistent=False)

    def forward(self, positions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        dt = torch.float64 if positions.dtype == torch.float64 else torch.float32
        ang = positions.to(dt).unsqueeze(-1) * self.inv_freq.to(dt)
        return (torch.cos(ang).unsqueeze(-3), torch.sin(ang).unsqueeze(-3))

def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    xf = x if x.dtype == torch.float64 else x.float()
    x1, x2 = (xf[..., :half], xf[..., half:])
    c, s = (cos.to(xf.dtype), sin.to(xf.dtype))
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).to(x.dtype)

def lean_step_inputs(cos: torch.Tensor, sin: torch.Tensor, ring_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ones = torch.ones_like(ring_mask[:, :1])
    mask = torch.cat([ring_mask, ones], dim=1)[:, None, None, :]
    return (torch.cat([cos, cos], dim=-1), torch.cat([-sin, sin], dim=-1), mask)

def lean_rotary(x: torch.Tensor, c2: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    xf = x if x.dtype == torch.float64 else x.float()
    sw = torch.cat([xf[..., half:], xf[..., :half]], dim=-1)
    return (xf * c2.to(xf.dtype) + sw * s2.to(xf.dtype)).to(x.dtype)

class MHA(nn.Module):

    def __init__(self, d_q: int, d_kv: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.h = n_heads
        self.hd = d_q // n_heads
        self.dropout = dropout
        self.q = nn.Linear(d_q, d_q)
        self.kv = nn.Linear(d_kv, 2 * d_q)
        self.o = nn.Linear(d_q, d_q)

    def heads(self, x: torch.Tensor, w: nn.Linear, n: int) -> torch.Tensor:
        b, t, _ = x.shape
        return w(x).view(b, t, n, self.h, self.hd).permute(2, 0, 3, 1, 4)

    def attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        p = self.dropout if self.training else 0.0
        if mask is not None and q.dtype != k.dtype:
            k, v = (k.to(q.dtype), v.to(q.dtype))
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p)
        b, h, t, hd = y.shape
        return self.o(y.transpose(1, 2).reshape(b, t, h * hd))

    def forward(self, x: torch.Tensor, mem: Optional[torch.Tensor], mask: Optional[torch.Tensor], rope: Optional[Tuple[torch.Tensor, torch.Tensor]]=None) -> torch.Tensor:
        q = self.heads(x, self.q, 1)[0]
        kv = self.heads(x if mem is None else mem, self.kv, 2)
        k, v = (kv[0], kv[1])
        if rope is not None:
            q, k = (apply_rotary(q, *rope), apply_rotary(k, *rope))
        return self.attend(q, k, v, mask)

class Block(nn.Module):

    def __init__(self, d: int, n_heads: int, ffn_mult: int, dropout: float, d_mem: Optional[int]=None) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = MHA(d, d_mem or d, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, ffn_mult * d), nn.GELU(), nn.Linear(ffn_mult * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor], mem: Optional[torch.Tensor]=None, rope: Optional[Tuple[torch.Tensor, torch.Tensor]]=None) -> torch.Tensor:
        h = self.ln1(x)
        x = x + self.drop(self.attn(h, mem, mask, rope))
        return x + self.drop(self.ffn(self.ln2(x)))

    def step(self, x: torch.Tensor, k_ring: torch.Tensor, v_ring: torch.Tensor, ring_mask: torch.Tensor, rope: Tuple[torch.Tensor, torch.Tensor], lean: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]=None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.ln1(x)
        a = self.attn
        q = a.heads(h, a.q, 1)[0]
        kv = a.heads(h, a.kv, 2)
        k, v = (kv[0], kv[1])
        if lean is None:
            q, k = (apply_rotary(q, *rope), apply_rotary(k, *rope))
        else:
            qk = lean_rotary(torch.stack([q, k]), lean[0], lean[1])
            q, k = (qk[0], qk[1])
        keys = torch.cat([k_ring.to(k.dtype), k], dim=2)
        vals = torch.cat([v_ring.to(v.dtype), v], dim=2)
        if lean is None:
            ones = torch.ones_like(ring_mask[:, :1])
            mask = torch.cat([ring_mask, ones], dim=1)[:, None, None, :]
        else:
            mask = lean[2]
        x = x + self.drop(a.attend(q, keys, vals, mask))
        x = x + self.drop(self.ffn(self.ln2(x)))
        return (x, k, v)

def _mlp(d_in: int, d_hidden: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out))

class TokenEmbedder(nn.Module):

    def __init__(self, cfg: SFNetConfig) -> None:
        super().__init__()
        d = cfg.d_model
        self.proj = nn.ModuleDict({n: nn.Linear(S.GROUPS[n].n_features, d) for n in S.GROUP_ORDER})
        self.type_emb = nn.Parameter(torch.randn(len(S.GROUP_ORDER), d) * 0.02)
        sizes = {'card': cfg.card_vocab, 'base': cfg.card_vocab, 'obj': cfg.obj_vocab, 'pop': cfg.n_pop}
        self.tables = nn.ModuleDict()
        for name, (size, pad) in S.CAT_TABLES.items():
            emb = nn.Embedding(sizes.get(name, size), d, padding_idx=pad)
            nn.init.normal_(emb.weight, std=0.02)
            if pad is not None:
                with torch.no_grad():
                    emb.weight[pad].zero_()
            self.tables['t_' + name] = emb
        self.lnk = nn.Embedding(S.LINK_CODES, cfg.d_lnk)
        nn.init.normal_(self.lnk.weight, std=1.0)
        self.role_proj = nn.ModuleDict({r: nn.Linear(cfg.d_lnk, d, bias=False) for r in S.LINK_ROLES})
        self.absent = nn.Parameter(torch.randn(len(S.LINK_ROLES), d) * 0.02)
        self.ln = nn.LayerNorm(d)
        self.population_input = bool(cfg.population_input)

    def forward(self, name: str, grp: Dict[str, torch.Tensor]) -> torch.Tensor:
        spec = S.GROUPS[name]
        gi = S.GROUP_ORDER.index(name)
        x = self.proj[name](grp['feat']) + self.type_emb[gi]
        cat = grp['cat']
        for j, (_, table) in enumerate(spec.cats):
            c = cat[..., j]
            if table == 'pop' and (not self.population_input):
                c = torch.zeros_like(c)
            x = x + self.tables['t_' + table](c)
        lnk = grp['lnk']
        for r, role in enumerate(spec.roles):
            code = lnk[..., r]
            e = self.lnk(code.clamp(min=0)) * (code >= 0).unsqueeze(-1).to(self.lnk.weight.dtype)
            x = x + self.role_proj[role](e)
            x = x + self.absent[S.LINK_ROLES.index(role)] * (code == S.LINK_ABSENT).unsqueeze(-1).to(x.dtype)
        return self.ln(x)
    UNI_CATS = max((len(g.cats) for g in S.GROUPS.values()))
    UNI_ROLES = max((len(g.roles) for g in S.GROUPS.values()))

    def clear_unified(self) -> None:
        self.__dict__.pop('_uni', None)

    def _unified_tables(self) -> Dict[str, Any]:
        w0 = self.lnk.weight
        cache = self.__dict__.get('_uni')
        if cache is not None and cache['W'].device == w0.device and (cache['W'].dtype == w0.dtype):
            return cache
        d = self.type_emb.shape[1]
        rows = [w0.new_zeros(1, d), self.type_emb]
        off = 1 + self.type_emb.shape[0]
        t_off: Dict[str, int] = {}
        for name in S.CAT_TABLES:
            emb = self.tables['t_' + name]
            w = emb.weight
            if emb.padding_idx is not None and torch.is_grad_enabled():
                keep = torch.ones(w.shape[0], 1, dtype=w.dtype, device=w.device)
                keep[emb.padding_idx] = 0
                w = w * keep + (w * (1 - keep)).detach()
            t_off[name] = off
            rows.append(w)
            off += w.shape[0]
        r_off: Dict[str, int] = {}
        for ri, role in enumerate(S.LINK_ROLES):
            r_off[role] = off
            rows.append(w0 @ self.role_proj[role].weight.t())
            rows.append(self.absent[ri:ri + 1])
            off += w0.shape[0] + 1
        cache = {'W': torch.cat(rows, 0), 't_off': t_off, 'r_off': r_off, 'layouts': {}}
        if not self.training and (not torch.is_grad_enabled()):
            self.__dict__['_uni'] = cache
        return cache

    def _unified_layout(self, cache: Dict[str, Any], names: Tuple[str, ...], sizes: Tuple[int, ...]) -> Dict[str, torch.Tensor]:
        key = (names, sizes)
        lay = cache['layouts'].get(key)
        if lay is not None:
            return lay
        C, R, lc = (self.UNI_CATS, self.UNI_ROLES, self.lnk.weight.shape[0])
        typ, coff, cmul, roff, rabs = ([], [], [], [], [])
        for name, g in zip(names, sizes):
            spec = S.GROUPS[name]
            co = [cache['t_off'][t] for _, t in spec.cats]
            cm = [0 if t == 'pop' and (not self.population_input) else 1 for _, t in spec.cats]
            ro = [cache['r_off'][r] for r in spec.roles]
            pad_c, pad_r = ([0] * (C - len(co)), [0] * (R - len(ro)))
            typ += [[1 + S.GROUP_ORDER.index(name)]] * g
            coff += [co + pad_c] * g
            cmul += [cm + pad_c] * g
            roff += [ro + pad_r] * g
            rabs += [[x + lc for x in ro] + pad_r] * g
        dev = cache['W'].device
        mk = lambda rows, width: torch.tensor(rows, dtype=torch.long, device=dev).reshape(len(rows), width)
        lay = {'type': mk(typ, 1).unsqueeze(0), 'coff': mk(coff, C), 'cmul': mk(cmul, C), 'roff': mk(roff, R), 'rabs': mk(rabs, R), 'zero': torch.zeros((), dtype=torch.long, device=dev), 'none': torch.full((1, 1, R), S.LINK_NONE, dtype=torch.long, device=dev)}
        cache['layouts'][key] = lay
        return lay

    def unified(self, names: Sequence[str], groups: Dict[str, Dict[str, torch.Tensor]]) -> torch.Tensor:
        cache = self._unified_tables()
        names = tuple(names)
        lay = self._unified_layout(cache, names, tuple((int(groups[nm]['feat'].shape[1]) for nm in names)))
        C, R = (self.UNI_CATS, self.UNI_ROLES)
        feats, cats, lnks = ([], [], [])
        for nm in names:
            g = groups[nm]
            feats.append(self.proj[nm](g['feat']))
            c = g['cat']
            cats.append(c if c.shape[-1] == C else F.pad(c, (0, C - c.shape[-1])))
            l = g['lnk']
            if l.shape[-1] == 0:
                l = lay['none'].expand(c.shape[0], c.shape[1], R)
            elif l.shape[-1] < R:
                l = F.pad(l, (0, R - l.shape[-1]), value=S.LINK_NONE)
            lnks.append(l)
        cat, code = (torch.cat(cats, dim=1), torch.cat(lnks, dim=1))
        ic = cat * lay['cmul'] + lay['coff']
        il = torch.where(code >= 0, code + lay['roff'], torch.where(code == S.LINK_ABSENT, lay['rabs'], lay['zero']))
        idx = torch.cat([lay['type'].expand(cat.shape[0], -1, -1), ic, il], dim=-1)
        add = F.embedding(idx, cache['W']).sum(dim=2)
        return self.ln(torch.cat(feats, dim=1) + add)

def take_rows(x: torch.Tensor, sel: torch.Tensor) -> torch.Tensor:
    if sel.dtype != torch.long:
        return x[sel]
    return x.reshape((x.shape[0] * x.shape[1],) + tuple(x.shape[2:])).index_select(0, sel)

@dataclass
class StepOut:
    z_step: torch.Tensor
    mem: torch.Tensor
    mem_mask: torch.Tensor
    hand: torch.Tensor
    ent: torch.Tensor
    ent_valid: torch.Tensor
    obj: torch.Tensor
    obj_valid: torch.Tensor
    tower: torch.Tensor

class StepEncoder(nn.Module):

    def __init__(self, cfg: SFNetConfig) -> None:
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        self.embed = TokenEmbedder(cfg)
        self.step_token = nn.Parameter(torch.randn(d) * 0.02)
        self.blocks = nn.ModuleList((Block(d, cfg.n_heads, cfg.ffn_mult, cfg.dropout) for _ in range(cfg.n_step_layers)))
        self.ln_out = nn.LayerNorm(d)
        self.packed = False
        self.unified = False
        self.compiled: Optional[Dict[str, Any]] = None
        self.pad_multiple = 0

    @staticmethod
    def _token_layout(valid_of: Dict[str, torch.Tensor], n: int, *, sort_tokens: bool=True):
        names, valids, offs = ([], [], {})
        off = 1
        for name in S.GROUP_ORDER:
            gv = valid_of[name]
            gsize = gv.shape[1]
            offs[name] = (off, gsize)
            off += gsize
            if gsize == 0:
                continue
            v = gv.bool()
            if S.GROUPS[name].always_valid:
                v = torch.ones_like(v)
            names.append(name)
            valids.append(v)
        dev = valids[0].device
        valid = torch.cat([torch.ones(n, 1, dtype=torch.bool, device=dev)] + valids, dim=1)
        order = torch.sort((~valid).to(torch.int8), dim=1, stable=True).indices if sort_tokens else None
        return (names, valids, offs, valid, order)

    @staticmethod
    def host_index(valid_of: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        n = next(iter(valid_of.values())).shape[0]
        names, valids, _, valid, _ = StepEncoder._token_layout(valid_of, n, sort_tokens=False)
        counts = valid.sum(dim=1)
        length = min(valid.shape[1], max(8, -(-int(counts.max().item()) // 8) * 8))
        # Stable packing moves all valid tokens into a prefix of each row.
        mc = torch.arange(length, device=valid.device)[None, :] < counts[:, None]
        return {'length': length, 'pslots': mc.reshape(-1).nonzero(as_tuple=True)[0], 'fi': {name: v.reshape(-1).nonzero(as_tuple=True)[0] for name, v in zip(names, valids)}}

    def forward(self, groups: Dict[str, Dict[str, torch.Tensor]], pre: Optional[Dict[str, Any]]=None) -> StepOut:
        n = groups['GLOBAL']['feat'].shape[0]
        d = self.cfg.d_model
        names, valids, offs, valid, order = self._token_layout({k: g['valid'] for k, g in groups.items()}, n)
        dev = valid.device
        total = valid.shape[1]
        if pre is None:
            length = min(total, max(8, -(-int(valid.sum(dim=1).max().item()) // 8) * 8))
        else:
            length = int(pre['length'])
        idx = order[:, :length]
        mc = valid.gather(1, idx)
        mask = mc[:, None, None, :]
        inv = torch.empty_like(order)
        inv.scatter_(1, order, torch.arange(total, device=dev).expand(n, -1))
        if self.packed:
            y = self._forward_packed(groups, names, valids, offs, inv, mc, mask, n, length, pre)
        else:
            if self.unified:
                embs = [self.embed.unified(names, groups)]
            else:
                embs = [self.embed(name, groups[name]) for name in names]
            step = self.step_token.to(embs[0].dtype).expand(n, 1, d)
            x = torch.cat([step] + embs, dim=1)
            xc = x.gather(1, idx.unsqueeze(-1).expand(-1, -1, d))
            for blk in self.blocks:
                if self.cfg.checkpoint_step and self.training and torch.is_grad_enabled():
                    xc = torch.utils.checkpoint.checkpoint(blk, xc, mask, use_reentrant=False)
                else:
                    xc = blk(xc, mask)
            y = self.ln_out(xc)

        def take(name: str) -> Tuple[torch.Tensor, torch.Tensor]:
            o, gsz = offs[name]
            pos = inv[:, o:o + gsz]
            ok = valid[:, o:o + gsz]
            pc = pos.clamp(max=length - 1)
            out = y.gather(1, pc.unsqueeze(-1).expand(-1, -1, d)) * ok.unsqueeze(-1).to(y.dtype)
            return (out, ok)
        hand, _ = take('HAND')
        ent, ent_ok = take('ENTITY')
        obj, obj_ok = take('OBJECT')
        tower, _ = take('TOWER')
        return StepOut(z_step=y[:, 0], mem=y, mem_mask=mc, hand=hand, ent=ent, ent_valid=ent_ok, obj=obj, obj_valid=obj_ok, tower=tower)

    def _forward_packed(self, groups, names, valids, offs, inv, mc, mask, n: int, length: int, pre: Optional[Dict[str, Any]]=None) -> torch.Tensor:
        d = self.cfg.d_model
        dev = mc.device
        slot = torch.arange(n, device=dev).unsqueeze(1) * length + inv
        pslots = mc.reshape(-1).nonzero(as_tuple=True)[0] if pre is None else pre['pslots']
        m = pslots.numel()
        pk = torch.full((n * length,), -1, dtype=torch.long, device=dev)
        pk[pslots] = torch.arange(m, device=dev)
        parts, dest = ([], [])
        for name, v in zip(names, valids):
            o, gsz = offs[name]
            fi = v.reshape(-1).nonzero(as_tuple=True)[0] if pre is None else pre['fi'][name]
            sub = {k: t.reshape((n * gsz,) + t.shape[2:]).index_select(0, fi) for k, t in groups[name].items()}
            parts.append(self.embed(name, sub))
            dest.append(pk.index_select(0, slot[:, o:o + gsz].reshape(-1).index_select(0, fi)))
        step = self.step_token.to(parts[0].dtype).expand(n, d)
        e = torch.cat([step] + parts, dim=0)
        dst = torch.cat([pk[slot[:, 0]]] + dest)
        perm = torch.empty_like(dst)
        perm[dst] = torch.arange(m, device=dev)
        xp = e[perm]
        pm = int(self.pad_multiple or 0)
        if pm > 0:
            xp = F.pad(xp, (0, 0, 0, -(-m // pm) * pm - m))
        for blk in self.blocks:
            if self.cfg.checkpoint_step and self.training and torch.is_grad_enabled():
                xp = torch.utils.checkpoint.checkpoint(_block_packed, blk, xp, pslots, mask, n, length, self.compiled, use_reentrant=False)
            else:
                xp = _block_packed(blk, xp, pslots, mask, n, length, self.compiled)
        y = self.ln_out(xp[:m])
        return y.new_zeros(n * length, d).index_copy(0, pslots, y).view(n, length, d)

def _sa_pre(x: torch.Tensor, ln_w: torch.Tensor, ln_b: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
    return F.linear(F.layer_norm(x, (x.shape[-1],), ln_w, ln_b, eps), w, b)

def _sa_post(x: torch.Tensor, y: torch.Tensor, wo: torch.Tensor, bo: torch.Tensor, ln_w: torch.Tensor, ln_b: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor, w2: torch.Tensor, b2: torch.Tensor, eps: float, p: float, training: bool) -> torch.Tensor:
    x = x + F.dropout(F.linear(y, wo, bo), p, training)
    h = F.gelu(F.linear(F.layer_norm(x, (x.shape[-1],), ln_w, ln_b, eps), w1, b1))
    return x + F.dropout(F.linear(h, w2, b2), p, training)

def _block_packed(blk: 'Block', xp: torch.Tensor, pslots: torch.Tensor, mask: torch.Tensor, n: int, length: int, compiled: Optional[Dict[str, Any]]=None) -> torch.Tensor:
    a = blk.attn
    d = xp.shape[-1]
    m = pslots.numel()
    pre = (compiled or {}).get('pre', _sa_pre)
    post = (compiled or {}).get('post', _sa_post)
    qkv = pre(xp, blk.ln1.weight, blk.ln1.bias, torch.cat([a.q.weight, a.kv.weight], 0), torch.cat([a.q.bias, a.kv.bias], 0), blk.ln1.eps)
    if qkv.shape[0] != m:
        qkv = qkv[:m]
    buf = qkv.new_zeros(n * length, 3 * d).index_copy(0, pslots, qkv)
    buf = buf.view(n, length, 3, a.h, a.hd).permute(2, 0, 3, 1, 4)
    p = a.dropout if a.training else 0.0
    y = F.scaled_dot_product_attention(buf[0], buf[1], buf[2], attn_mask=mask, dropout_p=p)
    y = y.transpose(1, 2).reshape(n * length, d).index_select(0, pslots)
    if y.shape[0] != xp.shape[0]:
        y = F.pad(y, (0, 0, 0, xp.shape[0] - y.shape[0]))
    f1, f2 = (blk.ffn[0], blk.ffn[2])
    return post(xp, y, a.o.weight, a.o.bias, blk.ln2.weight, blk.ln2.bias, f1.weight, f1.bias, f2.weight, f2.bias, blk.ln2.eps, blk.drop.p, blk.drop.training)

def _cross_block_flat(blk: 'Block', xf: torch.Tensor, m: torch.Tensor, mask: torch.Tensor, r: int, c: int, compiled: Optional[Dict[str, Any]]=None) -> torch.Tensor:
    a = blk.attn
    dq = xf.shape[-1]
    t = r * c
    pre = (compiled or {}).get('pre', _sa_pre)
    post = (compiled or {}).get('post', _sa_post)
    q = pre(xf, blk.ln1.weight, blk.ln1.bias, a.q.weight, a.q.bias, blk.ln1.eps)
    q = q[:t].view(r, c, a.h, a.hd).transpose(1, 2)
    kv = a.heads(m, a.kv, 2)
    k, v = (kv[0], kv[1])
    if q.dtype != k.dtype:
        k, v = (k.to(q.dtype), v.to(q.dtype))
    p = a.dropout if a.training else 0.0
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p)
    y = y.transpose(1, 2).reshape(t, dq)
    if y.shape[0] != xf.shape[0]:
        y = F.pad(y, (0, 0, 0, xf.shape[0] - y.shape[0]))
    f1, f2 = (blk.ffn[0], blk.ffn[2])
    return post(xf, y, a.o.weight, a.o.bias, blk.ln2.weight, blk.ln2.bias, f1.weight, f1.bias, f2.weight, f2.bias, blk.ln2.eps, blk.drop.p, blk.drop.training)

def compile_regions(mode: str='default', dynamic: Optional[bool]=False, backend: Optional[str]=None) -> Dict[str, Any]:
    import os
    import torch._dynamo
    import torch._inductor.config
    torch._dynamo.config.cache_size_limit = max(int(torch._dynamo.config.cache_size_limit), 64)
    if 'TORCHINDUCTOR_COMPILE_THREADS' not in os.environ:
        torch._inductor.config.compile_threads = 1
    kw: Dict[str, Any] = {'dynamic': dynamic}
    if backend:
        kw['backend'] = backend
    elif mode and mode != 'default':
        kw['mode'] = mode
    return {'pre': torch.compile(_sa_pre, **kw), 'post': torch.compile(_sa_post, **kw)}

class TemporalEncoder(nn.Module):

    def __init__(self, cfg: SFNetConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.blocks = nn.ModuleList((Block(cfg.d_model, cfg.n_heads, cfg.ffn_mult, cfg.dropout) for _ in range(cfg.n_temporal_layers)))
        self.ln_out = nn.LayerNorm(cfg.d_model)
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.rope_base)

    def band_mask(self, tq: torch.Tensor, row_valid: torch.Tensor) -> torch.Tensor:
        t = tq.shape[1]
        ar = torch.arange(t, device=tq.device)
        diff = ar[:, None] - ar[None, :]
        band = (diff >= 0) & (diff < self.cfg.window_rows)
        recent = tq[:, None, :] > tq[:, :, None] - self.cfg.window_ticks
        allowed = band[None] & recent & row_valid[:, None, :]
        if self.cfg.same_block_mask:
            blk = torch.div(tq, S.U_TICKS, rounding_mode='floor')
            allowed = allowed & (blk[:, None, :] != blk[:, :, None])
        allowed = allowed | torch.eye(t, dtype=torch.bool, device=tq.device)[None]
        return allowed[:, None]

    def forward(self, z: torch.Tensor, pos: torch.Tensor, tq: torch.Tensor, row_valid: torch.Tensor) -> torch.Tensor:
        mask = self.band_mask(tq, row_valid)
        rope = self.rope(pos)
        x = z
        for blk in self.blocks:
            x = blk(x, mask, rope=rope)
        return self.ln_out(x)

class PointerHead(nn.Module):

    def __init__(self, d: int) -> None:
        super().__init__()
        self.a = nn.Linear(d, d)
        self.b = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, 1)

    def forward(self, z: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        return self.v(F.gelu(self.a(z).unsqueeze(-2) + self.b(h))).squeeze(-1)

class CellDecoder(nn.Module):

    def __init__(self, cfg: SFNetConfig) -> None:
        super().__init__()
        d, dc = (cfg.d_model, cfg.cell_dim)
        self.cfg = cfg
        self.cell_emb = nn.Parameter(torch.randn(S.N_CELLS, dc) * 0.02)
        self.register_buffer('cell_coord', torch.from_numpy(S.cell_query_coords()), persistent=False)
        self.w_pos = nn.Linear(S.COORD_DIM, dc)
        self.w_z = nn.Linear(d, dc)
        self.mem_ln = nn.LayerNorm(d)
        self.stage_s = nn.ModuleList((Block(dc, cfg.cell_heads, cfg.cell_ffn_mult, cfg.dropout, d_mem=d) for _ in range(cfg.cell_layers)))
        self.s_ln = nn.LayerNorm(dc)
        self.aux_threat = nn.Linear(dc, 2)
        self.w_h = nn.Linear(d, dc)
        self.p_ln = nn.LayerNorm(dc)
        self.p_mlp = _mlp(dc, cfg.cell_ffn_mult * dc, dc)
        self.p_cross = Block(dc, cfg.cell_heads, cfg.cell_ffn_mult, cfg.dropout, d_mem=d)
        self.out_ln = nn.LayerNorm(dc)
        self.logit = nn.Linear(dc, 1)
        self.compiled: Optional[Dict[str, Any]] = None
        self.pad_rows = 0
        self.p_regions = False

    def queries(self) -> torch.Tensor:
        return self.cell_emb + self.w_pos(self.cell_coord.to(self.cell_emb.dtype))

    def run_s(self, z: torch.Tensor, mem: torch.Tensor, mem_mask: torch.Tensor) -> torch.Tensor:
        x = self.queries().unsqueeze(0) + self.w_z(z).unsqueeze(1)
        m = self.mem_ln(mem)
        mask = mem_mask[:, None, None, :]
        if self.compiled is not None or self.pad_rows:
            return self._run_s_regions(x, m, mask)
        for blk in self.stage_s:
            if self.cfg.checkpoint_cells and self.training and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(blk, x, mask, m, use_reentrant=False)
            else:
                x = blk(x, mask, mem=m)
        return self.s_ln(x)

    def _run_s_regions(self, x: torch.Tensor, m: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        r, c, dc = x.shape
        t = r * c
        xf = x.reshape(t, dc)
        pr = int(self.pad_rows or 0)
        if pr > 0:
            xf = F.pad(xf, (0, 0, 0, (-(-r // pr) * pr - r) * c))
        for blk in self.stage_s:
            if self.cfg.checkpoint_cells and self.training and torch.is_grad_enabled():
                xf = torch.utils.checkpoint.checkpoint(_cross_block_flat, blk, xf, m, mask, r, c, self.compiled, use_reentrant=False)
            else:
                xf = _cross_block_flat(blk, xf, m, mask, r, c, self.compiled)
        return self.s_ln(xf[:t].view(r, c, dc))

    def threat_logits(self, s: torch.Tensor) -> torch.Tensor:
        return _hp(self.aux_threat(s))

    def _p(self, s: torch.Tensor, hand: torch.Tensor, mem: torch.Tensor, mem_mask: torch.Tensor) -> torch.Tensor:
        r, p = (hand.shape[0], hand.shape[1])
        h = s.unsqueeze(1) + self.w_h(hand).unsqueeze(2)
        h = h + self.p_mlp(self.p_ln(h))
        h = h.reshape(r * p, S.N_CELLS, -1)
        m = self.mem_ln(mem).repeat_interleave(p, dim=0)
        mask = mem_mask.repeat_interleave(p, dim=0)[:, None, None, :]
        if self.p_regions and self.compiled is not None:
            rp, t = (r * p, r * p * S.N_CELLS)
            hf = h.reshape(t, -1)
            pr = int(self.pad_rows or 0)
            if pr > 0:
                hf = F.pad(hf, (0, 0, 0, (-(-rp // pr) * pr - rp) * S.N_CELLS))
            h = _cross_block_flat(self.p_cross, hf, m, mask, rp, S.N_CELLS, self.compiled)[:t]
        else:
            h = self.p_cross(h, mask, mem=m)
        return h.view(r, p, S.N_CELLS, -1)

    def run_p(self, s: torch.Tensor, hand: torch.Tensor, mem: torch.Tensor, mem_mask: torch.Tensor) -> torch.Tensor:
        mode = self.cfg.cell_fp32
        if mode == 'auto':
            mode = 'stage_p' if _autocast_dtype(s) == torch.bfloat16 else 'logit'
        if mode == 'stage_p':
            with fp32_region(s):
                h = self._p(_hp(s), _hp(hand), _hp(mem), mem_mask)
        elif self.cfg.checkpoint_cells and self.training and torch.is_grad_enabled():
            h = torch.utils.checkpoint.checkpoint(self._p, s, hand, mem, mem_mask, use_reentrant=False)
        else:
            h = self._p(s, hand, mem, mem_mask)
        with fp32_region(h):
            return self.logit(self.out_ln(_hp(h))).squeeze(-1)

@dataclass
class PolicyState:
    k: List[torch.Tensor]
    v: List[torch.Tensor]
    ring_tq: torch.Tensor
    ring_valid: torch.Tensor
    write_ptr: torch.Tensor
    last_tick: torch.Tensor
    window_ticks: int
    window_rows: int
    pending: Optional[Dict[str, Any]] = None

    @property
    def n(self) -> int:
        return int(self.write_ptr.shape[0])

    @property
    def capacity(self) -> int:
        return int(self.ring_valid.shape[1])

    def reset(self, rows: Optional[Sequence[int]]=None) -> 'PolicyState':
        sel = slice(None) if rows is None else torch.as_tensor(rows, dtype=torch.long, device=self.write_ptr.device)
        self.ring_valid[sel] = False
        self.write_ptr[sel] = 0
        self.last_tick[sel] = -1
        self.pending = None
        return self

class SFNet(nn.Module):
    lean_peek = False

    def load_state_dict(self, *args: Any, **kwargs: Any):
        out = super().load_state_dict(*args, **kwargs)
        self.step_encoder.embed.clear_unified()
        return out

    def __init__(self, cfg: SFNetConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.step_encoder = StepEncoder(cfg)
        self.temporal = TemporalEncoder(cfg)
        self.gate = _mlp(d, d, S.N_FAMILIES)
        self.slot_head = PointerHead(d)
        self.ability_head = PointerHead(d)
        self.cells = CellDecoder(cfg)
        self.value_head = _mlp(d, d, 1)
        self.priv_card = nn.Embedding(cfg.card_vocab, cfg.priv_card_dim, padding_idx=0)
        self.priv_proj = nn.Linear(S.PRIV_CARD_COLUMNS * cfg.priv_card_dim + S.PRIV_SCALAR_COLUMNS, d)
        self.value_priv_head = _mlp(2 * d, d, 1)
        self.aux_opp_next = _mlp(d, d, cfg.card_vocab)
        self.aux_opp_hand = _mlp(d, d, cfg.card_vocab)
        with torch.no_grad():
            self.aux_opp_hand[-1].bias.fill_(math.log(S.HAND_SLOTS / max(1, cfg.card_vocab - S.HAND_SLOTS)))
        self.aux_tower = _mlp(2 * d, d, 2)
        self.aux_land = _mlp(d, d, 3)
        self.aux_emerge = _mlp(d, d, 3)
        self.register_buffer('cell_bank', torch.from_numpy(S.cell_mask_bank().copy()), persistent=False)

    def gate_bias_tensor(self, like: torch.Tensor) -> Optional[torch.Tensor]:
        if self.cfg.gate_bias is None:
            return None
        return torch.tensor(self.cfg.gate_bias, dtype=like.dtype, device=like.device)
    HEAD_PREFIXES = {'gate': ('gate.',), 'slot': ('slot_head.',), 'ability': ('ability_head.',), 'cell': ('cells.',), 'aux': ('aux_opp_next.', 'aux_opp_hand.', 'aux_tower.', 'aux_land.', 'aux_emerge.', 'cells.aux_threat.'), 'value': ('value_head.', 'value_priv_head.', 'priv_card.', 'priv_proj.'), 'trunk': ('step_encoder.', 'temporal.')}

    def param_groups(self, weight_decay: float, lr_mult: Optional[Dict[str, float]]=None) -> List[Dict[str, Any]]:
        no_decay_ids = set()
        for mod in self.modules():
            if isinstance(mod, (nn.LayerNorm, nn.Embedding)):
                for p in mod.parameters(recurse=False):
                    no_decay_ids.add(id(p))
        mult = {str(k): float(v) for k, v in (lr_mult or {}).items()}
        for k, v in mult.items():
            if not k or not math.isfinite(v) or v < 0:
                raise ValueError(f'lr_mult: bad entry {k!r}: {v} (non-empty prefix, finite multiplier >= 0)')
        named = [(n, p) for n, p in self.named_parameters() if p.requires_grad]
        unused = [k for k in mult if not any((n.startswith(k) for n, _ in named))]
        if unused:
            raise ValueError(f'lr_mult: prefixes {unused} match no parameter (heads: {self.HEAD_PREFIXES})')

        def mult_of(name: str) -> float:
            hits = [k for k in mult if name.startswith(k)]
            return mult[max(hits, key=len)] if hits else 1.0
        decay, no_decay = ([], [])
        for name, p in named:
            if p.ndim < 2 or id(p) in no_decay_ids or name.endswith(('type_emb', 'absent', 'step_token', 'cell_emb')):
                no_decay.append((name, p))
            else:
                decay.append((name, p))
        if not mult:
            return [{'params': [p for _, p in decay], 'weight_decay': weight_decay}, {'params': [p for _, p in no_decay], 'weight_decay': 0.0}]
        groups: List[Dict[str, Any]] = []
        for members, wd in ((decay, weight_decay), (no_decay, 0.0)):
            by: Dict[float, List[Tuple[str, nn.Parameter]]] = {}
            for name, p in members:
                by.setdefault(mult_of(name), []).append((name, p))
            for m in sorted(by):
                groups.append({'params': [p for _, p in by[m]], 'weight_decay': wd, 'lr_mult': m})
        return groups

    @staticmethod
    def flatten_groups(groups: Dict[str, Dict[str, torch.Tensor]], row_valid: torch.Tensor) -> Dict[str, Dict[str, torch.Tensor]]:
        return {n: {k: take_rows(v, row_valid) for k, v in g.items()} for n, g in groups.items()}

    def policy_heads(self, z: torch.Tensor, st: StepOut, slot_legal: torch.Tensor, ability_ready: torch.Tensor) -> Dict[str, torch.Tensor]:
        fam = _hp(self.gate(z))
        ready = ability_ready.bool()
        avail = ready.any(dim=-1)
        fam = fam.clone()
        fam[:, S.FAMILY_ABILITY] = fam[:, S.FAMILY_ABILITY].masked_fill(~avail, MASK_FILL)
        slot = _hp(self.slot_head(z, st.hand)).masked_fill(~slot_legal.bool(), MASK_FILL)
        ge = min(st.ent.shape[1], S.ABILITY_POINTER)
        ab = torch.full((z.shape[0], S.ABILITY_POINTER), MASK_FILL, dtype=torch.float64 if z.dtype == torch.float64 else torch.float32, device=z.device)
        if ge > 0:
            ab[:, :ge] = _hp(self.ability_head(z, st.ent[:, :ge]))
        ab = ab.masked_fill(~ready, MASK_FILL)
        return {'family': fam, 'slot': slot, 'ability': ab, 'ability_avail': avail}

    def value_heads(self, z: torch.Tensor, priv_cards: Optional[torch.Tensor], priv_scalars: Optional[torch.Tensor]) -> Dict[str, torch.Tensor]:
        out = {'value': torch.tanh(_hp(self.value_head(z)).squeeze(-1))}
        if priv_cards is not None and priv_scalars is not None:
            pe = self.priv_card(priv_cards.long()).flatten(-2)
            pv = self.priv_proj(torch.cat([pe, priv_scalars.to(pe.dtype)], dim=-1))
            vp = self.value_priv_head(torch.cat([z, pv.to(z.dtype)], -1))
            out['value_priv'] = torch.tanh(_hp(vp).squeeze(-1))
        return out

    def forward(self, batch: Dict[str, Any], *, cell_rows: Optional[torch.Tensor]=None, play_slot: Optional[torch.Tensor]=None, with_aux: bool=True, all_slots: bool=False) -> Dict[str, torch.Tensor]:
        row = batch['row']
        rv = row['row_valid'].bool()
        hx = batch.get('host_index')
        sel = rv if hx is None else hx['rv']
        flat = self.flatten_groups(batch['groups'], sel)
        st = self.step_encoder(flat, None if hx is None else hx['step'])
        b, t = rv.shape
        d = self.cfg.d_model
        if hx is None:
            zs = st.z_step.new_zeros(b, t, d)
            zs[rv] = st.z_step
        else:
            zs = st.z_step.new_zeros(b * t, d).index_copy(0, sel, st.z_step).view(b, t, d)
        pos = row['pos'].to(torch.float64 if zs.dtype == torch.float64 else torch.float32)
        zt_full = self.temporal(zs, pos, row['tq'].long(), rv)
        z = take_rows(zt_full, sel)
        out = self.policy_heads(z, st, take_rows(row['slot_legal'], sel), take_rows(row['ability_ready'], sel))
        gb = self.gate_bias_tensor(out['family'])
        lab = batch.get('labels') or {}
        if gb is not None and (not self.training) and ('threat' in lab):
            out['family'] = apply_gate_bias(out['family'], take_rows(lab['threat'], sel), gb)
        mids = None
        if self.cfg.cell_mask:
            if 'cell_mask_id' not in row:
                raise KeyError("cfg.cell_mask needs batch['row']['cell_mask_id'] (tokenizer_v7 WAVE-5)")
            mids = take_rows(row['cell_mask_id'], sel).long()
        targets = batch.get('targets') or {}
        pc = take_rows(targets['priv_cards'], sel) if 'priv_cards' in targets else None
        ps = take_rows(targets['priv_scalars'], sel) if 'priv_scalars' in targets else None
        out.update(self.value_heads(z, pc, ps))
        out['z'] = z
        if with_aux:
            out['aux_opp_next'] = _hp(self.aux_opp_next(z))
            out['aux_opp_hand'] = _hp(self.aux_opp_hand(z))
            zt6 = z.unsqueeze(1).expand(-1, S.N_TOWERS, -1)
            out['aux_tower_dmg'] = _hp(self.aux_tower(torch.cat([st.tower, zt6], -1)))
            out['aux_land'] = _hp(self.aux_land(st.obj))
            out['aux_emerge'] = _hp(self.aux_emerge(st.ent))
        if cell_rows is not None:
            if hx is None:
                cr = cell_rows[rv].bool()
                ridx = cr.nonzero(as_tuple=True)[0]
            else:
                ridx = hx['ridx']
            out['cell_row_index'] = ridx
            rollout_slots = hx.get('rollout_slots') if all_slots and hx is not None else None
            if rollout_slots is not None:
                out['cells_all'] = out['family'].new_full((z.shape[0], S.HAND_SLOTS, S.N_CELLS), MASK_FILL)
            if ridx.numel():
                s = self.cells.run_s(z[ridx], st.mem[ridx], st.mem_mask[ridx])
                if with_aux:
                    out['aux_threat'] = self.cells.threat_logits(s)
                if rollout_slots is not None:
                    local, slots = rollout_slots
                    rows = ridx[local]
                    hand = st.hand[rows, slots].unsqueeze(1)
                    cells = self.cells.run_p(s[local], hand, st.mem[rows], st.mem_mask[rows]).squeeze(1)
                    if mids is not None:
                        cells = apply_cell_mask(cells, mids[rows, slots], self.cell_bank)
                    out['cells_all'][rows, slots] = cells
                elif all_slots:
                    out['cells_all'] = self.cells.run_p(s, st.hand[ridx], st.mem[ridx], st.mem_mask[ridx])
                    if mids is not None:
                        out['cells_all'] = apply_cell_mask(out['cells_all'], mids[ridx], self.cell_bank)
                if play_slot is not None:
                    ps = take_rows(play_slot, sel)[ridx].long()
                    if hx is None:
                        pidx = (ps >= 0).nonzero(as_tuple=True)[0]
                        out['cell_play_index'] = ridx[pidx]
                    else:
                        pidx = hx['pidx_local']
                        out['cell_play_index'] = hx['pidx']
                    if pidx.numel():
                        hsel = st.hand[ridx[pidx], ps[pidx]].unsqueeze(1)
                        out['cells'] = self.cells.run_p(s[pidx], hsel, st.mem[ridx[pidx]], st.mem_mask[ridx[pidx]]).squeeze(1)
                        if mids is not None:
                            out['cells'] = apply_cell_mask(out['cells'], mids[ridx[pidx], ps[pidx]], self.cell_bank)
        return out

    def initial_state(self, n: int, window_ticks: int=S.WINDOW_TICKS, window_rows: int=S.WINDOW_ROWS, device: Any=None, dtype: Optional[torch.dtype]=None) -> PolicyState:
        if window_ticks != self.cfg.window_ticks or window_rows != self.cfg.window_rows:
            raise ValueError('deployment window must equal the trained window')
        p = next(self.parameters())
        device = device or p.device
        dtype = dtype or p.dtype
        m = max(window_rows - 1, 0)
        cfg = self.cfg
        k = [torch.zeros(n, cfg.n_heads, m, cfg.head_dim, device=device, dtype=dtype) for _ in range(cfg.n_temporal_layers)]
        v = [torch.zeros_like(x) for x in k]
        return PolicyState(k=k, v=v, ring_tq=torch.zeros(n, m, dtype=torch.long, device=device), ring_valid=torch.zeros(n, m, dtype=torch.bool, device=device), write_ptr=torch.zeros(n, dtype=torch.long, device=device), last_tick=torch.full((n,), -1, dtype=torch.long, device=device), window_ticks=window_ticks, window_rows=window_rows)

    @torch.no_grad()
    def peek(self, tokens: Dict[str, Any], positions: torch.Tensor, state: PolicyState, ticks: Optional[torch.Tensor]=None) -> Dict[str, torch.Tensor]:
        if positions is None:
            raise ValueError('positions (tq / 5) are required')
        n = state.n
        positions = positions.reshape(n)
        tq = torch.round(positions.double() * S.TQ_STEP).long()
        tick = tq if ticks is None else ticks.reshape(n).long()
        if bool((tick < state.last_tick).any()):
            raise AssertionError('query tick precedes the last committed tick')
        st = self.step_encoder(tokens['groups'])
        x = st.z_step.view(n, 1, -1)
        pos = positions.to(torch.float64 if x.dtype == torch.float64 else torch.float32)
        cos, sin = self.temporal.rope(pos.view(n, 1))
        ring_mask = state.ring_valid & (state.ring_tq > tq.view(n, 1) - state.window_ticks)
        lean = lean_step_inputs(cos, sin, ring_mask) if self.lean_peek else None
        new_k, new_v = ([], [])
        for li, blk in enumerate(self.temporal.blocks):
            x, k, v = blk.step(x, state.k[li], state.v[li], ring_mask, (cos, sin), lean)
            new_k.append(k)
            new_v.append(v)
        z = self.temporal.ln_out(x).view(n, -1)
        row = tokens['row']
        out = self.policy_heads(z, st, row['slot_legal'], row['ability_ready'])
        gb = self.gate_bias_tensor(out['family'])
        if gb is not None and 'threat' in row:
            out['family'] = apply_gate_bias(out['family'], row['threat'].reshape(n), gb)
        out.update(self.value_heads(z, None, None))
        s = self.cells.run_s(z, st.mem, st.mem_mask)
        out['cells'] = self.cells.run_p(s, st.hand, st.mem, st.mem_mask)
        if self.cfg.cell_mask:
            if 'cell_mask_id' not in row:
                raise KeyError("cfg.cell_mask needs tokens['row']['cell_mask_id']")
            out['cells'] = apply_cell_mask(out['cells'], row['cell_mask_id'].reshape(n, -1).long(), self.cell_bank)
        out['z'] = z
        state.pending = {'k': new_k, 'v': new_v, 'tq': tq, 'tick': tick}
        return out

    @torch.no_grad()
    def commit(self, state: PolicyState, rows_mask: torch.Tensor) -> None:
        if state.pending is None:
            raise RuntimeError('commit() without a preceding peek()')
        mask = torch.as_tensor(rows_mask, device=state.write_ptr.device).bool().reshape(state.n)
        p = state.pending
        if bool((p['tick'][mask] < state.last_tick[mask]).any()):
            raise AssertionError('commit tick is not monotone')
        m = state.capacity
        if m > 0 and bool(mask.any()):
            rows = mask.nonzero(as_tuple=True)[0]
            ptr = state.write_ptr[rows]
            for li in range(len(state.k)):
                state.k[li][rows, :, ptr] = p['k'][li][rows, :, 0].to(state.k[li].dtype)
                state.v[li][rows, :, ptr] = p['v'][li][rows, :, 0].to(state.v[li].dtype)
            state.ring_tq[rows, ptr] = p['tq'][rows]
            state.ring_valid[rows, ptr] = True
            state.write_ptr[rows] = (ptr + 1) % m
        state.last_tick = torch.where(mask, p['tick'], state.last_tick)
        state.pending = None

def apply_cell_mask(cells: torch.Tensor, mask_id: torch.Tensor, bank: Optional[torch.Tensor]=None) -> torch.Tensor:
    if bank is None:
        bank = torch.from_numpy(S.cell_mask_bank().copy())
    bank = bank.to(cells.device)
    legal = bank[mask_id.to(cells.device).long()]
    return _hp(cells).masked_fill(~legal, MASK_FILL)

def apply_gate_bias(family: torch.Tensor, threat: torch.Tensor, bias: Any) -> torch.Tensor:
    b = torch.as_tensor(bias, dtype=family.dtype, device=family.device)
    return family + b[threat.to(family.device).long().clamp(0, 1)]

def hazard_probs(family_logits: torch.Tensor, ability_avail: torch.Tensor, dt: torch.Tensor, u_ticks: float=S.U_TICKS) -> torch.Tensor:
    lf = family_logits.double()
    odds_p = torch.exp(lf[:, S.FAMILY_PLAY] - lf[:, S.FAMILY_WAIT])
    odds_a = torch.exp(lf[:, S.FAMILY_ABILITY] - lf[:, S.FAMILY_WAIT])
    odds_a = torch.where(ability_avail.bool(), odds_a, torch.zeros_like(odds_a))
    tot = odds_p + odds_a
    rate = tot * dt.double().clamp(min=0) / float(u_ticks)
    p_none = torch.exp(-rate)
    p_act = -torch.expm1(-rate)
    safe = torch.where(tot > 0, tot, torch.ones_like(tot))
    p_play = p_act * odds_p / safe
    p_ab = p_act * odds_a / safe
    return torch.stack([p_none, p_play, p_ab], dim=-1)

def _pick(logits: torch.Tensor, greedy: bool, temperature: float, generator: Optional[torch.Generator]) -> torch.Tensor:
    if greedy:
        return logits.argmax(-1)
    if temperature != 1.0:
        logits = torch.where(logits > MASK_FILL / 2, logits / temperature, logits)
    return torch.multinomial(F.softmax(logits, -1), 1, generator=generator).squeeze(-1)

@torch.no_grad()
def sample_actions(out: Dict[str, torch.Tensor], dt: torch.Tensor, *, greedy: Optional[bool]=None, generator: Optional[torch.Generator]=None, u_ticks: float=S.U_TICKS, params: Any=None, gate_generator: Optional[torch.Generator]=None) -> Dict[str, torch.Tensor]:
    pp = PolicyParams.of(params).with_greedy(greedy)
    probs = hazard_probs(out['family'], out['ability_avail'], dt, u_ticks)
    n = probs.shape[0]
    if pp.gate_stream == 'separate':
        if gate_generator is None:
            raise ValueError("gate_stream 'separate' needs gate_generator (gate_generator_for(generator))")
        u = torch.rand(n, generator=gate_generator, dtype=torch.float64, device=probs.device)
    else:
        u = torch.rand(n, generator=generator, dtype=torch.float64, device=probs.device)
    cdf = probs.cumsum(-1)
    family = (u.unsqueeze(-1) > cdf[:, :2]).sum(-1)
    (t_slot, t_cell, t_ab), (g_slot, g_cell, g_ab) = (pp.temperature, pp.greedy)
    slot_logits = out['slot'].float()
    legal_any = slot_logits.max(-1).values > MASK_FILL / 2
    slot = _pick(slot_logits, g_slot, t_slot, generator)
    ab = _pick(out['ability'].float(), g_ab, t_ab, generator)
    cells = out['cells'].float()[torch.arange(n, device=probs.device), slot]
    cell = _pick(cells, g_cell, t_cell, generator)
    blocked = (family == S.FAMILY_PLAY) & ~legal_any
    family = torch.where(blocked, torch.zeros_like(family), family)
    return {'family': family, 'slot': slot, 'cell': cell, 'ability': ab, 'probs': probs, 'play_blocked': blocked}

def set_policy_params(ckpt_in: str, params: Optional[Dict[str, Any]], ckpt_out: str) -> Dict[str, Any]:
    import os
    from pathlib import Path
    if os.path.realpath(ckpt_in) == os.path.realpath(ckpt_out):
        raise ValueError('set_policy_params writes a copy: ckpt_out must differ from ckpt_in')
    ck = torch.load(ckpt_in, map_location='cpu', weights_only=False)
    mc = dict(ck['model_config'])
    mc['policy_params'] = None if params is None else PolicyParams.from_dict(params).to_dict()
    mc = SFNetConfig.from_dict(mc).to_dict()
    ck['model_config'] = mc
    ck.setdefault('history_policy_params', []).append(mc.get('policy_params'))
    tmp = Path(str(ckpt_out) + '.tmp')
    torch.save(ck, tmp)
    os.replace(tmp, ckpt_out)
    return mc

def count_parameters(model: nn.Module) -> int:
    return sum((p.numel() for p in model.parameters()))

def _main(argv: Optional[Sequence[str]]=None) -> int:
    import argparse
    import json
    ap = argparse.ArgumentParser(prog='sf_net', description=_main.__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('set-policy-params', help='write a checkpoint copy with the given policy settings')
    p.add_argument('--in', dest='ckpt_in', required=True)
    p.add_argument('--out', dest='ckpt_out', required=True)
    p.add_argument('--params', required=True, help='JSON, e.g. \'{"temperature": {"slot": 0.7, "cell": 0.5}}\' or \'{"greedy": {"slot": true, "cell": true}, "gate_stream": "separate"}\'; "none" = defaults')
    q = sub.add_parser('show-policy-params')
    q.add_argument('ckpt')
    a = ap.parse_args(argv)
    if a.cmd == 'show-policy-params':
        ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
        pp = PolicyParams.of(SFNetConfig.from_dict(ck['model_config']))
        print(json.dumps({'policy_params': pp.to_dict(), 'default': pp.is_default()}))
        return 0
    params = None if a.params.strip().lower() in ('none', 'null', '') else json.loads(a.params)
    mc = set_policy_params(a.ckpt_in, params, a.ckpt_out)
    print(json.dumps({'out': a.ckpt_out, 'policy_params': PolicyParams.of(mc.get('policy_params')).to_dict()}))
    return 0
__all__ = ['SFNet', 'SFNetConfig', 'PolicyState', 'hazard_probs', 'sample_actions', 'count_parameters', 'MASK_FILL', 'apply_cell_mask', 'apply_gate_bias', 'PolicyParams', 'gate_generator_for', 'set_policy_params', 'POLICY_HEADS', 'GATE_STREAMS']
if __name__ == '__main__':
    raise SystemExit(_main())
