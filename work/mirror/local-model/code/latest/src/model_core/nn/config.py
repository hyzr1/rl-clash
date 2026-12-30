from __future__ import annotations
from dataclasses import asdict, dataclass, fields, replace
from typing import Any, Dict, Mapping, Tuple
from .token_schema import DROPPABLE_GROUPS, OBJECT_VOCAB_SIZE, TOKEN_SCHEMA_VERSION
MODEL_CONFIG_VERSION = 'cr-model-v2'

@dataclass(frozen=True)
class ModelConfig:
    profile: str
    d_model: int
    n_step_layers: int
    n_temporal_layers: int
    n_heads: int
    ffn_mult: int
    window_K: int
    batch_seqs: int
    dropout: float = 0.0
    group_drop_p: float = 0.15
    group_drop_groups: Tuple[str, ...] = DROPPABLE_GROUPS
    priv_embed_dim: int = 16
    rope_base: float = 10000.0
    rope_time_unit_ticks: float = 5.0
    aux_weight: float = 0.1
    value_weight: float = 0.5
    schema_version: str = TOKEN_SCHEMA_VERSION
    config_version: str = MODEL_CONFIG_VERSION
    object_vocab_size: int = OBJECT_VOCAB_SIZE

    def __post_init__(self) -> None:
        if type(self.object_vocab_size) is not int or self.object_vocab_size < 2:
            raise ValueError('object_vocab_size must be an integer >= 2')
        if self.d_model % self.n_heads != 0:
            raise ValueError(f'd_model {self.d_model} not divisible by n_heads {self.n_heads}')
        if self.d_model // self.n_heads % 2 != 0:
            raise ValueError('head dim must be even for rotary embeddings')
        if self.window_K < 1:
            raise ValueError('window_K must be >= 1')
        if not 0.0 <= self.group_drop_p < 1.0:
            raise ValueError('group_drop_p must be in [0, 1)')
        for group in self.group_drop_groups:
            if group not in DROPPABLE_GROUPS:
                raise ValueError(f'group {group!r} may not be dropped (only {DROPPABLE_GROUPS})')

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data['group_drop_groups'] = list(self.group_drop_groups)
        return data
PROFILES: Dict[str, ModelConfig] = {'smoke': ModelConfig(profile='smoke', d_model=128, n_step_layers=4, n_temporal_layers=2, n_heads=4, ffn_mult=4, window_K=16, batch_seqs=8), 'medium': ModelConfig(profile='medium', d_model=192, n_step_layers=4, n_temporal_layers=3, n_heads=6, ffn_mult=4, window_K=32, batch_seqs=16), 'main': ModelConfig(profile='main', d_model=256, n_step_layers=6, n_temporal_layers=4, n_heads=8, ffn_mult=4, window_K=32, batch_seqs=32)}

def get_profile(name: str, **overrides: Any) -> ModelConfig:
    if name not in PROFILES:
        raise ValueError(f'unknown profile {name!r}; choose from {sorted(PROFILES)}')
    known = {f.name for f in fields(ModelConfig)}
    bad = set(overrides) - known
    if bad:
        raise ValueError(f'unknown ModelConfig fields: {sorted(bad)}')
    clean = {k: v for k, v in overrides.items() if v is not None}
    return replace(PROFILES[name], **clean)

def config_from_dict(data: Mapping[str, Any]) -> ModelConfig:
    version = data.get('config_version')
    if version != MODEL_CONFIG_VERSION:
        raise ValueError(f'model config version {version!r} != {MODEL_CONFIG_VERSION!r}')
    schema = data.get('schema_version')
    if schema != TOKEN_SCHEMA_VERSION:
        raise ValueError(f'token schema version {schema!r} != {TOKEN_SCHEMA_VERSION!r}')
    known = {f.name for f in fields(ModelConfig)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f'checkpoint config has unknown fields: {sorted(unknown)}')
    kwargs = dict(data)
    kwargs['group_drop_groups'] = tuple(kwargs.get('group_drop_groups', DROPPABLE_GROUPS))
    return ModelConfig(**kwargs)
__all__ = ['MODEL_CONFIG_VERSION', 'ModelConfig', 'PROFILES', 'config_from_dict', 'get_profile']
