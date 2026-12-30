from __future__ import annotations
import copy
import json
import platform
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Optional
import numpy as np
import torch
from ..nn.config import MODEL_CONFIG_VERSION, ModelConfig, config_from_dict
from ..nn.token_schema import TOKEN_SCHEMA_VERSION, schema_manifest
from ..nn.transformer_policy import CRTokenPolicy
CHECKPOINT_FORMAT = 'cr-ckpt-v1'
PARITY_STATUS = 'reconstruction_only'

def git_commit(path: Path) -> str:
    try:
        out = subprocess.run(['git', '-C', str(path), 'rev-parse', 'HEAD'], capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f'[checkpoint] git z4bee51{exc.__class__.__name__}: {exc}z0e56e7commit z176983 unavailable', file=sys.stderr)
        return f'(git unavailable: {exc.__class__.__name__})'
    if out.returncode != 0:
        return '(no commits)'
    return out.stdout.strip()

def rng_state() -> Dict[str, Any]:
    state: Dict[str, Any] = {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state()}
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    mps = getattr(torch, 'mps', None)
    if mps is not None and torch.backends.mps.is_available() and hasattr(mps, 'get_rng_state'):
        state['mps'] = mps.get_rng_state()
    return state

def set_rng_state(state: Mapping[str, Any]) -> None:
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if 'cuda' in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])
    if 'mps' in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state['mps'])

def provenance(*, data_hashes: Mapping[str, str], device_policy: Mapping[str, Any], repo_dir: Path, extra: Optional[Mapping[str, Any]]=None) -> Dict[str, Any]:
    doc: Dict[str, Any] = {'parity_status': PARITY_STATUS, 'training_admissible': False, 'note': 'reconstruction-only arrays/engine: pipeline validation, not official labels', 'token_schema_version': TOKEN_SCHEMA_VERSION, 'model_config_version': MODEL_CONFIG_VERSION, 'checkpoint_format': CHECKPOINT_FORMAT, 'data_sha256': dict(data_hashes), 'device_policy': dict(device_policy), 'git_commit': git_commit(repo_dir), 'python': sys.version.split()[0], 'torch': torch.__version__, 'numpy': np.__version__, 'platform': platform.platform()}
    if extra:
        doc.update(extra)
    return doc

def write_run_metadata(run_dir: Path, *, model_cfg: ModelConfig, train_cfg: Mapping[str, Any], prov: Mapping[str, Any]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'config.json').write_text(json.dumps({'model': model_cfg.to_dict(), 'train': dict(train_cfg), 'schema': schema_manifest(model_cfg.object_vocab_size)}, indent=1), encoding='utf-8')
    (run_dir / 'provenance.json').write_text(json.dumps(dict(prov), indent=1, default=str), encoding='utf-8')

def save_checkpoint(path: Path, *, model: torch.nn.Module, model_cfg: ModelConfig, prov: Mapping[str, Any], step: int, epoch: int, optimizer: Optional[torch.optim.Optimizer]=None, scheduler: Optional[Any]=None, scaler: Optional[Any]=None, extra: Optional[Mapping[str, Any]]=None, with_rng: bool=True) -> None:
    payload: Dict[str, Any] = {'format': CHECKPOINT_FORMAT, 'token_schema_version': TOKEN_SCHEMA_VERSION, 'model_config_version': MODEL_CONFIG_VERSION, 'model_config': model_cfg.to_dict(), 'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()}, 'provenance': dict(prov), 'step': int(step), 'epoch': int(epoch), 'extra': dict(extra or {})}
    if optimizer is not None:
        payload['optimizer'] = optimizer.state_dict()
        parameter_names = {id(parameter): name for name, parameter in model.named_parameters()}
        payload['optimizer_param_names'] = [[parameter_names[id(parameter)] for parameter in group['params']] for group in optimizer.param_groups]
    if scheduler is not None:
        payload['scheduler'] = scheduler.state_dict()
    if scaler is not None:
        payload['scaler'] = scaler.state_dict()
    if with_rng:
        payload['rng'] = rng_state()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)

def load_checkpoint(path: Path, map_location: str='cpu') -> Dict[str, Any]:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    if payload.get('format') != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: checkpoint format {payload.get('format')!r} != {CHECKPOINT_FORMAT!r}")
    if payload.get('token_schema_version') != TOKEN_SCHEMA_VERSION:
        raise ValueError(f"{path}: token schema {payload.get('token_schema_version')!r} != {TOKEN_SCHEMA_VERSION!r}")
    if payload.get('model_config_version') != MODEL_CONFIG_VERSION:
        raise ValueError(f"{path}: model config {payload.get('model_config_version')!r} != {MODEL_CONFIG_VERSION!r}")
    if payload.get('provenance', {}).get('parity_status') != PARITY_STATUS:
        raise ValueError(f'{path}: provenance must carry parity_status={PARITY_STATUS!r}')
    return payload

def restore_training_state(payload: Mapping[str, Any], model: CRTokenPolicy, optimizer: torch.optim.Optimizer, *, object_vocab: Mapping[str, int], card_vocab: Mapping[str, int], data_hashes: Mapping[str, str]) -> Dict[str, Any]:
    old_cfg = config_from_dict(payload['model_config'])
    new_cfg = model.cfg
    previous_config, current_config = (old_cfg.to_dict(), new_cfg.to_dict())
    previous_config.pop('object_vocab_size')
    current_config.pop('object_vocab_size')
    if previous_config != current_config:
        raise ValueError('resume model configuration changed outside object vocabulary size')
    previous_prov = payload.get('provenance') or {}
    old_vocab = previous_prov.get('object_vocab')
    changed_data = dict(previous_prov.get('data_sha256') or {}) != dict(data_hashes)
    grew = new_cfg.object_vocab_size != old_cfg.object_vocab_size
    if old_vocab is not None:
        if len(old_vocab) != old_cfg.object_vocab_size or new_cfg.object_vocab_size < old_cfg.object_vocab_size or any((object_vocab.get(name) != idx for name, idx in old_vocab.items())):
            raise ValueError('resume requires unchanged object ID prefix; renumbered or removed IDs')
    elif grew or changed_data:
        raise ValueError('checkpoint lacks object vocabulary mapping; cannot verify changed data')
    old_cards = previous_prov.get('card_vocab')
    if old_cards is not None and dict(old_cards) != dict(card_vocab):
        raise ValueError('resume card vocabulary mapping changed')
    if new_cfg.object_vocab_size < old_cfg.object_vocab_size:
        raise ValueError('resume object vocabulary cannot shrink')
    key = 'step_encoder.embed.object_embedding.weight'
    current_state = model.state_dict()
    state = dict(payload['state_dict'])
    for name, value in state.items():
        if name not in current_state:
            raise ValueError(f'resume contains an unknown model parameter: {name}')
        target = current_state[name]
        if value.shape == target.shape:
            continue
        if name != key or value.ndim != 2 or value.shape[1:] != target.shape[1:] or (value.shape[0] != old_cfg.object_vocab_size) or (target.shape[0] != new_cfg.object_vocab_size):
            raise ValueError(f'resume parameter shape differs: {name}: {value.shape} -> {target.shape}')
        expanded = target.detach().cpu().clone()
        expanded[:value.shape[0]].copy_(value)
        state[name] = expanded
    optimizer_state = copy.deepcopy(payload['optimizer'])
    names = payload.get('optimizer_param_names')
    if grew and names is None:
        raise ValueError('checkpoint lacks optimizer parameter names for vocabulary expansion')
    if names is not None:
        lookup = {id(parameter): name for name, parameter in model.named_parameters()}
        current_names = [[lookup[id(parameter)] for parameter in group['params']] for group in optimizer.param_groups]
        if names != current_names:
            raise ValueError('resume optimizer parameter groups changed')
        for group, group_names in zip(optimizer_state['param_groups'], names):
            for pid, name in zip(group['params'], group_names):
                if name != key:
                    continue
                for field, value in optimizer_state['state'].get(pid, {}).items():
                    if not torch.is_tensor(value) or value.ndim == 0:
                        continue
                    expected = current_state[name].shape
                    if value.shape == expected:
                        continue
                    if value.shape != payload['state_dict'][key].shape:
                        raise ValueError(f'resume optimizer tensor shape differs: {field}')
                    expanded = value.new_zeros(expected)
                    expanded[:value.shape[0]].copy_(value)
                    optimizer_state['state'][pid][field] = expanded
    model.load_state_dict(state, strict=True)
    optimizer.load_state_dict(optimizer_state)
    return {'data_changed': changed_data, 'object_vocab_grew': grew, 'old_object_vocab_size': old_cfg.object_vocab_size, 'object_vocab_size': new_cfg.object_vocab_size}

def model_from_checkpoint(payload: Mapping[str, Any], device: str='cpu') -> CRTokenPolicy:
    cfg = config_from_dict(payload['model_config'])
    model = CRTokenPolicy(cfg)
    model.load_state_dict(payload['state_dict'], strict=True)
    return model.to(device)
__all__ = ['CHECKPOINT_FORMAT', 'PARITY_STATUS', 'git_commit', 'load_checkpoint', 'model_from_checkpoint', 'provenance', 'rng_state', 'save_checkpoint', 'set_rng_state', 'write_run_metadata', 'restore_training_state']
