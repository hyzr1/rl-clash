from __future__ import annotations
import contextlib
import math
from typing import Optional, Tuple
import torch
from torch import nn
from .embedding import FourierFeatures
from .token_schema import ABILITY_SLOTS, CARD_VOCAB_SIZE, FOURIER_DIM, GRID_X, GRID_Y, HAND_SLOTS, N_CELLS, PAD_CARD, PRIVILEGED_CARD_COLUMNS, PRIVILEGED_RAW_DIM, PRIVILEGED_SCALAR_COLUMNS
N_RESULT_CLASSES = 3

def fp32_region(t: torch.Tensor) -> contextlib.AbstractContextManager:
    if t.device.type in ('cuda', 'cpu'):
        return torch.autocast(device_type=t.device.type, enabled=False)
    return contextlib.nullcontext()

class GateHead(nn.Linear):

    def __init__(self, d_model: int) -> None:
        super().__init__(d_model, 3)

class AbilityHead(nn.Module):

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.prior = nn.Linear(d_model, ABILITY_SLOTS)
        self.scale = 1.0 / math.sqrt(d_model)

    def forward(self, z: torch.Tensor, entity_tokens: torch.Tensor) -> torch.Tensor:
        if entity_tokens.shape[-2:] != (ABILITY_SLOTS, z.shape[-1]):
            raise ValueError(f'entity token shape {tuple(entity_tokens.shape)} incompatible with {ABILITY_SLOTS} slots and width {z.shape[-1]}')
        q = self.w_q(z).unsqueeze(-2)
        k = self.w_k(entity_tokens.to(q.dtype))
        return (q * k).sum(-1) * self.scale + self.prior(z)

class SlotHead(nn.Module):

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.prior = nn.Linear(d_model, HAND_SLOTS)
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.scale = 1.0 / math.sqrt(d_model)

    def forward(self, z: torch.Tensor, hand_tokens: torch.Tensor) -> torch.Tensor:
        q = self.w_q(z).unsqueeze(-2)
        k = self.w_k(hand_tokens.to(q.dtype))
        return (q * k).sum(-1) * self.scale + self.prior(z)

class ValueHead(nn.Module):

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.linear = nn.Linear(d_model, 1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.linear(z).squeeze(-1)

class CellHead(nn.Module):

    def __init__(self, d_model: int, card_embedding: nn.Embedding) -> None:
        super().__init__()
        self.d_model = d_model
        object.__setattr__(self, 'card_embedding', card_embedding)
        self.fourier = FourierFeatures()
        self.w_q = nn.Linear(2 * d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.cell_embedding = nn.Embedding(N_CELLS, d_model)
        nn.init.normal_(self.cell_embedding.weight, std=0.02)
        self.cell_xy_proj = nn.Linear(2 * FOURIER_DIM, d_model)
        self.bias = nn.Parameter(torch.zeros(N_CELLS))
        gy, gx = torch.meshgrid(torch.arange(GRID_Y), torch.arange(GRID_X), indexing='ij')
        xy = torch.stack([(gx.reshape(-1).float() + 0.5) / GRID_X, (gy.reshape(-1).float() + 0.5) / GRID_Y], dim=-1)
        self.register_buffer('cell_xy', xy, persistent=False)

    def cell_keys(self) -> torch.Tensor:
        fx = self.fourier(self.cell_xy[:, 0])
        fy = self.fourier(self.cell_xy[:, 1])
        emb = self.cell_embedding.weight.float() + self.cell_xy_proj(torch.cat([fx, fy], dim=-1))
        return self.w_k(emb)

    def forward(self, z: torch.Tensor, card_ids: torch.Tensor) -> torch.Tensor:
        with fp32_region(z):
            card = self.card_embedding(card_ids).float()
            q = self.w_q(torch.cat([z.float(), card], dim=-1))
            keys = self.cell_keys()
            logits = q @ keys.t() / math.sqrt(self.d_model) + self.bias
        return logits

class PrivilegedValueHead(nn.Module):

    def __init__(self, d_model: int, priv_embed_dim: int=16) -> None:
        super().__init__()
        self.priv_embedding = nn.Embedding(CARD_VOCAB_SIZE, priv_embed_dim, padding_idx=PAD_CARD)
        self.priv_dim = len(PRIVILEGED_SCALAR_COLUMNS) + priv_embed_dim * len(PRIVILEGED_CARD_COLUMNS)
        self.linear = nn.Linear(d_model + self.priv_dim, 1)
        self.register_buffer('_scalar_cols', torch.tensor(PRIVILEGED_SCALAR_COLUMNS), persistent=False)
        self.register_buffer('_card_cols', torch.tensor(PRIVILEGED_CARD_COLUMNS), persistent=False)

    def encode(self, privileged: torch.Tensor) -> torch.Tensor:
        if privileged.shape[-1] != PRIVILEGED_RAW_DIM:
            raise ValueError(f'privileged last dim {privileged.shape[-1]} != {PRIVILEGED_RAW_DIM}')
        if not torch.isfinite(privileged).all():
            raise ValueError('privileged input contains NaN/Inf (use card id 0 for unknown)')
        scalars = privileged.index_select(-1, self._scalar_cols).float()
        ids = privileged.index_select(-1, self._card_cols).round().long().clamp(0, CARD_VOCAB_SIZE - 1)
        cards = self.priv_embedding(ids).flatten(-2)
        return torch.cat([scalars, cards], dim=-1)

    def forward(self, z: torch.Tensor, privileged: torch.Tensor) -> torch.Tensor:
        feats = self.encode(privileged).to(z.dtype)
        return self.linear(torch.cat([z, feats], dim=-1)).squeeze(-1)

class AuxHeads(nn.Module):

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.opp_card = nn.Linear(d_model, CARD_VOCAB_SIZE)
        self.result = nn.Linear(d_model, N_RESULT_CLASSES)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return (self.opp_card(z), self.result(z))

def masked_cell_logits(logits: torch.Tensor, cell_mask: Optional[torch.Tensor], fill: float=-1000000000.0) -> torch.Tensor:
    if cell_mask is None:
        return logits
    if cell_mask.shape[-1] != N_CELLS:
        raise ValueError(f'cell_mask last dim {cell_mask.shape[-1]} != {N_CELLS}')
    return logits.float().masked_fill(~cell_mask.bool(), fill)

def masked_ability_logits(logits: torch.Tensor, ability_mask: Optional[torch.Tensor], fill: float=-1000000000.0) -> torch.Tensor:
    if ability_mask is None:
        return logits
    if ability_mask.shape[-1] != ABILITY_SLOTS:
        raise ValueError(f'ability_mask last dim {ability_mask.shape[-1]} != {ABILITY_SLOTS}')
    return logits.float().masked_fill(~ability_mask.bool(), fill)
__all__ = ['AbilityHead', 'AuxHeads', 'CellHead', 'GateHead', 'N_RESULT_CLASSES', 'PrivilegedValueHead', 'SlotHead', 'ValueHead', 'fp32_region', 'masked_ability_logits', 'masked_cell_logits']
