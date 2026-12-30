from __future__ import annotations
import math
from typing import Dict, Iterable, Optional
import torch
from torch import nn
from .token_schema import CARD_VOCAB_SIZE, FOURIER_DIM, FOURIER_FREQS, GROUP_ORDER, GROUP_SPECS, OBJECT_VOCAB_SIZE, PAD_CARD, PAD_OBJECT, GroupSpec

class FourierFeatures(nn.Module):

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer('freqs', torch.tensor(FOURIER_FREQS, dtype=torch.float32) * 2 * math.pi, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        angles = x.unsqueeze(-1).float() * self.freqs
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

class GroupEmbedding(nn.Module):

    def __init__(self, spec: GroupSpec, d_model: int, card_embedding: nn.Embedding, object_embedding: nn.Embedding, fourier: FourierFeatures) -> None:
        super().__init__()
        self.spec = spec
        self.d_model = d_model
        object.__setattr__(self, 'card_embedding', card_embedding)
        object.__setattr__(self, 'object_embedding', object_embedding)
        object.__setattr__(self, 'fourier', fourier)
        self.scalar_proj = nn.ModuleList((nn.Linear(1, d_model) for _ in spec.scalar_indices))
        self.coord_proj = nn.ModuleList((nn.Linear(FOURIER_DIM, d_model) for _ in spec.coord_indices))
        self.missing = nn.Parameter(torch.randn(d_model) * 0.02)
        self.group_embedding = nn.Parameter(torch.randn(d_model) * 0.02)
        self.pos_embedding = nn.Parameter(torch.randn(spec.n_tokens, d_model) * 0.02)
        self.register_buffer('_scalar_idx', torch.tensor(spec.scalar_indices, dtype=torch.long), persistent=False)

    def forward(self, feats: torch.Tensor, cards: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        out = feats.new_zeros(feats.shape[:-1] + (self.d_model,))
        if len(self.scalar_proj):
            weight = torch.cat([lin.weight.t() for lin in self.scalar_proj], dim=0)
            bias = torch.stack([lin.bias for lin in self.scalar_proj], dim=0).sum(dim=0)
            out = out + feats.index_select(-1, self._scalar_idx) @ weight + bias
        for lin, col in zip(self.coord_proj, self.spec.coord_indices):
            out = out + lin(self.fourier(feats[..., col]))
        if self.spec.card_index is not None:
            embedding = self.object_embedding if self.spec.name in ('TOWER', 'ENTITY', 'PROJECTILE') else self.card_embedding
            out = out + embedding(cards)
        out = torch.where(valid.unsqueeze(-1), out, self.missing.to(out.dtype))
        return out + self.group_embedding + self.pos_embedding

class TokenEmbedding(nn.Module):

    def __init__(self, d_model: int, object_vocab_size: int=OBJECT_VOCAB_SIZE) -> None:
        super().__init__()
        self.d_model = d_model
        self.card_embedding = nn.Embedding(CARD_VOCAB_SIZE, d_model, padding_idx=PAD_CARD)
        nn.init.normal_(self.card_embedding.weight, std=0.02)
        with torch.no_grad():
            self.card_embedding.weight[PAD_CARD].zero_()
        self.object_embedding = nn.Embedding(object_vocab_size, d_model, padding_idx=PAD_OBJECT)
        nn.init.normal_(self.object_embedding.weight, std=0.02)
        with torch.no_grad():
            self.object_embedding.weight[PAD_OBJECT].zero_()
        self.fourier = FourierFeatures()
        self.groups = nn.ModuleDict({name: GroupEmbedding(GROUP_SPECS[name], d_model, self.card_embedding, self.object_embedding, self.fourier) for name in GROUP_ORDER})

    def forward(self, step_feats: Dict[str, torch.Tensor], step_cards: Dict[str, torch.Tensor], step_valid: Dict[str, torch.Tensor], groups: Optional[Iterable[str]]=None) -> Dict[str, torch.Tensor]:
        names = list(groups) if groups is not None else list(GROUP_ORDER)
        return {name: self.groups[name](step_feats[name], step_cards[name], step_valid[name]) for name in names}
__all__ = ['FourierFeatures', 'GroupEmbedding', 'TokenEmbedding']
