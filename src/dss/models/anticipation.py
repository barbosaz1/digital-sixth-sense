"""Causal temporal transformer for multi-horizon action anticipation.

Input : dict of modality -> (B, T, D_m) features (T = 14 steps, 0.25 s apart, oldest first)
Output: dict with 'action' (B, T, A), 'verb' (B, T, V), 'noun' (B, T, N) logits, where the
        output at step j only depends on steps 0..j (causal mask) and therefore is an
        anticipation at tau_a = (T - j) * 0.25 s.
"""

from __future__ import annotations

import torch
from torch import nn


class ModalityProjection(nn.Module):
    def __init__(self, in_dim: int, d_model: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, d_model), nn.LayerNorm(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # (B, T, in_dim) -> (B, T, d_model)
        return self.net(x)


class AnticipationTransformer(nn.Module):
    def __init__(self, modality_dims: dict[str, int], n_actions: int, n_verbs: int, n_nouns: int,
                 n_steps: int = 14, d_model: int = 256, n_layers: int = 2, n_heads: int = 4,
                 dropout: float = 0.3, input_dropout: float = 0.5, modality_dropout: float = 0.2):
        super().__init__()
        self.modalities = sorted(modality_dims)
        self.proj = nn.ModuleDict({m: ModalityProjection(d, d_model, input_dropout) for m, d in modality_dims.items()})
        self.pos = nn.Parameter(torch.zeros(1, n_steps, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=4 * d_model, dropout=dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head_action = nn.Linear(d_model, n_actions)
        self.head_verb = nn.Linear(d_model, n_verbs)
        self.head_noun = nn.Linear(d_model, n_nouns)
        # "recognise the present": which action started most recently (cycle 4, recognise-then-transition)
        self.head_context = nn.Linear(d_model, n_actions)
        self.modality_dropout = modality_dropout
        self.register_buffer("causal_mask", torch.triu(torch.full((n_steps, n_steps), float("-inf")), diagonal=1))

    def fuse(self, feats: dict[str, torch.Tensor]) -> torch.Tensor:
        parts = [self.proj[m](feats[m].float()) for m in self.modalities]
        h = torch.stack(parts, 0)                                   # (M, B, T, d)
        if self.training and self.modality_dropout > 0 and len(parts) > 1:
            M, B = h.shape[:2]
            keep = torch.rand(M, B, device=h.device) > self.modality_dropout   # (M, B)
            keep[0, ~keep.any(0)] = True                            # never drop every modality of a sample
            scale = M / keep.sum(0).float()                         # (B,) keep the sum's expected scale
            return (h * keep[:, :, None, None]).sum(0) * scale[:, None, None]
        return h.sum(0)

    def encode(self, feats: dict[str, torch.Tensor]) -> torch.Tensor:
        h = self.fuse(feats)                                        # (B, T, d)
        T = h.shape[1]
        h = self.encoder(h + self.pos[:, :T], mask=self.causal_mask[:T, :T], is_causal=True)
        return self.norm(h)

    def forward(self, feats: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        h = self.encode(feats)
        return {"action": self.head_action(h), "verb": self.head_verb(h), "noun": self.head_noun(h),
                "context": self.head_context(h), "hidden": h}
