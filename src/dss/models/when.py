"""Joint "what + when" model on a 14-step window (lesson 06).

Same fusion + causal transformer encoder as the anticipation model; the output of the LAST step
(the observation time t) feeds two heads:
  time  : logits over 33 bins (32 x 0.25 s in [0, 8) + 1 censored bin ">= 8 s")
  action: logits over the next action (3806)
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from dss.models.anticipation import AnticipationTransformer

BIN_S = 0.25
HORIZON = 8.0
N_BINS = int(HORIZON / BIN_S) + 1          # 33, last one = censored


def delta_to_bin(delta: np.ndarray, censored: np.ndarray) -> np.ndarray:
    b = np.minimum(np.floor(delta / BIN_S).astype(np.int64), N_BINS - 2)
    return np.where(censored, N_BINS - 1, b)


def bin_quantiles(probs: torch.Tensor, qs: list[float]) -> torch.Tensor:
    """(n, N_BINS) bin probabilities -> (n, len(qs)) quantiles in seconds.

    Within a bin the mass is spread uniformly (linear interpolation of the CDF). The censored bin
    maps to HORIZON (the interval's upper end is then ">= 8 s").
    """
    cdf = probs.cumsum(-1)
    out = []
    for q in qs:
        b = (cdf < q).sum(-1).clamp(max=N_BINS - 1)                    # first bin with CDF >= q
        prev = torch.where(b > 0, cdf.gather(-1, (b - 1).clamp(min=0)[:, None])[:, 0], torch.zeros_like(q * cdf[:, 0]))
        mass = probs.gather(-1, b[:, None])[:, 0].clamp(min=1e-9)
        frac = ((q - prev) / mass).clamp(0, 1)
        sec = (b.float() + frac) * BIN_S
        out.append(torch.where(b == N_BINS - 1, torch.full_like(sec, HORIZON), sec.clamp(max=HORIZON)))
    return torch.stack(out, -1)


class WhenWhatModel(nn.Module):
    def __init__(self, modality_dims: dict[str, int], n_actions: int, d_model: int = 256, n_layers: int = 2,
                 dropout: float = 0.3, input_dropout: float = 0.5):
        super().__init__()
        # reuse the anticipation backbone (projections + causal encoder); its own heads stay unused
        self.backbone = AnticipationTransformer(modality_dims, n_actions, 1, 1, n_steps=14, d_model=d_model,
                                                n_layers=n_layers, dropout=dropout, input_dropout=input_dropout)
        self.head_time = nn.Linear(d_model, N_BINS)
        self.head_action = nn.Linear(d_model, n_actions)

    def forward(self, feats: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        h = self.backbone.encode(feats)[:, -1]          # (B, d): representation at the observation time
        return {"time": self.head_time(h), "action": self.head_action(h)}
