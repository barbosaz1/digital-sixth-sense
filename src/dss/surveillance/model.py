"""Causal anomaly model for streaming CCTV, trained with weak (video-level) labels.

Causal = the score at snippet t only uses snippets <= t, so the same network runs live on a camera.
Architecture: linear projection, then a stack of left-padded dilated 1-D convolutions (a TCN). With
kernel 3 and dilations 1, 2, 4, 8, 16 each output sees the last 63 snippets (~34 s).

Heads, per snippet:
  anomaly logit  -> "something abnormal is happening now"
  class logits   -> which of the 13 anomaly classes (only trained on anomalous videos)

Multiple-instance learning (MIL, Sultani et al. 2018): we do not know WHICH snippets are abnormal,
only that an anomalous video has at least one. The video score is the mean of its top-k snippet
logits (k = len/16), trained with BCE against the video label. Normal videos push their top-k down,
which is what limits false alarms.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class CausalBlock(nn.Module):
    def __init__(self, d: int, kernel: int, dilation: int, dropout: float, causal: bool = True):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.causal = causal
        self.norm = nn.LayerNorm(d)
        self.conv = nn.Conv1d(d, d, kernel, dilation=dilation)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:            # x (B, T, D)
        h = self.norm(x).transpose(1, 2)
        pad = (self.pad, 0) if self.causal else (self.pad // 2, self.pad - self.pad // 2)
        h = self.conv(F.pad(h, pad)).transpose(1, 2)               # causal: pad only on the left (the past)
        return x + self.drop(F.gelu(h))


class CausalAnomalyNet(nn.Module):
    def __init__(self, in_dim: int = 512, d: int = 256, n_classes: int = 13, kernel: int = 3,
                 dilations: tuple[int, ...] = (1, 2, 4, 8, 16), dropout: float = 0.3, input_dropout: float = 0.2,
                 causal: bool = True, n_ahead: int = 0, monotone: bool = False,
                 zs_text: torch.Tensor | None = None, zs_normal: torch.Tensor | None = None):
        super().__init__()
        self.inp = nn.Sequential(nn.Dropout(input_dropout), nn.Linear(in_dim, d))
        self.blocks = nn.ModuleList(CausalBlock(d, kernel, dl, dropout, causal) for dl in dilations)
        self.norm = nn.LayerNorm(d)
        self.anomaly = nn.Linear(d, 1)
        self.cls = nn.Linear(d, n_classes)
        # anticipation (cycle 13): one logit per horizon, "an anomaly is under way within the next H s"
        self.ahead = nn.Linear(d, n_ahead) if n_ahead else None
        # monotone (cycle 13): horizons as a discrete hazard, P(<=H_j) = 1 - prod_{i<=j} (1 - h_i), so the
        # chance of "within 5 s" can never exceed "within 10 s". The head then returns probabilities' logits.
        self.monotone = monotone
        self.receptive_field = 1 + (kernel - 1) * sum(dilations)
        # zero-shot anchor (cycle 14): CLIP with no training beats our trained models on never-seen video
        # in AP, so the anomaly logit starts AT the zero-shot logit, log p(crime prompts) - log p(normal
        # prompts) of the raw frame, and the network learns only a correction (zero-initialised head).
        self.zs = zs_text is not None
        if self.zs:
            self.register_buffer("zs_text", zs_text.float())
            self.register_buffer("zs_normal", zs_normal.bool())
            self.zs_w = nn.Parameter(torch.ones(()))
            nn.init.zeros_(self.anomaly.weight)
            nn.init.zeros_(self.anomaly.bias)

    def zs_logit(self, x: torch.Tensor) -> torch.Tensor:
        lp = torch.log_softmax(100.0 * F.normalize(x[..., :512], dim=-1) @ self.zs_text.T, -1)
        return torch.logsumexp(lp[..., ~self.zs_normal], -1) - torch.logsumexp(lp[..., self.zs_normal], -1)

    def forward(self, x: torch.Tensor, with_ahead: bool = False):
        h = self.inp(x)
        for b in self.blocks:
            h = b(h)
        h = self.norm(h)
        a = self.anomaly(h).squeeze(-1)
        if self.zs:
            a = a + self.zs_w * self.zs_logit(x)
        out = (a, self.cls(h))                                     # (B, T), (B, T, C)
        if with_ahead:
            z = self.ahead(h) if self.ahead is not None else None
            if z is not None and self.monotone:
                log_surv = torch.cumsum(F.logsigmoid(-z), -1)                    # log prod (1 - h_i)
                p = (-torch.expm1(log_surv)).clamp(1e-6, 1 - 1e-6)
                z = torch.log(p) - torch.log1p(-p)                               # back to logits
            return (*out, z)
        return out


def topk_k(lengths: torch.Tensor) -> torch.Tensor:
    return torch.clamp(lengths // 16, min=1)


def mil_losses(a_logits: torch.Tensor, c_logits: torch.Tensor, lengths: torch.Tensor, is_anom: torch.Tensor,
               cls: torch.Tensor, lam_smooth: float = 1e-3, lam_sparse: float = 1e-3) -> dict[str, torch.Tensor]:
    """a_logits (B,T), c_logits (B,T,C), lengths (B,), is_anom (B,) float, cls (B,) long (-1 for normal)."""
    B, T = a_logits.shape
    mask = torch.arange(T, device=a_logits.device)[None, :] < lengths[:, None]
    masked = a_logits.masked_fill(~mask, -1e4)
    k = topk_k(lengths)
    kmax = int(k.max())
    top_val, top_idx = masked.topk(kmax, dim=1)                                  # (B, kmax)
    sel = torch.arange(kmax, device=a_logits.device)[None, :] < k[:, None]
    video_logit = (top_val * sel).sum(1) / k
    loss_mil = F.binary_cross_entropy_with_logits(video_logit, is_anom)

    out = {"mil": loss_mil}
    anom = is_anom > 0.5
    if anom.any():
        c_top = c_logits.gather(1, top_idx[..., None].expand(-1, -1, c_logits.shape[-1]))   # (B, kmax, C)
        c_video = (c_top * sel[..., None]).sum(1) / k[:, None]
        out["cls"] = F.cross_entropy(c_video[anom], cls[anom])
        p = torch.sigmoid(a_logits)
        diff = (p[:, 1:] - p[:, :-1]) ** 2 * (mask[:, 1:] & mask[:, :-1])
        out["smooth"] = lam_smooth * (diff.sum(1) / lengths.clamp(min=2)).mean()
        out["sparse"] = lam_sparse * ((p * mask).sum(1) / lengths)[anom].mean()
    out["total"] = sum(out.values())
    return out
