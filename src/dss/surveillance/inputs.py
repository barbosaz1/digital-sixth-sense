"""Extra inputs for the CCTV model, all computable live from the past only (cycle 13, issue #12).

scene  : the change from the camera's own recent past, x_t - EMA_{t-1}(x). A shop at night looks
         "abnormal" to a model that sees only x_t (scene bias, cycle 10). The difference removes what
         is constant in the camera and keeps what changes.
text   : cosine similarity of the frame with CLIP text prompts ("a CCTV video of a robbery" ...).
         CLIP already knows these words; the similarities are a cheap, language-based hint.
cut    : edited video (films, news, compilations) changes shot without warning. A shot cut is not an
         event, it is a new scene, so the scene memory restarts there: if cos(x_t, x_{t-1}) < cut, the
         memory becomes x_t and the change is 0. A fixed camera almost never cuts (0.4% of UCF snippets
         under 0.85, against 16% in XD-Violence), so this changes nothing on real CCTV.
"""

from __future__ import annotations

import numpy as np

from dss import paths

TEXT_FILE = paths.DATA_ROOT / "cache" / "ucf_text_prompts.npz"


def cosine_prev(x: np.ndarray) -> np.ndarray:
    """cos(x_t, x_{t-1}); 1 for t = 0."""
    xn = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)
    return np.concatenate([[1.0], (xn[1:] * xn[:-1]).sum(-1)])


def ema_delta(x: np.ndarray, tau: float, cut: float = 0.0) -> np.ndarray:
    """x_t - m_{t-1}, with m the exponential moving average of the past (time constant tau snippets).
    cut > 0: restart the memory at shot cuts (cos with the previous snippet under cut)."""
    a = 1.0 / tau
    out = np.zeros_like(x)
    m = x[0].astype(np.float64)
    new_shot = cosine_prev(x) < cut if cut else np.zeros(len(x), bool)
    for t in range(1, len(x)):
        if new_shot[t]:
            m = x[t].astype(np.float64)
            continue
        out[t] = x[t] - m
        m = (1 - a) * m + a * x[t]
    return out.astype(np.float32)


class EMA:
    """The same as ema_delta, one step at a time (for live cameras)."""

    def __init__(self, tau: float, cut: float = 0.0):
        self.a, self.m, self.cut, self.prev = 1.0 / tau, None, cut, None

    def step(self, x: np.ndarray) -> np.ndarray:
        prev, self.prev = self.prev, x
        new_shot = self.cut and prev is not None and float(
            x @ prev / max(np.linalg.norm(x) * np.linalg.norm(prev), 1e-6)) < self.cut
        if self.m is None or new_shot:
            self.m = x.astype(np.float64)
            return np.zeros_like(x)
        d = (x - self.m).astype(np.float32)
        self.m = (1 - self.a) * self.m + self.a * x
        return d


def text_sims(x: np.ndarray, text: np.ndarray, scale: float = 10.0) -> np.ndarray:
    xn = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)
    return (scale * xn @ text.T).astype(np.float32)


def load_text() -> np.ndarray:
    return np.load(TEXT_FILE)["emb"]


def taus(scene_tau) -> list[float]:
    """scene_tau: None/0 (off), one time constant, or several (multi-scale: fast and slow memories)."""
    if not scene_tau:
        return []
    return [float(t) for t in (scene_tau if isinstance(scene_tau, (list, tuple)) else [scene_tau]) if t]


def build(x: np.ndarray, scene_tau, text: np.ndarray | None, cut: float = 0.0) -> np.ndarray:
    parts = [x]
    for tau in taus(scene_tau):
        parts.append(ema_delta(x, tau, cut))
    if text is not None:
        parts.append(text_sims(x, text))
    return np.concatenate(parts, -1) if len(parts) > 1 else x


def in_dim(scene_tau, text: np.ndarray | None) -> int:
    return 512 * (1 + len(taus(scene_tau))) + (len(text) if text is not None else 0)
