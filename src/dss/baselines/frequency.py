"""Vision-free baselines: how much of the future is predictable from the "grammar" of cooking alone?

PriorBaseline : P(a) = N(a) / N                       — always the same answer
MarkovBaseline: P(a_next | a_prev), first-order chain  — depends only on the previous action

Two smoothing schemes for the Markov chain (alpha > 0):
  laplace : (C(i->j) + alpha)        / (C(i) + alpha * |A|)   pulls unseen transitions toward uniform
  prior   : (C(i->j) + alpha * P(j)) / (C(i) + alpha)         pulls them toward the action prior
            (a.k.a. Dirichlet / "additive prior" smoothing; alpha = pseudo-count of the prior)
Back-off: when there is no previous action (prev = -1) or it was never seen with a successor, use P(a).
"""

from __future__ import annotations

import numpy as np


class PriorBaseline:
    def __init__(self, n_actions: int, alpha: float = 0.0):
        self.n_actions = n_actions
        self.alpha = alpha
        self.prior_: np.ndarray | None = None

    def fit(self, actions: np.ndarray) -> "PriorBaseline":
        counts = np.bincount(actions, minlength=self.n_actions).astype(np.float64)
        self.prior_ = (counts + self.alpha) / (counts.sum() + self.alpha * self.n_actions)
        return self

    def predict_proba(self, n: int) -> np.ndarray:
        return np.broadcast_to(self.prior_.astype(np.float32), (n, self.n_actions))


class MarkovBaseline:
    def __init__(self, n_actions: int, alpha: float = 1.0, smoothing: str = "prior"):
        if alpha <= 0:
            raise ValueError("alpha must be > 0")
        if smoothing not in ("laplace", "prior"):
            raise ValueError("smoothing must be 'laplace' or 'prior'")
        self.n_actions, self.alpha, self.smoothing = n_actions, alpha, smoothing
        self.counts_: np.ndarray | None = None   # (A, A) transition counts C(i -> j)
        self.prior_: np.ndarray | None = None    # (A,)

    def fit(self, prev_actions: np.ndarray, next_actions: np.ndarray) -> "MarkovBaseline":
        A = self.n_actions
        self.prior_ = PriorBaseline(A, alpha=1.0).fit(next_actions).prior_
        has_prev = prev_actions >= 0
        flat = prev_actions[has_prev] * A + next_actions[has_prev]
        self.counts_ = np.bincount(flat, minlength=A * A).reshape(A, A).astype(np.float32)
        return self

    def transition_row(self, prev: int) -> np.ndarray:
        """P(. | prev) as an (A,) vector — used in the lesson's worked example and in the tests."""
        return self.predict_proba(np.array([prev]))[0]

    def predict_proba(self, prev_actions: np.ndarray) -> np.ndarray:
        prev_actions = np.asarray(prev_actions)
        out = np.empty((len(prev_actions), self.n_actions), dtype=np.float32)
        prior = self.prior_.astype(np.float32)
        row_totals = self.counts_.sum(axis=1)
        for start in range(0, len(prev_actions), 4096):   # chunks keep memory at ~4096 x A floats
            prev = prev_actions[start:start + 4096]
            known = (prev >= 0) & (row_totals[np.maximum(prev, 0)] > 0)
            block = np.broadcast_to(prior, (len(prev), self.n_actions)).copy()
            if known.any():
                c = self.counts_[prev[known]]
                total = row_totals[prev[known]][:, None]
                if self.smoothing == "laplace":
                    block[known] = (c + self.alpha) / (total + self.alpha * self.n_actions)
                else:
                    block[known] = (c + self.alpha * prior) / (total + self.alpha)
            out[start:start + len(prev)] = block
        return out
