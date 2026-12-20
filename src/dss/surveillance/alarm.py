"""Turning a per-snippet anomaly score into alarms with a controlled false-alarm rate.

Conformal alarm threshold
  Calibration uses NORMAL videos the model never saw. They are cut into non-overlapping windows of
  `window` snippets (60 s by default) and each window keeps its maximum score. The threshold q is the
  conformal quantile of those maxima at level 1 - alpha. For a new normal window exchangeable with the
  calibration windows: P(max score > q) <= alpha, i.e. at most alpha of normal minutes raise an alarm.
  (Windows from the same video are correlated, so the guarantee is approximate; we check it on test.)

Time of day (the user's decision: a configurable, transparent context, not a learned one)
  The store says how many false alarms it can live with in each period: few while open and busy (staff
  are watching, people move a lot), more while closed (any activity matters). Each period gets its own
  alpha, and the same calibration turns alpha into a threshold. Nothing is learned from the hour.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dss.uncertainty.conformal import conformal_quantile


def causal_smooth(p: np.ndarray, k: int) -> np.ndarray:
    """Mean of the last k scores (only the past), to remove one-snippet flicker."""
    if k <= 1:
        return p
    c = np.cumsum(np.concatenate([[0.0], p]))
    i = np.arange(1, len(p) + 1)
    lo = np.maximum(0, i - k)
    return (c[i] - c[lo]) / (i - lo)


def window_maxima(scores: list[np.ndarray], window: int) -> np.ndarray:
    """Max score of every complete, non-overlapping window (a trailing partial window counts if >= half)."""
    out = []
    for s in scores:
        for a in range(0, len(s), window):
            w = s[a:a + window]
            if len(w) >= window // 2:
                out.append(w.max())
    return np.asarray(out)


def threshold(cal_maxima: np.ndarray, alpha: float) -> float:
    return conformal_quantile(cal_maxima, alpha)


@dataclass
class Period:
    name: str
    start: int        # hour, inclusive
    end: int          # hour, exclusive (may wrap past midnight)
    alpha: float      # tolerated fraction of normal minutes with an alarm

    def contains(self, hour: int) -> bool:
        return self.start <= hour < self.end if self.start < self.end else (hour >= self.start or hour < self.end)


class Schedule:
    def __init__(self, periods: list[Period]):
        self.periods = periods
        for h in range(24):
            n = sum(p.contains(h) for p in periods)
            if n != 1:
                raise ValueError(f"hour {h} is covered by {n} periods (must be exactly 1)")

    @classmethod
    def from_json(cls, path: Path) -> "Schedule":
        d = json.loads(Path(path).read_text())
        return cls([Period(**p) for p in d["periods"]])

    def period(self, hour: int) -> Period:
        return next(p for p in self.periods if p.contains(hour % 24))

    def thresholds(self, cal_maxima: np.ndarray) -> dict[str, float]:
        return {p.name: threshold(cal_maxima, p.alpha) for p in self.periods}


def first_alarm(scores: np.ndarray, q: float) -> int | None:
    hits = np.flatnonzero(scores > q)
    return int(hits[0]) if len(hits) else None
