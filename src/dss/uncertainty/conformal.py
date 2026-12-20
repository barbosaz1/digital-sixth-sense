"""Conformal prediction sets for classification (split conformal + adaptive conformal inference).

Scores (higher = less conforming):
  LAC : s(x, y) = 1 - p_y(x)                                    (Sadinle et al., 2019)
  APS : s(x, y) = sum of probabilities ranked above y + U * p_y  (Romano et al., 2020), U ~ Uniform(0, 1)
Sets: C(x) = { y : s(x, y) <= qhat }.
"""

from __future__ import annotations

import math

import numpy as np


def conformal_quantile(cal_scores: np.ndarray, alpha: float) -> float:
    """The finite-sample-corrected (1 - alpha) quantile: the ceil((n+1)(1-alpha))-th smallest score."""
    n = len(cal_scores)
    rank = math.ceil((n + 1) * (1 - alpha))
    if rank > n:
        return float("inf")          # too few calibration points for this alpha: the set is everything
    if rank < 1:
        return -float("inf")         # alpha so large (ACI can push it >= 1) that the set is empty
    return float(np.partition(cal_scores, rank - 1)[rank - 1])


# ---------- LAC ----------
def lac_scores(probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    return 1.0 - probs[np.arange(len(labels)), labels]


def lac_sets(probs: np.ndarray, qhat: float) -> np.ndarray:
    return probs >= 1.0 - qhat


# ---------- APS ----------
def _aps_cumulative(probs: np.ndarray, u: np.ndarray) -> np.ndarray:
    """For every (sample, class): mass of strictly higher-ranked classes + u * own probability."""
    order = np.argsort(-probs, axis=1, kind="stable")
    sorted_p = np.take_along_axis(probs, order, axis=1)
    cum_before = np.cumsum(sorted_p, axis=1) - sorted_p
    scores_sorted = cum_before + u[:, None] * sorted_p
    out = np.empty_like(scores_sorted)
    np.put_along_axis(out, order, scores_sorted, axis=1)
    return out


def aps_scores(probs: np.ndarray, labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    u = rng.random(len(labels))
    return _aps_cumulative(probs, u)[np.arange(len(labels)), labels]


def aps_sets(probs: np.ndarray, qhat: float, rng: np.random.Generator) -> np.ndarray:
    return _aps_cumulative(probs, rng.random(len(probs))) <= qhat


# ---------- evaluation ----------
def coverage(sets: np.ndarray, labels: np.ndarray) -> float:
    return float(sets[np.arange(len(labels)), labels].mean())


def mean_size(sets: np.ndarray) -> float:
    return float(sets.sum(axis=1).mean())


# ---------- adaptive conformal inference (online, Gibbs & Candes 2021) ----------
def adaptive_conformal(test_scores: np.ndarray, cal_scores: np.ndarray, alpha: float, gamma: float,
                       update_calibration: bool = False) -> dict[str, np.ndarray]:
    """Run ACI over a stream of test scores in their natural (temporal) order.

    At step t the set is {y : s <= q_t} with q_t the conformal quantile of the calibration scores at
    level alpha_t; err_t = 1[s_t > q_t]; then alpha_{t+1} = alpha_t + gamma * (alpha - err_t).
    With update_calibration=True each observed score joins the calibration pool (the system keeps
    learning from its own validated predictions).
    """
    pool = list(cal_scores) if update_calibration else None
    cal_sorted = np.sort(cal_scores)
    alpha_t, alphas, errs, qs = alpha, [], [], []
    for s in test_scores:
        if alpha_t <= 0:
            q = float("inf")
        elif alpha_t >= 1:
            q = -float("inf")
        elif update_calibration:
            q = conformal_quantile(np.asarray(pool), alpha_t)
        else:
            n = len(cal_sorted)
            rank = math.ceil((n + 1) * (1 - alpha_t))
            q = float("inf") if rank > n else float(cal_sorted[max(rank, 1) - 1])
        err = float(s > q)
        alphas.append(alpha_t), errs.append(err), qs.append(q)
        alpha_t = alpha_t + gamma * (alpha - err)
        if update_calibration:
            pool.append(s)
    return {"alpha_t": np.array(alphas), "err": np.array(errs), "q": np.array(qs)}
