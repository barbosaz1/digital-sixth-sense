"""Evaluation metrics for action anticipation.

Official EPIC-KITCHENS-100 anticipation metric: class-mean top-5 recall (MCR@5), reported
separately for verb, noun and action.
"""

from __future__ import annotations

import numpy as np


def topk_hits(scores: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    """Boolean (N,) array: is the true label among the k highest scores?

    scores: (N, C) any real scores (probabilities or logits); labels: (N,) ints in [0, C).
    Uses argpartition (O(C) per row) instead of a full sort.
    """
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    if scores.ndim != 2 or labels.shape != (scores.shape[0],):
        raise ValueError(f"bad shapes: scores {scores.shape}, labels {labels.shape}")
    k = min(k, scores.shape[1])
    top = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    return (top == labels[:, None]).any(axis=1)


def topk_recall(scores: np.ndarray, labels: np.ndarray, k: int = 5) -> float:
    """Fraction of samples whose label is in the top-k (a.k.a. top-k accuracy)."""
    return float(topk_hits(scores, labels, k).mean())


def mean_class_topk_recall(scores: np.ndarray, labels: np.ndarray, k: int = 5) -> float:
    """Average over classes present in ``labels`` of the per-class top-k recall."""
    hits = topk_hits(scores, labels, k)
    classes, inverse = np.unique(labels, return_inverse=True)
    per_class_hits = np.bincount(inverse, weights=hits, minlength=len(classes))
    per_class_count = np.bincount(inverse, minlength=len(classes))
    return float(np.mean(per_class_hits / per_class_count))


def marginalize(action_scores: np.ndarray, action_to_group: np.ndarray, n_groups: int) -> np.ndarray:
    """Sum action probabilities into verb (or noun) probabilities: P(v) = sum_{a: verb(a)=v} P(a).

    action_scores: (N, A); action_to_group: (A,) ints; returns (N, n_groups).
    """
    one_hot = np.zeros((action_scores.shape[1], n_groups), dtype=action_scores.dtype)
    one_hot[np.arange(action_scores.shape[1]), action_to_group] = 1.0
    return action_scores @ one_hot


def anticipation_report(action_probs: np.ndarray, actions: np.ndarray, verbs: np.ndarray, nouns: np.ndarray,
                        action_verb: np.ndarray, action_noun: np.ndarray, n_verbs: int, n_nouns: int,
                        k: int = 5) -> dict[str, float]:
    """MCR@k and top-k recall for verb / noun / action, in percent (the convention of the papers)."""
    verb_probs = marginalize(action_probs, action_verb, n_verbs)
    noun_probs = marginalize(action_probs, action_noun, n_nouns)
    report = {}
    for name, probs, y in (("verb", verb_probs, verbs), ("noun", noun_probs, nouns), ("action", action_probs, actions)):
        report[f"{name}_mcr@{k}"] = 100 * mean_class_topk_recall(probs, y, k)
        report[f"{name}_top{k}"] = 100 * topk_recall(probs, y, k)
    return report


def roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    """Area under the ROC curve = P(score of a random positive > score of a random negative), ties
    counting 1/2 (Mann-Whitney U with average ranks). Same value as sklearn's roc_auc_score."""
    from scipy.stats import rankdata

    y = np.asarray(y).astype(bool)
    r = rankdata(np.asarray(s, dtype=np.float64))
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        raise ValueError("AUC needs both classes")
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    """AP = sum over distinct thresholds of (recall step) * precision, as sklearn's average_precision_score."""
    y = np.asarray(y).astype(np.float64)
    s = np.asarray(s, dtype=np.float64)
    o = np.argsort(-s, kind="mergesort")
    y, s = y[o], s[o]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]      # last index of each group of tied scores
    tp = np.cumsum(y)[last]
    prec = tp / (last + 1)
    rec = tp / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))
