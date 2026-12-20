import numpy as np
import pytest

from dss.uncertainty.conformal import (adaptive_conformal, aps_scores, aps_sets, conformal_quantile, coverage,
                                       lac_scores, lac_sets, mean_size)


def test_quantile_matches_lesson_example():
    scores = np.arange(1, 10, dtype=float)        # n = 9
    assert conformal_quantile(scores, 0.2) == 8.0  # ceil(10 * 0.8) = 8 -> 8th smallest
    assert conformal_quantile(scores, 0.05) == float("inf")   # ceil(10 * 0.95) = 10 > 9


def _synthetic(n, C, rng):
    logits = rng.normal(size=(n, C)) * 2
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    y = np.array([rng.choice(C, p=row) for row in p])   # labels drawn from the model: well specified
    return p, y


@pytest.mark.parametrize("method", ["lac", "aps"])
def test_marginal_coverage_holds_on_exchangeable_data(method):
    rng = np.random.default_rng(0)
    covs = []
    for _ in range(30):
        p, y = _synthetic(1000, 20, rng)
        cal, test = slice(0, 500), slice(500, 1000)
        if method == "lac":
            q = conformal_quantile(lac_scores(p[cal], y[cal]), 0.1)
            sets = lac_sets(p[test], q)
        else:
            q = conformal_quantile(aps_scores(p[cal], y[cal], rng), 0.1)
            sets = aps_sets(p[test], q, rng)
        covs.append(coverage(sets, y[test]))
    assert np.mean(covs) >= 0.89            # guarantee: >= 0.9 in expectation (small MC slack)
    assert np.mean(covs) <= 0.93            # and not trivially large


def test_lac_sets_contain_high_probability_classes():
    p = np.array([[0.7, 0.2, 0.1]])
    assert lac_sets(p, 0.85).tolist() == [[True, True, False]]   # keep classes with p >= 0.15
    assert mean_size(lac_sets(p, 0.85)) == 2


def test_aci_long_run_error_rate_tracks_alpha_under_shift():
    rng = np.random.default_rng(1)
    cal = rng.normal(0, 1, 2000)
    test = np.concatenate([rng.normal(0, 1, 3000), rng.normal(1.5, 1, 3000)])   # abrupt shift
    static_err = np.mean(test > conformal_quantile(cal, 0.1))
    res = adaptive_conformal(test, cal, alpha=0.1, gamma=0.01)
    assert static_err > 0.25                       # static calibration breaks after the shift
    assert abs(res["err"].mean() - 0.1) < 0.02     # ACI keeps the long-run error near alpha


def test_quantile_extreme_alphas():
    scores = np.arange(1, 10, dtype=float)                  # n = 9
    assert conformal_quantile(scores, 0.05) == float("inf")  # rank 10 > n: everything
    assert conformal_quantile(scores, 1.0) == -float("inf")  # rank 0: empty set (used to return the max)
    assert conformal_quantile(scores, 1.5) == -float("inf")
    assert conformal_quantile(scores, 0.2) == 8.0             # the lesson example still holds
