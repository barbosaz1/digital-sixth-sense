import numpy as np
import pytest

from dss.baselines.frequency import MarkovBaseline, PriorBaseline

# Lesson 01 worked example: actions 0=open fridge, 1=take milk, 2=take butter, 3=close fridge.
# After "open fridge": 6x take milk, 3x take butter, 1x close fridge.
PREV = np.array([0] * 10)
NEXT = np.array([1] * 6 + [2] * 3 + [3] * 1)


def test_markov_laplace_matches_lesson_example():
    m = MarkovBaseline(n_actions=4, alpha=1.0, smoothing="laplace").fit(PREV, NEXT)
    row = m.transition_row(0)
    assert row[1] == pytest.approx(7 / 14)   # (6+1)/(10+4) = 0.50
    assert row[3] == pytest.approx(2 / 14)   # (1+1)/14 ~ 0.14
    assert row[0] == pytest.approx(1 / 14)   # never seen -> (0+1)/14, not zero
    assert row.sum() == pytest.approx(1.0)


def test_markov_prior_smoothing_rows_sum_to_one():
    m = MarkovBaseline(n_actions=4, alpha=2.0, smoothing="prior").fit(PREV, NEXT)
    probs = m.predict_proba(np.array([0, 1, -1]))
    assert probs.sum(axis=1) == pytest.approx([1, 1, 1], abs=1e-6)


def test_markov_backs_off_to_prior_for_unknown_or_missing_context():
    m = MarkovBaseline(n_actions=4, alpha=1.0, smoothing="laplace").fit(PREV, NEXT)
    probs = m.predict_proba(np.array([-1, 3]))   # no context / context never seen with a successor
    assert probs[0] == pytest.approx(m.prior_)
    assert probs[1] == pytest.approx(m.prior_)


def test_prior_ranks_by_frequency():
    p = PriorBaseline(4).fit(NEXT)
    assert np.argmax(p.predict_proba(1)[0]) == 1
    assert p.prior_.sum() == pytest.approx(1.0)
