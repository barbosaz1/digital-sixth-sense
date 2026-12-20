import numpy as np
import pytest

from dss.eval.metrics import marginalize, mean_class_topk_recall, topk_hits, topk_recall


def test_topk_hits_basic():
    scores = np.array([[0.1, 0.7, 0.2], [0.5, 0.3, 0.2], [0.2, 0.3, 0.5]])
    labels = np.array([2, 0, 0])
    assert topk_hits(scores, labels, 1).tolist() == [False, True, False]
    assert topk_hits(scores, labels, 2).tolist() == [True, True, False]
    assert topk_recall(scores, labels, 3) == 1.0


def test_mean_class_recall_weights_classes_equally():
    # class 0 appears 3 times (all correct), class 1 once (wrong)
    scores = np.array([[0.9, 0.1]] * 4)
    labels = np.array([0, 0, 0, 1])
    assert topk_recall(scores, labels, 1) == pytest.approx(0.75)
    assert mean_class_topk_recall(scores, labels, 1) == pytest.approx(0.5)


def test_marginalize_sums_actions_into_verbs():
    probs = np.array([[0.2, 0.3, 0.5]])
    action_to_verb = np.array([0, 0, 1])
    assert marginalize(probs, action_to_verb, 2)[0] == pytest.approx([0.5, 0.5])


def test_shape_validation():
    with pytest.raises(ValueError):
        topk_hits(np.zeros((3, 4)), np.zeros(2, dtype=int), 1)
