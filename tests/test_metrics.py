import numpy as np
import pytest

from vinafood.metrics import contingency, evaluate, mcnemar_p, topk_accuracy, yule_q


def test_contingency_counts_every_outcome_once():
    a = np.array([1, 1, 1, 0, 0], bool)
    b = np.array([1, 1, 0, 1, 0], bool)
    assert contingency(a, b) == (2, 1, 1, 1)


def test_yule_q_is_one_for_identical_errors_and_minus_one_for_opposite_errors():
    a = np.array([1, 1, 0, 0], bool)
    assert yule_q(a, a) == 1
    assert yule_q(a, ~a) == -1


def test_mcnemar_separates_a_tie_from_a_clear_win():
    a = np.array([1, 0] * 5, bool)
    assert mcnemar_p(a, a) == 1
    assert mcnemar_p(a, ~a) == 1
    assert mcnemar_p(np.ones(10, bool), np.zeros(10, bool)) == pytest.approx(2 * 0.5**10)


def test_evaluate():
    probs = np.array([[0.7, 0.2, 0.1], [0.5, 0.4, 0.1], [0.2, 0.3, 0.5]])
    y = np.array([0, 1, 2])
    scores = evaluate(probs, y, noodle_ids=[1, 2])
    assert scores["top1"] == pytest.approx(2 / 3)
    assert scores["noodle_top1"] == pytest.approx(1 / 2)
    assert topk_accuracy(probs, y, 2) == 1
