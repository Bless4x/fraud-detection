"""Metric and cost functions, checked on tiny examples worked out by hand."""

import numpy as np
import pytest

from fraud.config import CostModel
from fraud.metrics import (
    accuracy,
    amount_aware_decisions,
    best_threshold,
    confusion_counts,
    cost_curve,
    decision_cost,
    expected_costs,
    f1,
    precision,
    recall,
    summarise,
    undo_class_weight,
)

COSTS = CostModel(false_positive_cost=10.0, true_positive_cost=2.0)


def test_confusion_counts_by_hand():
    y = [1, 1, 0, 0, 0, 1]
    flag = [1, 0, 1, 0, 0, 1]
    c = confusion_counts(y, flag)
    assert (c.tp, c.fp, c.fn, c.tn) == (2, 1, 1, 2)
    assert c.total == 6


def test_confusion_counts_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        confusion_counts([1, 0], [1])


def test_precision_recall_f1():
    c = confusion_counts([1, 1, 0, 0, 0, 1], [1, 0, 1, 0, 0, 1])
    assert precision(c) == pytest.approx(2 / 3)
    assert recall(c) == pytest.approx(2 / 3)
    assert f1(c) == pytest.approx(2 / 3)
    assert accuracy(c) == pytest.approx(4 / 6)


def test_metrics_do_not_divide_by_zero_when_nothing_is_flagged():
    c = confusion_counts([1, 0, 0], [0, 0, 0])
    assert precision(c) == 0.0
    assert recall(c) == 0.0
    assert f1(c) == 0.0


def test_accuracy_trap():
    """Approving everything on 1,000 transactions with 2 frauds is 99.8% 'accurate'."""
    y = np.zeros(1000, dtype=int)
    y[[10, 500]] = 1
    s = summarise(y, np.zeros(1000), np.full(1000, 50.0), COSTS)
    assert s["accuracy"] == pytest.approx(0.998)
    assert s["recall"] == 0.0
    assert s["total_cost_eur"] == pytest.approx(100.0)  # both frauds of EUR 50 missed


def test_decision_cost_breakdown():
    y = np.array([1, 1, 0, 0])
    flag = np.array([1, 0, 1, 0])
    amount = np.array([100.0, 40.0, 7.0, 3.0])
    d = decision_cost(y, flag, amount, COSTS)
    assert d["missed_fraud_eur"] == 40.0
    assert d["false_alarm_cost_eur"] == 10.0
    assert d["review_cost_eur"] == 2.0
    assert d["total_cost_eur"] == 52.0
    assert d["fraud_amount_caught_eur"] == 100.0


def test_cost_curve_matches_a_slow_loop():
    rng = np.random.default_rng(0)
    y = (rng.random(300) < 0.05).astype(int)
    scores = np.clip(rng.random(300) * 0.6 + y * 0.4, 0, 1)
    amount = rng.exponential(80, 300)
    thresholds = np.array([0.0, 0.2, 0.5, 0.7, 0.9, 1.0, np.inf])
    fast = cost_curve(y, scores, amount, thresholds, COSTS)
    slow = [decision_cost(y, scores >= t, amount, COSTS)["total_cost_eur"] for t in thresholds]
    np.testing.assert_allclose(fast, slow)


def test_cost_curve_handles_tied_scores():
    y = np.array([1, 0, 1, 0])
    scores = np.array([0.5, 0.5, 0.9, 0.1])
    amount = np.array([20.0, 1.0, 30.0, 1.0])
    # threshold 0.5 blocks the two tied rows and the 0.9 row
    assert cost_curve(y, scores, amount, [0.5], COSTS)[0] == pytest.approx(2 + 10 + 2)


def test_best_threshold_finds_the_cheapest_cut():
    # Two big frauds score high, one genuine scores in between, one tiny fraud scores low.
    y = np.array([1, 1, 0, 0, 0, 1])
    scores = np.array([0.95, 0.90, 0.80, 0.30, 0.20, 0.10])
    amount = np.array([500.0, 300.0, 50.0, 20.0, 20.0, 1.0])
    thr, cost = best_threshold(y, scores, amount, COSTS)
    # Blocking the top two costs 2 + 2 + 1 (missed tiny fraud) = 5, the cheapest option.
    assert thr == pytest.approx(0.90)
    assert cost == pytest.approx(5.0)


def test_best_threshold_can_choose_to_block_nothing():
    y = np.array([0, 0, 1])
    scores = np.array([0.9, 0.8, 0.1])
    amount = np.array([10.0, 10.0, 1.0])
    thr, cost = best_threshold(y, scores, amount, COSTS)
    assert thr == np.inf
    assert cost == pytest.approx(1.0)


def test_undo_class_weight():
    # A weighted score of 0.5 (odds 1) with weight 99 becomes odds 1/99 -> p = 0.01
    assert undo_class_weight(0.5, 99) == pytest.approx(0.01)
    # Weight 1 changes nothing
    np.testing.assert_allclose(undo_class_weight([0.1, 0.7], 1), [0.1, 0.7])
    with pytest.raises(ValueError):
        undo_class_weight(0.5, 0)


def test_expected_costs_and_amount_aware_rule():
    p = np.array([0.1, 0.1])
    amount = np.array([20.0, 500.0])
    approve, block = expected_costs(p, amount, COSTS)
    np.testing.assert_allclose(approve, [2.0, 50.0])
    np.testing.assert_allclose(block, [0.1 * 2 + 0.9 * 10] * 2)
    # Same probability, different amounts: only the big payment is worth blocking.
    assert amount_aware_decisions(p, amount, COSTS).tolist() == [False, True]


def test_bootstrap_intervals_contain_the_point_estimate():
    from fraud.metrics import bootstrap_intervals

    rng = np.random.default_rng(0)
    y = (rng.random(4000) < 0.02).astype(int)
    scores = np.clip(0.6 * y + rng.random(4000) * 0.5, 0, 1)
    amount = rng.uniform(1, 200, 4000)
    out = bootstrap_intervals(y, scores, amount, 0.5, COSTS, n_resamples=200, seed=1)
    point = summarise(y, scores >= 0.5, amount, COSTS)
    assert out["resamples_used"] == 200
    for key in ("precision", "recall"):
        lo, hi = out[key]
        assert lo <= point[key] <= hi
    lo, hi = out["saved_vs_no_model_eur"]
    saved = amount[y == 1].sum() - point["total_cost_eur"]
    assert lo <= saved <= hi
    # Same seed, same answer
    assert bootstrap_intervals(y, scores, amount, 0.5, COSTS, n_resamples=200, seed=1) == out
