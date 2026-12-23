"""Metrics and the money side of fraud decisions.

Everything here is plain numpy so each formula can be read line by line and
tested on tiny hand-made examples (see tests/).

Vocabulary (fraud is the "positive" class):
    TP  true positive   fraud that we blocked           (good)
    FN  false negative  fraud that we let through       (money lost)
    FP  false positive  genuine customer that we blocked (annoyed customer)
    TN  true negative   genuine customer we let through  (good)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .config import CostModel


@dataclass
class Confusion:
    tp: int
    fp: int
    fn: int
    tn: int

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.fn + self.tn


def confusion_counts(y_true, y_flag) -> Confusion:
    """Count TP/FP/FN/TN from true labels (1 = fraud) and decisions (1 = block)."""
    y_true = np.asarray(y_true).astype(bool)
    y_flag = np.asarray(y_flag).astype(bool)
    if y_true.shape != y_flag.shape:
        raise ValueError("y_true and y_flag must have the same length")
    return Confusion(
        tp=int(np.sum(y_true & y_flag)),
        fp=int(np.sum(~y_true & y_flag)),
        fn=int(np.sum(y_true & ~y_flag)),
        tn=int(np.sum(~y_true & ~y_flag)),
    )


def _safe_divide(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0


def accuracy(c: Confusion) -> float:
    """Share of all decisions that were right. Misleading when fraud is rare."""
    return _safe_divide(c.tp + c.tn, c.total)


def precision(c: Confusion) -> float:
    """Of the transactions we blocked, what share were really fraud?"""
    return _safe_divide(c.tp, c.tp + c.fp)


def recall(c: Confusion) -> float:
    """Of all the frauds that happened, what share did we catch?"""
    return _safe_divide(c.tp, c.tp + c.fn)


def f1(c: Confusion) -> float:
    """Harmonic mean of precision and recall: high only if both are high."""
    p, r = precision(c), recall(c)
    return _safe_divide(2 * p * r, p + r)


def decision_cost(y_true, y_flag, amount, costs: CostModel) -> dict:
    """Total euro cost of a set of decisions, broken down by type of outcome."""
    y_true = np.asarray(y_true).astype(bool)
    y_flag = np.asarray(y_flag).astype(bool)
    amount = np.asarray(amount, dtype=float)
    c = confusion_counts(y_true, y_flag)
    missed_fraud = float(amount[y_true & ~y_flag].sum())
    caught_fraud_amount = float(amount[y_true & y_flag].sum())
    false_alarm = c.fp * costs.false_positive_cost
    review = c.tp * costs.true_positive_cost
    return {
        "total_cost_eur": missed_fraud + false_alarm + review,
        "missed_fraud_eur": missed_fraud,
        "false_alarm_cost_eur": false_alarm,
        "review_cost_eur": review,
        "fraud_amount_caught_eur": caught_fraud_amount,
    }


def summarise(y_true, y_flag, amount, costs: CostModel) -> dict:
    """Confusion counts, rates and costs for one set of decisions, as a dict."""
    c = confusion_counts(y_true, y_flag)
    out = asdict(c)
    out.update(
        flagged=c.tp + c.fp,
        accuracy=accuracy(c),
        precision=precision(c),
        recall=recall(c),
        f1=f1(c),
    )
    out.update(decision_cost(y_true, y_flag, amount, costs))
    return out


def cost_curve(y_true, scores, amount, thresholds, costs: CostModel) -> np.ndarray:
    """Total cost for each threshold, where we block every score >= threshold.

    Done with sorting and running totals instead of a loop, so trying tens of
    thousands of thresholds takes milliseconds.
    """
    y_true = np.asarray(y_true).astype(bool)
    scores = np.asarray(scores, dtype=float)
    amount = np.asarray(amount, dtype=float)
    thresholds = np.asarray(thresholds, dtype=float)

    order = np.argsort(scores, kind="stable")
    s = scores[order]
    fraud = y_true[order]
    fraud_amt = np.where(fraud, amount[order], 0.0)

    # Running totals from the top (highest scores) down.
    # tail_x[i] = sum of x over positions i..end  (with tail_x[n] = 0)
    def tail_sum(x):
        return np.concatenate([np.cumsum(x[::-1])[::-1], [0.0]])

    tail_fraud = tail_sum(fraud.astype(float))
    tail_genuine = tail_sum((~fraud).astype(float))
    tail_fraud_amt = tail_sum(fraud_amt)
    total_fraud_amt = fraud_amt.sum()

    first_blocked = np.searchsorted(s, thresholds, side="left")
    tp = tail_fraud[first_blocked]
    fp = tail_genuine[first_blocked]
    caught_amt = tail_fraud_amt[first_blocked]
    missed_amt = total_fraud_amt - caught_amt
    return missed_amt + fp * costs.false_positive_cost + tp * costs.true_positive_cost


def best_threshold(y_true, scores, amount, costs: CostModel) -> tuple[float, float]:
    """The threshold with the lowest total cost, trying every distinct score.

    Blocking everything at or above a score s gives the same decisions for any
    threshold between s and the next lower score, so the distinct scores (plus
    "block nothing") are the only candidates worth trying. Ties go to the higher
    threshold, which blocks fewer customers.
    """
    scores = np.asarray(scores, dtype=float)
    candidates = np.append(np.unique(scores), np.inf)  # np.inf = block nothing
    costs_at = cost_curve(y_true, scores, amount, candidates, costs)
    best = np.flatnonzero(costs_at == costs_at.min())[-1]
    return float(candidates[best]), float(costs_at[best])


def undo_class_weight(prob, fraud_weight: float):
    """Turn a class-weighted model's score back into an estimated probability.

    Training with fraud weight w makes the model behave as if there were w
    times more fraud than there really is, so its odds are about w times too
    high. Dividing the odds by w removes that inflation:

        odds = p / (1 - p);  true_odds = odds / w;  p_true = true_odds / (1 + true_odds)

    This is a standard correction; it is approximate, so we check it against
    the observed fraud rate on validation data.
    """
    if fraud_weight <= 0:
        raise ValueError("fraud_weight must be positive")
    p = np.clip(np.asarray(prob, dtype=float), 1e-12, 1 - 1e-12)
    odds = p / (1 - p) / fraud_weight
    return odds / (1 + odds)


def expected_costs(prob_fraud, amount, costs: CostModel) -> tuple[np.ndarray, np.ndarray]:
    """Expected euro cost of approving vs blocking each transaction.

    approve: if it is fraud (probability p) we lose the amount.
    block:   if it is fraud we pay the review cost, if it is genuine
             (probability 1 - p) we pay the false-alarm cost.
    """
    p = np.asarray(prob_fraud, dtype=float)
    amount = np.asarray(amount, dtype=float)
    approve = p * amount
    block = p * costs.true_positive_cost + (1 - p) * costs.false_positive_cost
    return approve, block


def amount_aware_decisions(prob_fraud, amount, costs: CostModel) -> np.ndarray:
    """Block whenever the expected cost of blocking is lower than approving."""
    approve, block = expected_costs(prob_fraud, amount, costs)
    return block < approve


def bootstrap_intervals(y_true, scores, amount, threshold: float, costs: CostModel,
                        n_resamples: int = 1000, seed: int = 42, level: float = 0.95) -> dict:
    """How much the test-period results could move by luck alone.

    The test period holds only a few dozen frauds, so one or two frauds more or
    less change every number. The bootstrap estimates that wobble: draw a new
    "test period" of the same size by picking transactions at random *with
    replacement*, recompute each result, repeat many times, and read off the
    middle 95% of the answers. The model and threshold are NOT refitted; only
    the test transactions are resampled.
    """
    from sklearn.metrics import average_precision_score  # local import keeps the module light

    y_true = np.asarray(y_true).astype(bool)
    scores = np.asarray(scores, dtype=float)
    amount = np.asarray(amount, dtype=float)
    flag = scores >= threshold
    rng = np.random.default_rng(seed)
    n = len(y_true)
    out = {"saved_vs_no_model_eur": [], "precision": [], "recall": [], "average_precision": []}
    for _ in range(n_resamples):
        idx = rng.integers(0, n, n)
        y, f, a, s = y_true[idx], flag[idx], amount[idx], scores[idx]
        if not y.any():
            continue  # a resample with no fraud says nothing about fraud metrics
        c = confusion_counts(y, f)
        no_model = float(a[y].sum())
        out["saved_vs_no_model_eur"].append(no_model - decision_cost(y, f, a, costs)["total_cost_eur"])
        out["precision"].append(precision(c))
        out["recall"].append(recall(c))
        out["average_precision"].append(float(average_precision_score(y, s)))
    tail = (1 - level) / 2 * 100
    result = {"resamples_used": len(out["recall"]), "seed": seed, "level": level}
    for key, values in out.items():
        lo, hi = np.percentile(values, [tail, 100 - tail])
        result[key] = [float(lo), float(hi)]
    return result
