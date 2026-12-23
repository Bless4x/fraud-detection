"""Score a few transactions from the test period and explain each decision.

    python -m fraud.score                      # 3 frauds + 5 genuine, picked at random
    python -m fraud.score --fraud 5 --genuine 5 --seed 7
    python -m fraud.score --explain            # also show which features drove each score

Needs the trained model (models/fraud_logreg.json, made by python -m fraud.train)
and the data file. Only test-period transactions are used, so the model has
never seen any of them.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import config
from .config import CostModel
from .data import drop_exact_duplicates, load_transactions, time_split
from .metrics import expected_costs, undo_class_weight
from .model import FraudModel


def pick_transactions(test: pd.DataFrame, n_fraud: int, n_genuine: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    fraud_idx = test.index[test["Class"] == 1].to_numpy()
    genuine_idx = test.index[test["Class"] == 0].to_numpy()
    chosen = np.concatenate([
        rng.choice(fraud_idx, size=min(n_fraud, len(fraud_idx)), replace=False),
        rng.choice(genuine_idx, size=min(n_genuine, len(genuine_idx)), replace=False),
    ])
    return test.loc[np.sort(chosen)]


def outcome(actual_fraud: bool, blocked: bool) -> str:
    if actual_fraud and blocked:
        return "fraud caught"
    if actual_fraud:
        return "FRAUD MISSED"
    if blocked:
        return "FALSE ALARM"
    return "good customer approved"


def realised_cost(actual_fraud: bool, blocked: bool, amount: float, costs: CostModel) -> float:
    if actual_fraud and blocked:
        return costs.true_positive_cost
    if actual_fraud:
        return amount
    if blocked:
        return costs.false_positive_cost
    return 0.0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--fraud", type=int, default=3, help="number of fraud transactions to score")
    parser.add_argument("--genuine", type=int, default=5, help="number of genuine transactions to score")
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--explain", action="store_true", help="show the top features behind each score")
    args = parser.parse_args(argv)

    if not config.MODEL_PATH.is_file():
        raise SystemExit("No trained model found. Run `python -m fraud.train` first.")
    model = FraudModel.load(config.MODEL_PATH)
    costs = CostModel(**model.costs)

    df = drop_exact_duplicates(load_transactions(config.find_data_file()))
    test = time_split(df).test
    sample = pick_transactions(test, args.fraud, args.genuine, args.seed)

    scores = model.score(sample)
    prob = undo_class_weight(scores, model.fraud_weight)
    cost_approve, cost_block = expected_costs(prob, sample["Amount"].to_numpy(), costs)

    print(f"Model threshold: block if score >= {model.threshold:.7f}")
    print(f"Costs: missed fraud = amount, false alarm = EUR {costs.false_positive_cost:g}, "
          f"review of a caught fraud = EUR {costs.true_positive_cost:g}\n")
    header = (f"{'row':>7} {'amount':>10} {'score':>10} {'est. P(fraud)':>13} {'decision':>8} "
              f"{'E[cost] approve':>15} {'E[cost] block':>13}  {'actually':>8}  outcome (cost)")
    print(header)
    print("-" * len(header))
    total = 0.0
    for i, (idx, row) in enumerate(sample.iterrows()):
        blocked = scores[i] >= model.threshold
        actual = bool(row["Class"] == 1)
        cost = realised_cost(actual, blocked, float(row["Amount"]), costs)
        total += cost
        print(f"{idx:>7} {row['Amount']:>10,.2f} {scores[i]:>10.6f} {prob[i]:>13.6f} "
              f"{'BLOCK' if blocked else 'approve':>8} {cost_approve[i]:>15,.2f} {cost_block[i]:>13,.2f}  "
              f"{'fraud' if actual else 'genuine':>8}  {outcome(actual, blocked)} (EUR {cost:,.2f})")
        if args.explain:
            contrib = model.contributions(sample.loc[[idx]])
            top = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:4]
            parts = ", ".join(f"{k} {v:+.2f}" for k, v in top.items())
            print(f"{'':>7} biggest pushes on the log-odds: {parts}")

    print(f"\nTotal realised cost for these {len(sample)} transactions: EUR {total:,.2f}")
    print("\nHow to read this:")
    print("  score          the model's output. It is inflated because training gave fraud extra weight,")
    print("                 which is why the threshold sits so close to 1.")
    print("  est. P(fraud)  the score with the class weight undone: a rough probability of fraud.")
    print("  E[cost]        expected euro cost of each action using that probability:")
    print("                 approve = P x amount; block = P x review cost + (1 - P) x false-alarm cost.")
    print("  decision       uses the single threshold tuned on the validation period, not the E[cost] columns.")


if __name__ == "__main__":
    main()
