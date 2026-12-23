"""Run the whole project end to end.

    python -m fraud.train

Steps
  1. Load the data, check it, drop exact duplicates.
  2. Split by time: oldest 60% train, next 20% validation, newest 20% test.
  3. Show the accuracy trap.
  4. Train logistic regressions with different fraud weights; pick one on validation.
  5. Pick the cost-minimising threshold on validation.
  6. Report everything on the untouched test set, against "no model" and the 0.5 default.
  7. Sensitivity to the false-alarm cost, a tree-based comparison, and a random-split comparison.
  8. Save the model, metrics.json, charts and REPORT.md.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from . import config, plots, report
from .config import CostModel
from .data import (
    Standardiser,
    build_features,
    describe_data,
    drop_exact_duplicates,
    load_transactions,
    random_split,
    time_split,
)
from .metrics import (
    amount_aware_decisions,
    best_threshold,
    bootstrap_intervals,
    cost_curve,
    summarise,
    undo_class_weight,
)
from .model import FraudModel, fit_logistic, fraud_weight_ratio


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def split_summary(name: str, df: pd.DataFrame) -> dict:
    return {
        "name": name,
        "rows": int(len(df)),
        "fraud_rows": int(df["Class"].sum()),
        "fraud_rate": float(df["Class"].mean()),
        "start_hour": float(df["Time"].min() / 3600),
        "end_hour": float(df["Time"].max() / 3600),
        "fraud_amount_eur": float(df.loc[df["Class"] == 1, "Amount"].sum()),
    }


def main() -> dict:
    np.random.seed(config.SEED)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    costs = config.COSTS
    metrics: dict = {"cost_model": asdict(costs), "seed": config.SEED}

    # 1. Load and check --------------------------------------------------------
    path = config.find_data_file()
    log(f"Loading {path}")
    raw = load_transactions(path)
    metrics["data_checks_raw"] = describe_data(raw)
    df = drop_exact_duplicates(raw)
    metrics["data_checks_after_dedup"] = describe_data(df)
    log(f"{len(raw):,} rows, {len(raw) - len(df):,} exact duplicates dropped")

    # 2. Time split ------------------------------------------------------------
    split = time_split(df)
    train, val, test = split.train, split.validation, split.test
    metrics["split"] = {
        "method": "time",
        "train_end_time_seconds": split.train_end_time,
        "validation_end_time_seconds": split.validation_end_time,
        "parts": [split_summary("train", train), split_summary("validation", val),
                  split_summary("test", test)],
    }

    # Leakage check: rows that are not exact duplicates but share every V value and
    # the amount (a different second). These look like repeat payments, e.g. the
    # same card paying the same merchant the same amount again. Count how many such
    # groups span more than one part of the split, and whether any involve fraud.
    part = np.select([df["Time"] < split.train_end_time, df["Time"] < split.validation_end_time],
                     ["train", "validation"], "test")
    same_features = df.groupby(config.V_COLUMNS + ["Amount"], sort=False)
    groups = pd.DataFrame({"parts": pd.Series(part).groupby(same_features.ngroup()).nunique(),
                           "size": same_features.size().to_numpy(),
                           "frauds": same_features["Class"].sum().to_numpy()})
    repeats = groups[groups["size"] > 1]
    metrics["split"]["repeat_payment_groups"] = int(len(repeats))
    metrics["split"]["repeat_payment_groups_spanning_parts"] = int((repeats["parts"] > 1).sum())
    metrics["split"]["repeat_payment_groups_with_fraud"] = int((repeats["frauds"] > 0).sum())

    scaler = Standardiser().fit(build_features(train))  # fitted on TRAIN only
    X_train = scaler.transform(build_features(train))
    X_val = scaler.transform(build_features(val))
    X_test = scaler.transform(build_features(test))
    y_train, y_val, y_test = (d["Class"].to_numpy() for d in (train, val, test))
    amt_val, amt_test = val["Amount"].to_numpy(), test["Amount"].to_numpy()

    # 3. The accuracy trap -----------------------------------------------------
    never_fraud = np.zeros(len(test), dtype=bool)
    metrics["accuracy_trap_test"] = summarise(y_test, never_fraud, amt_test, costs)

    # 4. Class weights, compared on validation --------------------------------
    candidates = []
    fitted = {}
    for weight in config.CANDIDATE_FRAUD_WEIGHTS:
        t0 = time.time()
        model = fit_logistic(X_train, y_train, weight)
        p_val = model.predict_proba(X_val)[:, 1]
        thr, val_cost = best_threshold(y_val, p_val, amt_val, costs)
        row = {
            "fraud_weight": str(weight),
            "fraud_weight_ratio": fraud_weight_ratio(weight, y_train),
            "val_average_precision": float(average_precision_score(y_val, p_val)),
            "val_roc_auc": float(roc_auc_score(y_val, p_val)),
            "val_at_0_5": summarise(y_val, p_val >= 0.5, amt_val, costs),
            "val_best_threshold": thr,
            "val_min_cost_eur": val_cost,
        }
        candidates.append(row)
        fitted[str(weight)] = (model, p_val)
        log(f"weight={weight!s:>8}  val PR-AUC={row['val_average_precision']:.4f}  "
            f"({time.time() - t0:.1f}s)")
    metrics["weight_comparison_validation"] = candidates

    # Selection rule: highest validation PR-AUC (ranking quality). The threshold
    # is chosen separately, by cost, so the weight only has to rank well.
    chosen = max(candidates, key=lambda r: r["val_average_precision"])
    chosen_key = chosen["fraud_weight"]
    lr, p_val = fitted[chosen_key]
    weight_ratio = chosen["fraud_weight_ratio"]
    unweighted, p_val_unweighted = fitted["1"]
    log(f"Chosen fraud weight: {chosen_key} (ratio {weight_ratio:.1f})")

    # 5. Cost-based threshold on validation -----------------------------------
    threshold, val_cost = best_threshold(y_val, p_val, amt_val, costs)
    metrics["chosen_model"] = {
        "type": "logistic regression",
        "fraud_weight": chosen_key,
        "fraud_weight_ratio": weight_ratio,
        "threshold": threshold,
        "threshold_as_estimated_probability": float(undo_class_weight(threshold, weight_ratio)),
        "validation_cost_at_threshold_eur": val_cost,
        "validation_no_model_cost_eur": float(amt_val[y_val == 1].sum()),
    }

    # 6. Test-set evaluation ----------------------------------------------------
    p_test = lr.predict_proba(X_test)[:, 1]
    p_test_unweighted = unweighted.predict_proba(X_test)[:, 1]
    prob_test = undo_class_weight(p_test, weight_ratio)
    policies = {
        "no_model_approve_all": never_fraud,
        "unweighted_lr_threshold_0_5": p_test_unweighted >= 0.5,
        "weighted_lr_threshold_0_5": p_test >= 0.5,
        "weighted_lr_cost_threshold": p_test >= threshold,
        "weighted_lr_amount_aware_rule": amount_aware_decisions(prob_test, amt_test, costs),
    }
    test_results = {name: summarise(y_test, flag, amt_test, costs)
                    for name, flag in policies.items()}
    baseline_cost = test_results["no_model_approve_all"]["total_cost_eur"]
    for res in test_results.values():
        res["saved_vs_no_model_eur"] = baseline_cost - res["total_cost_eur"]
        res["saved_vs_no_model_share"] = res["saved_vs_no_model_eur"] / baseline_cost
    metrics["test_policies"] = test_results
    metrics["test_ranking"] = {
        "weighted_lr_average_precision": float(average_precision_score(y_test, p_test)),
        "weighted_lr_roc_auc": float(roc_auc_score(y_test, p_test)),
        "unweighted_lr_average_precision": float(average_precision_score(y_test, p_test_unweighted)),
        "unweighted_lr_roc_auc": float(roc_auc_score(y_test, p_test_unweighted)),
        "fraud_rate_test": float(y_test.mean()),
    }

    # How much could the main test results move by luck? (bootstrap of the test period)
    log("Bootstrap intervals for the test results")
    metrics["test_uncertainty_bootstrap"] = bootstrap_intervals(
        y_test, p_test, amt_test, threshold, costs, n_resamples=1000, seed=config.SEED)

    # How well does "undoing" the class weight give honest probabilities?
    prob_val = undo_class_weight(p_val, weight_ratio)
    metrics["probability_check"] = {
        "validation_mean_estimated_probability": float(prob_val.mean()),
        "validation_actual_fraud_rate": float(y_val.mean()),
        "test_mean_estimated_probability": float(prob_test.mean()),
        "test_actual_fraud_rate": float(y_test.mean()),
    }

    # Table of threshold choices on the test set
    grid = sorted({0.1, 0.5, 0.9, 0.95, 0.99, 0.995, 0.999, 0.9999, threshold})
    metrics["threshold_table_test"] = [
        {"threshold": t, **summarise(y_test, p_test >= t, amt_test, costs)} for t in grid
    ]

    # 7a. Sensitivity to the false-alarm cost ---------------------------------
    sensitivity = []
    for fp_cost in config.FALSE_POSITIVE_COST_GRID:
        c = CostModel(false_positive_cost=fp_cost, true_positive_cost=costs.true_positive_cost)
        t, _ = best_threshold(y_val, p_val, amt_val, c)
        res = summarise(y_test, p_test >= t, amt_test, c)
        no_model = summarise(y_test, never_fraud, amt_test, c)["total_cost_eur"]
        sensitivity.append({
            "false_positive_cost_eur": fp_cost,
            "threshold_chosen_on_validation": t,
            **res,
            "saved_vs_no_model_eur": no_model - res["total_cost_eur"],
        })
    metrics["sensitivity_false_positive_cost"] = sensitivity

    # 7b. Comparison: gradient-boosted trees with class weights ----------------
    log("Training the gradient-boosting comparison model")
    hgb = HistGradientBoostingClassifier(class_weight="balanced", random_state=config.SEED)
    hgb.fit(X_train, y_train)
    h_val = hgb.predict_proba(X_val)[:, 1]
    h_test = hgb.predict_proba(X_test)[:, 1]
    h_thr, _ = best_threshold(y_val, h_val, amt_val, costs)
    h_res = summarise(y_test, h_test >= h_thr, amt_test, costs)
    h_res["saved_vs_no_model_eur"] = baseline_cost - h_res["total_cost_eur"]
    metrics["comparison_gradient_boosting"] = {
        "val_average_precision": float(average_precision_score(y_val, h_val)),
        "test_average_precision": float(average_precision_score(y_test, h_test)),
        "test_roc_auc": float(roc_auc_score(y_test, h_test)),
        "threshold_chosen_on_validation": h_thr,
        "test_at_threshold": h_res,
    }

    # 7c. Why not a random split? ------------------------------------------------
    log("Random-split comparison")
    rs = random_split(df)
    rs_scaler = Standardiser().fit(build_features(rs.train))
    rs_model = fit_logistic(rs_scaler.transform(build_features(rs.train)),
                            rs.train["Class"].to_numpy(), chosen_key if chosen_key == "balanced"
                            else float(chosen_key))
    rs_p = rs_model.predict_proba(rs_scaler.transform(build_features(rs.test)))[:, 1]
    metrics["random_split_comparison"] = {
        "random_split_test_average_precision": float(average_precision_score(rs.test["Class"], rs_p)),
        "random_split_test_roc_auc": float(roc_auc_score(rs.test["Class"], rs_p)),
        "time_split_test_average_precision": metrics["test_ranking"]["weighted_lr_average_precision"],
        "time_split_test_roc_auc": metrics["test_ranking"]["weighted_lr_roc_auc"],
        "random_split_test_fraud_rows": int(rs.test["Class"].sum()),
    }

    # Coefficients ------------------------------------------------------------
    coef = pd.Series(lr.coef_[0], index=config.FEATURES)
    metrics["coefficients"] = {
        "intercept": float(lr.intercept_[0]),
        "by_feature": {k: float(v) for k, v in coef.sort_values(key=np.abs, ascending=False).items()},
    }

    # 8. Save -------------------------------------------------------------------
    fraud_model = FraudModel.from_fitted(
        scaler, lr, weight_ratio, threshold, asdict(costs),
        notes=("Logistic regression trained on the oldest 60% of transactions. "
               "Block when score >= threshold. Score is inflated by the class weight; "
               "use fraud.metrics.undo_class_weight for an estimated probability."),
    )
    fraud_model.save(config.MODEL_PATH)
    metrics["model_file_bytes"] = config.MODEL_PATH.stat().st_size

    log("Drawing charts")
    curves_val = {
        "thresholds": np.unique(np.concatenate([np.linspace(0, 1, 2001),
                                                1 - np.logspace(-6, -1, 400)])),
    }
    curves_val["cost_val"] = cost_curve(y_val, p_val, amt_val, curves_val["thresholds"], costs)
    curves_val["cost_test"] = cost_curve(y_test, p_test, amt_test, curves_val["thresholds"], costs)
    plots.draw_all(
        df=df, split=split, metrics=metrics,
        y_test=y_test, scores_test={
            "Logistic regression, weighted (main model)": p_test,
            "Logistic regression, no weights": p_test_unweighted,
            "Gradient boosting, weighted (comparison)": h_test,
        },
        p_test=p_test, logit_test=lr.decision_function(X_test), threshold=threshold, curves=curves_val, coef=coef,
        weight_rows=candidates,
    )

    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    report.write_report(metrics, config.REPORT_PATH)
    log(f"Wrote {config.METRICS_PATH}, {config.REPORT_PATH} and charts in {config.FIGURES_DIR}")
    return metrics


if __name__ == "__main__":
    main()
