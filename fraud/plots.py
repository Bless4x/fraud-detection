"""All charts, saved as PNG files in reports/figures/."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from . import config  # noqa: E402

# Colours: a colour-blind-checked categorical palette, used in a fixed order.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 110,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": TEXT,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlecolor": TEXT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.frameon": False,
    "lines.linewidth": 2,
})


def _save(fig, name: str) -> None:
    fig.savefig(config.FIGURES_DIR / name)
    plt.close(fig)


def euros(x, _pos=None) -> str:
    return f"EUR {x:,.0f}"


def class_balance(df: pd.DataFrame) -> None:
    counts = df["Class"].value_counts().reindex([0, 1]).fillna(0).astype(int)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    bars = ax.bar(["Genuine", "Fraud"], counts.values, color=[BLUE, ORANGE], width=0.55)
    for bar, n in zip(bars, counts.values):
        ax.annotate(f"{n:,}  ({n / counts.sum():.3%})", (bar.get_x() + bar.get_width() / 2, n),
                    xytext=(0, 4), textcoords="offset points", ha="center", color=TEXT)
    ax.set_ylabel("Transactions")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.set_ylim(0, counts.max() * 1.15)
    ax.set_title("Fraud is a tiny sliver of all transactions")
    ax.grid(axis="x", visible=False)
    _save(fig, "class_balance.png")


def amount_distribution(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4))
    bins = np.linspace(0, np.log1p(df["Amount"].max()), 50)
    for cls, colour, label in [(0, BLUE, "Genuine"), (1, ORANGE, "Fraud")]:
        ax.hist(np.log1p(df.loc[df["Class"] == cls, "Amount"]), bins=bins, density=True,
                histtype="step", linewidth=2, color=colour, label=label)
    ticks = np.array([0, 1, 5, 20, 100, 500, 2000, 10000])
    ax.set_xticks(np.log1p(ticks))
    ax.set_xticklabels([f"{t:,}" for t in ticks])
    ax.set_xlabel("Transaction amount in EUR (log scale)")
    ax.set_ylabel("Share of transactions (density)")
    ax.set_title("Fraud amounts: many tiny 'test' payments, then a long tail")
    ax.legend()
    _save(fig, "amount_distribution.png")


def over_time(df: pd.DataFrame, split) -> None:
    hours = (df["Time"] // 3600).astype(int)
    per_hour = df.groupby(hours)["Class"].agg(["size", "sum"])
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True)
    axes[0].plot(per_hour.index, per_hour["size"], color=BLUE)
    axes[0].set_ylabel("Transactions per hour")
    axes[1].bar(per_hour.index, per_hour["sum"], color=ORANGE, width=0.8)
    axes[1].set_ylabel("Frauds per hour")
    axes[1].set_xlabel("Hours since the first transaction (two days of data)")
    b1, b2 = split.train_end_time / 3600, split.validation_end_time / 3600
    for ax in axes:
        for b in (b1, b2):
            ax.axvline(b, color=MUTED, linestyle="--", linewidth=1)
    top = per_hour["size"].max() * 1.25
    axes[0].set_ylim(0, top)
    for x, label in [(b1 / 2, "train (oldest 60%)"), ((b1 + b2) / 2, "validation"),
                     ((b2 + 48) / 2, "test (newest)")]:
        axes[0].text(x, top * 0.97, label, ha="center", va="top", color=TEXT, fontsize=9)
    axes[0].set_title("Split by time: train on the past, test on the future")
    _save(fig, "transactions_over_time.png")


def pr_curves(y_test, scores: dict, p_main, threshold: float) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 5))
    for (name, s), colour in zip(scores.items(), [BLUE, ORANGE, AQUA]):
        prec, rec, _ = precision_recall_curve(y_test, s)
        ap = average_precision_score(y_test, s)
        ax.plot(rec, prec, color=colour, label=f"{name}  (PR-AUC {ap:.3f})")
    flag = p_main >= threshold
    tp = np.sum(flag & (y_test == 1))
    ax.scatter([tp / y_test.sum()], [tp / max(flag.sum(), 1)], s=70, color=TEXT, zorder=5,
               edgecolor="white", linewidth=2, label="Main model at the cost-based threshold")
    ax.axhline(y_test.mean(), color=MUTED, linestyle=":", linewidth=1.2)
    ax.text(0.30, y_test.mean() + 0.012, f"random guessing = fraud rate ({y_test.mean():.2%})",
            color=MUTED, fontsize=8)
    ax.set_xlabel("Recall: share of frauds caught")
    ax.set_ylabel("Precision: share of blocks that were fraud")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision-recall curves on the test period")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 0.06), fontsize=8)
    _save(fig, "pr_curve.png")


def roc_curves(y_test, scores: dict) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 5))
    for (name, s), colour in zip(scores.items(), [BLUE, ORANGE, AQUA]):
        fpr, tpr, _ = roc_curve(y_test, s)
        ax.plot(fpr, tpr, color=colour, label=f"{name}  (ROC-AUC {roc_auc_score(y_test, s):.3f})")
    ax.plot([0, 1], [0, 1], color=MUTED, linestyle=":", linewidth=1.2)
    ax.set_xlabel("False positive rate: share of genuine customers blocked")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title("ROC curves look excellent - because genuine customers are so many")
    ax.legend(loc="lower right", fontsize=8)
    _save(fig, "roc_curve.png")


def confusion_matrices(y_test, p_test, threshold: float) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (thr, title) in zip(axes, [(0.5, "Default threshold 0.5"),
                                       (threshold, f"Cost-based threshold {threshold:.7f}")]):
        cm = confusion_matrix(y_test, (p_test >= thr).astype(int), labels=[0, 1])
        ax.imshow(np.zeros_like(cm, dtype=float), cmap="Greys", vmin=0, vmax=1)
        names = [["True negative\n(genuine, approved)", "False positive\n(genuine, BLOCKED)"],
                 ["False negative\n(fraud, MISSED)", "True positive\n(fraud, caught)"]]
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}\n{names[i][j]}", ha="center", va="center",
                        color=ORANGE if i != j else TEXT, fontsize=10)
        ax.set_xticks([0, 1], ["Approved", "Blocked"])
        ax.set_yticks([0, 1], ["Genuine", "Fraud"])
        ax.set_xlabel("Model decision")
        ax.set_ylabel("What really happened")
        ax.set_title(title)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(True)
        ax.axhline(0.5, color=MUTED, linewidth=1)
        ax.axvline(0.5, color=MUTED, linewidth=1)
    fig.suptitle("Test period confusion matrices, main model", fontweight="bold", color=TEXT)
    _save(fig, "confusion_matrices.png")


LOGIT_TICKS = [0.5, 0.9, 0.99, 0.999, 0.9999, 0.99999, 0.999999]


def _logit_ticks(ax, ticks=LOGIT_TICKS) -> None:
    ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda *_: ""))


def cost_vs_threshold(curves: dict, threshold: float, metrics: dict) -> None:
    t = curves["thresholds"]
    keep = (t >= 0.5) & (t <= 0.999999)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(t[keep], curves["cost_val"][keep], color=BLUE, label="Validation period (used to choose)")
    ax.plot(t[keep], curves["cost_test"][keep], color=ORANGE, label="Test period (never used to choose)")
    val_no_model = metrics["chosen_model"]["validation_no_model_cost_eur"]
    test_no_model = metrics["test_policies"]["no_model_approve_all"]["total_cost_eur"]
    ax.axhline(val_no_model, color=BLUE, linestyle=":", linewidth=1.5,
               label=f"No model, validation (EUR {val_no_model:,.0f})")
    ax.axhline(test_no_model, color=ORANGE, linestyle=":", linewidth=1.5,
               label=f"No model, test (EUR {test_no_model:,.0f})")
    ax.axvline(threshold, color=TEXT, linestyle="--", linewidth=1)
    ax.set_xscale("logit")
    _logit_ticks(ax)
    ax.set_ylim(0, max(val_no_model, test_no_model) * 2.2)
    ax.text(threshold, ax.get_ylim()[1] * 0.97, f"chosen\n{threshold:.7f} ", color=TEXT, fontsize=9,
            va="top", ha="right")
    ax.text(0.97, ax.get_ylim()[1] * 0.97, "cost at the default 0.5 is off the chart:\n"
            f" EUR {metrics['test_policies']['weighted_lr_threshold_0_5']['total_cost_eur']:,.0f} on test",
            color=MUTED, fontsize=8.5, va="top")
    ax.set_xlabel("Threshold: block if score >= threshold (logit scale, zoomed to 0.5 and above)")
    ax.set_ylabel("Total cost")
    ax.yaxis.set_major_formatter(FuncFormatter(euros))
    fp = metrics["cost_model"]["false_positive_cost"]
    tp = metrics["cost_model"]["true_positive_cost"]
    ax.set_title(f"Total cost by threshold (false alarm EUR {fp:g}, review EUR {tp:g}, "
                 "missed fraud = its amount)", fontsize=10.5)
    ax.legend(loc="lower left", fontsize=8.5)
    _save(fig, "cost_vs_threshold.png")


def score_distribution(y_test, logit, threshold: float) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    bins = np.linspace(logit.min(), logit.max(), 60)
    ax.hist(logit[y_test == 0], bins=bins, color=BLUE, alpha=0.75, label="Genuine")
    ax.hist(logit[y_test == 1], bins=bins, color=ORANGE, alpha=0.9, label="Fraud")
    ax.set_yscale("log")
    thr_logit = np.log(threshold / (1 - threshold))
    ax.axvline(thr_logit, color=TEXT, linestyle="--", linewidth=1)
    ax.text(thr_logit, ax.get_ylim()[1] * 0.6, " blocked", color=TEXT, fontsize=9)
    ax.text(thr_logit, ax.get_ylim()[1] * 0.6, "approved ", color=TEXT, fontsize=9, ha="right")
    labels = ["0.000001", "0.001", "0.5", "0.999", "0.999999"]
    ticks = np.array([float(v) for v in labels])
    tl = np.log(ticks / (1 - ticks))
    ok = (tl >= bins[0]) & (tl <= bins[-1])
    ax.set_xticks(tl[ok], [lab for lab, keep in zip(labels, ok) if keep], fontsize=8.5)
    ax.set_xlabel("Model score (logit scale)")
    ax.set_ylabel("Transactions (log scale)")
    ax.set_title("Test period scores: most genuine payments score low, most frauds high")
    ax.legend(loc="upper left")
    _save(fig, "score_distribution.png")


def coefficients(coef: pd.Series, top: int = 15) -> None:
    s = coef.reindex(coef.abs().sort_values(ascending=False).index)[:top][::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(s.index, s.values, color=[ORANGE if v > 0 else BLUE for v in s.values], height=0.6)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_xlabel("Coefficient (change in log-odds per 1 standard deviation)")
    ax.set_title(f"Top {top} coefficients: orange raises fraud odds, blue lowers them", fontsize=11)
    ax.grid(axis="y", visible=False)
    _save(fig, "coefficients.png")


def weight_comparison(rows: list[dict]) -> None:
    labels = [r["fraud_weight"] if r["fraud_weight"] != "balanced"
              else f"balanced\n(~{r['fraud_weight_ratio']:.0f})" for r in rows]
    ap = [r["val_average_precision"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    bars = ax.bar(labels, ap, color=BLUE, width=0.6)
    for bar, v in zip(bars, ap):
        ax.annotate(f"{v:.3f}", (bar.get_x() + bar.get_width() / 2, v), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=8, color=TEXT)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Weight given to each fraud during training (1 = no weighting)")
    ax.set_ylabel("PR-AUC on validation")
    ax.set_title("Validation PR-AUC for each fraud weight")
    ax.grid(axis="x", visible=False)
    _save(fig, "weight_comparison.png")


def draw_all(df, split, metrics, y_test, scores_test, p_test, logit_test, threshold, curves,
             coef, weight_rows) -> None:
    class_balance(df)
    amount_distribution(df)
    over_time(df, split)
    pr_curves(y_test, scores_test, p_test, threshold)
    roc_curves(y_test, scores_test)
    confusion_matrices(y_test, p_test, threshold)
    cost_vs_threshold(curves, threshold, metrics)
    score_distribution(y_test, logit_test, threshold)
    coefficients(coef)
    weight_comparison(weight_rows)
