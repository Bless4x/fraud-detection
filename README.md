# Card fraud detection with cost-based decisions

**Try it live:** https://blessedmasai-fraud-detection-demo.vercel.app (runs in your browser, no install).

A fraud model for card payments that is judged the way a bank would judge it: by the money it saves, not by its accuracy.

It uses the public [Kaggle credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): 284,807 card transactions made by European cardholders over two days in September 2013, of which 492 (0.173%) are fraud. A logistic regression is trained with **class weights** to cope with how rare fraud is, evaluated on **precision, recall and the precision-recall curve**, and its blocking **threshold is set by weighing what a missed fraud costs against what a wrongly blocked customer costs**.

New to fraud modelling? Read [LEARN.md](LEARN.md) first. It explains every idea here from zero.

## Why this project

Fraud teams face two opposite mistakes. Let a fraud through and the bank loses the money. Block a genuine customer and they are stuck at the till, call the contact centre, and may move to another bank. A good fraud model is not the one with the highest score on a leaderboard; it is the one that makes the cheapest set of decisions. This project builds that argument step by step:

1. **The accuracy trap.** On the test period, approving every transaction is **99.87% accurate** and catches **0 of 74 frauds**.
2. **Class weights.** Training with each fraud counting as much as about 497 genuine payments ("balanced") gave the best validation PR-AUC of the weights tried.
3. **A threshold chosen by cost, not by habit.** With the usual 0.5 cut-off the weighted model blocks 2,939 customers to catch 67 frauds and costs more than having no model at all. A threshold chosen to minimise cost on the validation period blocks 50 and catches 48.
4. **Honest testing.** Data is split by time (train on the past, test on the future), and the test period is never used to choose anything.

## Results (test period: the newest 20% of transactions, 56,746 payments, 74 frauds)

Cost model (in [`fraud/config.py`](fraud/config.py)): a missed fraud costs its amount in euros; a false alarm costs EUR 10 (support call, friction, risk of losing the customer); a caught fraud costs EUR 2 of analyst time.

| Policy | Blocked | Fraud caught | False alarms | Precision | Recall | Total cost | Saved vs no model |
|---|---:|---:|---:|---:|---:|---:|---:|
| No model (approve everything) | 0 | 0 | 0 | 0.0000 | 0.0000 | EUR 7,727.67 | EUR 0.00 |
| Logistic regression, no weights, threshold 0.5 | 58 | 42 | 16 | 0.7241 | 0.5676 | EUR 5,151.96 | EUR 2,575.71 |
| Logistic regression, balanced weights, threshold 0.5 | 2,939 | 67 | 2,872 | 0.0228 | 0.9054 | EUR 30,837.35 | -EUR 23,109.68 |
| **Logistic regression, balanced weights, cost-based threshold** | **50** | **48** | **2** | **0.9600** | **0.6486** | **EUR 3,181.73** | **EUR 4,545.94 (58.8%)** |
| Gradient boosting, balanced weights, cost-based threshold (comparison) | 57 | 50 | 7 | 0.8772 | 0.6757 | EUR 4,363.35 | EUR 3,364.32 |

Ranking quality on the test period:

| Model | PR-AUC (headline) | ROC-AUC |
|---|---:|---:|
| Logistic regression, balanced weights (main model) | 0.7446 | 0.9812 |
| Logistic regression, no weights | 0.7000 | 0.9710 |
| Gradient boosting, balanced weights (comparison only) | 0.7537 | 0.9667 |

**How sure are these numbers?** The test period holds only 74 frauds, so a few transactions more or less change everything. Resampling the test period 1,000 times (a bootstrap, with the model and threshold fixed) gives 95% ranges for the main model of EUR 1,512.37 to EUR 9,089.72 saved, recall 0.5357 to 0.7600, precision 0.8983 to 1.0000 and PR-AUC 0.6384 to 0.8518. So the gap between the main model and gradient boosting in PR-AUC (0.7446 against 0.7537) is well inside the noise and should not be read as one model being better.

For reference, a model that guesses at random has a PR-AUC equal to the fraud rate, 0.0013. Every ROC-AUC is above 0.96, which shows why ROC-AUC is the wrong headline here: it is flattered by the 56,672 genuine transactions.

The full set of numbers, including the threshold table and the sensitivity analysis, is in [reports/REPORT.md](reports/REPORT.md) and [reports/metrics.json](reports/metrics.json).

### Key charts

Total cost at each threshold. The validation curve (blue) chooses the threshold; the test curve (orange) shows what happened on data the model had never seen.

![Cost vs threshold](reports/figures/cost_vs_threshold.png)

Precision-recall curves. The dot is the main model at its chosen threshold.

![PR curve](reports/figures/pr_curve.png)

What the threshold changes, in counts of customers:

![Confusion matrices](reports/figures/confusion_matrices.png)

More charts: [class balance](reports/figures/class_balance.png), [amounts](reports/figures/amount_distribution.png), [time split](reports/figures/transactions_over_time.png), [ROC](reports/figures/roc_curve.png), [score distribution](reports/figures/score_distribution.png), [coefficients](reports/figures/coefficients.png), [class-weight comparison](reports/figures/weight_comparison.png).

## Decisions and why

**Duplicates.** 1,081 rows are identical to another row in all 31 columns (same second, same amount, same 28 PCA values to 15 decimal places), 19 of them fraud. Two genuinely separate payments would not match that closely, so they are treated as the same record logged twice and dropped, keeping the first copy. Leaving them in would count the same loss twice. Because the split cuts at timestamps, the copies could never have landed on both sides of it anyway.

A related check: after de-duplication, 4,383 groups of rows still share every V value and the amount but happened at different seconds. They look like repeat payments (the same card paying the same merchant the same amount again). 1,223 of those groups span more than one part of the split, but none of them involves a fraud, so no fraud label is shared between training and test. They were kept, since genuine repeat payments recur in real use too.

**Time-based split.** Transactions are ordered by time: the oldest 60% train the model, the next 20% (validation) are used for every choice (class weight, threshold), and the newest 20% are the test. A fraud model is always used on tomorrow's payments, so it must be tested that way. A random split mixes future transactions into training, which normally makes results look better than they will be in real use, because fraud patterns change.

On this dataset, the random split did **not** come out higher: PR-AUC 0.7207 on a random test set against 0.7446 on the time-based one. Two reasons. The data covers only two days, so there is little time for patterns to drift, and each test set holds fewer than 100 frauds, so a few transactions move the score noticeably. The time split is still the right method; it just did not show a big gap here. With months of real data the gap is usually clear.

**Features.** V1 to V28 are used as given. `Amount` is transformed with `log(1 + amount)` because it is very skewed (median EUR 22, maximum EUR 25,691). Raw `Time` (seconds since the first transaction) is replaced by time of day on a circle (sine and cosine), because in a time split the test period's `Time` values are all larger than anything seen in training. All features are standardised using means and spreads from the training period only.

**Class weights.** Weights of 1 (none), 2, 5, 10, 25, 50, 100 and "balanced" (about 497) were compared on validation; balanced gave the highest PR-AUC (0.7532). Once the threshold is tuned by cost, the weights matter less than you might expect: the lowest validation cost ranged from EUR 4,657.86 (balanced) to EUR 4,863.33 (no weights). With only 57 validation frauds, the PR-AUC differences between weights of 10 and above (0.7181 to 0.7532) are small enough to be partly luck; "balanced" won, but not by a margin you should lean on.

**Threshold.** Every distinct validation score was tried as a cut-off and the one with the lowest total validation cost was kept: 0.9999958. It looks extreme because the balanced weights push scores towards 1; with the weighting undone it corresponds to an estimated fraud probability of about 0.998.

## How to run

```bash
pip install -r requirements.txt

# 1. Get the data (needs a Kaggle API token; see the top of scripts/download_data.py)
python scripts/download_data.py
#    or, if you already have the file:
python scripts/download_data.py --copy-from path/to/creditcard.csv

# 2. Train, evaluate, write reports/metrics.json, reports/REPORT.md and the charts (about 1-2 minutes)
python -m fraud.train

# 3. Score a few test transactions and see each decision explained
python -m fraud.score --explain

# Or do 2 and 3 together
python scripts/run_all.py

# Tests (use small synthetic data, no download needed)
pytest
```

**Kaggle login.** Kaggle now issues an API token (starting `KGAT_`) rather than a `kaggle.json` file. Generate one under Settings, API on kaggle.com, then either save it as one line in `~/.kaggle/access_token` or set `KAGGLE_API_TOKEN` in your terminal. The data is about 150 MB and is never committed (`data/` is in `.gitignore`). You can also point the code at an existing copy with the `FRAUD_DATA` environment variable.

## Project structure

```
fraud/
  config.py      every setting: paths, seed, split sizes, class weights tried, the cost model
  data.py        loading, data checks, de-duplication, time split, features, standardiser
  metrics.py     confusion matrix, precision/recall/F1, euro costs, threshold search
  model.py       logistic regression training; the saved model as plain numbers
  train.py       the end-to-end pipeline (python -m fraud.train)
  score.py       command-line scorer (python -m fraud.score)
  plots.py       all charts
  report.py      writes reports/REPORT.md from metrics.json
scripts/
  download_data.py   fetch the Kaggle data into data/raw/
  run_all.py         train, then score a few transactions
tests/           pytest tests on synthetic data
reports/         metrics.json, REPORT.md, figures/
models/          fraud_logreg.json: scaler, coefficients, threshold (about 3 KB)
LEARN.md         beginner's guide to every concept used here
```

## Limitations

- **Two days of 2013 data.** Fraud changes month to month. Two days cannot show drift, seasonality or new attack types, and the test period holds only 74 frauds, so every number here has wide uncertainty: the bootstrap range for money saved runs from EUR 1,512.37 to EUR 9,089.72. Moving a handful of frauds from "missed" to "caught" changes the money saved by hundreds of euros. The dataset is also public and widely used, so results on it say little about performance on a real bank's current traffic.
- **The threshold sits on a cliff.** The chosen threshold was the cheapest on validation, but cost rises steeply just above it, and on the test period a slightly lower threshold (0.999) would have been cheaper (EUR 2,804.79 against EUR 3,181.73). With only 57 validation frauds, the exact optimum is partly luck. A bank would choose from a smoothed curve or a longer validation window.
- **Anonymised features.** V1 to V28 are principal components (PCA) produced by the data provider. They hide what the original fields were, so the coefficients say *which component* matters, not *why*. The provider also appears to have fitted the PCA on the whole file, including what is our test period: across all 284,807 rows every V column averages exactly zero and no two V columns are correlated (largest average and largest correlation both below 1e-13, see `data_checks_raw` in metrics.json), which is exactly what PCA fitted on the full data produces. That is a small leak we cannot undo.
- **The cost model is an assumption.** EUR 10 for a false alarm and EUR 2 for a review are reasonable guesses, not measured values. The sensitivity table in [REPORT.md](reports/REPORT.md) shows the threshold only moved when the false-alarm cost fell to EUR 2. The cost model also undervalues catching tiny "card-testing" payments: a missed EUR 0 or EUR 1 fraud costs almost nothing on paper, yet catching it often stops the larger fraud that would follow on the same card. Two days of anonymised data with no card identifier cannot measure that, so the savings figure leaves it out.
- **Probabilities are rough.** Undoing the class weight gives an estimated probability, but it averaged 0.233% on validation where the true fraud rate was 0.100%. That is why the "amount-aware" rule (block when the expected loss exceeds the expected cost of blocking) did worse than the single threshold: EUR 3,469.24 against EUR 3,181.73.
- **Blocking is all-or-nothing here.** Real systems also have a middle option: step-up checks such as a one-time PIN or an in-app confirmation.

## What a bank would do next

1. Use months of data and validate on several future windows (rolling or "walk-forward" validation), not one.
2. Engineer behavioural features from raw fields: spend compared with the cardholder's usual amount, distance from the usual location, number of attempts in the last hour, new merchant, new device.
3. Calibrate the probabilities on recent data so that expected-cost decisions per transaction can be trusted, then use a three-way decision: approve, step-up check, block.
4. Measure the real costs: chargeback losses, contact-centre minutes, and customer attrition after a false decline.
5. Monitor in production: fraud rate, score distribution and precision every week, with alerts when they drift, plus a plan for retraining.
6. Feed confirmed outcomes back quickly. Fraud labels often arrive weeks later, when the customer disputes the charge, so the training data always lags.

## Licence

MIT, see [LICENSE](LICENSE).
