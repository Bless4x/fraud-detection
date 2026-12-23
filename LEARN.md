# Learning fraud detection from zero

This guide explains every idea used in this project, assuming you have never built a fraud model. It takes about 20 minutes to read. Each section ends with **Where it lives in the code**, so you can open the file and see the idea at work.

The numbers quoted come from `reports/metrics.json` after running `python -m fraud.train`.

---

## 1. What card fraud is and how it shows up

Card fraud is any payment made on a card by someone who is not the cardholder and did not have permission. The common types:

- **Card-not-present fraud.** Stolen card numbers used online, where nobody sees the physical card. This is the largest category in most countries.
- **Counterfeit cards.** Card details copied (skimmed) at a compromised machine and written onto a fake card.
- **Lost or stolen cards.** The physical card used before the owner reports it.
- **Account takeover.** The fraudster gets into the customer's account itself, often after a phishing call or, in Kenya, a SIM swap that lets them receive the one-time passwords.

Fraud leaves traces in the data. A few common ones:

- **Card testing.** A fraudster with a list of stolen numbers first makes tiny payments (EUR 1, or KES 10) to see which cards still work, then spends big on the ones that do. In this dataset the median fraud is only EUR 9.25, and the amount chart shows a sharp spike of fraud at around EUR 1 and at zero.
- **Unusual time, place or merchant.** A Nairobi cardholder suddenly paying a merchant in another country at 3 a.m.
- **Bursts.** Many attempts in a few minutes.

When the bank's system sees a payment, it has a fraction of a second to say **approve** or **decline**. A fraud model gives each payment a score, and a rule turns that score into a decision.

**About this dataset.** The 284,807 transactions are from European cardholders over two days in September 2013. Amounts are in euros. To protect customers, the bank converted the original fields (merchant, location, device and so on) into 28 anonymous numbers, V1 to V28, using a technique called PCA (section 13). Only `Time`, `Amount` and `Class` (1 = fraud) are left as they were.

Where it lives in the code: `fraud/data.py`, `describe_data()`; chart `reports/figures/amount_distribution.png`.

---

## 2. Class imbalance

Of the 283,726 transactions left after removing duplicates, only 473 are fraud: **0.167%**, about 1 in 600. This is called **class imbalance**: one class (genuine) vastly outnumbers the other (fraud).

Imbalance causes two problems:

1. **The model barely sees fraud.** Training adds up the model's errors over every example and makes the total as small as possible. When 599 out of 600 examples are genuine, the genuine ones dominate that total, so the model can do well on paper while paying little attention to the rare class.
2. **Ordinary scores stop meaning anything.** As the next section shows, a useless model can look excellent.

Think of a Nairobi matatu stage where one in 600 passengers is a pickpocket. A guard who waves everyone through is "right" about 599 people and has still failed at the only job that matters.

Where it lives in the code: `reports/figures/class_balance.png`; `fraud/train.py`, section 1.

---

## 3. Why accuracy lies

**Accuracy** is the share of decisions that were correct. In the test period there are 56,746 transactions and 74 frauds. A "model" that approves everything gets 56,672 right and 74 wrong:

> 56,672 / 56,746 = **99.87% accuracy**. It catches **0 frauds** and lets **EUR 7,727.67** of fraud through.

Accuracy is dominated by the big class, so it rewards doing nothing. That is why this project never uses it to judge a model. We use precision, recall and cost instead.

Where it lives in the code: `fraud/metrics.py`, `accuracy()`; `fraud/train.py`, section 3 ("The accuracy trap"); `tests/test_metrics.py`, `test_accuracy_trap`.

---

## 4. The confusion matrix: four outcomes, four stories

Every decision falls into one of four boxes. Fraud is called the **positive** class (positive means "the thing we are looking for", not "good").

| | Model approves | Model blocks |
|---|---|---|
| **Really genuine** | **True negative (TN)**: a good customer pays normally | **False positive (FP)**: a good customer is wrongly blocked |
| **Really fraud** | **False negative (FN)**: fraud gets through | **True positive (TP)**: fraud is stopped |

Two stories make this real.

**A true positive.** At 2 a.m. someone in another country tries to use Wanjiru's card number for an online purchase of EUR 640 after a EUR 1 test payment went through. The model scores it very high and blocks it. Wanjiru gets a text asking if it was her; she says no; the bank cancels the card. The bank spends a few minutes of an analyst's time (we price that at EUR 2) and saves EUR 640.

**A false positive.** On Saturday afternoon Otieno is at the till at a supermarket in Nairobi's Westlands with a full trolley. His card is declined because the model thought the payment looked odd (he rarely shops at that branch, and the amount is larger than usual). He is embarrassed, the queue behind him grows, he calls the bank, and he wonders whether to move his salary account. Nothing was stolen, but the bank has still lost something: the call-centre time, his goodwill and possibly his business. We price that at EUR 10.

The **false negative** is the fraud we let through: the bank (or the customer) loses the amount. The **true negative** is the normal, happy case and costs nothing.

On the test period, the main model at its chosen threshold gives: **TN 56,670, FP 2, FN 26, TP 48**. With the default threshold of 0.5 the same model gives: TN 53,800, **FP 2,872**, FN 7, TP 67. Same model, very different bank.

Where it lives in the code: `fraud/metrics.py`, `confusion_counts()`; chart `reports/figures/confusion_matrices.png`.

---

## 5. Precision and recall in plain words

- **Precision**: *of the payments we blocked, how many were really fraud?*
  Precision = TP / (TP + FP). High precision means few innocent customers are bothered.
- **Recall**: *of all the frauds that happened, how many did we catch?*
  Recall = TP / (TP + FN). High recall means little fraud gets through.

Using the main model's test results: precision = 48 / (48 + 2) = **0.96** (96 of every 100 blocks were real fraud) and recall = 48 / (48 + 26) = **0.6486** (it caught about two-thirds of the frauds).

There is a trade-off. Block more payments and recall goes up but precision goes down, because you start catching innocent customers too. Block fewer and the reverse happens. With the 0.5 threshold, recall was 0.9054 but precision was only 0.0228: 2,939 blocks to catch 67 frauds.

**F1** combines the two into one number (their harmonic mean). It is high only if both are high. It is handy for a quick comparison but, unlike cost, it does not know that a EUR 2,000 fraud matters more than a EUR 1 one.

Where it lives in the code: `fraud/metrics.py`, `precision()`, `recall()`, `f1()`.

---

## 6. The precision-recall curve and PR-AUC

A model does not output "fraud" or "genuine"; it outputs a **score** between 0 and 1. If we slide the cut-off from high to low, we get a different (precision, recall) pair at each point. Plotting them all gives the **precision-recall (PR) curve**.

- A perfect model hugs the top-right corner: catch everything, block nothing innocent.
- A random model is a flat line at the fraud rate (0.13% on the test period), because blocking random payments gives you fraud at the same rate as it occurs.

**PR-AUC** is the area under that curve, a single number between 0 and 1. This project measures it with **average precision**: walk down the list from the highest score, and every time you reach a real fraud, note the precision at that point; average precision is the average of those notes. It is the standard way to measure the area without drawing straight lines between points (which would flatter the model). It is the headline measure in this project:

| Model (test period) | PR-AUC | ROC-AUC |
|---|---:|---:|
| Logistic regression, balanced weights | 0.7446 | 0.9812 |
| Logistic regression, no weights | 0.7000 | 0.9710 |
| Gradient boosting (comparison) | 0.7537 | 0.9667 |

**Why not ROC-AUC?** The ROC curve plots recall against the **false positive rate**: the share of *genuine* customers who get blocked. Because there are 56,672 genuine customers, blocking 300 of them is a false positive rate of only 0.5%, which looks tiny on a ROC chart. But 300 blocked customers to catch 60 frauds is terrible precision. ROC-AUC is easy to push towards 1 on imbalanced data; every model above scores over 0.96, and ROC-AUC even puts gradient boosting last while PR-AUC puts it first. PR-AUC keeps the false alarms visible.

Where it lives in the code: `fraud/train.py` (uses scikit-learn's `average_precision_score` and `roc_auc_score`); charts `reports/figures/pr_curve.png` and `roc_curve.png`.

---

## 7. Logistic regression in one page

**Logistic regression** is the workhorse model of banking: credit scoring, fraud, collections. It works like this:

1. Each feature gets a weight called a **coefficient**. Multiply each feature by its coefficient, add them up, add a constant (the intercept). The result is the **log-odds** of fraud.
2. Pass the log-odds through the S-shaped **sigmoid** function to turn it into a score between 0 and 1.

**Odds** are what bookmakers use: odds of 1 to 99 means 1 fraud for every 99 genuine, a probability of 1%. Log-odds is just the logarithm of the odds; it turns multiplying into adding, which is why the model can add up its features.

Because every feature here is **standardised** (section 11), a coefficient means "how much the log-odds change when this feature goes up by one standard deviation". Take the exponential of a coefficient and you get an **odds multiplier**. V4's coefficient is +1.3463, so a one-standard-deviation rise in V4 multiplies the odds of fraud by about 3.84. V12's is -1.2197, which multiplies the odds by about 0.30 (cuts them by roughly 70%). One caution: these coefficients come from the class-weighted model. The weighting mostly moves the intercept (it is what inflates every score), but it also shifts the coefficients a little, so treat the multipliers as a guide to direction and relative strength rather than exact facts about the real world.

The model is trained by finding the coefficients that make the observed labels most likely. A small penalty (called **regularisation**) stops the coefficients from growing too large and fitting noise.

Why use it when fancier models exist? It is fast, stable, and **explainable**: for any decision you can list which features pushed the score up or down, which regulators and customers increasingly expect. In this project a gradient-boosting model was added as a comparison. Its PR-AUC was slightly higher (0.7537 against 0.7446), yet at its own cost-tuned threshold it cost more on the test period (EUR 4,363.35 against EUR 3,181.73), because the frauds it missed were larger. A small edge in a ranking score does not always become money.

Where it lives in the code: `fraud/model.py`, `fit_logistic()` and `FraudModel` (scoring by hand: `linear_score()` and `sigmoid()`); `python -m fraud.score --explain` prints each transaction's biggest pushes.

---

## 8. Class weights, and how they differ from oversampling and SMOTE

A **class weight** tells the model how much each mistake matters while training. With a fraud weight of 10, missing one fraud during training hurts as much as misclassifying 10 genuine payments. "Balanced" sets the weight so that both classes count equally in total: here, about **497** (342 frauds against 169,893 genuine payments in the training period).

We compared weights of 1, 2, 5, 10, 25, 50, 100 and balanced on the validation period. Balanced had the highest validation PR-AUC (0.7532 against 0.6108 with no weight), so it became the main model.

Two other ways to deal with imbalance:

- **Random oversampling**: copy the fraud rows many times so the training set looks more balanced. For logistic regression this is almost the same as a class weight, but it makes the data bigger and slower to train on.
- **SMOTE**: invent *new* synthetic fraud rows by drawing points between real fraud rows. It can help some models, but the invented rows may not look like real fraud, and if you do it before splitting the data, synthetic copies of test frauds leak into training. A common interview trap.
- **Undersampling**: throw away most genuine rows. Fast, but you lose information.

Class weights change nothing in the data; they only change how the model counts its mistakes. That makes them the simplest and safest option, which is why this project uses them.

**A side effect to remember.** Weighting fraud 497 times makes the model behave as if fraud were 497 times more common than it is, so its scores are **inflated**. That is why, in section 9, the best threshold is 0.9999958 rather than something near 0.5. You can roughly undo the inflation by dividing the odds by the weight; the project does this to get an "estimated probability". The check in `REPORT.md` shows it is only approximate: an average estimate of 0.233% against a real fraud rate of 0.100% on validation.

Interesting detail: once the threshold is tuned by cost, the weight mattered less than expected. The lowest validation cost was EUR 4,657.86 with balanced weights and EUR 4,863.33 with none. Weights mainly help the model *rank* fraud; the threshold does much of the rest.

Where it lives in the code: `fraud/config.py`, `CANDIDATE_FRAUD_WEIGHTS`; `fraud/model.py`, `fit_logistic()` and `fraud_weight_ratio()`; `fraud/metrics.py`, `undo_class_weight()`; chart `reports/figures/weight_comparison.png`.

---

## 9. Thresholds

The model gives a score; the **threshold** turns it into a decision: block if the score is at or above the threshold, approve otherwise.

0.5 is the default in most software, and there is nothing special about it. It is right only when both kinds of mistake cost the same and the scores are honest probabilities. Neither is true here. With balanced weights and a 0.5 threshold, the model blocked 2,939 payments on the test period and cost the bank **EUR 30,837.35**, four times more than having no model (EUR 7,727.67).

The table in `REPORT.md` shows how the decisions change as the threshold rises:

| Threshold | Blocked | Caught | False alarms | Precision | Recall | Total cost |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 2,939 | 67 | 2,872 | 0.0228 | 0.9054 | EUR 30,837.35 |
| 0.99 | 131 | 60 | 71 | 0.4580 | 0.8108 | EUR 3,215.48 |
| 0.999 | 87 | 58 | 29 | 0.6667 | 0.7838 | EUR 2,804.79 |
| 0.9999958 (chosen) | 50 | 48 | 2 | 0.9600 | 0.6486 | EUR 3,181.73 |

Where it lives in the code: `fraud/train.py`, `threshold_table_test`; chart `reports/figures/score_distribution.png`.

---

## 10. Cost-sensitive decisions, with a worked example

Rather than guess a threshold, we let money decide. The **cost model** (in `fraud/config.py`):

| Outcome | Cost |
|---|---|
| Missed fraud (FN) | the transaction amount |
| False alarm (FP) | EUR 10 |
| Caught fraud (TP) | EUR 2 (analyst review) |
| Correct approval (TN) | EUR 0 |

**Worked example.** Suppose that at some threshold, on a day's payments, the model blocks 10 transactions: 6 are fraud worth EUR 50, 120, 300, 8, 1 and 900, and 4 are genuine customers. It lets through 3 frauds worth EUR 15, 60 and 2.

- False alarms: 4 x EUR 10 = EUR 40
- Reviews of caught fraud: 6 x EUR 2 = EUR 12
- Missed fraud: 15 + 60 + 2 = EUR 77
- **Total cost: EUR 129.**

With no model, all nine frauds get through: 50 + 120 + 300 + 8 + 1 + 900 + 15 + 60 + 2 = EUR 1,456. So this threshold saves EUR 1,327.

Now try a lower threshold that also catches the EUR 60 fraud but adds 20 more false alarms. You save EUR 60 - EUR 2 = EUR 58 but pay 20 x EUR 10 = EUR 200. Worse. A higher threshold that drops 3 of the false alarms but also misses the EUR 900 fraud saves EUR 30 and loses EUR 898. Also worse. The best threshold is wherever the next fraud you would catch is no longer worth the extra false alarms.

The code does exactly this on the validation period for every possible threshold and picks the cheapest. Result: **0.9999958**, costing EUR 4,657.86 on validation against EUR 12,231.09 with no model. Applied unchanged to the test period, it cost **EUR 3,181.73** against EUR 7,727.67, a saving of **EUR 4,545.94 (58.8%)**.

Because nobody knows the real cost of a false alarm, we repeated the choice for EUR 2, 5, 10, 25 and 50. From EUR 5 upwards the chosen threshold did not move; at EUR 2 it dropped to 0.9163927, blocking 359 payments and catching 63 frauds. If false alarms are cheap, block more.

An even more precise rule would use each transaction's own amount: block when *probability x amount* is bigger than the expected cost of blocking. We tried it ("amount-aware rule"), and it did worse (EUR 3,469.24) because the estimated probabilities were too high on average (section 8). It only works with well-calibrated probabilities.

**A caution.** The chosen threshold sits on a cliff: just above it, validation cost jumps. On the test period a slightly lower threshold (0.999) would have been cheaper. With only 57 frauds in the validation period, the exact best point is partly luck. In practice you would use more data and pick from a smoothed curve.

**A second caution.** "Missed fraud costs its amount" treats a missed EUR 1 card-testing payment as nearly free. In real life, catching that test payment often stops the EUR 640 purchase that would have followed on the same card (Wanjiru's story in section 4). This dataset has no card identifier, so the project cannot measure that follow-on loss, and its savings figures leave it out. A bank would add it to the cost model.

Where it lives in the code: `fraud/config.py`, `CostModel`; `fraud/metrics.py`, `decision_cost()`, `cost_curve()`, `best_threshold()`, `expected_costs()`, `amount_aware_decisions()`; chart `reports/figures/cost_vs_threshold.png`.

---

## 11. Time-based validation and data leakage

**Three data sets.** The data is split into:

- **Training** (oldest 60%, hours 0 to 33.4): the model learns its coefficients here.
- **Validation** (next 20%, hours 33.4 to 40.3): we make choices here (which class weight, which threshold).
- **Test** (newest 20%, hours 40.3 to 48.0): the final exam. It is touched once, at the end, and never used to choose anything.

If you choose the threshold on the test set, the test result is no longer an honest estimate; you have marked your own exam.

**Why split by time?** A fraud model is trained on the past and used on the future. Splitting by time copies that. A random split sprinkles future transactions into training, so the model gets a peek at patterns from the very days it is tested on (for example, a fraud ring active on Tuesday afternoon appears in both training and test). That usually makes results look better than they will be in real life.

On this dataset the random split did not actually score higher (PR-AUC 0.7207 against 0.7446 for the time split). With only two days of data there is little time for patterns to change, and each test set has fewer than 100 frauds, so the numbers move a lot by chance. The principle stands; this data is just too short to show the gap.

**Data leakage** means information reaching the model that it would not have in real use. Examples:

- Fitting the standardiser (mean and spread) on all the data, including the test period. Here it is fitted on training only, then reused unchanged. See `Standardiser` in `fraud/data.py`.
- Using raw `Time`: test transactions all have larger values than anything in training. We use time of day instead.
- Applying SMOTE or oversampling before the split.
- Features computed with information from after the payment, such as "was this card reported stolen later that week".

One leak we cannot fix: the data provider appears to have run PCA on the whole dataset, so V1 to V28 were built with some knowledge of our test period. The evidence: across the full file every V column averages exactly zero and no two V columns are correlated (both below 1e-13, see `data_checks_raw` in `reports/metrics.json`), which is exactly what PCA fitted on those same rows produces. It is small, but worth saying in an interview.

A check that came back clean: after removing exact duplicates, 4,383 groups of rows still share every V value and the amount at different times (probably repeat payments to the same merchant). 1,223 of those groups span more than one part of the split, but none involves a fraud, so no fraud label leaks from training into test.

Where it lives in the code: `fraud/data.py`, `time_split()`, `build_features()`, `Standardiser`; `fraud/train.py`, sections 2 and 7c; chart `reports/figures/transactions_over_time.png`.

---

## 12. Concept drift

**Concept drift** means the relationship between the features and fraud changes over time. Fraudsters adapt: when banks block one trick, they move to another. Customer behaviour also shifts (festive-season spending in December, school-fee payments in January, a new mobile wallet launch).

You can already see a hint of change inside two days: the fraud rate was 0.201% in training, 0.100% in validation and 0.130% in test.

Banks deal with drift by:

- monitoring the score distribution, precision and fraud rate every week;
- retraining regularly on recent data;
- using several validation windows over time, not one;
- keeping a fast feedback loop from confirmed frauds and customer disputes back to the training data.

---

## 13. Explainability, and why banks anonymise

The top coefficients of the main model (all on standardised features):

| Feature | Coefficient | Odds multiplier per 1 SD |
|---|---:|---:|
| V4 | +1.3463 | 3.843 |
| V12 | -1.2197 | 0.295 |
| V14 | -0.9177 | 0.399 |
| V10 | -0.7273 | 0.483 |
| V8 | -0.7020 | 0.496 |

Normally you would say "fraud is more likely when the merchant is new to the customer". Here we can only say "fraud is more likely when V4 is high and V12 and V14 are low", because V1 to V28 are **principal components**: blends of the original fields, produced by **PCA**, with the original names removed.

Why would a bank do that? To publish data without exposing customers or revealing how its fraud system works. Card numbers, merchant names and locations are personal data under laws such as the EU's GDPR and Kenya's Data Protection Act 2019, and the exact features a bank watches are useful to fraudsters.

What it means for this project: the model is *mechanically* explainable (we can show exactly how each component pushed a score, as `python -m fraud.score --explain` does) but not *meaningfully* explainable to a customer or regulator. Inside a real bank, the same logistic regression on named features would give reasons like "amount 8 times above this card's average" and "first payment to this merchant", which an analyst can act on.

Where it lives in the code: `fraud/model.py`, `contributions()`; `fraud/train.py`, the coefficients section; chart `reports/figures/coefficients.png`.

---

## 14. How to talk about this project in an interview

A 30-second version:

> "I built a card fraud model on the public Kaggle dataset, where fraud is about 0.17% of transactions. I showed that a do-nothing model is 99.87% accurate, so I judged models on precision, recall and PR-AUC instead. I trained a logistic regression with class weights, split the data by time so it was tested on future transactions, and chose the blocking threshold by minimising expected cost: a missed fraud costs its amount, a blocked good customer costs EUR 10. On the held-out test period it caught 48 of 74 frauds with only 2 false alarms and cut the total cost (fraud losses plus false-alarm and review costs) by 58.8% compared with no model. The default 0.5 threshold would have blocked nearly 3,000 customers and cost more than having no model."

Then be ready to discuss the limits: two days of data, anonymised features, an assumed cost model, and a threshold chosen on only 57 validation frauds. Be ready to say how uncertain the result is: resampling the test period 1,000 times (a **bootstrap**: draw the same number of transactions at random, with replacement, and recompute) puts the money saved anywhere between EUR 1,512.37 and EUR 9,089.72 and recall between 0.5357 and 0.7600, 95% of the time. Interviewers trust candidates who know where their results are weak.

Connect it to the business: fraud loss, customer experience and operations cost (analysts, call centre) all live in the same equation. That is the point of the project.

---

## 15. Ten interview questions with short answers

1. **Why not use accuracy for fraud?**
   Because fraud is so rare that approving everything is about 99.9% accurate and catches nothing. Use precision, recall, PR-AUC and, best of all, cost.

2. **What is the difference between precision and recall?**
   Precision: of the payments I blocked, how many were fraud. Recall: of all the fraud, how much I caught. Raising one usually lowers the other.

3. **Why PR-AUC rather than ROC-AUC on imbalanced data?**
   ROC uses the false positive rate, which stays tiny when genuine payments are plentiful, so it hides large numbers of false alarms. PR uses precision, which shows them.

4. **How do class weights help?**
   They make mistakes on the rare class count more during training, so the model pays attention to fraud. They also inflate the scores, so the threshold must be re-chosen.

5. **Class weights or SMOTE?**
   Weights are simpler and create no new rows, so there is nothing to leak. SMOTE creates synthetic frauds that may be unrealistic, and must only be applied to training data after the split.

6. **How did you choose the threshold?**
   I defined costs for each outcome, tried every threshold on the validation period, and kept the cheapest. Then I reported the result once on the test period.

7. **Why split by time?**
   The model will be used on future payments, and fraud patterns change. A random split lets the model learn from the same days it is tested on and usually overstates performance.

8. **What is data leakage? Give an example.**
   Information in training that would not be available in real use. Example: standardising with the mean of the whole dataset, including the test period, or using a feature recorded after the fraud was reported.

9. **What would you do with a missed-fraud cost that depends on the amount?**
   Use expected cost per transaction: block if probability times amount exceeds the expected cost of blocking. It needs calibrated probabilities, so calibrate on recent data first.

10. **The business says too many good customers are being declined. What do you change?**
    Raise the false-alarm cost in the cost model (or raise the threshold), check how much fraud recall drops, and consider a middle option such as a one-time PIN or in-app confirmation instead of a hard decline.

---

## 16. Glossary

- **Amount-aware rule**: blocking a transaction when its expected fraud loss (probability x amount) exceeds the expected cost of blocking it.
- **Average precision / PR-AUC**: area under the precision-recall curve; the headline score here. Random guessing scores the fraud rate.
- **Bootstrap**: resampling a data set with replacement many times and recomputing a result each time, to see how much it could move by luck.
- **Calibration**: how well scores match real frequencies. If 100 payments score 0.02, about 2 should be fraud.
- **Class imbalance**: one class is much rarer than the other.
- **Class weight**: how much each class's mistakes count during training.
- **Concept drift**: the link between features and fraud changing over time.
- **Confusion matrix**: the 2 x 2 table of TP, FP, FN, TN.
- **Cost model**: the price of each outcome, used to choose the threshold.
- **Data leakage**: information reaching the model that would not be available at decision time.
- **F1 score**: the harmonic mean of precision and recall.
- **False negative (FN)**: a fraud the model let through.
- **False positive (FP) / false alarm / false decline**: a genuine payment the model blocked.
- **Feature**: an input to the model, such as `log_amount` or V14.
- **Gradient boosting**: a model made of many small decision trees, each fixing the previous ones' errors. Used here only for comparison.
- **Log-odds**: the logarithm of probability / (1 - probability); what logistic regression adds up.
- **Logistic regression**: a model that adds up weighted features to get log-odds, then converts them to a score between 0 and 1.
- **Odds multiplier**: exp(coefficient); how the odds change for a one-unit (here, one standard deviation) rise in a feature.
- **Oversampling / undersampling**: copying rare-class rows / removing common-class rows to balance the data.
- **PCA (principal component analysis)**: a method that blends many original columns into new uncorrelated ones; used here by the data provider to anonymise.
- **Precision**: TP / (TP + FP).
- **Recall (true positive rate)**: TP / (TP + FN).
- **Regularisation**: a penalty that keeps coefficients small to avoid fitting noise.
- **ROC curve / ROC-AUC**: recall against the false positive rate across thresholds, and the area under it.
- **SMOTE**: creating synthetic rare-class rows between existing ones.
- **Standardising**: subtracting the mean and dividing by the standard deviation, using training data only.
- **Test set**: the newest data, used once for the final, honest result.
- **Threshold**: the score above which we block.
- **True negative (TN)**: a genuine payment correctly approved.
- **True positive (TP)**: a fraud correctly blocked.
- **Validation set**: data used to make choices (weights, threshold), kept separate from both training and test.
