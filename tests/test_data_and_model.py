"""Data preparation and the saved model, on small synthetic transactions."""

import numpy as np
import pandas as pd
import pytest

from fraud import config
from fraud.data import (
    Standardiser,
    build_features,
    describe_data,
    drop_exact_duplicates,
    hour_of_day,
    time_split,
)
from fraud.model import FraudModel, fit_logistic, fraud_weight_ratio


def synthetic_transactions(n: int = 2000, fraud_rate: float = 0.05, seed: int = 0) -> pd.DataFrame:
    """Fake data in the Kaggle layout: frauds have a shifted V14 and V4."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < fraud_rate).astype(int)
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=config.V_COLUMNS)
    df["V14"] -= 3 * y
    df["V4"] += 2 * y
    df.insert(0, "Time", np.sort(rng.integers(0, 2 * 86400, n)).astype(float))
    df["Amount"] = np.round(rng.exponential(60, n), 2)
    df["Class"] = y
    return df


def test_drop_exact_duplicates_keeps_one_copy():
    df = synthetic_transactions(100)
    doubled = pd.concat([df, df.iloc[:5]], ignore_index=True)
    assert describe_data(doubled)["exact_duplicate_rows"] == 5
    assert len(drop_exact_duplicates(doubled)) == 100


def test_time_split_is_ordered_and_complete():
    df = synthetic_transactions(1000)
    s = time_split(df, 0.6, 0.2)
    assert len(s.train) + len(s.validation) + len(s.test) == len(df)
    assert s.train["Time"].max() < s.validation["Time"].min()
    assert s.validation["Time"].max() < s.test["Time"].min()
    assert abs(len(s.train) - 600) <= 10


def test_time_split_never_splits_one_second_across_parts():
    df = synthetic_transactions(100)
    df["Time"] = np.repeat(np.arange(10.0), 10)  # ten transactions every second
    s = time_split(df, 0.55, 0.2)
    assert set(s.train["Time"]).isdisjoint(s.validation["Time"])
    assert set(s.validation["Time"]).isdisjoint(s.test["Time"])


def test_time_split_rejects_bad_fractions():
    df = synthetic_transactions(50)
    with pytest.raises(ValueError):
        time_split(df, 0.8, 0.2)
    with pytest.raises(ValueError):
        time_split(df, 0.0, 0.2)


def test_hour_of_day_wraps_every_24_hours():
    np.testing.assert_allclose(hour_of_day([0, 3600, 86400, 86400 + 1800]), [0, 1, 0, 0.5])


def test_build_features_columns_and_log_amount():
    df = synthetic_transactions(10)
    df.loc[0, "Amount"] = 0.0
    df.loc[1, "Amount"] = np.e - 1
    X = build_features(df)
    assert list(X.columns) == config.FEATURES
    assert X.loc[0, "log_amount"] == 0.0
    assert X.loc[1, "log_amount"] == pytest.approx(1.0)
    # time of day sits on a circle
    np.testing.assert_allclose(X["hour_sin"] ** 2 + X["hour_cos"] ** 2, 1.0)


def test_standardiser_uses_training_statistics_only():
    train = np.array([[1.0, 5.0], [3.0, 5.0]])
    later = np.array([[5.0, 6.0]])
    sc = Standardiser().fit(train)
    np.testing.assert_allclose(sc.mean_, [2.0, 5.0])
    np.testing.assert_allclose(sc.transform(later), [[3.0, 1.0]])  # constant column: scale 1
    with pytest.raises(RuntimeError):
        Standardiser().transform(train)


def test_fraud_weight_ratio():
    y = np.array([0] * 98 + [1] * 2)
    assert fraud_weight_ratio("balanced", y) == pytest.approx(49.0)
    assert fraud_weight_ratio(10, y) == 10.0


def test_class_weight_raises_scores_for_fraud():
    df = synthetic_transactions(3000, fraud_rate=0.02)
    sc = Standardiser().fit(build_features(df))
    X = sc.transform(build_features(df))
    y = df["Class"].to_numpy()
    plain = fit_logistic(X, y, 1).predict_proba(X)[:, 1]
    weighted = fit_logistic(X, y, "balanced").predict_proba(X)[:, 1]
    assert weighted.mean() > plain.mean()
    # the signal we planted is found: V14 lowers, V4 raises the fraud odds
    coef = dict(zip(config.FEATURES, fit_logistic(X, y, "balanced").coef_[0]))
    assert coef["V14"] < 0 < coef["V4"]


def test_saved_model_reproduces_sklearn_scores(tmp_path):
    df = synthetic_transactions(1500)
    sc = Standardiser().fit(build_features(df))
    lr = fit_logistic(sc.transform(build_features(df)), df["Class"], "balanced")
    m = FraudModel.from_fitted(sc, lr, fraud_weight_ratio("balanced", df["Class"]), 0.9,
                               {"false_positive_cost": 10.0, "true_positive_cost": 2.0})
    m.save(tmp_path / "m.json")
    loaded = FraudModel.load(tmp_path / "m.json")
    expected = lr.predict_proba(sc.transform(build_features(df)))[:, 1]
    np.testing.assert_allclose(loaded.score(df), expected, rtol=1e-9, atol=1e-12)
    # contributions add up to the linear score
    one = df.iloc[[3]]
    assert loaded.contributions(one).sum() + loaded.intercept == pytest.approx(
        loaded.linear_score(one)[0])
