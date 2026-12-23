"""Loading, checking, splitting and transforming the transactions.

The rule that matters most in this file: anything that *learns* from data
(the scaler) is fitted on the training period only, then applied unchanged to
validation and test. Otherwise information from the future leaks into the past.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

SECONDS_PER_DAY = 24 * 60 * 60


def load_transactions(path: Path | str) -> pd.DataFrame:
    """Read the Kaggle file and sort it by time (it is already sorted, but we make sure)."""
    df = pd.read_csv(path)
    expected = {"Time", "Amount", "Class", *config.V_COLUMNS}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"File is missing columns: {sorted(missing)}")
    return df.sort_values("Time", kind="stable").reset_index(drop=True)


def describe_data(df: pd.DataFrame) -> dict:
    """The basic facts we check before modelling anything."""
    duplicated = df.duplicated(keep="first")
    amount = df["Amount"]
    fraud_amount = df.loc[df["Class"] == 1, "Amount"]
    return {
        "rows": int(len(df)),
        "fraud_rows": int(df["Class"].sum()),
        "fraud_rate": float(df["Class"].mean()),
        "exact_duplicate_rows": int(duplicated.sum()),
        "exact_duplicate_fraud_rows": int(df.loc[duplicated, "Class"].sum()),
        "rows_involved_in_duplication": int(df.duplicated(keep=False).sum()),
        "missing_values": int(df.isna().sum().sum()),
        "time_span_hours": float(df["Time"].max() / 3600),
        "amount_zero_rows": int((amount == 0).sum()),
        "amount_quantiles_all": {
            str(q): float(amount.quantile(q)) for q in (0.25, 0.5, 0.75, 0.99)
        },
        "amount_max_all": float(amount.max()),
        "amount_median_fraud": float(fraud_amount.median()),
        "amount_mean_fraud": float(fraud_amount.mean()),
        "amount_max_fraud": float(fraud_amount.max()),
        "total_fraud_amount_eur": float(fraud_amount.sum()),
        # PCA fitted on exactly these rows gives columns with mean 0 and no correlation
        # with each other. Tiny values here are a sign the provider fitted it on the whole file.
        "v_columns_largest_abs_mean": float(df[config.V_COLUMNS].mean().abs().max()),
        "v_columns_largest_abs_correlation": float(
            np.abs(np.corrcoef(df[config.V_COLUMNS].to_numpy(dtype=float), rowvar=False)
                   - np.eye(len(config.V_COLUMNS))).max()),
    }


def drop_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove rows that are identical in every column, keeping the first copy.

    Identical means the same second, the same amount and the same 28 PCA values
    to 15 decimal places. Two genuinely different card payments would not
    produce that, so these are almost certainly the same record logged twice.
    Keeping them would count the same transaction twice in training and,
    worse, twice in the euro cost figures.
    """
    return df.drop_duplicates(keep="first").reset_index(drop=True)


@dataclass
class Split:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    train_end_time: float
    validation_end_time: float


def time_split(
    df: pd.DataFrame,
    train_fraction: float = config.TRAIN_FRACTION,
    validation_fraction: float = config.VALIDATION_FRACTION,
) -> Split:
    """Split by the Time column: oldest rows train, newest rows test.

    The cut points are timestamps, so transactions from the same second never
    land on both sides of a boundary.
    """
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("fractions must be between 0 and 1")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train + validation must leave room for a test set")
    ordered = df.sort_values("Time", kind="stable").reset_index(drop=True)
    n = len(ordered)
    t1 = float(ordered["Time"].iloc[int(n * train_fraction)])
    t2 = float(ordered["Time"].iloc[int(n * (train_fraction + validation_fraction))])
    train = ordered[ordered["Time"] < t1]
    validation = ordered[(ordered["Time"] >= t1) & (ordered["Time"] < t2)]
    test = ordered[ordered["Time"] >= t2]
    return Split(
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True),
        t1,
        t2,
    )


def random_split(df: pd.DataFrame, seed: int = config.SEED) -> Split:
    """A shuffled 60/20/20 split, used only to show why we do NOT use one."""
    shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n = len(shuffled)
    a = int(n * config.TRAIN_FRACTION)
    b = int(n * (config.TRAIN_FRACTION + config.VALIDATION_FRACTION))
    return Split(shuffled.iloc[:a], shuffled.iloc[a:b], shuffled.iloc[b:], np.nan, np.nan)


def hour_of_day(time_seconds: pd.Series | np.ndarray) -> np.ndarray:
    """Hours since the start of the data, wrapped every 24 hours (0 to <24).

    We do not know the real clock time of the first transaction, so hour 0 is
    "the same time of day as the first transaction", not necessarily midnight.
    """
    return (np.asarray(time_seconds, dtype=float) % SECONDS_PER_DAY) / 3600.0


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw columns into model inputs. Nothing here is learnt from data.

    * V1..V28 are used as they are.
    * Amount is heavily skewed (most payments are small, a few are huge), so we
      use log(1 + Amount), which squeezes the long tail.
    * Raw Time is "seconds since the first transaction". In a time-based split
      the test period has bigger Time values than anything seen in training,
      so the model would be extrapolating. The useful part is the time of day,
      which we put on a circle (sine and cosine) so that 23:59 sits next to 00:00.
    """
    features = df[config.V_COLUMNS].copy()
    features["log_amount"] = np.log1p(df["Amount"].to_numpy(dtype=float))
    hours = hour_of_day(df["Time"])
    features["hour_sin"] = np.sin(2 * np.pi * hours / 24)
    features["hour_cos"] = np.cos(2 * np.pi * hours / 24)
    return features[config.FEATURES]


class Standardiser:
    """Subtract the mean and divide by the standard deviation, column by column.

    A tiny version of scikit-learn's StandardScaler, written out so it is clear
    that the mean and spread come from the training data only and are then
    reused, unchanged, on newer data.
    """

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X: pd.DataFrame | np.ndarray) -> "Standardiser":
        values = np.asarray(X, dtype=float)
        self.mean_ = values.mean(axis=0)
        scale = values.std(axis=0)
        scale[scale == 0] = 1.0  # a constant column stays constant instead of dividing by zero
        self.scale_ = scale
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("call fit() on the training data first")
        return (np.asarray(X, dtype=float) - self.mean_) / self.scale_

    def fit_transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)
