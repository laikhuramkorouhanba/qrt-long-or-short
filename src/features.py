"""Feature engineering for the QRT asset-allocation performance challenge.

Each row of the dataset is one allocation observed over a 20-day window,
described by its daily returns (``RET_1`` ... ``RET_20``) and its signed
trading volume (``SIGNED_VOLUME_1`` ... ``SIGNED_VOLUME_20``), plus a
``MEDIAN_DAILY_TURNOVER`` and a categorical ``GROUP`` (the allocation family).

This module turns those raw sequences into a compact set of summary features:
core return and volume statistics, an exponentially weighted recent-return
signal, distribution shape (skew and kurtosis), drawdown risk (max drawdown and
the ulcer index), a momentum signal, an Amihud illiquidity proxy, the
return-volume correlation, and group-relative ranks and z-scores that make each
feature comparable across allocation families.

The computations here are intentionally kept identical to the original
exploratory notebook so that results reproduce exactly; only the packaging has
changed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RET_PREFIX = "RET_"
VOL_PREFIX = "SIGNED_VOLUME_"

# Features that are additionally normalised within each GROUP, producing a
# percentile rank and a z-score per allocation family.
GROUP_RELATIVE_COLS = [
    "mean_ret",
    "vol_ret",
    "mean_vol",
    "vol_vol",
    "amihud",
    "momentum",
    "max_drawdown",
    "win_rate",
]


def get_sequence_columns(columns) -> tuple[list[str], list[str]]:
    """Return the return and signed-volume columns, ordered from day 20 to 1.

    The sequences are sorted most-distant-day first (``RET_20`` ... ``RET_1``)
    so that, once converted to a matrix, the last column is always the most
    recent day. Several features below rely on that ordering.
    """
    ret_cols = [c for c in columns if c.startswith(RET_PREFIX)]
    vol_cols = [c for c in columns if c.startswith(VOL_PREFIX)]
    ret_cols = sorted(ret_cols, key=lambda c: int(c.split("_")[1]), reverse=True)
    vol_cols = sorted(vol_cols, key=lambda c: int(c.split("_")[-1]), reverse=True)
    return ret_cols, vol_cols


def clean_frames(train, test, ret_cols, vol_cols):
    """Coerce raw columns to numeric and fill missing values in place.

    Return and volume gaps are filled with ``0.0``, ``GROUP`` is cast to an
    integer code, and missing turnover is filled with the *training* median
    only. Using the training median for both frames avoids leaking any
    information from the test set into the features.
    """
    for df in (train, test):
        df[ret_cols] = df[ret_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        df[vol_cols] = df[vol_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        df["GROUP"] = pd.to_numeric(df["GROUP"], errors="coerce").fillna(-1).astype(int)
        df["MEDIAN_DAILY_TURNOVER"] = pd.to_numeric(
            df["MEDIAN_DAILY_TURNOVER"], errors="coerce"
        )

    turnover_median = train["MEDIAN_DAILY_TURNOVER"].median()
    for df in (train, test):
        df["MEDIAN_DAILY_TURNOVER"] = df["MEDIAN_DAILY_TURNOVER"].fillna(turnover_median)

    return train, test


def winsorize_series(s: pd.Series, lower_q: float = 0.01, upper_q: float = 0.99) -> pd.Series:
    """Clip a series to its 1st and 99th percentiles.

    Financial features often carry a few extreme spikes. Winsorising trims that
    tail noise while preserving the overall structure of the distribution.
    """
    lo = s.quantile(lower_q)
    hi = s.quantile(upper_q)
    return s.clip(lo, hi)


def make_features(df: pd.DataFrame, ret_cols, vol_cols) -> pd.DataFrame:
    """Build the summary feature matrix for one frame.

    Expects the frame to have already been passed through :func:`clean_frames`.
    Returns a new DataFrame with one row per input row, the categorical
    ``GROUP`` column, and all engineered features winsorised.
    """
    # Convert sequences into numpy matrices for fast per-row computation.
    R = df[ret_cols].to_numpy()  # returns: shape (n, 20)
    V = df[vol_cols].to_numpy()  # signed volume: shape (n, 20)

    absR = np.abs(R)
    absV = np.abs(V)

    feats = pd.DataFrame(index=df.index)

    # Core statistical return features.
    feats["mean_ret"] = R.mean(axis=1)          # average performance
    feats["vol_ret"] = R.std(axis=1, ddof=1)    # volatility (risk)

    # Volume-flow features.
    feats["mean_vol"] = V.mean(axis=1)          # net buying / selling pressure
    feats["vol_vol"] = V.std(axis=1, ddof=1)    # liquidity instability

    # Exponentially weighted return: recent days carry more weight.
    span = 10
    alpha = 2 / (span + 1)
    weights = np.array([(1 - alpha) ** i for i in range(19, -1, -1)])
    weights /= weights.sum()
    feats["ewma_ret"] = (R * weights).sum(axis=1)

    # Distribution shape: skewness and excess kurtosis.
    mu = R.mean(axis=1, keepdims=True)
    sd = R.std(axis=1, ddof=1, keepdims=True) + 1e-12  # guard against divide-by-zero
    z = (R - mu) / sd

    feats["skew_ret"] = (z ** 3).mean(axis=1)          # positive skew: big upside moves
    feats["kurt_ret"] = (z ** 4).mean(axis=1) - 3.0    # excess kurtosis: frequency of shocks

    # Drawdown risk.
    cum = np.cumprod(1 + R, axis=1)
    peak = np.maximum.accumulate(cum, axis=1)
    dd = (cum - peak) / (peak + 1e-12)

    feats["max_drawdown"] = dd.min(axis=1)              # worst peak-to-trough drop
    feats["ulcer_index"] = np.sqrt((dd ** 2).mean(axis=1))

    # Momentum: recent five days minus the earliest five days.
    feats["momentum"] = R[:, -5:].sum(axis=1) - R[:, :5].sum(axis=1)

    # Consistency of positive days.
    feats["win_rate"] = (R > 0).mean(axis=1)

    # Liquidity proxies.
    feats["turnover"] = df["MEDIAN_DAILY_TURNOVER"].values

    # Amihud illiquidity: price movement per unit of volume.
    feats["amihud"] = (absR / (absV + 1e-8)).mean(axis=1)

    # Return-volume correlation (a flow-driven signal).
    Rc = R - R.mean(axis=1, keepdims=True)
    Vc = V - V.mean(axis=1, keepdims=True)
    cov = (Rc * Vc).mean(axis=1)
    feats["corr_ret_vol"] = cov / (Rc.std(axis=1) * Vc.std(axis=1) + 1e-12)

    # Keep GROUP as a categorical feature for the model.
    feats["GROUP"] = df["GROUP"].values

    # Group-relative normalisation makes features comparable across families.
    for col in GROUP_RELATIVE_COLS:
        feats[f"{col}_grp_rank"] = feats.groupby("GROUP")[col].rank(pct=True)

        grp_mean = feats.groupby("GROUP")[col].transform("mean")
        grp_std = feats.groupby("GROUP")[col].transform("std").replace(0, 1.0)
        feats[f"{col}_grp_z"] = (feats[col] - grp_mean) / grp_std

    # Clip numeric outliers to keep the model stable.
    for c in feats.columns:
        if c != "GROUP":
            feats[c] = winsorize_series(feats[c])

    return feats
