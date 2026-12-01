"""Held-out out-of-sample predictive evaluation for OFI vs. Trade-Volume baseline."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class HeldOutEvalResult:
    """Out-of-sample regression metrics evaluated strictly on the held-out test window."""

    model_name: str
    horizon_buckets: int
    n_train: int
    n_test: int
    oos_r2: float
    oos_ic: float
    directional_hit_rate: float
    rmse: float


def _fit_linear_ols(x_train: FloatArray, y_train: FloatArray) -> FloatArray:
    design = np.column_stack([np.ones(x_train.shape[0], dtype=np.float64), x_train])
    coeffs, _, _, _ = np.linalg.lstsq(design, y_train, rcond=None)
    return coeffs


def _predict_linear_ols(x_test: FloatArray, coeffs: FloatArray) -> FloatArray:
    design = np.column_stack([np.ones(x_test.shape[0], dtype=np.float64), x_test])
    return design @ coeffs


def evaluate_predictor_oos(
    *,
    model_name: str,
    features: FloatArray,
    mid_prices: FloatArray,
    horizon_buckets: int,
    train_fraction: float = 0.60,
) -> HeldOutEvalResult:
    """Evaluate linear predictability strictly out-of-sample with zero target overlap.

    Training uses buckets ``0 .. split_idx - horizon - 1`` so every training target
    ``mid[t + h] - mid[t]`` resolves strictly prior to ``split_idx``.
    Held-out evaluation uses buckets ``split_idx .. N - horizon - 1``.
    """
    feat = np.asarray(features, dtype=np.float64)
    if feat.ndim == 1:
        feat = feat[:, np.newaxis]
    mids = np.asarray(mid_prices, dtype=np.float64)
    if feat.shape[0] != mids.size:
        raise ValueError("features and mid_prices must share bucket count.")
    if horizon_buckets < 1:
        raise ValueError("horizon_buckets must be >= 1.")
    if not (0.2 <= train_fraction <= 0.85):
        raise ValueError("train_fraction must be between 0.20 and 0.85.")

    n_total = mids.size
    split_idx = int(n_total * train_fraction)
    train_end = split_idx - horizon_buckets
    test_start = split_idx
    test_end = n_total - horizon_buckets

    if train_end < 20 or (test_end - test_start) < 20:
        raise ValueError("Insufficient sample size for purged train/test predictive split.")

    y_all = np.empty(n_total - horizon_buckets, dtype=np.float64)
    for t in range(n_total - horizon_buckets):
        y_all[t] = mids[t + horizon_buckets] - mids[t]

    x_train = feat[:train_end]
    y_train = y_all[:train_end]
    x_test = feat[test_start:test_end]
    y_test = y_all[test_start:test_end]

    coeffs = _fit_linear_ols(x_train, y_train)
    y_pred = _predict_linear_ols(x_test, coeffs)

    train_mean_y = float(np.mean(y_train))
    sse = float(np.sum((y_test - y_pred) ** 2))
    sst = float(np.sum((y_test - train_mean_y) ** 2))
    oos_r2 = 1.0 - (sse / max(sst, 1e-18))
    rmse = math.sqrt(sse / max(y_test.size, 1))

    if float(np.std(y_pred)) < 1e-15 or float(np.std(y_test)) < 1e-15:
        oos_ic = 0.0
    else:
        oos_ic = float(np.corrcoef(y_test, y_pred)[0, 1])

    nonzero_mask = np.abs(y_test) > 1e-12
    if int(np.sum(nonzero_mask)) == 0:
        hit_rate = 0.0
    else:
        hit_rate = float(
            np.mean(np.sign(y_pred[nonzero_mask]) == np.sign(y_test[nonzero_mask]))
        )

    return HeldOutEvalResult(
        model_name=model_name,
        horizon_buckets=horizon_buckets,
        n_train=int(y_train.size),
        n_test=int(y_test.size),
        oos_r2=oos_r2,
        oos_ic=oos_ic,
        directional_hit_rate=hit_rate,
        rmse=rmse,
    )
