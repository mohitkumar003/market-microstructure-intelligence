"""Purged walk-forward OOS evaluation with embargoing and Newey-West HAC t-statistics."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import stats

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class HeldOutEvalResult:
    """Out-of-sample regression metrics evaluated strictly on a held-out test window."""

    model_name: str
    horizon_buckets: int
    n_train: int
    n_test: int
    oos_r2: float
    oos_ic: float
    directional_hit_rate: float
    rmse: float
    hac_t_stat: float = 0.0
    hac_p_value: float = 1.0


@dataclass(frozen=True, slots=True)
class WalkForwardFoldSummary:
    """Single purged & embargoed expanding walk-forward fold OOS summary."""

    fold_index: int
    n_train: int
    test_start_idx: int
    test_end_idx: int
    oos_r2: float
    oos_ic: float


@dataclass(frozen=True, slots=True)
class WalkForwardEvalResult:
    """Aggregated OOS performance across expanding walk-forward folds with Newey-West HAC."""

    model_name: str
    horizon_buckets: int
    embargo_buckets: int
    n_folds: int
    total_oos_samples: int
    oos_r2: float
    oos_ic: float
    directional_hit_rate: float
    rmse: float
    hac_t_stat: float
    hac_p_value: float
    folds: tuple[WalkForwardFoldSummary, ...]


@dataclass(frozen=True, slots=True)
class ExecutionFeasibilitySlice:
    """Exploratory mid-price realization vs. prevailing spread (not a fill/queue simulator)."""

    model_name: str
    horizon_buckets: int
    delay_buckets: int
    signal_tier: str
    min_abs_pred_quantile: float
    n_signals: int
    mean_forecast_abs_usd: float
    mean_forecast_abs_ticks: float
    mean_realized_signed_usd: float
    mean_realized_signed_ticks: float
    directional_hit_rate: float
    mean_spread_ticks: float
    mean_half_spread_ticks: float
    net_vs_half_spread_ticks: float
    is_fill_simulator: bool = False


def _fit_linear_ols(x_train: FloatArray, y_train: FloatArray) -> FloatArray:
    design = np.column_stack([np.ones(x_train.shape[0], dtype=np.float64), x_train])
    coeffs, _, _, _ = np.linalg.lstsq(design, y_train, rcond=None)
    return coeffs


def _predict_linear_ols(x_test: FloatArray, coeffs: FloatArray) -> FloatArray:
    design = np.column_stack([np.ones(x_test.shape[0], dtype=np.float64), x_test])
    return design @ coeffs


def compute_mincer_zarnowitz_hac_tstat(
    y_true: FloatArray,
    y_pred: FloatArray,
    *,
    nlags: int,
) -> tuple[float, float]:
    """Compute Newey-West (1987) Bartlett-kernel HAC t-stat on y_true = c0 + c1 * y_pred + e.

    Corrects standard errors for serial overlap correlation across ``h > 1`` forecast horizons.
    Returns ``(t_stat, two_sided_p_value)``.
    """
    n = y_true.size
    if n < 10 or float(np.std(y_pred)) < 1e-15 or float(np.std(y_true)) < 1e-15:
        return 0.0, 1.0

    design = np.column_stack([np.ones(n, dtype=np.float64), y_pred])
    coeffs, _, _, _ = np.linalg.lstsq(design, y_true, rcond=None)
    resid = y_true - (design @ coeffs)

    scores = design * resid[:, np.newaxis]  # shape (n, 2)
    omega = scores.T @ scores
    eff_lags = max(0, min(nlags, n - 2))
    for lag in range(1, eff_lags + 1):
        weight = 1.0 - (float(lag) / float(eff_lags + 1))
        gamma_l = scores[lag:].T @ scores[:-lag]
        omega += weight * (gamma_l + gamma_l.T)

    # Solve via SVD of design to avoid unstable inversion of X'X
    _, s_vals, vt_mat = np.linalg.svd(design, full_matrices=False)
    tol = max(design.shape) * float(np.finfo(np.float64).eps) * float(s_vals[0])
    inv_s2 = np.where(s_vals > tol, 1.0 / (s_vals * s_vals), 0.0)
    xtx_inv = (vt_mat.T * inv_s2) @ vt_mat
    cov_hc = xtx_inv @ omega @ xtx_inv
    var_c1 = max(float(cov_hc[1, 1]), 1e-18)
    t_stat = float(coeffs[1]) / math.sqrt(var_c1)
    p_val = float(2.0 * stats.norm.sf(abs(t_stat)))
    return t_stat, p_val


def _score_predictions(
    *,
    y_test: FloatArray,
    y_pred: FloatArray,
    benchmark_mean: float,
    horizon_buckets: int,
) -> tuple[float, float, float, float, float, float]:
    sse = float(np.sum((y_test - y_pred) ** 2))
    sst = float(np.sum((y_test - benchmark_mean) ** 2))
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

    hac_t, hac_p = compute_mincer_zarnowitz_hac_tstat(
        y_test, y_pred, nlags=max(1, horizon_buckets)
    )
    return oos_r2, oos_ic, hit_rate, rmse, hac_t, hac_p


def evaluate_predictor_oos(
    *,
    model_name: str,
    features: FloatArray,
    mid_prices: FloatArray,
    horizon_buckets: int,
    train_fraction: float = 0.60,
    embargo_buckets: int = 0,
) -> HeldOutEvalResult:
    """Evaluate linear predictability strictly out-of-sample with zero target overlap.

    Training uses buckets ``0 .. split_idx - horizon - embargo - 1`` so every training
    target ``mid[t + h] - mid[t]`` resolves strictly prior to ``split_idx``.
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
    if embargo_buckets < 0:
        raise ValueError("embargo_buckets must be >= 0.")
    if not (0.2 <= train_fraction <= 0.85):
        raise ValueError("train_fraction must be between 0.20 and 0.85.")

    n_total = mids.size
    split_idx = int(n_total * train_fraction)
    train_end = split_idx - horizon_buckets - embargo_buckets
    test_start = split_idx
    test_end = n_total - horizon_buckets

    if train_end < 20 or (test_end - test_start) < 20:
        raise ValueError("Insufficient sample size for purged train/test predictive split.")

    y_all = mids[horizon_buckets:] - mids[:-horizon_buckets]
    x_train = feat[:train_end]
    y_train = y_all[:train_end]
    x_test = feat[test_start:test_end]
    y_test = y_all[test_start:test_end]

    coeffs = _fit_linear_ols(x_train, y_train)
    y_pred = _predict_linear_ols(x_test, coeffs)

    oos_r2, oos_ic, hit_rate, rmse, hac_t, hac_p = _score_predictions(
        y_test=y_test,
        y_pred=y_pred,
        benchmark_mean=float(np.mean(y_train)),
        horizon_buckets=horizon_buckets,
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
        hac_t_stat=hac_t,
        hac_p_value=hac_p,
    )


def evaluate_walk_forward_oos(
    *,
    model_name: str,
    features: FloatArray,
    mid_prices: FloatArray,
    horizon_buckets: int,
    initial_train_buckets: int = 160,
    test_window_buckets: int = 40,
    embargo_buckets: int = 2,
) -> WalkForwardEvalResult:
    """Run purged & embargoed expanding walk-forward evaluation across chronological folds."""
    feat = np.asarray(features, dtype=np.float64)
    if feat.ndim == 1:
        feat = feat[:, np.newaxis]
    mids = np.asarray(mid_prices, dtype=np.float64)
    if feat.shape[0] != mids.size:
        raise ValueError("features and mid_prices must share bucket count.")
    if horizon_buckets < 1 or embargo_buckets < 0:
        raise ValueError("horizon_buckets must be >= 1 and embargo_buckets >= 0.")

    n_total = mids.size
    max_target_idx = n_total - horizon_buckets
    if initial_train_buckets < 30 or initial_train_buckets + test_window_buckets > max_target_idx:
        raise ValueError("Insufficient observations for expanding walk-forward splits.")

    y_all = mids[horizon_buckets:] - mids[:-horizon_buckets]
    fold_summaries: list[WalkForwardFoldSummary] = []
    oos_preds: list[FloatArray] = []
    oos_trues: list[FloatArray] = []
    oos_bench_means: list[FloatArray] = []

    fold_idx = 0
    test_start = initial_train_buckets
    while test_start + 15 <= max_target_idx:
        train_end = test_start - horizon_buckets - embargo_buckets
        test_end = min(max_target_idx, test_start + test_window_buckets)
        if train_end >= 25:
            x_tr = feat[:train_end]
            y_tr = y_all[:train_end]
            x_te = feat[test_start:test_end]
            y_te = y_all[test_start:test_end]

            coeffs = _fit_linear_ols(x_tr, y_tr)
            y_pr = _predict_linear_ols(x_te, coeffs)
            tr_mean = float(np.mean(y_tr))
            r2_f, ic_f, _, _, _, _ = _score_predictions(
                y_test=y_te,
                y_pred=y_pr,
                benchmark_mean=tr_mean,
                horizon_buckets=horizon_buckets,
            )
            fold_summaries.append(
                WalkForwardFoldSummary(
                    fold_index=fold_idx,
                    n_train=int(y_tr.size),
                    test_start_idx=test_start,
                    test_end_idx=test_end,
                    oos_r2=r2_f,
                    oos_ic=ic_f,
                )
            )
            oos_preds.append(y_pr)
            oos_trues.append(y_te)
            oos_bench_means.append(np.full(y_te.size, tr_mean, dtype=np.float64))
            fold_idx += 1
        test_start = test_end

    if not fold_summaries:
        raise ValueError("No valid walk-forward folds constructed.")

    all_true = np.concatenate(oos_trues)
    all_pred = np.concatenate(oos_preds)
    all_bench = np.concatenate(oos_bench_means)

    sse = float(np.sum((all_true - all_pred) ** 2))
    sst = float(np.sum((all_true - all_bench) ** 2))
    agg_r2 = 1.0 - (sse / max(sst, 1e-18))
    rmse = math.sqrt(sse / max(all_true.size, 1))
    agg_ic = (
        0.0
        if (float(np.std(all_pred)) < 1e-15 or float(np.std(all_true)) < 1e-15)
        else float(np.corrcoef(all_true, all_pred)[0, 1])
    )
    nz = np.abs(all_true) > 1e-12
    hit = float(np.mean(np.sign(all_pred[nz]) == np.sign(all_true[nz]))) if np.any(nz) else 0.0
    hac_t, hac_p = compute_mincer_zarnowitz_hac_tstat(
        all_true, all_pred, nlags=max(1, horizon_buckets)
    )

    return WalkForwardEvalResult(
        model_name=model_name,
        horizon_buckets=horizon_buckets,
        embargo_buckets=embargo_buckets,
        n_folds=len(fold_summaries),
        total_oos_samples=int(all_true.size),
        oos_r2=agg_r2,
        oos_ic=agg_ic,
        directional_hit_rate=hit,
        rmse=rmse,
        hac_t_stat=hac_t,
        hac_p_value=hac_p,
        folds=tuple(fold_summaries),
    )


def evaluate_execution_feasibility(
    *,
    model_name: str,
    features: FloatArray,
    mid_prices: FloatArray,
    spreads: FloatArray,
    horizon_buckets: int,
    delay_buckets: int = 0,
    tick_size: float = 0.01,
    initial_train_buckets: int = 160,
    test_window_buckets: int = 40,
    embargo_buckets: int = 2,
    signal_quantiles: tuple[tuple[str, float], ...] = (
        ("all_100pct", 0.0),
        ("top_50pct", 0.50),
        ("top_20pct", 0.80),
        ("top_10pct", 0.90),
        ("top_5pct", 0.95),
    ),
) -> tuple[ExecutionFeasibilitySlice, ...]:
    """Exploratory check translating OOS OFI forecasts into ticks vs. prevailing spread.

    Signal strength thresholds are calibrated strictly on in-sample training predictions
    prior to each purged/embargoed walk-forward fold (zero OOS threshold leakage), and
    prevailing spread is measured at the assumed execution bucket ``t + delay_buckets``.
    Explicitly NOT a fill or PnL simulator (passive queue priority & adverse selection unmodeled).
    """
    feat = np.asarray(features, dtype=np.float64)
    if feat.ndim == 1:
        feat = feat[:, np.newaxis]
    mids = np.asarray(mid_prices, dtype=np.float64)
    sprs = np.asarray(spreads, dtype=np.float64)
    if feat.shape[0] != mids.size or sprs.size != mids.size:
        raise ValueError("features, mid_prices, and spreads must share bucket count.")
    if horizon_buckets < 1 or delay_buckets < 0 or embargo_buckets < 0 or tick_size <= 0.0:
        raise ValueError("Invalid horizon, delay, embargo, or tick_size.")

    total_offset = delay_buckets + horizon_buckets
    max_target_idx = mids.size - total_offset
    if initial_train_buckets < 30 or initial_train_buckets + test_window_buckets > max_target_idx:
        raise ValueError("Insufficient observations for execution-feasibility walk-forward.")

    y_all = mids[total_offset:] - mids[delay_buckets : mids.size - horizon_buckets]
    tier_preds: dict[str, list[FloatArray]] = {name: [] for name, _ in signal_quantiles}
    tier_reals: dict[str, list[FloatArray]] = {name: [] for name, _ in signal_quantiles}
    tier_sprs: dict[str, list[FloatArray]] = {name: [] for name, _ in signal_quantiles}

    test_start = initial_train_buckets
    while test_start + 15 <= max_target_idx:
        train_end = test_start - total_offset - embargo_buckets
        test_end = min(max_target_idx, test_start + test_window_buckets)
        if train_end >= 25:
            x_tr = feat[:train_end]
            y_tr = y_all[:train_end]
            x_te = feat[test_start:test_end]
            y_te = y_all[test_start:test_end]
            s_te = sprs[test_start + delay_buckets : test_end + delay_buckets]

            coeffs = _fit_linear_ols(x_tr, y_tr)
            y_pr_tr = _predict_linear_ols(x_tr, coeffs)
            y_pr_te = _predict_linear_ols(x_te, coeffs)
            abs_tr = np.abs(y_pr_tr)
            abs_te = np.abs(y_pr_te)

            for name, q in signal_quantiles:
                thresh = 0.0 if q <= 0.0 else float(np.quantile(abs_tr, q))
                sel = (abs_te >= thresh) & np.isfinite(s_te) & np.isfinite(y_te)
                if np.any(sel):
                    tier_preds[name].append(y_pr_te[sel])
                    tier_reals[name].append(y_te[sel])
                    tier_sprs[name].append(s_te[sel])
        test_start = test_end

    out: list[ExecutionFeasibilitySlice] = []
    for name, q in signal_quantiles:
        if not tier_preds[name]:
            continue
        p_vec = np.concatenate(tier_preds[name])
        r_vec = np.concatenate(tier_reals[name])
        s_vec = np.concatenate(tier_sprs[name])
        signs = np.sign(p_vec)
        signed_real = signs * r_vec
        nz = (np.abs(r_vec) > 1e-12) & (signs != 0.0)
        hit = float(np.mean(signs[nz] == np.sign(r_vec[nz]))) if np.any(nz) else 0.0
        mean_abs_pred = float(np.mean(np.abs(p_vec)))
        mean_signed_real = float(np.mean(signed_real))
        mean_spr_ticks = float(np.mean(s_vec)) / tick_size
        mean_half_ticks = 0.5 * mean_spr_ticks
        real_ticks = mean_signed_real / tick_size
        out.append(
            ExecutionFeasibilitySlice(
                model_name=model_name,
                horizon_buckets=horizon_buckets,
                delay_buckets=delay_buckets,
                signal_tier=name,
                min_abs_pred_quantile=q,
                n_signals=int(p_vec.size),
                mean_forecast_abs_usd=mean_abs_pred,
                mean_forecast_abs_ticks=mean_abs_pred / tick_size,
                mean_realized_signed_usd=mean_signed_real,
                mean_realized_signed_ticks=real_ticks,
                directional_hit_rate=hit,
                mean_spread_ticks=mean_spr_ticks,
                mean_half_spread_ticks=mean_half_ticks,
                net_vs_half_spread_ticks=real_ticks - mean_half_ticks,
            )
        )
    return tuple(out)
