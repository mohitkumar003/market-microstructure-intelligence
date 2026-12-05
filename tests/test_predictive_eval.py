"""Tests for purged walk-forward OOS evaluation, embargoing, and Newey-West HAC stats."""

from __future__ import annotations

import numpy as np
import pytest

from microstructure.evaluation.predictive import (
    compute_mincer_zarnowitz_hac_tstat,
    evaluate_execution_feasibility,
    evaluate_predictor_oos,
    evaluate_walk_forward_oos,
)
from microstructure.flow.ofi import aggregate_ofi_buckets
from microstructure.simulation.synthetic_lob import simulate_lob_stream


def test_walk_forward_purged_embargoed_eval_on_shock_vs_noshock() -> None:
    shock = simulate_lob_stream(n_buckets=400, bucket_size=15, shock_strength=0.65, seed=42)
    b_shock = aggregate_ofi_buckets(shock.snapshots, bucket_size=15, max_levels=5)

    wf_shock = evaluate_walk_forward_oos(
        model_name="ofi_l1",
        features=b_shock.ofi_l1,
        mid_prices=b_shock.mid_end,
        horizon_buckets=3,
        initial_train_buckets=160,
        test_window_buckets=40,
        embargo_buckets=2,
    )
    assert wf_shock.n_folds >= 4
    assert wf_shock.oos_r2 > 0.05
    assert wf_shock.hac_t_stat > 2.0
    assert wf_shock.hac_p_value < 0.05
    assert wf_shock.folds[0].n_train == 160 - 3 - 2  # verified purge + embargo gap

    # Falsification control: symmetric balanced stream yields insignificant HAC t-stat
    ctrl = simulate_lob_stream(n_buckets=400, bucket_size=15, shock_strength=0.0, seed=108)
    b_ctrl = aggregate_ofi_buckets(ctrl.snapshots, bucket_size=15, max_levels=5)
    wf_ctrl = evaluate_walk_forward_oos(
        model_name="ofi_l1",
        features=b_ctrl.ofi_l1,
        mid_prices=b_ctrl.mid_end,
        horizon_buckets=3,
        initial_train_buckets=160,
        test_window_buckets=40,
        embargo_buckets=2,
    )
    assert abs(wf_ctrl.hac_t_stat) < 1.96
    assert wf_ctrl.oos_r2 < 0.03


def test_newey_west_hac_shrinks_tstat_under_overlapping_autocorrelation() -> None:
    rng = np.random.default_rng(7)
    n = 300
    # Persistent regressor + overlapping MA(4) errors -> positive score autocorrelation x_t * u_t
    x_raw = rng.normal(size=n)
    x = np.convolve(x_raw, np.ones(4), mode="same")
    eps_iid = rng.normal(size=n)
    u = np.convolve(eps_iid, np.ones(5), mode="same")
    y = 0.25 * x + u

    design = np.column_stack([np.ones(n), x])
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    resid = y - design @ beta
    s2 = float(np.dot(resid, resid)) / (n - 2)
    naive_se = float(np.sqrt(np.linalg.inv(design.T @ design)[1, 1] * s2))
    naive_t = float(beta[1]) / naive_se

    hac_t_lag0, _ = compute_mincer_zarnowitz_hac_tstat(y, x, nlags=0)
    hac_t_lag5, _ = compute_mincer_zarnowitz_hac_tstat(y, x, nlags=5)
    assert abs(hac_t_lag5) < abs(naive_t)
    assert abs(hac_t_lag5) < abs(hac_t_lag0)


def test_embargo_and_validation_errors() -> None:
    with pytest.raises(ValueError, match="embargo_buckets"):
        evaluate_predictor_oos(
            model_name="bad",
            features=np.zeros(100),
            mid_prices=np.zeros(100),
            horizon_buckets=1,
            embargo_buckets=-1,
        )


def test_execution_feasibility_reports_ticks_spread_and_delay_sensitivity() -> None:
    shock = simulate_lob_stream(n_buckets=400, bucket_size=15, shock_strength=0.65, seed=42)
    b = aggregate_ofi_buckets(shock.snapshots, bucket_size=15, max_levels=5)

    res_d0 = evaluate_execution_feasibility(
        model_name="ofi_norm_k3",
        features=b.ofi_normalized_levels[:, :3],
        mid_prices=b.mid_end,
        spreads=b.spread_end,
        horizon_buckets=1,
        delay_buckets=0,
        tick_size=0.01,
        initial_train_buckets=160,
        test_window_buckets=40,
    )
    res_d1 = evaluate_execution_feasibility(
        model_name="ofi_norm_k3",
        features=b.ofi_normalized_levels[:, :3],
        mid_prices=b.mid_end,
        spreads=b.spread_end,
        horizon_buckets=1,
        delay_buckets=1,
        tick_size=0.01,
        initial_train_buckets=160,
        test_window_buckets=40,
    )
    assert len(res_d0) == 5
    assert res_d0[0].is_fill_simulator is False
    assert res_d0[-1].n_signals <= res_d0[0].n_signals
    # Top-5% conditional forecasts carry larger magnitude than unconditional mean
    assert res_d0[-1].mean_forecast_abs_ticks > res_d0[0].mean_forecast_abs_ticks
    assert res_d0[0].net_vs_half_spread_ticks == pytest.approx(
        res_d0[0].mean_realized_signed_ticks - res_d0[0].mean_half_spread_ticks
    )
    assert len(res_d1) == 5


def test_hac_tstat_extreme_tail_uses_survival_function_without_underflow() -> None:
    from scipy import stats

    rng = np.random.default_rng(123)
    x = rng.normal(0.0, 1.0, size=500)
    y = 2.0 * x + rng.normal(0.0, 2.5, size=500)
    t_val, p_val = compute_mincer_zarnowitz_hac_tstat(y, x, nlags=2)
    assert 10.0 < t_val < 30.0
    assert p_val > 0.0
    assert p_val == pytest.approx(float(2.0 * stats.norm.sf(abs(t_val))), rel=1e-12)


def test_execution_feasibility_measures_spread_at_execution_delay() -> None:
    rng = np.random.default_rng(9)
    n = 260
    feat = rng.normal(0.0, 1.0, size=n)
    mids = 100.0 + np.cumsum(0.02 * feat + rng.normal(0.0, 0.01, size=n))
    # Put 0.02 spread everywhere except odd indices >= 161 have 0.50:
    spreads_custom = np.full(n, 0.02, dtype=np.float64)
    spreads_custom[161::2] = 0.50
    # Wait: filter strictly to even test bars by setting |feat| high on even and 0 on odd in OOS
    feat_gated = feat.copy()
    feat_gated[161::2] = 0.0
    res_d0 = evaluate_execution_feasibility(
        model_name="ofi_norm_k3",
        features=feat_gated,
        mid_prices=mids,
        spreads=spreads_custom,
        horizon_buckets=1,
        delay_buckets=0,
        tick_size=0.01,
        initial_train_buckets=160,
        test_window_buckets=40,
        embargo_buckets=2,
    )
    res_d1 = evaluate_execution_feasibility(
        model_name="ofi_norm_k3",
        features=feat_gated,
        mid_prices=mids,
        spreads=spreads_custom,
        horizon_buckets=1,
        delay_buckets=1,
        tick_size=0.01,
        initial_train_buckets=160,
        test_window_buckets=40,
        embargo_buckets=2,
    )
    top10_d0 = next(s for s in res_d0 if s.signal_tier == "top_10pct")
    top10_d1 = next(s for s in res_d1 if s.signal_tier == "top_10pct")
    assert top10_d0.mean_spread_ticks == pytest.approx(2.0)
    assert top10_d1.mean_spread_ticks == pytest.approx(50.0)
