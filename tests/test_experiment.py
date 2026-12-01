"""Held-out OOS predictive evaluation and synthetic shock/no-shock scenario tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from microstructure.evaluation.plots import render_ofi_experiment_svg
from microstructure.evaluation.predictive import evaluate_predictor_oos
from microstructure.flow.baselines import compute_signed_trade_volume_imbalance
from microstructure.flow.ofi import aggregate_ofi_buckets
from microstructure.simulation.synthetic_lob import simulate_lob_stream


def test_controlled_shock_stream_predictability_on_held_out_test() -> None:
    stream = simulate_lob_stream(n_buckets=400, bucket_size=15, shock_strength=0.65, seed=42)
    assert len(stream.snapshots) == len(stream.events) + 1

    buckets = aggregate_ofi_buckets(stream.snapshots, bucket_size=15, max_levels=5)
    tvi = compute_signed_trade_volume_imbalance(stream.events, bucket_size=15)

    res_l1 = evaluate_predictor_oos(
        model_name="ofi_l1",
        features=buckets.ofi_l1,
        mid_prices=buckets.mid_end,
        horizon_buckets=1,
        train_fraction=0.60,
    )
    res_ml = evaluate_predictor_oos(
        model_name="ofi_multilevel_k3",
        features=buckets.ofi_levels[:, :3],
        mid_prices=buckets.mid_end,
        horizon_buckets=1,
        train_fraction=0.60,
    )
    res_tv = evaluate_predictor_oos(
        model_name="signed_trade_volume_baseline",
        features=tvi,
        mid_prices=buckets.mid_end,
        horizon_buckets=1,
        train_fraction=0.60,
    )

    assert res_l1.n_train + 1 + res_l1.n_test == 400 - 1  # purge gap of 1 bucket verified
    assert res_l1.oos_r2 > 0.05
    assert res_ml.oos_r2 > 0.05
    assert res_l1.oos_ic > 0.20
    # Ensure baseline runs cleanly on exact same held-out window
    assert res_tv.n_test == res_l1.n_test


def test_no_shock_balanced_control_has_near_zero_predictability() -> None:
    stream = simulate_lob_stream(n_buckets=400, bucket_size=15, shock_strength=0.0, seed=108)
    buckets = aggregate_ofi_buckets(stream.snapshots, bucket_size=15, max_levels=5)

    res_l1 = evaluate_predictor_oos(
        model_name="ofi_l1",
        features=buckets.ofi_l1,
        mid_prices=buckets.mid_end,
        horizon_buckets=1,
        train_fraction=0.60,
    )
    res_ml = evaluate_predictor_oos(
        model_name="ofi_multilevel_k3",
        features=buckets.ofi_levels[:, :3],
        mid_prices=buckets.mid_end,
        horizon_buckets=1,
        train_fraction=0.60,
    )
    assert res_l1.oos_r2 < 0.04
    assert res_ml.oos_r2 < 0.04


def test_simulation_reproducibility_and_svg_rendering(tmp_path: Path) -> None:
    s1 = simulate_lob_stream(n_buckets=80, bucket_size=10, shock_strength=0.5, seed=7)
    s2 = simulate_lob_stream(n_buckets=80, bucket_size=10, shock_strength=0.5, seed=7)
    assert s1.events == s2.events
    assert s1.snapshots == s2.snapshots

    b = aggregate_ofi_buckets(s1.snapshots, bucket_size=10, max_levels=3)
    res = evaluate_predictor_oos(
        model_name="ofi_l1",
        features=b.ofi_l1,
        mid_prices=b.mid_end,
        horizon_buckets=1,
        train_fraction=0.60,
    )
    svg = render_ofi_experiment_svg(
        mid_test=b.mid_end[48:],
        cum_ofi_l1_test=np.cumsum(b.ofi_l1[48:]),
        eval_results=[res],
        title="Test",
        subtitle="Sub",
        output_path=tmp_path / "ofi.svg",
    )
    assert svg.exists()
    assert "<svg" in svg.read_text(encoding="utf-8")
