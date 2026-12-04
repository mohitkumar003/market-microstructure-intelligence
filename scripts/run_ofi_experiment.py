"""Run reproducible synthetic LOB & OFI short-horizon predictability experiments."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np

from microstructure.evaluation.plots import render_ofi_experiment_svg
from microstructure.evaluation.predictive import HeldOutEvalResult, evaluate_predictor_oos
from microstructure.flow.baselines import compute_signed_trade_volume_imbalance
from microstructure.flow.ofi import aggregate_ofi_buckets
from microstructure.simulation.synthetic_lob import simulate_lob_stream


def _run_scenario(
    *,
    name: str,
    shock_strength: float,
    seed: int,
    fig_path: Path,
    title: str,
) -> list[dict[str, object]]:
    n_buckets = 400
    bucket_size = 15
    train_fraction = 0.60
    horizons = (1, 3, 5)

    stream = simulate_lob_stream(
        n_buckets=n_buckets,
        bucket_size=bucket_size,
        shock_strength=shock_strength,
        max_levels=5,
        seed=seed,
    )
    ofi_buckets = aggregate_ofi_buckets(stream.snapshots, bucket_size=bucket_size, max_levels=5)
    tvi_baseline = compute_signed_trade_volume_imbalance(stream.events, bucket_size=bucket_size)

    evals: list[HeldOutEvalResult] = []
    for h in horizons:
        evals.append(
            evaluate_predictor_oos(
                model_name="ofi_l1",
                features=ofi_buckets.ofi_l1,
                mid_prices=ofi_buckets.mid_end,
                horizon_buckets=h,
                train_fraction=train_fraction,
            )
        )
        evals.append(
            evaluate_predictor_oos(
                model_name="ofi_multilevel_k3",
                features=ofi_buckets.ofi_levels[:, :3],
                mid_prices=ofi_buckets.mid_end,
                horizon_buckets=h,
                train_fraction=train_fraction,
            )
        )
        evals.append(
            evaluate_predictor_oos(
                model_name="signed_trade_volume_baseline",
                features=tvi_baseline,
                mid_prices=ofi_buckets.mid_end,
                horizon_buckets=h,
                train_fraction=train_fraction,
            )
        )

    split_idx = int(n_buckets * train_fraction)
    mid_test = ofi_buckets.mid_end[split_idx:]
    cum_ofi_test = np.cumsum(ofi_buckets.ofi_l1[split_idx:])

    h1_l1 = next(r for r in evals if r.model_name == "ofi_l1" and r.horizon_buckets == 1)
    h1_ml = next(
        r for r in evals if r.model_name == "ofi_multilevel_k3" and r.horizon_buckets == 1
    )
    h1_tv = next(
        r
        for r in evals
        if r.model_name == "signed_trade_volume_baseline" and r.horizon_buckets == 1
    )
    render_ofi_experiment_svg(
        mid_test=mid_test,
        cum_ofi_l1_test=cum_ofi_test,
        eval_results=evals,
        title=title,
        subtitle=(
            f"Held-Out h=1 OOS R2: Multi-Level={h1_ml.oos_r2:.3f}, "
            f"L1 OFI={h1_l1.oos_r2:.3f}, Trade-Vol Baseline={h1_tv.oos_r2:.3f}"
        ),
        output_path=fig_path,
    )

    records: list[dict[str, object]] = []
    for r in evals:
        d = asdict(r)
        d["scenario"] = name
        d["oos_r2"] = round(r.oos_r2, 4)
        d["oos_ic"] = round(r.oos_ic, 4)
        d["directional_hit_rate"] = round(r.directional_hit_rate, 4)
        d["rmse"] = round(r.rmse, 5)
        d["hac_t_stat"] = round(r.hac_t_stat, 2)
        d["hac_p_value"] = round(r.hac_p_value, 4)
        records.append(d)
    return records


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    fig_dir = repo_root / "docs" / "figures"

    shock_records = _run_scenario(
        name="controlled_order_flow_shocks",
        shock_strength=0.65,
        seed=42,
        fig_path=fig_dir / "ofi_controlled_shock.svg",
        title="Synthetic LOB: Controlled Order-Flow Shocks (Held-Out Test)",
    )
    noshock_records = _run_scenario(
        name="no_shock_balanced_control",
        shock_strength=0.0,
        seed=108,
        fig_path=fig_dir / "ofi_no_shock_control.svg",
        title="Synthetic LOB: No-Shock Balanced Control (Held-Out Test)",
    )

    summary = shock_records + noshock_records
    out_json = repo_root / "docs" / "synthetic_ofi_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    logger = logging.getLogger(__name__)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Wrote synthetic OFI summary to %s", out_json)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
