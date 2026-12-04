"""Replay public LOBSTER AAPL sample data: walk-forward OFI, HAC stats, detectors, benchmark."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from microstructure.data.lobster import download_lobster_sample, load_lobster_csv_pair
from microstructure.detectors.events import (
    EventStudyHorizonStats,
    apply_bh_fdr_correction,
    detect_l2_microstructure_events,
    evaluate_detection_event_study,
    fit_predict_isolation_forest,
)
from microstructure.evaluation.plots import render_ofi_experiment_svg
from microstructure.evaluation.predictive import HeldOutEvalResult, evaluate_walk_forward_oos
from microstructure.flow.baselines import compute_signed_trade_volume_imbalance
from microstructure.flow.ofi import aggregate_ofi_buckets

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    raw_dir = repo_root / "data" / "raw" / "lobster"

    msg_csv, book_csv = download_lobster_sample(raw_dir)
    logger.info("Loading public AAPL 2012-06-21 LOBSTER sample (first 50,000 valid events)")
    dataset = load_lobster_csv_pair(msg_csv, book_csv, n_levels=5, max_rows=50_000)

    bucket_size = 25
    t0 = time.perf_counter()
    buckets = aggregate_ofi_buckets(dataset.snapshots, bucket_size=bucket_size, max_levels=5)
    tvi = compute_signed_trade_volume_imbalance(
        dataset.events,
        bucket_size=bucket_size,
        pre_trade_snapshots=dataset.snapshots[:-1],
    )
    det_flags = detect_l2_microstructure_events(dataset.events, dataset.snapshots)
    elapsed_s = max(time.perf_counter() - t0, 1e-6)
    throughput_eps = len(dataset.events) / elapsed_s
    logger.info(
        "Processed %d real ITCH events into %d buckets in %.3fs (%.0f events/sec)",
        len(dataset.events),
        buckets.ofi_l1.size,
        elapsed_s,
        throughput_eps,
    )

    horizons = (1, 3, 5)
    wf_records: list[dict[str, object]] = []
    svg_evals: list[HeldOutEvalResult] = []
    n_buckets = buckets.ofi_l1.size
    init_train = int(n_buckets * 0.50)
    test_win = max(60, int(n_buckets * 0.12))

    feature_specs = [
        ("ofi_l1", buckets.ofi_l1),
        ("ofi_norm_k3", buckets.ofi_normalized_levels[:, :3]),
        ("ofi_multilevel_k3", buckets.ofi_levels[:, :3]),
        ("signed_trade_volume_baseline", tvi),
    ]
    for h in horizons:
        for model_name, feat in feature_specs:
            wf = evaluate_walk_forward_oos(
                model_name=model_name,
                features=feat,
                mid_prices=buckets.mid_end,
                horizon_buckets=h,
                initial_train_buckets=init_train,
                test_window_buckets=test_win,
                embargo_buckets=2,
            )
            wf_records.append(
                {
                    "model_name": wf.model_name,
                    "horizon_buckets": wf.horizon_buckets,
                    "n_folds": wf.n_folds,
                    "total_oos_samples": wf.total_oos_samples,
                    "oos_r2": round(wf.oos_r2, 4),
                    "oos_ic": round(wf.oos_ic, 4),
                    "directional_hit_rate": round(wf.directional_hit_rate, 4),
                    "rmse": round(wf.rmse, 5),
                    "hac_t_stat": round(wf.hac_t_stat, 2),
                    "hac_p_value": round(wf.hac_p_value, 4),
                }
            )
            if model_name in ("ofi_l1", "ofi_multilevel_k3", "signed_trade_volume_baseline"):
                svg_evals.append(
                    HeldOutEvalResult(
                        model_name=model_name,
                        horizon_buckets=h,
                        n_train=init_train,
                        n_test=wf.total_oos_samples,
                        oos_r2=wf.oos_r2,
                        oos_ic=wf.oos_ic,
                        directional_hit_rate=wf.directional_hit_rate,
                        rmse=wf.rmse,
                        hac_t_stat=wf.hac_t_stat,
                        hac_p_value=wf.hac_p_value,
                    )
                )

    # Event studies for L2 rule detectors (jointly BH-FDR adjusted across all 8 tests)
    raw_studies: list[EventStudyHorizonStats] = []
    for det_name, mask in (
        ("large_trade_sweep", det_flags.large_trade_sweep),
        ("touch_depletion", det_flags.touch_depletion),
        ("absorption_candidate", det_flags.absorption_candidate),
        ("passive_replenishment_candidate", det_flags.passive_replenishment_candidate),
    ):
        raw_studies.extend(
            evaluate_detection_event_study(
                detector_name=det_name,
                flags=mask,
                snapshots=dataset.snapshots,
                horizons=(1, 10),
                directional_signs=det_flags.directional_signs,
            )
        )
    detector_studies = [asdict(stat) for stat in apply_bh_fdr_correction(raw_studies)]

    # Intraday regime sensitivity across Open, Midday, Close of AAPL 2012-06-21
    intraday_sensitivity: list[dict[str, object]] = []
    for slice_name, s_row in (
        ("open_0_50k", 0),
        ("midday_100k_150k", 100_000),
        ("close_250k_300k", 250_000),
    ):
        sl_ds = load_lobster_csv_pair(
            msg_csv, book_csv, n_levels=5, start_row=s_row, max_rows=50_000
        )
        sl_b = aggregate_ofi_buckets(sl_ds.snapshots, bucket_size=bucket_size, max_levels=5)
        sl_tvi = compute_signed_trade_volume_imbalance(
            sl_ds.events, bucket_size=bucket_size, pre_trade_snapshots=sl_ds.snapshots[:-1]
        )
        sl_nb = sl_b.ofi_l1.size
        for m_name, m_feat in (
            ("ofi_l1", sl_b.ofi_l1),
            ("ofi_norm_k3", sl_b.ofi_normalized_levels[:, :3]),
            ("signed_trade_volume_baseline", sl_tvi),
        ):
            sl_wf = evaluate_walk_forward_oos(
                model_name=m_name,
                features=m_feat,
                mid_prices=sl_b.mid_end,
                horizon_buckets=1,
                initial_train_buckets=int(sl_nb * 0.50),
                test_window_buckets=max(60, int(sl_nb * 0.12)),
                embargo_buckets=2,
            )
            intraday_sensitivity.append(
                {
                    "intraday_window": slice_name,
                    "model_name": m_name,
                    "horizon_buckets": 1,
                    "oos_r2": round(sl_wf.oos_r2, 4),
                    "hac_t_stat": round(sl_wf.hac_t_stat, 2),
                }
            )

    # Out-of-sample IsolationForest over bucket microstructure features
    depletion_buckets = np.array(
        [
            float(np.sum(det_flags.touch_depletion[b * bucket_size : (b + 1) * bucket_size]))
            for b in range(n_buckets)
        ],
        dtype=np.float64,
    )
    iso_features = np.column_stack(
        [
            np.abs(buckets.ofi_l1),
            buckets.ofi_normalized_levels[:, 0],
            np.abs(tvi),
            buckets.spread_end,
            depletion_buckets,
        ]
    )
    iso_res = fit_predict_isolation_forest(
        feature_matrix=iso_features,
        train_end_idx=init_train,
        contamination=0.05,
    )

    split_idx = init_train
    h1_l1 = next(r for r in svg_evals if r.model_name == "ofi_l1" and r.horizon_buckets == 1)
    h1_ml = next(
        r for r in svg_evals if r.model_name == "ofi_multilevel_k3" and r.horizon_buckets == 1
    )
    h1_tv = next(
        r
        for r in svg_evals
        if r.model_name == "signed_trade_volume_baseline" and r.horizon_buckets == 1
    )
    render_ofi_experiment_svg(
        mid_test=buckets.mid_end[split_idx:],
        cum_ofi_l1_test=np.cumsum(buckets.ofi_l1[split_idx:]),
        eval_results=svg_evals,
        title="Public LOBSTER AAPL (2012-06-21): Walk-Forward OFI vs. Trade Baseline",
        subtitle=(
            f"OOS h=1 R2: Multi-Level={h1_ml.oos_r2:.3f}, L1 OFI={h1_l1.oos_r2:.3f} "
            f"(HAC t={h1_l1.hac_t_stat:.2f}), Trade-Vol={h1_tv.oos_r2:.3f}"
        ),
        output_path=repo_root / "docs" / "figures" / "ofi_public_lobster_aapl.svg",
    )

    summary = {
        "data_source": dataset.source_description,
        "scope_note": "Single AAPL equity trading day (2012-06-21); not broad multi-asset proof.",
        "n_events": len(dataset.events),
        "bucket_size_events": bucket_size,
        "n_buckets": n_buckets,
        "benchmark_elapsed_seconds": round(elapsed_s, 3),
        "benchmark_throughput_events_per_sec": round(throughput_eps, 1),
        "walk_forward_results": wf_records,
        "intraday_sensitivity_h1": intraday_sensitivity,
        "detector_event_studies": detector_studies,
        "isolation_forest_oos": {
            "n_train_buckets": iso_res.train_end_idx,
            "n_test_buckets": int(iso_res.anomaly_flags_test.size),
            "n_test_anomalies_flagged": int(np.sum(iso_res.anomaly_flags_test)),
        },
    }
    out_json = repo_root / "docs" / "public_lobster_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved public LOBSTER study summary to %s", out_json)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
