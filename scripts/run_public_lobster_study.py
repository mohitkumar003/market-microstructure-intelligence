"""Replay public LOBSTER AAPL sample data: walk-forward OFI, clock-time & feasibility."""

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
    evaluate_large_trade_threshold_sensitivity,
    fit_predict_isolation_forest,
)
from microstructure.evaluation.plots import render_ofi_experiment_svg
from microstructure.evaluation.predictive import (
    HeldOutEvalResult,
    evaluate_execution_feasibility,
    evaluate_walk_forward_oos,
)
from microstructure.flow.baselines import (
    compute_signed_trade_volume_imbalance,
    compute_signed_trade_volume_time_buckets,
)
from microstructure.flow.ofi import aggregate_ofi_buckets, aggregate_ofi_time_buckets
from microstructure.simulation.synthetic_lob import simulate_lob_stream

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def _stage_bench(name: str, n_events: int, elapsed_s: float) -> dict[str, object]:
    safe_s = max(elapsed_s, 1e-6)
    return {
        "stage": name,
        "n_events": n_events,
        "elapsed_seconds": round(safe_s, 4),
        "events_per_sec": round(float(n_events) / safe_s, 1),
    }


def _round_study(stat: EventStudyHorizonStats) -> dict[str, object]:
    return {
        "detector_name": stat.detector_name,
        "horizon": stat.horizon,
        "n_events_raw": stat.n_events_raw,
        "n_events_declustered": stat.n_events_declustered,
        "n_baseline": stat.n_baseline,
        "hypothesis_role": stat.hypothesis_role,
        "background_mode": stat.background_mode,
        "mean_signed_mid_move": round(stat.mean_signed_mid_move, 6),
        "signed_ci_low": round(stat.signed_ci_low, 6),
        "signed_ci_high": round(stat.signed_ci_high, 6),
        "signed_t_stat": round(stat.signed_t_stat, 3),
        "signed_p_value": float(f"{stat.signed_p_value:.3e}"),
        "signed_hac_t_stat": round(stat.signed_hac_t_stat, 3),
        "signed_hac_p_value": float(f"{stat.signed_hac_p_value:.3e}"),
        "signed_fdr_q_value": float(f"{stat.signed_fdr_q_value:.3e}"),
        "mean_abs_mid_move": round(stat.mean_abs_mid_move, 6),
        "baseline_abs_mid_move": round(stat.baseline_abs_mid_move, 6),
        "abs_declustered_t_stat": round(stat.abs_declustered_t_stat, 3),
        "abs_declustered_p_value": float(f"{stat.abs_declustered_p_value:.3e}"),
        "abs_hac_t_stat": round(stat.abs_hac_t_stat, 3),
        "abs_hac_p_value": float(f"{stat.abs_hac_p_value:.3e}"),
        "abs_fdr_q_value": float(f"{stat.abs_fdr_q_value:.3e}"),
        "mean_spread_change": round(stat.mean_spread_change, 6),
        "baseline_spread_change": round(stat.baseline_spread_change, 6),
        "spread_t_stat": round(stat.spread_t_stat, 3),
        "spread_p_value": float(f"{stat.spread_p_value:.3e}"),
        "spread_fdr_q_value": float(f"{stat.spread_fdr_q_value:.3e}"),
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    raw_dir = repo_root / "data" / "raw" / "lobster"
    msg_csv, book_csv = download_lobster_sample(raw_dir)

    with msg_csv.open("r", encoding="utf-8") as f_cnt:
        total_csv_rows = sum(1 for _ in f_cnt)

    # 1. Granular benchmark across distinct pipeline stages on morning 50,000 rows (49,999 events)
    t_parse0 = time.perf_counter()
    dataset = load_lobster_csv_pair(msg_csv, book_csv, n_levels=5, max_rows=50_000)
    t_parse1 = time.perf_counter()

    bucket_size = 25
    t_feat0 = time.perf_counter()
    buckets = aggregate_ofi_buckets(
        dataset.snapshots, bucket_size=bucket_size, max_levels=5, events=dataset.events
    )
    tvi = compute_signed_trade_volume_imbalance(
        dataset.events,
        bucket_size=bucket_size,
        pre_trade_snapshots=dataset.snapshots[:-1],
    )
    t_feat1 = time.perf_counter()

    t_det0 = time.perf_counter()
    det_flags = detect_l2_microstructure_events(dataset.events, dataset.snapshots)
    t_det1 = time.perf_counter()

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
    t_wf0 = time.perf_counter()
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
    t_wf1 = time.perf_counter()

    t_lob0 = time.perf_counter()
    _ = simulate_lob_stream(n_buckets=2000, bucket_size=25, shock_strength=0.65, seed=42)
    t_lob1 = time.perf_counter()

    n_ev = len(dataset.events)
    benchmark_breakdown = [
        _stage_bench("csv_parse_and_object_creation", n_ev, t_parse1 - t_parse0),
        _stage_bench("l2_book_replay_50k_events", 50_000, t_lob1 - t_lob0),
        _stage_bench("feature_computation_preparsed", n_ev, t_feat1 - t_feat0),
        _stage_bench("detector_computation_preparsed", n_ev, t_det1 - t_det0),
        _stage_bench(
            "end_to_end_pipeline_load_feat_det_wf",
            n_ev,
            (t_parse1 - t_parse0) + (t_feat1 - t_feat0) + (t_det1 - t_det0) + (t_wf1 - t_wf0),
        ),
    ]
    logger.info(
        "Benchmarks (%d events): parse=%.3fs, feat=%.3fs, det=%.3fs, e2e=%.3fs, l2_replay=%.3fs",
        n_ev,
        t_parse1 - t_parse0,
        t_feat1 - t_feat0,
        t_det1 - t_det0,
        (t_parse1 - t_parse0) + (t_feat1 - t_feat0) + (t_det1 - t_det0) + (t_wf1 - t_wf0),
        t_lob1 - t_lob0,
    )

    # 2. Exploratory Event Studies (visible Type 4 vs preserved Type 5 hidden, symmetric background)
    detector_masks = (
        ("large_trade_vs_median", det_flags.large_trade_vs_median),
        ("touch_consuming_trade", det_flags.touch_consuming_trade),
        ("touch_depletion", det_flags.touch_depletion),
        ("large_partial_touch_consumption", det_flags.large_partial_touch_consumption),
        ("passive_replenishment_candidate", det_flags.passive_replenishment_candidate),
        ("hidden_inside_spread", det_flags.hidden_inside_spread),
    )
    raw_studies_disjoint: list[EventStudyHorizonStats] = []
    raw_studies_nonov: list[EventStudyHorizonStats] = []
    raw_studies_prev_bg: list[EventStudyHorizonStats] = []
    for det_name, mask in detector_masks:
        raw_studies_disjoint.extend(
            evaluate_detection_event_study(
                detector_name=det_name,
                flags=mask,
                snapshots=dataset.snapshots,
                horizons=(1, 10),
                directional_signs=det_flags.directional_signs,
                background_mode="disjoint",
                hypothesis_role="exploratory",
            )
        )
        raw_studies_nonov.extend(
            evaluate_detection_event_study(
                detector_name=det_name,
                flags=mask,
                snapshots=dataset.snapshots,
                horizons=(1, 10),
                directional_signs=det_flags.directional_signs,
                background_mode="non_overlapping",
                hypothesis_role="exploratory",
            )
        )
        raw_studies_prev_bg.extend(
            evaluate_detection_event_study(
                detector_name=det_name,
                flags=mask,
                snapshots=dataset.snapshots,
                horizons=(1, 10),
                directional_signs=det_flags.directional_signs,
                background_mode="all_non_event",
                hypothesis_role="exploratory",
            )
        )

    detector_studies = [_round_study(s) for s in apply_bh_fdr_correction(raw_studies_disjoint)]
    detector_prev_bg_comparison = [
        _round_study(s)
        for s in (
            *apply_bh_fdr_correction(raw_studies_nonov),
            *apply_bh_fdr_correction(raw_studies_prev_bg),
        )
        if s.horizon == 10
        and s.detector_name
        in (
            "large_trade_vs_median",
            "touch_consuming_trade",
            "touch_depletion",
            "large_partial_touch_consumption",
        )
    ]

    sensitivity_rows = [
        {
            "criterion": r.criterion,
            "threshold_value": r.threshold_value,
            "n_visible_trades": r.n_visible_trades,
            "n_triggers": r.n_triggers,
            "trigger_rate_of_visible": round(r.trigger_rate_of_visible, 4),
            "horizon": r.horizon,
            "n_events_declustered": r.n_events_declustered,
            "mean_signed_mid_move": round(r.mean_signed_mid_move, 6),
            "signed_hac_t_stat": round(r.signed_hac_t_stat, 3),
            "signed_hac_p_value": float(f"{r.signed_hac_p_value:.3e}"),
        }
        for r in evaluate_large_trade_threshold_sensitivity(
            dataset.events, dataset.snapshots, horizon=10
        )
    ]

    # 3. Intraday Event-Time Sensitivity (all 6 non-overlapping 50k partitions across trading day)
    intraday_sensitivity: list[dict[str, object]] = []
    for slice_name, s_row in (
        ("open_0_50k", 0),
        ("midmorning_50k_100k", 50_000),
        ("midday_100k_150k", 100_000),
        ("afternoon_150k_200k", 150_000),
        ("late_200k_250k", 200_000),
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

    # 4. Genuine Clock-Time Bucket Experiments across Full Day (1s, 5s, 10s via ts_ns)
    logger.info("Running full-day (%d rows) clock-time bucket study via ts_ns...", total_csv_rows)
    full_ds = load_lobster_csv_pair(
        msg_csv, book_csv, n_levels=5, start_row=0, max_rows=total_csv_rows
    )
    clock_time_results: list[dict[str, object]] = []
    for sec in (1.0, 5.0, 10.0):
        cb = aggregate_ofi_time_buckets(
            full_ds.events, full_ds.snapshots, bucket_seconds=sec, max_levels=5
        )
        ctvi = compute_signed_trade_volume_time_buckets(
            full_ds.events,
            t0_ns=cb.t0_ns,
            n_buckets=cb.ofi_l1.size,
            bucket_seconds=sec,
            pre_trade_snapshots=full_ds.snapshots[:-1],
        )
        c_nb = cb.ofi_l1.size
        c_init = int(c_nb * 0.50)
        c_win = max(100, int(c_nb * 0.10))
        for h in horizons:
            for m_name, m_feat in (
                ("ofi_norm_k3", cb.ofi_normalized_levels[:, :3]),
                ("ofi_l1", cb.ofi_l1),
                ("signed_trade_volume_baseline", ctvi),
            ):
                c_wf = evaluate_walk_forward_oos(
                    model_name=m_name,
                    features=m_feat,
                    mid_prices=cb.mid_end,
                    horizon_buckets=h,
                    initial_train_buckets=c_init,
                    test_window_buckets=c_win,
                    embargo_buckets=2,
                )
                clock_time_results.append(
                    {
                        "bucket_seconds": sec,
                        "n_clock_buckets": c_nb,
                        "horizon_buckets": h,
                        "model_name": m_name,
                        "total_oos_samples": c_wf.total_oos_samples,
                        "oos_r2": round(c_wf.oos_r2, 4),
                        "oos_ic": round(c_wf.oos_ic, 4),
                        "hac_t_stat": round(c_wf.hac_t_stat, 2),
                        "hac_p_value": round(c_wf.hac_p_value, 4),
                    }
                )

    # 5. Exploratory Execution-Feasibility Analysis (morning 0..50k, ticks vs prevailing spread)
    execution_feasibility: list[dict[str, object]] = []
    for h in horizons:
        for delay in (0,) if h > 1 else (0, 1, 2):
            slices = evaluate_execution_feasibility(
                model_name="ofi_norm_k3",
                features=buckets.ofi_normalized_levels[:, :3],
                mid_prices=buckets.mid_end,
                spreads=buckets.spread_end,
                horizon_buckets=h,
                delay_buckets=delay,
                tick_size=0.01,
                initial_train_buckets=init_train,
                test_window_buckets=test_win,
                embargo_buckets=2,
            )
            for sl in slices:
                d_sl = asdict(sl)
                for key in (
                    "mean_forecast_abs_usd",
                    "mean_realized_signed_usd",
                ):
                    d_sl[key] = round(float(d_sl[key]), 5)
                for key in (
                    "mean_forecast_abs_ticks",
                    "mean_realized_signed_ticks",
                    "directional_hit_rate",
                    "mean_spread_ticks",
                    "mean_half_spread_ticks",
                    "net_vs_half_spread_ticks",
                ):
                    d_sl[key] = round(float(d_sl[key]), 4)
                execution_feasibility.append(d_sl)

    # 6. Out-of-Sample IsolationForest over bucket microstructure features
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
        footer_note=(
            "Public LOBSTER AAPL (2012-06-21) Purged Walk-Forward Study "
            "(Single Equity Trading Day Sample)"
        ),
    )

    visible_t4_count = sum(
        1 for e in dataset.events if e.action == "TRADE" and not e.is_hidden
    )
    summary = {
        "data_source": dataset.source_description,
        "scope_note": (
            "Single AAPL equity trading day (2012-06-21, 301,587 total rows); "
            "not broad multi-asset proof."
        ),
        "n_events_morning": n_ev,
        "n_events_full_day": len(full_ds.events),
        "bucket_size_events": bucket_size,
        "n_buckets_morning": n_buckets,
        "execution_visibility_counts_morning": {
            "visible_type4_trades": visible_t4_count,
            "hidden_type5_trades": int(np.sum(det_flags.hidden_execution)),
            "hidden_inside_spread": int(np.sum(det_flags.hidden_inside_spread)),
            "visible_large_partial_touch_consumption": int(
                np.sum(det_flags.large_partial_touch_consumption)
            ),
            "visible_large_trade_vs_median": int(np.sum(det_flags.large_trade_vs_median)),
            "visible_touch_consuming_trades": int(np.sum(det_flags.touch_consuming_trade)),
        },
        "benchmark_breakdown": benchmark_breakdown,
        "walk_forward_event_buckets": wf_records,
        "walk_forward_clock_time": clock_time_results,
        "intraday_sensitivity_h1": intraday_sensitivity,
        "detector_event_studies_corrected": detector_studies,
        "detector_methodology_comparison": detector_prev_bg_comparison,
        "large_trade_threshold_sensitivity": sensitivity_rows,
        "execution_feasibility_exploratory": execution_feasibility,
        "isolation_forest_oos": {
            "n_train_buckets": iso_res.train_end_idx,
            "n_test_buckets": int(iso_res.anomaly_flags_test.size),
            "n_test_anomalies_flagged": int(np.sum(iso_res.anomaly_flags_test)),
        },
    }
    out_json = repo_root / "docs" / "public_lobster_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved corrected public LOBSTER summary to %s", out_json)


if __name__ == "__main__":
    main()
