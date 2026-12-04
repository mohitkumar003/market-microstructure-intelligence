"""Tests for L2 event detectors, Isolation Forest training split, and event studies."""

from __future__ import annotations

import numpy as np
import pytest

from microstructure.detectors.events import (
    DetectorThresholds,
    detect_l2_microstructure_events,
    evaluate_detection_event_study,
    fit_predict_isolation_forest,
)
from microstructure.orderbook.lob import LimitOrderBook, LOBEvent


def test_detectors_fire_on_hand_constructed_sweep_depletion_absorption_and_replenish() -> None:
    lob = LimitOrderBook(tick_size=0.01)
    lob.seed_levels(bids={100.00: 20, 99.99: 40}, asks={100.02: 20, 100.03: 40})
    snaps = [lob.snapshot(event_id=0, ts_ns=0, max_levels=3)]

    events = [
        # Event 0: Large aggressive trade consumes 15/20 of best ask (0.75 >= 0.70, held at 100.02)
        # Triggers large_trade_candidate, absorption_candidate, and touch_depletion!
        LOBEvent(1, 10, "A", "TRADE", 100.02, 15, aggressor_side="BUY"),
        # Event 1: Quick passive reload of 12 lots at 100.02 (0.80 >= 0.50 of 15) -> replenish
        LOBEvent(2, 20, "A", "ADD", 100.02, 12),
        # Event 2: Heavy cancel wipes 16/20 of best bid -> touch_depletion
        LOBEvent(3, 30, "B", "CANCEL", 100.00, 16),
    ]
    for ev in events:
        snaps.append(lob.apply(ev, max_levels=3))

    flags = detect_l2_microstructure_events(
        events,
        snaps,
        DetectorThresholds(
            large_trade_touch_fraction=0.70,
            depletion_drop_fraction=0.60,
            absorption_min_trade_fraction=0.65,
            replenish_lookback_events=3,
            replenish_min_ratio=0.50,
        ),
    )

    assert flags.large_trade_candidate[0]
    assert flags.absorption_candidate[0]
    assert flags.touch_depletion[0]
    assert not flags.hidden_execution[0]
    assert flags.passive_replenishment_candidate[1]
    assert not flags.passive_replenishment_candidate[2]
    assert flags.touch_depletion[2]


def test_hidden_inside_spread_trade_does_not_trigger_visible_absorption() -> None:
    lob = LimitOrderBook(tick_size=0.01)
    lob.seed_levels(bids={100.00: 20}, asks={100.04: 20})
    snaps = [lob.snapshot(event_id=0, ts_ns=0, max_levels=2)]
    events = [
        # Hidden midpoint fill inside [100.00, 100.04] leaves visible touch untouched
        LOBEvent(1, 10, "A", "TRADE", 100.02, 50, aggressor_side="BUY", is_hidden=True),
        # Visible ADD immediately after hidden midpoint print must NOT trigger replenishment
        LOBEvent(2, 20, "A", "ADD", 100.04, 50),
    ]
    for ev in events:
        snaps.append(lob.apply(ev, max_levels=2))

    flags = detect_l2_microstructure_events(events, snaps)
    assert flags.hidden_execution[0]
    assert flags.hidden_inside_spread[0]
    assert not flags.absorption_candidate[0]
    assert not flags.large_trade_candidate[0]
    assert not flags.passive_replenishment_candidate[1]


def test_isolation_forest_fits_train_only_and_detects_oos_spike() -> None:
    rng = np.random.default_rng(42)
    x_train = rng.normal(0.0, 1.0, size=(120, 4))
    x_test = rng.normal(0.0, 1.0, size=(60, 4))
    x_test[15] = np.array([12.0, -9.0, 11.0, 8.0])  # OOS spike
    full = np.vstack([x_train, x_test])

    res1 = fit_predict_isolation_forest(feature_matrix=full, train_end_idx=120, contamination=0.05)
    assert res1.anomaly_flags_test[15]
    assert res1.anomaly_scores_test[15] > np.median(res1.anomaly_scores_test)

    # Zero leakage check: mutating test row 30 cannot alter test row 15 score or model fit!
    full_mut = full.copy()
    full_mut[150] = np.array([50.0, 50.0, 50.0, 50.0])
    res2 = fit_predict_isolation_forest(
        feature_matrix=full_mut, train_end_idx=120, contamination=0.05
    )
    assert res1.anomaly_scores_test[15] == pytest.approx(res2.anomaly_scores_test[15], rel=1e-12)


def test_event_study_measures_post_detection_mid_impact() -> None:
    from microstructure.simulation.synthetic_lob import simulate_lob_stream

    stream = simulate_lob_stream(n_buckets=100, bucket_size=15, shock_strength=0.65, seed=42)
    flags = detect_l2_microstructure_events(stream.events, stream.snapshots)
    study_disjoint = evaluate_detection_event_study(
        detector_name="touch_depletion",
        flags=flags.touch_depletion,
        snapshots=stream.snapshots,
        horizons=(1, 5),
        directional_signs=flags.directional_signs,
        background_mode="disjoint",
    )
    study_nonov = evaluate_detection_event_study(
        detector_name="touch_depletion",
        flags=flags.touch_depletion,
        snapshots=stream.snapshots,
        horizons=(1, 5),
        directional_signs=flags.directional_signs,
        background_mode="non_overlapping",
    )
    study_all = evaluate_detection_event_study(
        detector_name="touch_depletion",
        flags=flags.touch_depletion,
        snapshots=stream.snapshots,
        horizons=(1, 5),
        directional_signs=flags.directional_signs,
        background_mode="all_non_event",
    )
    assert len(study_disjoint) == 2
    assert study_disjoint[0].hypothesis_role == "exploratory"
    assert study_disjoint[0].n_events_raw >= study_disjoint[0].n_events_declustered > 0
    assert study_disjoint[1].n_events_declustered <= study_disjoint[0].n_events_declustered
    # Strictly disjoint background <= non_overlapping < all_non_event at h=5
    assert study_disjoint[1].n_baseline <= study_nonov[1].n_baseline < study_all[1].n_baseline
    s0 = study_disjoint[0]
    assert s0.signed_ci_low <= s0.mean_signed_mid_move <= s0.signed_ci_high
    assert 0.0 <= s0.signed_hac_p_value <= 1.0
    assert 0.0 <= s0.signed_fdr_q_value <= 1.0
    assert 0.0 <= s0.abs_fdr_q_value <= 1.0
    assert 0.0 <= s0.spread_fdr_q_value <= 1.0


def test_disjoint_background_excludes_any_overlap_with_triggered_horizons() -> None:
    from microstructure.orderbook.lob import BookSnapshot

    # Construct 30 snapshots with a permanent +$10 step inside the triggered [11..16] horizon
    snaps = [
        BookSnapshot(
            event_id=i,
            ts_ns=i * 100,
            bid_prices=(100.0 + (10.0 if i >= 13 else 0.0),),
            bid_sizes=(20,),
            ask_prices=(100.02 + (10.0 if i >= 13 else 0.0),),
            ask_sizes=(20,),
            mid_price=100.01 + (10.0 if i >= 13 else 0.0),
            spread=0.02,
        )
        for i in range(30)
    ]
    flags = np.zeros(29, dtype=bool)
    flags[10] = True  # single trigger at i=10 -> post-event horizon [11..16] at h=5
    res_disjoint = evaluate_detection_event_study(
        detector_name="isolated_shock",
        flags=flags,
        snapshots=snaps,
        horizons=(5,),
        background_mode="disjoint",
    )
    res_nonov = evaluate_detection_event_study(
        detector_name="isolated_shock",
        flags=flags,
        snapshots=snaps,
        horizons=(5,),
        background_mode="non_overlapping",
    )
    # In disjoint mode zero background windows overlap [11..16], so baseline |d_mid| == 0
    assert res_disjoint[0].baseline_abs_mid_move == pytest.approx(0.0)
    assert res_nonov[0].baseline_abs_mid_move > 0.0
