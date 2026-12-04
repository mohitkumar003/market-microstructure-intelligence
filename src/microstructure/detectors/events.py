"""Interpretable Level-2 microstructure event detectors, Isolation Forest, and event studies.

Important scope note:
  All detectors operate strictly on Level-2 price-level state transitions. L2 passive
  replenishment identifies candidate reload behavior at a price level and is NOT proof
  of hidden iceberg orders (which require Level-3/MBO order-ID queue reconstruction).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from microstructure.evaluation.predictive import compute_mincer_zarnowitz_hac_tstat
from microstructure.orderbook.lob import BookSnapshot, LOBEvent, Side

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class DetectorThresholds:
    """Explicit, inspectable causal thresholds for L2 microstructure detectors."""

    trailing_trade_window: int = 50
    large_trade_median_mult: float = 2.5
    large_trade_touch_fraction: float = 0.70
    depletion_drop_fraction: float = 0.60
    absorption_min_trade_fraction: float = 0.65
    replenish_lookback_events: int = 5
    replenish_min_ratio: float = 0.50


@dataclass(frozen=True, slots=True)
class EventDetectionFlags:
    """Per-event boolean detection flags aligned to ``events`` (indices 0..N-1)."""

    large_trade_sweep: BoolArray
    touch_depletion: BoolArray
    absorption_candidate: BoolArray
    passive_replenishment_candidate: BoolArray
    directional_signs: NDArray[np.int64]  # +1 bullish/buy-side, -1 bearish/sell-side, 0 neutral


@dataclass(frozen=True, slots=True)
class EventStudyHorizonStats:
    """Post-detection event-study evaluation using declustered windows, HAC, and BH-FDR."""

    detector_name: str
    horizon: int
    n_events_raw: int
    n_events_declustered: int
    n_baseline: int
    mean_signed_mid_move: float
    mean_abs_mid_move: float
    baseline_abs_mid_move: float
    declustered_t_stat: float
    declustered_p_value: float
    hac_t_stat: float
    hac_p_value: float
    mean_spread_change: float
    baseline_spread_change: float
    bh_fdr_q_value: float = 1.0


@dataclass(frozen=True, slots=True)
class IsolationForestAnomalyResult:
    """Out-of-sample Isolation Forest anomaly scores trained strictly on training buckets."""

    train_end_idx: int
    test_start_idx: int
    anomaly_flags_test: BoolArray
    anomaly_scores_test: FloatArray  # higher => more anomalous (-decision_function)
    contamination: float


def detect_l2_microstructure_events(
    events: Sequence[LOBEvent],
    snapshots: Sequence[BookSnapshot],
    thresholds: DetectorThresholds | None = None,
) -> EventDetectionFlags:
    """Detect causal L2 microstructure events without look-ahead bias.

    ``snapshots`` must have length ``len(events) + 1`` where ``snapshots[i]`` is pre-event
    state before ``events[i]`` and ``snapshots[i + 1]`` is post-event state.
    """
    cfg = thresholds if thresholds is not None else DetectorThresholds()
    n = len(events)
    if len(snapshots) != n + 1:
        raise ValueError(f"Expected len(snapshots) == {n + 1}, got {len(snapshots)}.")

    large_flags = np.zeros(n, dtype=bool)
    depletion_flags = np.zeros(n, dtype=bool)
    absorption_flags = np.zeros(n, dtype=bool)
    replenish_flags = np.zeros(n, dtype=bool)
    signs = np.zeros(n, dtype=np.int64)

    trailing_trades: deque[int] = deque(maxlen=cfg.trailing_trade_window)
    # Track recent aggressive trade depletion (event_idx, side, price, trade_qty)
    recent_trade_hits: deque[tuple[int, Side, float, int]] = deque(maxlen=25)

    for idx, ev in enumerate(events):
        pre = snapshots[idx]
        post = snapshots[idx + 1]

        pre_bid_px, pre_bid_q = pre.level("B", 1)
        pre_ask_px, pre_ask_q = pre.level("A", 1)
        post_bid_px, post_bid_q = post.level("B", 1)
        post_ask_px, post_ask_q = post.level("A", 1)

        if ev.action == "TRADE":
            if ev.aggressor_side == "BUY":
                direction = 1
            elif ev.aggressor_side == "SELL":
                direction = -1
            else:
                direction = 0
            signs[idx] = direction
            passive_touch_q = pre_ask_q if ev.side == "A" else pre_bid_q
            med_trade = (
                float(np.median(trailing_trades)) if len(trailing_trades) >= 10 else math.inf
            )

            hits_size_mult = ev.qty >= cfg.large_trade_median_mult * med_trade
            consumes_touch = (
                passive_touch_q > 0 and ev.qty >= cfg.large_trade_touch_fraction * passive_touch_q
            )
            if hits_size_mult or consumes_touch:
                large_flags[idx] = True

            # Absorption: heavy trade at touch does NOT push touch price through
            touch_price_held = (
                (ev.side == "A" and post_ask_px == pre_ask_px and post_ask_q > 0)
                or (ev.side == "B" and post_bid_px == pre_bid_px and post_bid_q > 0)
            )
            if (
                passive_touch_q > 0
                and ev.qty >= cfg.absorption_min_trade_fraction * passive_touch_q
                and touch_price_held
            ):
                absorption_flags[idx] = True

            trailing_trades.append(ev.qty)
            recent_trade_hits.append((idx, ev.side, ev.price, ev.qty))

        # Touch depletion: same-side L1 depth falls sharply or touch retreats
        bid_depleted = (
            pre_bid_q > 0
            and (
                post_bid_px < pre_bid_px
                or (
                    post_bid_px == pre_bid_px
                    and post_bid_q <= (1.0 - cfg.depletion_drop_fraction) * pre_bid_q
                )
            )
        )
        ask_depleted = (
            pre_ask_q > 0
            and (
                post_ask_px > pre_ask_px
                or (
                    post_ask_px == pre_ask_px
                    and post_ask_q <= (1.0 - cfg.depletion_drop_fraction) * pre_ask_q
                )
            )
        )
        if bid_depleted or ask_depleted:
            depletion_flags[idx] = True
            if signs[idx] == 0:
                signs[idx] = 1 if (ask_depleted and not bid_depleted) else (
                    -1 if (bid_depleted and not ask_depleted) else 0
                )

        # Passive replenishment candidate: ADD at same price shortly after a TRADE hit that level
        if ev.action == "ADD":
            for t_idx, t_side, t_px, t_qty in reversed(recent_trade_hits):
                if idx - t_idx > cfg.replenish_lookback_events:
                    break
                if (
                    ev.side == t_side
                    and abs(ev.price - t_px) <= 1e-8
                    and ev.qty >= cfg.replenish_min_ratio * t_qty
                ):
                    replenish_flags[idx] = True
                    # Supporting passive ask reload leans bearish (-1); bid reload bullish (+1)
                    if signs[idx] == 0:
                        signs[idx] = 1 if ev.side == "B" else -1
                    break

    return EventDetectionFlags(
        large_trade_sweep=large_flags,
        touch_depletion=depletion_flags,
        absorption_candidate=absorption_flags,
        passive_replenishment_candidate=replenish_flags,
        directional_signs=signs,
    )


def _decluster_flags(flags: BoolArray, *, min_separation: int) -> BoolArray:
    """Retain non-overlapping event triggers separated by at least ``min_separation`` steps."""
    out = np.zeros_like(flags, dtype=bool)
    last_idx = -min_separation - 1
    for idx in np.flatnonzero(flags):
        i = int(idx)
        if i - last_idx >= min_separation:
            out[i] = True
            last_idx = i
    return out


def apply_bh_fdr_correction(
    studies: Sequence[EventStudyHorizonStats],
) -> tuple[EventStudyHorizonStats, ...]:
    """Compute Benjamini-Hochberg FDR q-values across a family of event-study hypotheses."""
    m = len(studies)
    if m == 0:
        return ()
    p_vals = np.array(
        [max(s.declustered_p_value, s.hac_p_value) for s in studies], dtype=np.float64
    )
    order = np.argsort(p_vals)
    q_sorted = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for rank_rev in range(m - 1, -1, -1):
        rank = rank_rev + 1
        q_raw = float(p_vals[order[rank_rev]]) * float(m) / float(rank)
        running_min = min(running_min, q_raw)
        q_sorted[rank_rev] = min(1.0, running_min)

    q_vals = np.empty(m, dtype=np.float64)
    q_vals[order] = q_sorted
    return tuple(
        replace(study, bh_fdr_q_value=float(q_vals[idx]))
        for idx, study in enumerate(studies)
    )


def evaluate_detection_event_study(
    *,
    detector_name: str,
    flags: BoolArray,
    snapshots: Sequence[BookSnapshot],
    horizons: Sequence[int] = (1, 5, 20),
    directional_signs: NDArray[np.int64] | None = None,
    use_pre_event_snapshot: bool = False,
) -> tuple[EventStudyHorizonStats, ...]:
    """Evaluate flagged events strictly post-detection using declustered & HAC inference."""
    n = flags.size
    offset = 0 if use_pre_event_snapshot else 1
    mids = np.array([s.mid_price for s in snapshots], dtype=np.float64)
    spreads = np.array([s.spread for s in snapshots], dtype=np.float64)

    results: list[EventStudyHorizonStats] = []
    for h in horizons:
        if h < 1:
            raise ValueError("Event-study horizon must be >= 1.")
        valid_limit = min(n, mids.size - h - offset)
        if valid_limit <= 2:
            continue
        m_raw = flags[:valid_limit]
        idx_all = np.arange(valid_limit) + offset
        d_mid = mids[idx_all + h] - mids[idx_all]
        d_abs = np.abs(d_mid)
        d_spr = spreads[idx_all + h] - spreads[idx_all]

        finite_mask = np.isfinite(d_mid) & np.isfinite(d_spr)
        raw_ev_mask = m_raw & finite_mask
        bg_mask = (~m_raw) & finite_mask
        n_raw = int(np.sum(raw_ev_mask))
        n_bg = int(np.sum(bg_mask))

        # Decluster event bursts by horizon h so post-event [t, t+h] windows never overlap
        declustered_mask = _decluster_flags(raw_ev_mask, min_separation=max(1, h))
        n_dec = int(np.sum(declustered_mask))

        if n_dec == 0 or n_bg == 0:
            results.append(
                EventStudyHorizonStats(
                    detector_name=detector_name,
                    horizon=h,
                    n_events_raw=n_raw,
                    n_events_declustered=n_dec,
                    n_baseline=n_bg,
                    mean_signed_mid_move=0.0,
                    mean_abs_mid_move=0.0,
                    baseline_abs_mid_move=0.0,
                    declustered_t_stat=0.0,
                    declustered_p_value=1.0,
                    hac_t_stat=0.0,
                    hac_p_value=1.0,
                    mean_spread_change=0.0,
                    baseline_spread_change=0.0,
                )
            )
            continue

        if directional_signs is not None:
            dec_signs = directional_signs[:valid_limit][declustered_mask]
            signed_moves = d_mid[declustered_mask] * dec_signs
            mean_signed = float(np.mean(signed_moves))
        else:
            mean_signed = float(np.mean(d_mid[declustered_mask]))

        ev_abs = d_abs[declustered_mask]
        bg_abs = d_abs[bg_mask]
        has_var = float(np.std(ev_abs)) > 1e-12 or float(np.std(bg_abs)) > 1e-12
        if n_dec >= 2 and n_bg >= 2 and has_var:
            t_res = stats.ttest_ind(ev_abs, bg_abs, equal_var=False)
            dec_t = float(t_res.statistic) if math.isfinite(float(t_res.statistic)) else 0.0
            dec_p = float(t_res.pvalue) if math.isfinite(float(t_res.pvalue)) else 1.0
        else:
            dec_t = 0.0
            dec_p = 1.0

        # Full-stream Bartlett-kernel Newey-West HAC t-stat on indicator regression
        if int(np.sum(finite_mask)) >= 20:
            hac_t, hac_p = compute_mincer_zarnowitz_hac_tstat(
                d_abs[finite_mask],
                raw_ev_mask[finite_mask].astype(np.float64),
                nlags=max(2 * h, 10),
            )
        else:
            hac_t, hac_p = 0.0, 1.0

        results.append(
            EventStudyHorizonStats(
                detector_name=detector_name,
                horizon=h,
                n_events_raw=n_raw,
                n_events_declustered=n_dec,
                n_baseline=n_bg,
                mean_signed_mid_move=mean_signed,
                mean_abs_mid_move=float(np.mean(ev_abs)),
                baseline_abs_mid_move=float(np.mean(bg_abs)),
                declustered_t_stat=dec_t,
                declustered_p_value=dec_p,
                hac_t_stat=hac_t,
                hac_p_value=hac_p,
                mean_spread_change=float(np.mean(d_spr[declustered_mask])),
                baseline_spread_change=float(np.mean(d_spr[bg_mask])),
            )
        )

    return apply_bh_fdr_correction(results)


def fit_predict_isolation_forest(
    *,
    feature_matrix: FloatArray,
    train_end_idx: int,
    contamination: float = 0.05,
    random_state: int = 42,
) -> IsolationForestAnomalyResult:
    """Fit StandardScaler + IsolationForest strictly on training buckets, score held-out test.

    Guarantees zero test-set contamination during threshold or tree fitting.
    """
    mat = np.asarray(feature_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] <= train_end_idx + 10 or train_end_idx < 30:
        raise ValueError("Invalid feature_matrix dimensions or train_end_idx for IsolationForest.")
    if not np.all(np.isfinite(mat)):
        raise ValueError("feature_matrix contains non-finite values.")

    x_train = mat[:train_end_idx]
    x_test = mat[train_end_idx:]

    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train)
    x_test_s = scaler.transform(x_test)

    iso = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=random_state,
    )
    iso.fit(x_train_s)

    raw_preds = iso.predict(x_test_s)  # -1 == anomaly, +1 == normal
    # Higher score => more anomalous
    anomaly_scores = -np.asarray(iso.decision_function(x_test_s), dtype=np.float64)
    return IsolationForestAnomalyResult(
        train_end_idx=train_end_idx,
        test_start_idx=train_end_idx,
        anomaly_flags_test=(raw_preds == -1),
        anomaly_scores_test=anomaly_scores,
        contamination=contamination,
    )
