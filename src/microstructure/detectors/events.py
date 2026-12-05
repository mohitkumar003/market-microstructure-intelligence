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
from typing import Literal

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
    partial_touch_min_trade_fraction: float = 0.65
    replenish_lookback_events: int = 5
    replenish_min_ratio: float = 0.50


@dataclass(frozen=True, slots=True)
class EventDetectionFlags:
    """Per-event boolean detection flags aligned to ``events`` (indices 0..N-1)."""

    large_trade_vs_median: BoolArray
    touch_consuming_trade: BoolArray
    touch_depletion: BoolArray
    large_partial_touch_consumption: BoolArray
    passive_replenishment_candidate: BoolArray
    hidden_execution: BoolArray
    hidden_inside_spread: BoolArray
    directional_signs: NDArray[np.int64]  # +1 bullish/buy-side, -1 bearish/sell-side, 0 neutral


@dataclass(frozen=True, slots=True)
class LargeTradeSensitivityRow:
    """Objective threshold-sensitivity summary for separated large-trade definitions."""

    criterion: Literal["trade_size_vs_median", "touch_liquidity_fraction"]
    threshold_value: float
    n_visible_trades: int
    n_triggers: int
    trigger_rate_of_visible: float
    horizon: int
    n_events_declustered: int
    mean_signed_mid_move: float
    signed_hac_t_stat: float
    signed_hac_p_value: float


@dataclass(frozen=True, slots=True)
class EventStudyHorizonStats:
    """Post-detection event-study evaluation separating directional, volatility & spread tests."""

    detector_name: str
    horizon: int
    n_events_raw: int
    n_events_declustered: int
    n_baseline: int
    hypothesis_role: Literal["exploratory", "confirmatory"]
    background_mode: Literal["disjoint", "non_overlapping", "all_non_event"]
    # Directional signed-return statistics (declustered active directional triggers vs. 0)
    mean_signed_mid_move: float
    signed_ci_low: float
    signed_ci_high: float
    signed_t_stat: float
    signed_p_value: float
    signed_hac_t_stat: float
    signed_hac_p_value: float
    # Absolute-return / volatility clustering statistics (Welch & full-stream NW HAC)
    mean_abs_mid_move: float
    baseline_abs_mid_move: float
    abs_declustered_t_stat: float
    abs_declustered_p_value: float
    abs_hac_t_stat: float
    abs_hac_p_value: float
    # Spread-change statistics (Welch declustered event vs. background)
    mean_spread_change: float
    baseline_spread_change: float
    spread_t_stat: float
    spread_p_value: float
    # Full-family BH-FDR q-values across (signed, abs, spread) x detectors x horizons
    signed_fdr_q_value: float = 1.0
    abs_fdr_q_value: float = 1.0
    spread_fdr_q_value: float = 1.0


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
    Visible executions (``is_hidden=False``) are evaluated separately for
    ``large_trade_vs_median`` (trade size >= ``large_trade_median_mult`` x trailing median),
    ``touch_consuming_trade`` (trade size >= ``large_trade_touch_fraction`` x displayed L1),
    ``large_partial_touch_consumption`` (trade consumes >= ``partial_touch_min_trade_fraction``
    of visible L1 touch while leaving residual size ``post_q > 0`` at the same price; this
    captures near-exhausting aggressive trades rather than passive liquidity absorption), and
    ``passive_replenishment_candidate`` seeding.
    Hidden executions (``is_hidden=True``, e.g. LOBSTER Type 5) are excluded from visible
    touch detectors and tracked separately via ``hidden_execution`` and
    ``hidden_inside_spread``. Events tagged ``action="UNSUPPORTED"`` (e.g. Type 6/7)
    are skipped so they never trigger L2 detectors while preserving snapshot alignment.
    """
    cfg = thresholds if thresholds is not None else DetectorThresholds()
    n = len(events)
    if len(snapshots) != n + 1:
        raise ValueError(f"Expected len(snapshots) == {n + 1}, got {len(snapshots)}.")

    size_outlier_flags = np.zeros(n, dtype=bool)
    touch_consume_flags = np.zeros(n, dtype=bool)
    depletion_flags = np.zeros(n, dtype=bool)
    partial_touch_flags = np.zeros(n, dtype=bool)
    replenish_flags = np.zeros(n, dtype=bool)
    hidden_flags = np.zeros(n, dtype=bool)
    hidden_inside_flags = np.zeros(n, dtype=bool)
    signs = np.zeros(n, dtype=np.int64)

    trailing_trades: deque[int] = deque(maxlen=cfg.trailing_trade_window)
    # Track recent visible touch trade depletion (event_idx, side, price, trade_qty)
    recent_trade_hits: deque[tuple[int, Side, float, int]] = deque(maxlen=25)

    for idx, ev in enumerate(events):
        if ev.action == "UNSUPPORTED":
            continue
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

            if ev.is_hidden:
                hidden_flags[idx] = True
                if (
                    pre_bid_px > 0.0
                    and pre_ask_px > 0.0
                    and (pre_bid_px + 1e-8) < ev.price < (pre_ask_px - 1e-8)
                ):
                    hidden_inside_flags[idx] = True
                continue

            passive_touch_px = pre_ask_px if ev.side == "A" else pre_bid_px
            passive_touch_q = pre_ask_q if ev.side == "A" else pre_bid_q
            med_trade = (
                float(np.median(trailing_trades)) if len(trailing_trades) >= 10 else math.inf
            )

            if ev.qty >= cfg.large_trade_median_mult * med_trade:
                size_outlier_flags[idx] = True
            if passive_touch_q > 0 and ev.qty >= cfg.large_trade_touch_fraction * passive_touch_q:
                touch_consume_flags[idx] = True

            # Large partial touch consumption: trade eats >= threshold while residual > 0 holds
            at_visible_touch = (
                passive_touch_px > 0.0 and abs(ev.price - passive_touch_px) <= 1e-8
            )
            touch_price_held = (
                (ev.side == "A" and post_ask_px == pre_ask_px and post_ask_q > 0)
                or (ev.side == "B" and post_bid_px == pre_bid_px and post_bid_q > 0)
            )
            if (
                at_visible_touch
                and passive_touch_q > 0
                and ev.qty >= cfg.partial_touch_min_trade_fraction * passive_touch_q
                and touch_price_held
            ):
                partial_touch_flags[idx] = True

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

        # Passive replenishment candidate: ADD at same price shortly after a visible TRADE hit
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
        large_trade_vs_median=size_outlier_flags,
        touch_consuming_trade=touch_consume_flags,
        touch_depletion=depletion_flags,
        large_partial_touch_consumption=partial_touch_flags,
        passive_replenishment_candidate=replenish_flags,
        hidden_execution=hidden_flags,
        hidden_inside_spread=hidden_inside_flags,
        directional_signs=signs,
    )


def evaluate_large_trade_threshold_sensitivity(
    events: Sequence[LOBEvent],
    snapshots: Sequence[BookSnapshot],
    *,
    median_mults: Sequence[float] = (1.5, 2.0, 2.5, 3.0, 4.0),
    touch_fractions: Sequence[float] = (0.50, 0.70, 0.90, 1.00),
    horizon: int = 10,
) -> tuple[LargeTradeSensitivityRow, ...]:
    """Report trigger rates & post-trade responses across thresholds without cherry-picking."""
    n_visible = sum(1 for e in events if e.action == "TRADE" and not e.is_hidden)
    rows: list[LargeTradeSensitivityRow] = []

    for mult in median_mults:
        det = detect_l2_microstructure_events(
            events, snapshots, DetectorThresholds(large_trade_median_mult=mult)
        )
        study = evaluate_detection_event_study(
            detector_name="large_trade_vs_median",
            flags=det.large_trade_vs_median,
            snapshots=snapshots,
            horizons=(horizon,),
            directional_signs=det.directional_signs,
            background_mode="disjoint",
        )[0]
        n_trig = int(np.sum(det.large_trade_vs_median))
        rows.append(
            LargeTradeSensitivityRow(
                criterion="trade_size_vs_median",
                threshold_value=float(mult),
                n_visible_trades=n_visible,
                n_triggers=n_trig,
                trigger_rate_of_visible=float(n_trig) / float(max(n_visible, 1)),
                horizon=horizon,
                n_events_declustered=study.n_events_declustered,
                mean_signed_mid_move=study.mean_signed_mid_move,
                signed_hac_t_stat=study.signed_hac_t_stat,
                signed_hac_p_value=study.signed_hac_p_value,
            )
        )

    for frac in touch_fractions:
        det = detect_l2_microstructure_events(
            events, snapshots, DetectorThresholds(large_trade_touch_fraction=frac)
        )
        study = evaluate_detection_event_study(
            detector_name="touch_consuming_trade",
            flags=det.touch_consuming_trade,
            snapshots=snapshots,
            horizons=(horizon,),
            directional_signs=det.directional_signs,
            background_mode="disjoint",
        )[0]
        n_trig = int(np.sum(det.touch_consuming_trade))
        rows.append(
            LargeTradeSensitivityRow(
                criterion="touch_liquidity_fraction",
                threshold_value=float(frac),
                n_visible_trades=n_visible,
                n_triggers=n_trig,
                trigger_rate_of_visible=float(n_trig) / float(max(n_visible, 1)),
                horizon=horizon,
                n_events_declustered=study.n_events_declustered,
                mean_signed_mid_move=study.mean_signed_mid_move,
                signed_hac_t_stat=study.signed_hac_t_stat,
                signed_hac_p_value=study.signed_hac_p_value,
            )
        )

    return tuple(rows)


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


def _welch_t_and_p(sample_a: FloatArray, sample_b: FloatArray) -> tuple[float, float]:
    has_var = float(np.std(sample_a)) > 1e-12 or float(np.std(sample_b)) > 1e-12
    if sample_a.size >= 2 and sample_b.size >= 2 and has_var:
        t_res = stats.ttest_ind(sample_a, sample_b, equal_var=False)
        t_val = float(t_res.statistic) if math.isfinite(float(t_res.statistic)) else 0.0
        p_val = float(t_res.pvalue) if math.isfinite(float(t_res.pvalue)) else 1.0
        return t_val, p_val
    return 0.0, 1.0


def _one_sample_ci_t_p(
    sample: FloatArray, *, hac_lags: int = 4
) -> tuple[float, float, float, float, float, float, float]:
    n_obs = sample.size
    if n_obs == 0:
        return 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0
    mean_v = float(np.mean(sample))
    std_v = float(np.std(sample, ddof=1)) if n_obs >= 2 else 0.0
    if n_obs >= 2 and std_v > 1e-12:
        se = std_v / math.sqrt(float(n_obs))
        t_crit = float(stats.t.ppf(0.975, df=n_obs - 1))
        ci_low = mean_v - t_crit * se
        ci_high = mean_v + t_crit * se
        t_res = stats.ttest_1samp(sample, 0.0)
        t_val = float(t_res.statistic) if math.isfinite(float(t_res.statistic)) else 0.0
        p_val = float(t_res.pvalue) if math.isfinite(float(t_res.pvalue)) else 1.0

        # Bartlett-kernel Newey-West HAC variance for the sample mean (residual serial correlation)
        centered = sample - mean_v
        eff_lags = max(0, min(hac_lags, n_obs // 4))
        lrv = float(np.dot(centered, centered)) / float(n_obs)
        for lag in range(1, eff_lags + 1):
            weight = 1.0 - (float(lag) / float(eff_lags + 1))
            gamma_l = float(np.dot(centered[lag:], centered[:-lag])) / float(n_obs)
            lrv += 2.0 * weight * gamma_l
        lrv = max(lrv, 1e-18)
        hac_se = math.sqrt(lrv / float(n_obs))
        hac_t = mean_v / hac_se
        hac_p = float(2.0 * stats.norm.sf(abs(hac_t)))
        return mean_v, ci_low, ci_high, t_val, p_val, hac_t, hac_p
    return mean_v, mean_v, mean_v, 0.0, 1.0, 0.0, 1.0


def apply_bh_fdr_correction(
    studies: Sequence[EventStudyHorizonStats],
) -> tuple[EventStudyHorizonStats, ...]:
    """Compute Benjamini-Hochberg FDR q-values across the full family of hypotheses.

    Corrects jointly across all ``3 * len(studies)`` reported test families using
    conservative ``max(t_p, hac_p)`` for both directional signed-return tests and
    absolute-return volatility tests alongside spread-change tests.
    """
    m_studies = len(studies)
    if m_studies == 0:
        return ()

    all_p_vals: list[float] = []
    for s in studies:
        all_p_vals.append(max(s.signed_p_value, s.signed_hac_p_value))
        all_p_vals.append(max(s.abs_declustered_p_value, s.abs_hac_p_value))
        all_p_vals.append(s.spread_p_value)

    total_m = len(all_p_vals)
    p_arr = np.array(all_p_vals, dtype=np.float64)
    order = np.argsort(p_arr)
    q_sorted = np.empty(total_m, dtype=np.float64)
    running_min = 1.0
    for rank_rev in range(total_m - 1, -1, -1):
        rank = rank_rev + 1
        q_raw = float(p_arr[order[rank_rev]]) * float(total_m) / float(rank)
        running_min = min(running_min, q_raw)
        q_sorted[rank_rev] = min(1.0, running_min)

    q_vals = np.empty(total_m, dtype=np.float64)
    q_vals[order] = q_sorted

    return tuple(
        replace(
            study,
            signed_fdr_q_value=float(q_vals[3 * idx]),
            abs_fdr_q_value=float(q_vals[3 * idx + 1]),
            spread_fdr_q_value=float(q_vals[3 * idx + 2]),
        )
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
    background_mode: Literal["disjoint", "non_overlapping", "all_non_event"] = "disjoint",
    hypothesis_role: Literal["exploratory", "confirmatory"] = "exploratory",
) -> tuple[EventStudyHorizonStats, ...]:
    """Evaluate flagged events strictly post-detection with separate directional/vol inference.

    Under ``background_mode="disjoint"`` (default), excludes any baseline candidate index
    whose ``[j, j + h]`` measurement horizon overlaps any triggered event's ``[i, i + h]``
    horizon, and declusters the remaining baseline indices by ``h`` so baseline windows are
    mutually non-overlapping and strictly disjoint from triggered horizons.
    """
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
        bg_raw_mask = (~m_raw) & finite_mask

        # Decluster event bursts by horizon h so post-event [t, t+h] windows never overlap
        declustered_mask = _decluster_flags(raw_ev_mask, min_separation=max(1, h))
        if background_mode == "disjoint":
            # Exclude any candidate index j whose [j+offset, j+offset+h] snapshots touch
            # any triggered event's [i+offset, i+offset+h] window (i.e. |j - i| <= h).
            blocked = np.zeros(valid_limit, dtype=bool)
            for ev_i in np.flatnonzero(raw_ev_mask):
                lo = max(0, int(ev_i) - h)
                hi = min(valid_limit, int(ev_i) + h + 1)
                blocked[lo:hi] = True
            bg_mask = _decluster_flags((~blocked) & finite_mask, min_separation=max(1, h))
        elif background_mode == "non_overlapping":
            bg_mask = _decluster_flags(bg_raw_mask, min_separation=max(1, h))
        else:
            bg_mask = bg_raw_mask

        n_raw = int(np.sum(raw_ev_mask))
        n_dec = int(np.sum(declustered_mask))
        n_bg = int(np.sum(bg_mask))

        if n_dec == 0 or n_bg == 0:
            results.append(
                EventStudyHorizonStats(
                    detector_name=detector_name,
                    horizon=h,
                    n_events_raw=n_raw,
                    n_events_declustered=n_dec,
                    n_baseline=n_bg,
                    hypothesis_role=hypothesis_role,
                    background_mode=background_mode,
                    mean_signed_mid_move=0.0,
                    signed_ci_low=0.0,
                    signed_ci_high=0.0,
                    signed_t_stat=0.0,
                    signed_p_value=1.0,
                    signed_hac_t_stat=0.0,
                    signed_hac_p_value=1.0,
                    mean_abs_mid_move=0.0,
                    baseline_abs_mid_move=0.0,
                    abs_declustered_t_stat=0.0,
                    abs_declustered_p_value=1.0,
                    abs_hac_t_stat=0.0,
                    abs_hac_p_value=1.0,
                    mean_spread_change=0.0,
                    baseline_spread_change=0.0,
                    spread_t_stat=0.0,
                    spread_p_value=1.0,
                )
            )
            continue

        if directional_signs is not None:
            dec_signs = directional_signs[:valid_limit][declustered_mask]
            active_dir = dec_signs != 0
            signed_moves = (
                d_mid[declustered_mask][active_dir] * dec_signs[active_dir]
                if np.any(active_dir)
                else d_mid[declustered_mask]
            )
        else:
            signed_moves = d_mid[declustered_mask]

        mean_signed, s_ci_lo, s_ci_hi, s_t, s_p, s_hac_t, s_hac_p = _one_sample_ci_t_p(
            signed_moves, hac_lags=max(4, h)
        )

        ev_abs = d_abs[declustered_mask]
        bg_abs = d_abs[bg_mask]
        abs_dec_t, abs_dec_p = _welch_t_and_p(ev_abs, bg_abs)

        # Full-stream Bartlett-kernel Newey-West HAC t-stat on indicator regression
        if int(np.sum(finite_mask)) >= 20:
            abs_hac_t, abs_hac_p = compute_mincer_zarnowitz_hac_tstat(
                d_abs[finite_mask],
                raw_ev_mask[finite_mask].astype(np.float64),
                nlags=max(2 * h, 10),
            )
        else:
            abs_hac_t, abs_hac_p = 0.0, 1.0

        ev_spr = d_spr[declustered_mask]
        bg_spr = d_spr[bg_mask]
        spr_t, spr_p = _welch_t_and_p(ev_spr, bg_spr)

        results.append(
            EventStudyHorizonStats(
                detector_name=detector_name,
                horizon=h,
                n_events_raw=n_raw,
                n_events_declustered=n_dec,
                n_baseline=n_bg,
                hypothesis_role=hypothesis_role,
                background_mode=background_mode,
                mean_signed_mid_move=mean_signed,
                signed_ci_low=s_ci_lo,
                signed_ci_high=s_ci_hi,
                signed_t_stat=s_t,
                signed_p_value=s_p,
                signed_hac_t_stat=s_hac_t,
                signed_hac_p_value=s_hac_p,
                mean_abs_mid_move=float(np.mean(ev_abs)),
                baseline_abs_mid_move=float(np.mean(bg_abs)),
                abs_declustered_t_stat=abs_dec_t,
                abs_declustered_p_value=abs_dec_p,
                abs_hac_t_stat=abs_hac_t,
                abs_hac_p_value=abs_hac_p,
                mean_spread_change=float(np.mean(ev_spr)),
                baseline_spread_change=float(np.mean(bg_spr)),
                spread_t_stat=spr_t,
                spread_p_value=spr_p,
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
