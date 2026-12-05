"""Exact event-level CKS (2014) OFI and causal depth-normalized Multi-Level OFI."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from microstructure.orderbook.lob import BookSnapshot, LOBEvent

FloatArray = NDArray[np.float64]


def level_order_flow_imbalance(
    prev_snap: BookSnapshot,
    curr_snap: BookSnapshot,
    *,
    level: int = 1,
) -> float:
    """Compute exact Cont, Kukanov & Stoikov (2014) OFI at a single depth level (1-indexed).

    Bid flow e_B:
      +q_t^B               if P_t^B > P_{t-1}^B
       q_t^B - q_{t-1}^B   if P_t^B == P_{t-1}^B
      -q_{t-1}^B           if P_t^B < P_{t-1}^B
    Ask flow e_A:
      -q_{t-1}^A           if P_t^A > P_{t-1}^A
       q_t^A - q_{t-1}^A   if P_t^A == P_{t-1}^A
      +q_t^A               if P_t^A < P_{t-1}^A
    OFI = e_B - e_A.
    """
    p_b_prev, q_b_prev = prev_snap.level("B", level)
    p_b_curr, q_b_curr = curr_snap.level("B", level)
    p_a_prev, q_a_prev = prev_snap.level("A", level)
    p_a_curr, q_a_curr = curr_snap.level("A", level)

    if p_b_curr > p_b_prev:
        e_b = float(q_b_curr)
    elif p_b_curr == p_b_prev:
        e_b = float(q_b_curr - q_b_prev)
    else:
        e_b = -float(q_b_prev)

    if p_a_curr < p_a_prev:
        e_a = float(q_a_curr)
    elif p_a_curr == p_a_prev:
        e_a = float(q_a_curr - q_a_prev)
    else:
        e_a = -float(q_a_prev)

    return e_b - e_a


@dataclass(frozen=True, slots=True)
class BucketedOFISeries:
    """Bucket-aggregated raw & depth-normalized OFI vectors aligned with end-of-bucket mids."""

    ofi_l1: FloatArray
    ofi_levels: FloatArray  # shape: (n_buckets, max_levels)
    ofi_normalized_levels: FloatArray  # shape: (n_buckets, max_levels), Xu-Gould-Howison scaling
    avg_depth_per_bucket: FloatArray  # shape: (n_buckets,) causal average top-M queue depth
    mid_end: FloatArray
    spread_end: FloatArray
    t0_ns: int = 0
    bucket_seconds: float | None = None


def compute_event_ofi_matrix(
    snapshots: Sequence[BookSnapshot],
    *,
    max_levels: int = 5,
    events: Sequence[LOBEvent] | None = None,
) -> FloatArray:
    """Compute per-transition OFI matrix of shape (len(snapshots) - 1, max_levels).

    When ``events`` is supplied, transitions tagged ``action="UNSUPPORTED"`` (such as
    LOBSTER Type 6/7 crosses or halts) contribute ``0.0`` OFI so non-order state shifts
    are never fabricated as order-flow imbalance while keeping snapshot alignment intact.
    """
    if len(snapshots) < 2:
        raise ValueError("At least 2 BookSnapshots are required to compute event OFI.")
    if max_levels < 1:
        raise ValueError("max_levels must be >= 1.")

    n_transitions = len(snapshots) - 1
    if events is not None and len(events) != n_transitions:
        raise ValueError(
            f"Expected len(events) == {n_transitions} matching transitions, got {len(events)}."
        )
    out = np.empty((n_transitions, max_levels), dtype=np.float64)
    for idx in range(n_transitions):
        if events is not None and events[idx].action == "UNSUPPORTED":
            out[idx, :] = 0.0
            continue
        prev_s = snapshots[idx]
        curr_s = snapshots[idx + 1]
        for lvl in range(1, max_levels + 1):
            out[idx, lvl - 1] = level_order_flow_imbalance(prev_s, curr_s, level=lvl)
    return out


def compute_snapshot_avg_depth(snapshot: BookSnapshot, *, max_levels: int = 5) -> float:
    """Compute mean resting size across levels 1..max_levels on both sides of a snapshot."""
    total = 0.0
    count = 0
    for lvl in range(1, max_levels + 1):
        _, qb = snapshot.level("B", lvl)
        _, qa = snapshot.level("A", lvl)
        total += float(qb + qa)
        count += 2
    return total / float(max(count, 1))


def _finalize_bucketed_ofi(
    *,
    ofi_levels: FloatArray,
    avg_depths: FloatArray,
    mid_end: FloatArray,
    spread_end: FloatArray,
    t0_ns: int = 0,
    bucket_seconds: float | None = None,
) -> BucketedOFISeries:
    safe_depths = np.where(np.isfinite(avg_depths) & (avg_depths > 1e-12), avg_depths, 1.0)
    ofi_normalized = ofi_levels / safe_depths[:, np.newaxis]
    return BucketedOFISeries(
        ofi_l1=ofi_levels[:, 0].copy(),
        ofi_levels=ofi_levels,
        ofi_normalized_levels=ofi_normalized,
        avg_depth_per_bucket=safe_depths,
        mid_end=mid_end,
        spread_end=spread_end,
        t0_ns=t0_ns,
        bucket_seconds=bucket_seconds,
    )


def aggregate_ofi_buckets(
    snapshots: Sequence[BookSnapshot],
    *,
    bucket_size: int,
    max_levels: int = 5,
    events: Sequence[LOBEvent] | None = None,
) -> BucketedOFISeries:
    """Aggregate exact event-level OFI and causal depth-normalized OFI into event buckets.

    Depth normalization follows Xu, Gould & Howison (2019), dividing each bucket's raw OFI
    vector strictly by that bucket's own average resting depth across top ``max_levels``
    (zero future depth leakage). ``snapshots`` must start with initial seeded snapshot.
    """
    if bucket_size < 1:
        raise ValueError("bucket_size must be >= 1.")
    event_ofi = compute_event_ofi_matrix(snapshots, max_levels=max_levels, events=events)
    n_transitions = event_ofi.shape[0]
    n_buckets = n_transitions // bucket_size
    if n_buckets < 1:
        raise ValueError("Not enough transitions to form at least one bucket.")

    usable_transitions = n_buckets * bucket_size
    trimmed = event_ofi[:usable_transitions].reshape(n_buckets, bucket_size, max_levels)
    ofi_levels = np.sum(trimmed, axis=1)

    # Causal within-bucket average depth across post-event snapshots in each bucket
    avg_depths = np.empty(n_buckets, dtype=np.float64)
    for b in range(n_buckets):
        start_snap = b * bucket_size + 1
        end_snap = (b + 1) * bucket_size + 1
        depths = [
            compute_snapshot_avg_depth(snapshots[s_idx], max_levels=max_levels)
            for s_idx in range(start_snap, end_snap)
        ]
        avg_depths[b] = float(np.mean(depths))

    end_indices = [bucket_size * (b + 1) for b in range(n_buckets)]
    mid_end = np.array([snapshots[i].mid_price for i in end_indices], dtype=np.float64)
    spread_end = np.array([snapshots[i].spread for i in end_indices], dtype=np.float64)

    return _finalize_bucketed_ofi(
        ofi_levels=ofi_levels,
        avg_depths=avg_depths,
        mid_end=mid_end,
        spread_end=spread_end,
    )


def aggregate_ofi_time_buckets(
    events: Sequence[LOBEvent],
    snapshots: Sequence[BookSnapshot],
    *,
    bucket_seconds: float,
    max_levels: int = 5,
) -> BucketedOFISeries:
    """Aggregate exact event-level OFI and causal depth into wall-clock buckets via ``ts_ns``.

    Empty clock intervals carry forward the latest past mid-price, spread, and average depth
    strictly causally (zero future-state leakage).
    """
    if bucket_seconds <= 0.0:
        raise ValueError("bucket_seconds must be > 0.")
    if len(snapshots) != len(events) + 1:
        raise ValueError("snapshots must have length len(events) + 1.")
    if not events:
        raise ValueError("At least one event is required for clock-time bucketing.")

    event_ofi = compute_event_ofi_matrix(snapshots, max_levels=max_levels, events=events)
    t0_ns = snapshots[0].ts_ns
    t_end_ns = events[-1].ts_ns
    if t_end_ns < t0_ns:
        raise ValueError("Event timestamps cannot precede initial snapshot timestamp.")

    step_ns = max(1, int(round(bucket_seconds * 1_000_000_000.0)))
    n_buckets = int((t_end_ns - t0_ns) // step_ns) + 1
    if n_buckets < 2:
        raise ValueError("Time span insufficient to form multiple clock-time buckets.")

    ofi_levels = np.zeros((n_buckets, max_levels), dtype=np.float64)
    depth_sums = np.zeros(n_buckets, dtype=np.float64)
    depth_counts = np.zeros(n_buckets, dtype=np.int64)
    mid_end = np.full(n_buckets, math.nan, dtype=np.float64)
    spread_end = np.full(n_buckets, math.nan, dtype=np.float64)

    for idx, ev in enumerate(events):
        b_idx = min(n_buckets - 1, max(0, int((ev.ts_ns - t0_ns) // step_ns)))
        ofi_levels[b_idx] += event_ofi[idx]
        post_s = snapshots[idx + 1]
        depth_sums[b_idx] += compute_snapshot_avg_depth(post_s, max_levels=max_levels)
        depth_counts[b_idx] += 1
        mid_end[b_idx] = post_s.mid_price
        spread_end[b_idx] = post_s.spread

    avg_depths = np.empty(n_buckets, dtype=np.float64)
    prev_mid = snapshots[0].mid_price
    prev_spread = snapshots[0].spread
    prev_depth = compute_snapshot_avg_depth(snapshots[0], max_levels=max_levels)
    for b in range(n_buckets):
        if depth_counts[b] > 0:
            prev_depth = depth_sums[b] / float(depth_counts[b])
        avg_depths[b] = prev_depth
        if math.isfinite(mid_end[b]):
            prev_mid = mid_end[b]
        else:
            mid_end[b] = prev_mid
        if math.isfinite(spread_end[b]):
            prev_spread = spread_end[b]
        else:
            spread_end[b] = prev_spread

    return _finalize_bucketed_ofi(
        ofi_levels=ofi_levels,
        avg_depths=avg_depths,
        mid_end=mid_end,
        spread_end=spread_end,
        t0_ns=t0_ns,
        bucket_seconds=bucket_seconds,
    )
