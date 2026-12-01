"""Exact event-level Cont-Kukanov-Stoikov (2014) Order Flow Imbalance (OFI)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from microstructure.orderbook.lob import BookSnapshot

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
    """Bucket-aggregated Level-1 and Multi-Level OFI vectors aligned with end-of-bucket mids."""

    ofi_l1: FloatArray
    ofi_levels: FloatArray  # shape: (n_buckets, max_levels)
    mid_end: FloatArray
    spread_end: FloatArray


def compute_event_ofi_matrix(
    snapshots: Sequence[BookSnapshot],
    *,
    max_levels: int = 5,
) -> FloatArray:
    """Compute per-transition OFI matrix of shape (len(snapshots) - 1, max_levels)."""
    if len(snapshots) < 2:
        raise ValueError("At least 2 BookSnapshots are required to compute event OFI.")
    if max_levels < 1:
        raise ValueError("max_levels must be >= 1.")

    n_transitions = len(snapshots) - 1
    out = np.empty((n_transitions, max_levels), dtype=np.float64)
    for idx in range(n_transitions):
        prev_s = snapshots[idx]
        curr_s = snapshots[idx + 1]
        for lvl in range(1, max_levels + 1):
            out[idx, lvl - 1] = level_order_flow_imbalance(prev_s, curr_s, level=lvl)
    return out


def aggregate_ofi_buckets(
    snapshots: Sequence[BookSnapshot],
    *,
    bucket_size: int,
    max_levels: int = 5,
) -> BucketedOFISeries:
    """Aggregate exact event-level OFI into fixed event-count buckets.

    ``snapshots`` must contain the initial seeded snapshot followed by ``n_buckets * bucket_size``
    post-event snapshots so each bucket sums strictly ``bucket_size`` consecutive transitions.
    """
    if bucket_size < 1:
        raise ValueError("bucket_size must be >= 1.")
    event_ofi = compute_event_ofi_matrix(snapshots, max_levels=max_levels)
    n_transitions = event_ofi.shape[0]
    n_buckets = n_transitions // bucket_size
    if n_buckets < 1:
        raise ValueError("Not enough transitions to form at least one bucket.")

    usable_transitions = n_buckets * bucket_size
    trimmed = event_ofi[:usable_transitions].reshape(n_buckets, bucket_size, max_levels)
    ofi_levels = np.sum(trimmed, axis=1)

    end_indices = [bucket_size * (b + 1) for b in range(n_buckets)]
    mid_end = np.array([snapshots[i].mid_price for i in end_indices], dtype=np.float64)
    spread_end = np.array([snapshots[i].spread for i in end_indices], dtype=np.float64)

    return BucketedOFISeries(
        ofi_l1=ofi_levels[:, 0].copy(),
        ofi_levels=ofi_levels,
        mid_end=mid_end,
        spread_end=spread_end,
    )
