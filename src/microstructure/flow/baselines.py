"""Separate signed trade-volume imbalance baseline (not a substitute for OFI)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from microstructure.orderbook.lob import LOBEvent

FloatArray = NDArray[np.float64]


def compute_signed_trade_volume_imbalance(
    events: Sequence[LOBEvent],
    *,
    bucket_size: int,
) -> FloatArray:
    """Compute bucketed signed aggressive trade volume (+qty BUY, -qty SELL).

    Quote additions and cancellations contribute 0 to this baseline, isolating the
    incremental value of full order-book queue dynamics captured by OFI.
    """
    if bucket_size < 1:
        raise ValueError("bucket_size must be >= 1.")
    n_buckets = len(events) // bucket_size
    if n_buckets < 1:
        raise ValueError("Not enough events to form at least one bucket.")

    out = np.zeros(n_buckets, dtype=np.float64)
    for b in range(n_buckets):
        start = b * bucket_size
        end = start + bucket_size
        signed_vol = 0.0
        for ev in events[start:end]:
            if ev.action == "TRADE":
                if ev.aggressor_side == "BUY":
                    signed_vol += float(ev.qty)
                elif ev.aggressor_side == "SELL":
                    signed_vol -= float(ev.qty)
        out[b] = signed_vol
    return out
