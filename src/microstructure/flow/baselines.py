"""Trade-direction inference (Lee-Ready & tick rule) and signed trade-volume baselines."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from microstructure.orderbook.lob import BookSnapshot, LOBEvent

FloatArray = NDArray[np.float64]


def classify_trade_direction(
    trade_price: float,
    *,
    aggressor_side: str | None = None,
    pre_trade_mid: float | None = None,
    prev_trade_price: float | None = None,
    prev_trade_sign: int = 0,
) -> int:
    """Classify trade direction (+1 buyer-initiated, -1 seller-initiated, 0 unknown).

    Priority order:
    1. Explicit exchange ``aggressor_side`` tag (``BUY`` -> +1, ``SELL`` -> -1).
    2. Lee-Ready (1991) quote test against ``pre_trade_mid`` (above mid -> +1, below -> -1).
    3. Tick-rule fallback for midpoint or unquoted prints (uptick -> +1, downtick -> -1,
       zero-tick preserves ``prev_trade_sign``).
    """
    if aggressor_side == "BUY":
        return 1
    if aggressor_side == "SELL":
        return -1

    if pre_trade_mid is not None and math.isfinite(pre_trade_mid):
        diff_mid = trade_price - pre_trade_mid
        if diff_mid > 1e-12:
            return 1
        if diff_mid < -1e-12:
            return -1

    if prev_trade_price is not None and math.isfinite(prev_trade_price):
        diff_px = trade_price - prev_trade_price
        if diff_px > 1e-12:
            return 1
        if diff_px < -1e-12:
            return -1
        return prev_trade_sign

    return 0


def compute_signed_trade_volume_imbalance(
    events: Sequence[LOBEvent],
    *,
    bucket_size: int,
    pre_trade_snapshots: Sequence[BookSnapshot] | None = None,
    allow_lee_ready_fallback: bool = True,
) -> FloatArray:
    """Compute bucketed signed aggressive trade volume (+qty BUY, -qty SELL).

    Quote additions and cancellations contribute 0 to this baseline, isolating the
    incremental value of order-book queue updates captured by OFI. When a TRADE event
    lacks ``aggressor_side`` (if constructed from unflagged feeds) and
    ``allow_lee_ready_fallback`` is enabled, applies Lee-Ready + tick-rule inference.
    """
    if bucket_size < 1:
        raise ValueError("bucket_size must be >= 1.")
    n_buckets = len(events) // bucket_size
    if n_buckets < 1:
        raise ValueError("Not enough events to form at least one bucket.")
    if pre_trade_snapshots is not None and len(pre_trade_snapshots) < len(events):
        raise ValueError("pre_trade_snapshots must have at least len(events) entries.")

    out = np.zeros(n_buckets, dtype=np.float64)
    prev_px: float | None = None
    prev_sign = 0

    for b in range(n_buckets):
        start = b * bucket_size
        end = start + bucket_size
        signed_vol = 0.0
        for idx in range(start, end):
            ev = events[idx]
            if ev.action != "TRADE":
                continue
            mid_pre = (
                pre_trade_snapshots[idx].mid_price if pre_trade_snapshots is not None else None
            )
            if ev.aggressor_side is not None or allow_lee_ready_fallback:
                sign = classify_trade_direction(
                    ev.price,
                    aggressor_side=ev.aggressor_side,
                    pre_trade_mid=mid_pre,
                    prev_trade_price=prev_px,
                    prev_trade_sign=prev_sign,
                )
            else:
                sign = 0
            signed_vol += float(sign * ev.qty)
            prev_px = ev.price
            if sign != 0:
                prev_sign = sign
        out[b] = signed_vol
    return out
