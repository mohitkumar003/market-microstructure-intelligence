"""Unit tests verifying exact Cont-Kukanov-Stoikov (2014) OFI rules and baseline."""

from __future__ import annotations

import pytest

from microstructure.flow.baselines import compute_signed_trade_volume_imbalance
from microstructure.flow.ofi import aggregate_ofi_buckets, level_order_flow_imbalance
from microstructure.orderbook.lob import BookSnapshot, LOBEvent


def _snap(
    ev_id: int,
    bids: tuple[tuple[float, int], ...],
    asks: tuple[tuple[float, int], ...],
) -> BookSnapshot:
    return BookSnapshot(
        event_id=ev_id,
        ts_ns=ev_id * 100,
        bid_prices=tuple(p for p, _ in bids),
        bid_sizes=tuple(q for _, q in bids),
        ask_prices=tuple(p for p, _ in asks),
        ask_sizes=tuple(q for _, q in asks),
        mid_price=0.5 * (bids[0][0] + asks[0][0]),
        spread=round(asks[0][0] - bids[0][0], 8),
    )


def test_cks_ofi_all_price_and_size_transitions() -> None:
    s0 = _snap(0, ((100.00, 20), (99.99, 30)), ((100.02, 25), (100.03, 40)))

    # Case 1: Bid rises (100.00 -> 100.01, size 12) => e_B = +12; ask unchanged => OFI = +12
    s_bid_up = _snap(1, ((100.01, 12), (100.00, 20)), ((100.02, 25), (100.03, 40)))
    assert level_order_flow_imbalance(s0, s_bid_up, level=1) == pytest.approx(12.0)

    # Case 2: Bid price unchanged, size increases 20 -> 35; ask price unchanged, size drops 25 -> 15
    # e_B = +15, e_A = -10 => OFI = +25
    s_same = _snap(2, ((100.00, 35), (99.99, 30)), ((100.02, 15), (100.03, 40)))
    assert level_order_flow_imbalance(s0, s_same, level=1) == pytest.approx(25.0)

    # Case 3: Bid drops (100.00 -> 99.99, old size 20 gone) => e_B = -20
    # Ask rises (100.02 -> 100.03, old size 25 gone) => e_A = -25 => OFI = -20 - (-25) = +5
    s_both_shift_up_ask_down_bid = _snap(3, ((99.99, 30),), ((100.03, 40),))
    assert level_order_flow_imbalance(s0, s_both_shift_up_ask_down_bid, level=1) == pytest.approx(
        5.0
    )

    # Case 4: Ask price drops (100.02 -> 100.01, new size 18) => e_A = +18 => OFI = -18
    s_ask_down = _snap(4, ((100.00, 20), (99.99, 30)), ((100.01, 18), (100.02, 25)))
    assert level_order_flow_imbalance(s0, s_ask_down, level=1) == pytest.approx(-18.0)


def test_multilevel_ofi_and_separate_trade_volume_baseline() -> None:
    s0 = _snap(0, ((100.00, 20), (99.99, 30)), ((100.02, 25), (100.03, 40)))
    # Event 1: L2 bid increases 30 -> 50 (quote add only, zero trade!)
    s1 = _snap(1, ((100.00, 20), (99.99, 50)), ((100.02, 25), (100.03, 40)))
    # Event 2: BUY trade hits ask at 100.02 for 10 lots
    s2 = _snap(2, ((100.00, 20), (99.99, 50)), ((100.02, 15), (100.03, 40)))

    events = [
        LOBEvent(1, 10, "B", "ADD", 99.99, 20),
        LOBEvent(2, 20, "A", "TRADE", 100.02, 10, aggressor_side="BUY"),
    ]
    buckets = aggregate_ofi_buckets([s0, s1, s2], bucket_size=2, max_levels=2)
    tvi = compute_signed_trade_volume_imbalance(events, bucket_size=2)

    assert buckets.ofi_l1[0] == pytest.approx(10.0)
    assert buckets.ofi_levels[0, 1] == pytest.approx(20.0)  # Level-2 quote add captured!
    assert tvi[0] == pytest.approx(10.0)  # Trade baseline ignores L2 quote add

    # Depth normalization divides by mean top-2 depth across snapshots s1, s2:
    # s1: (20+25+50+40)/4 = 33.75; s2: (20+15+50+40)/4 = 31.25 => avg = 32.5
    assert buckets.avg_depth_per_bucket[0] == pytest.approx(32.5)
    assert buckets.ofi_normalized_levels[0, 0] == pytest.approx(10.0 / 32.5)
    assert buckets.ofi_normalized_levels[0, 1] == pytest.approx(20.0 / 32.5)


def test_lee_ready_and_tick_rule_trade_classification() -> None:
    from microstructure.flow.baselines import classify_trade_direction

    # Explicit tag overrides quotes
    assert classify_trade_direction(100.00, aggressor_side="BUY", pre_trade_mid=100.05) == 1
    assert classify_trade_direction(100.05, aggressor_side="SELL", pre_trade_mid=100.00) == -1

    # Quote rule against pre-trade midpoint
    assert classify_trade_direction(100.02, pre_trade_mid=100.00) == 1
    assert classify_trade_direction(99.98, pre_trade_mid=100.00) == -1

    # Midpoint trade falls back to tick rule (uptick/downtick/zero-tick)
    assert classify_trade_direction(100.00, pre_trade_mid=100.00, prev_trade_price=99.99) == 1
    assert classify_trade_direction(100.00, pre_trade_mid=100.00, prev_trade_price=100.01) == -1
    assert (
        classify_trade_direction(
            100.00, pre_trade_mid=100.00, prev_trade_price=100.00, prev_trade_sign=-1
        )
        == -1
    )

    # Bucketed baseline falls back to Lee-Ready/tick inference when aggressor_side=None
    s0 = _snap(0, ((100.00, 20),), ((100.02, 20),))  # mid = 100.01
    events = [
        LOBEvent(1, 10, "A", "TRADE", 100.02, 12, aggressor_side=None),  # > 100.01 => BUY (+12)
        LOBEvent(2, 20, "B", "TRADE", 100.00, 5, aggressor_side=None),   # < 100.01 => SELL (-5)
    ]
    tvi = compute_signed_trade_volume_imbalance(
        events, bucket_size=2, pre_trade_snapshots=[s0, s0]
    )
    assert tvi[0] == pytest.approx(7.0)


def test_clock_time_ofi_and_trade_volume_carry_forward_causally() -> None:
    from microstructure.flow.baselines import compute_signed_trade_volume_time_buckets
    from microstructure.flow.ofi import aggregate_ofi_time_buckets

    s0 = _snap(0, ((100.00, 20),), ((100.02, 20),))
    # Event 1 at t = 0.2s: BUY trade takes 10 lots from ask (OFI = +10)
    s1 = _snap(1, ((100.00, 20),), ((100.02, 10),))
    # Gap across second 1 (t in [1s, 2s)) -> must carry forward s1 mid without peeking at s2!
    # Event 2 at t = 2.5s: bid jumps to 100.01 with size 15 (OFI = +15)
    s2 = _snap(2, ((100.01, 15),), ((100.02, 10),))
    events = [
        LOBEvent(1, 200_000_000, "A", "TRADE", 100.02, 10, aggressor_side="BUY"),
        LOBEvent(2, 2_500_000_000, "B", "ADD", 100.01, 15),
    ]
    tb = aggregate_ofi_time_buckets(events, [s0, s1, s2], bucket_seconds=1.0, max_levels=1)
    assert tb.ofi_l1.tolist() == pytest.approx([10.0, 0.0, 15.0])
    assert tb.mid_end.tolist() == pytest.approx([100.01, 100.01, 100.015])
    tvi_t = compute_signed_trade_volume_time_buckets(
        events, t0_ns=tb.t0_ns, n_buckets=tb.ofi_l1.size, bucket_seconds=1.0
    )
    assert tvi_t.tolist() == pytest.approx([10.0, 0.0, 0.0])
