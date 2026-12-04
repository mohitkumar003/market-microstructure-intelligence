"""Unit tests for deterministic Level-2 Limit Order Book invariants."""

from __future__ import annotations

import math

import pytest

from microstructure.orderbook.lob import LimitOrderBook, LOBEvent, LOBInvariantError


def test_lob_seed_snapshot_add_cancel_trade_invariants() -> None:
    lob = LimitOrderBook(tick_size=0.01)
    lob.seed_levels(bids={99.99: 20, 99.98: 30}, asks={100.01: 25, 100.02: 40})
    snap0 = lob.snapshot(event_id=0, ts_ns=0, max_levels=3)
    assert snap0.mid_price == pytest.approx(100.00)
    assert snap0.spread == pytest.approx(0.02)
    assert snap0.level("B", 1) == (99.99, 20)
    assert snap0.level("A", 2) == (100.02, 40)
    assert snap0.level("B", 5) == (0.0, 0)

    # Add inside-spread bid
    snap1 = lob.apply(LOBEvent(1, 10, "B", "ADD", 100.00, 15))
    assert snap1.bid_prices[0] == pytest.approx(100.00)
    assert snap1.spread == pytest.approx(0.01)

    # Trade consumes best ask completely -> ask shifts up to 100.02
    snap2 = lob.apply(LOBEvent(2, 20, "A", "TRADE", 100.01, 25, aggressor_side="BUY"))
    assert snap2.ask_prices[0] == pytest.approx(100.02)
    assert snap2.mid_price == pytest.approx(100.01)

    # Partial cancel on bid
    snap3 = lob.apply(LOBEvent(3, 30, "B", "CANCEL", 100.00, 5))
    assert snap3.bid_sizes[0] == 10


def test_lob_rejects_crossed_book_overcancel_out_of_order_and_missing_aggressor() -> None:
    lob = LimitOrderBook(tick_size=0.01)
    lob.seed_levels(bids={99.99: 20}, asks={100.01: 20})

    with pytest.raises(LOBInvariantError, match="Crossed or locked book"):
        lob.apply(LOBEvent(1, 10, "B", "ADD", 100.01, 5))

    lob2 = LimitOrderBook(tick_size=0.01)
    lob2.seed_levels(bids={99.99: 20}, asks={100.01: 20, 100.02: 30})
    with pytest.raises(LOBInvariantError, match="exceeds resting qty"):
        lob2.apply(LOBEvent(1, 10, "A", "CANCEL", 100.01, 25))

    with pytest.raises(LOBInvariantError, match="aggressor_side"):
        lob2.apply(LOBEvent(2, 20, "A", "TRADE", 100.01, 5, aggressor_side=None))

    with pytest.raises(LOBInvariantError, match="Incoherent TRADE side"):
        lob2.apply(LOBEvent(2, 20, "A", "TRADE", 100.01, 5, aggressor_side="SELL"))

    with pytest.raises(LOBInvariantError, match="Non-touch TRADE"):
        lob2.apply(LOBEvent(2, 20, "A", "TRADE", 100.02, 5, aggressor_side="BUY"))

    with pytest.raises(LOBInvariantError, match="finite and positive"):
        lob2.apply(LOBEvent(2, 20, "B", "ADD", -1.0, 5))

    with pytest.raises(LOBInvariantError, match="qty must be positive"):
        lob2.apply(LOBEvent(3, 30, "B", "ADD", 99.98, 0))

    lob2.apply(LOBEvent(4, 50, "B", "ADD", 99.98, 5))
    with pytest.raises(LOBInvariantError, match="Out-of-order timestamp"):
        lob2.apply(LOBEvent(5, 40, "B", "ADD", 99.98, 5))


def test_lob_sweep_and_empty_side_recovery_when_configured() -> None:
    lob = LimitOrderBook(tick_size=0.01, require_two_sided=False, allow_trade_sweep=True)
    lob.seed_levels(bids={99.99: 20}, asks={100.01: 15, 100.02: 20})

    # Sweep clears all ask liquidity -> one-sided book returns NaN mid/spread without crashing
    snap = lob.apply(LOBEvent(1, 10, "A", "TRADE", 100.01, 35, aggressor_side="BUY"))
    assert snap.ask_prices == ()
    assert math.isnan(snap.mid_price)
    assert math.isnan(snap.spread)

    # Replenish ask restores valid two-sided book
    snap_rep = lob.apply(LOBEvent(2, 20, "A", "ADD", 100.03, 10))
    assert snap_rep.mid_price == pytest.approx(100.01)
    assert snap_rep.spread == pytest.approx(0.04)


def test_lob_hidden_trade_preserves_visible_depth_and_checks_coherence() -> None:
    lob = LimitOrderBook(tick_size=0.01)
    lob.seed_levels(bids={99.99: 20}, asks={100.03: 25})
    snap0 = lob.snapshot(event_id=0, ts_ns=0, max_levels=2)

    # Hidden midpoint fill (e.g., LOBSTER Type 5) preserves visible depth & spread unchanged
    snap1 = lob.apply(
        LOBEvent(1, 10, "A", "TRADE", 100.01, 100, aggressor_side="BUY", is_hidden=True)
    )
    assert snap1.bid_prices == snap0.bid_prices
    assert snap1.bid_sizes == snap0.bid_sizes
    assert snap1.ask_prices == snap0.ask_prices
    assert snap1.ask_sizes == snap0.ask_sizes

    with pytest.raises(LOBInvariantError, match="Incoherent TRADE side"):
        lob.apply(
            LOBEvent(2, 20, "B", "TRADE", 100.01, 10, aggressor_side="BUY", is_hidden=True)
        )
