"""Deterministic synthetic L2 LOB simulator with controlled-shock and no-shock regimes."""

from __future__ import annotations

import random
from dataclasses import dataclass

from microstructure.orderbook.lob import BookSnapshot, LimitOrderBook, LOBEvent


@dataclass(frozen=True, slots=True)
class SimulatedLOBStream:
    """Simulated event sequence and synchronized snapshots (initial + post-event)."""

    events: tuple[LOBEvent, ...]
    snapshots: tuple[BookSnapshot, ...]  # length = len(events) + 1


def _seed_initial_book(
    lob: LimitOrderBook,
    *,
    mid_init: float = 75.00,
    tick_size: float = 0.01,
    n_levels: int = 12,
    base_qty: int = 30,
) -> BookSnapshot:
    best_bid = round(mid_init - tick_size, 8)
    best_ask = round(mid_init + tick_size, 8)
    bids = {round(best_bid - i * tick_size, 8): base_qty + 4 * i for i in range(n_levels)}
    asks = {round(best_ask + i * tick_size, 8): base_qty + 4 * i for i in range(n_levels)}
    lob.seed_levels(bids=bids, asks=asks)
    return lob.snapshot(event_id=0, ts_ns=0, max_levels=5)


def simulate_lob_stream(
    *,
    n_buckets: int = 400,
    bucket_size: int = 15,
    shock_strength: float = 0.65,
    tick_size: float = 0.01,
    max_levels: int = 5,
    seed: int = 42,
) -> SimulatedLOBStream:
    """Generate a deterministic synthetic L2 LOB stream under controlled-shock or no-shock mode.

    In controlled-shock mode (``shock_strength > 0``), an AR(1) latent order-flow regime tilts
    quote additions and cancellations across L1-L3 alongside touch trades, so order-book queue
    shifts carry incremental short-horizon predictive power over trade-only volume imbalance.
    In no-shock mode (``shock_strength == 0.0``), arrival/cancel/trade probabilities are strictly
    symmetric around zero drift.
    """
    if not (0.0 <= shock_strength <= 0.95):
        raise ValueError("shock_strength must be in [0.0, 0.95].")

    rng = random.Random(seed)
    lob = LimitOrderBook(tick_size=tick_size)
    init_snap = _seed_initial_book(lob, tick_size=tick_size)

    events: list[LOBEvent] = []
    snapshots: list[BookSnapshot] = [init_snap]
    curr_snap = init_snap

    total_events = n_buckets * bucket_size
    regime_signal = 0.0
    ts_ns = 1_000_000

    for ev_id in range(1, total_events + 1):
        ts_ns += rng.randint(50_000, 500_000)
        if shock_strength > 0.0 and (ev_id - 1) % bucket_size == 0:
            shock_step = rng.gauss(0.0, shock_strength * 0.60)
            regime_signal = max(-0.92, min(0.92, 0.80 * regime_signal + shock_step))
        elif shock_strength == 0.0:
            regime_signal = 0.0

        best_bid = curr_snap.bid_prices[0]
        best_ask = curr_snap.ask_prices[0]
        best_bid_q = curr_snap.bid_sizes[0]
        best_ask_q = curr_snap.ask_sizes[0]
        spread_ticks = max(1, round((best_ask - best_bid) / tick_size))

        p_buy = 0.5 + 0.42 * regime_signal
        is_buy_pressure = rng.random() < p_buy

        # Maintain healthy multi-level depth outside touch so the book never exhausts
        if len(curr_snap.bid_prices) < 4:
            target_px = round(curr_snap.bid_prices[-1] - tick_size, 8)
            ev = LOBEvent(ev_id, ts_ns, "B", "ADD", target_px, rng.randint(25, 45))
        elif len(curr_snap.ask_prices) < 4:
            target_px = round(curr_snap.ask_prices[-1] + tick_size, 8)
            ev = LOBEvent(ev_id, ts_ns, "A", "ADD", target_px, rng.randint(25, 45))
        elif spread_ticks >= 3 and rng.random() < 0.50:
            # Spread tightening via inside-spread limit addition
            if is_buy_pressure:
                ev = LOBEvent(
                    ev_id, ts_ns, "B", "ADD", round(best_bid + tick_size, 8), rng.randint(15, 30)
                )
            else:
                ev = LOBEvent(
                    ev_id, ts_ns, "A", "ADD", round(best_ask - tick_size, 8), rng.randint(15, 30)
                )
        else:
            roll = rng.random()
            if roll < 0.34:
                # Passive quote additions at L1-L3 (route deeper if touch already thick)
                if (is_buy_pressure and best_bid_q > 75) or (
                    (not is_buy_pressure) and best_ask_q > 75
                ):
                    lvl_offset = rng.choices([1, 2], weights=[0.6, 0.4])[0]
                else:
                    lvl_offset = rng.choices([0, 1, 2], weights=[0.50, 0.30, 0.20])[0]
                if is_buy_pressure:
                    px = round(best_bid - lvl_offset * tick_size, 8)
                    ev = LOBEvent(ev_id, ts_ns, "B", "ADD", px, rng.randint(8, 22))
                else:
                    px = round(best_ask + lvl_offset * tick_size, 8)
                    ev = LOBEvent(ev_id, ts_ns, "A", "ADD", px, rng.randint(8, 22))
            elif roll < 0.68:
                # Cancellations across L1-L3 (clears stale depth or pulls liquidity ahead of move)
                lvl_idx = rng.choices([0, 1, 2], weights=[0.60, 0.25, 0.15])[0]
                if is_buy_pressure and len(curr_snap.ask_prices) > lvl_idx + 1:
                    px = curr_snap.ask_prices[lvl_idx]
                    avail = curr_snap.ask_sizes[lvl_idx]
                    qty = (
                        avail
                        if (lvl_idx == 0 and avail <= 25)
                        else min(avail, rng.randint(10, 32))
                    )
                    ev = LOBEvent(ev_id, ts_ns, "A", "CANCEL", px, qty)
                elif (not is_buy_pressure) and len(curr_snap.bid_prices) > lvl_idx + 1:
                    px = curr_snap.bid_prices[lvl_idx]
                    avail = curr_snap.bid_sizes[lvl_idx]
                    qty = (
                        avail
                        if (lvl_idx == 0 and avail <= 25)
                        else min(avail, rng.randint(10, 32))
                    )
                    ev = LOBEvent(ev_id, ts_ns, "B", "CANCEL", px, qty)
                else:
                    ev = LOBEvent(ev_id, ts_ns, "B", "ADD", best_bid, rng.randint(8, 16))
            else:
                # Aggressive market trade consuming touch liquidity
                if is_buy_pressure and len(curr_snap.ask_prices) > 1:
                    qty = (
                        best_ask_q
                        if best_ask_q <= 35
                        else min(best_ask_q, max(15, int(0.55 * best_ask_q)))
                    )
                    ev = LOBEvent(ev_id, ts_ns, "A", "TRADE", best_ask, qty, aggressor_side="BUY")
                elif (not is_buy_pressure) and len(curr_snap.bid_prices) > 1:
                    qty = (
                        best_bid_q
                        if best_bid_q <= 35
                        else min(best_bid_q, max(15, int(0.55 * best_bid_q)))
                    )
                    ev = LOBEvent(ev_id, ts_ns, "B", "TRADE", best_bid, qty, aggressor_side="SELL")
                else:
                    ev = LOBEvent(ev_id, ts_ns, "A", "ADD", best_ask, rng.randint(10, 20))

        curr_snap = lob.apply(ev, max_levels=max_levels)
        events.append(ev)
        snapshots.append(curr_snap)

    return SimulatedLOBStream(events=tuple(events), snapshots=tuple(snapshots))
