"""Deterministic Level-2 Limit Order Book (LOB) state engine and invariants."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Side = Literal["B", "A"]
Action = Literal["ADD", "CANCEL", "TRADE"]
AggressorSide = Literal["BUY", "SELL"]


class LOBInvariantError(ValueError):
    """Raised when an event violates LOB state invariants (e.g., crossed book or bad qty)."""


@dataclass(frozen=True, slots=True)
class LOBEvent:
    """Single order-book event (quote add/cancel or aggressive trade)."""

    event_id: int
    ts_ns: int
    side: Side
    action: Action
    price: float
    qty: int
    aggressor_side: AggressorSide | None = None


@dataclass(frozen=True, slots=True)
class BookSnapshot:
    """Immutable top-K L2 order-book snapshot after applying a single LOBEvent."""

    event_id: int
    ts_ns: int
    bid_prices: tuple[float, ...]
    bid_sizes: tuple[int, ...]
    ask_prices: tuple[float, ...]
    ask_sizes: tuple[int, ...]
    mid_price: float
    spread: float

    def level(self, side: Side, depth_level: int) -> tuple[float, int]:
        """Return 1-indexed (price, size) at depth_level, or (0.0, 0) if absent."""
        if depth_level < 1:
            raise ValueError(f"depth_level must be >= 1, got {depth_level}")
        idx = depth_level - 1
        if side == "B":
            if idx < len(self.bid_prices):
                return self.bid_prices[idx], self.bid_sizes[idx]
            return 0.0, 0
        if idx < len(self.ask_prices):
            return self.ask_prices[idx], self.ask_sizes[idx]
        return 0.0, 0


class LimitOrderBook:
    """Minimal, deterministic price-level L2 Limit Order Book."""

    def __init__(self, *, tick_size: float = 0.01) -> None:
        if tick_size <= 0.0:
            raise ValueError("tick_size must be positive.")
        self.tick_size = tick_size
        self._bids: dict[float, int] = {}
        self._asks: dict[float, int] = {}
        self._last_ts_ns: int = -1

    def _round_price(self, price: float) -> float:
        ticks = round(price / self.tick_size)
        return round(ticks * self.tick_size, 8)

    def seed_levels(
        self,
        *,
        bids: dict[float, int],
        asks: dict[float, int],
    ) -> None:
        """Initialize book depth with non-crossed positive quantities."""
        self._bids = {
            self._round_price(p): q for p, q in bids.items() if q > 0
        }
        self._asks = {
            self._round_price(p): q for p, q in asks.items() if q > 0
        }
        self._check_invariants()

    def _best_bid(self) -> float | None:
        return max(self._bids) if self._bids else None

    def _best_ask(self) -> float | None:
        return min(self._asks) if self._asks else None

    def _check_invariants(self) -> None:
        best_bid = self._best_bid()
        best_ask = self._best_ask()
        if best_bid is None or best_ask is None:
            raise LOBInvariantError("Book must retain at least one bid and one ask level.")
        if best_bid >= best_ask:
            raise LOBInvariantError(
                f"Crossed or locked book detected: best_bid={best_bid} >= best_ask={best_ask}"
            )

    def apply(self, event: LOBEvent, *, max_levels: int = 5) -> BookSnapshot:
        """Apply one LOBEvent deterministically and return the resulting top-K snapshot."""
        if event.qty <= 0:
            raise LOBInvariantError(f"Event qty must be positive, got {event.qty}.")
        if event.ts_ns < self._last_ts_ns:
            raise LOBInvariantError(
                f"Out-of-order timestamp {event.ts_ns} < {self._last_ts_ns}."
            )
        self._last_ts_ns = event.ts_ns
        px = self._round_price(event.price)
        book_side = self._bids if event.side == "B" else self._asks

        if event.action == "ADD":
            book_side[px] = book_side.get(px, 0) + event.qty
        elif event.action in ("CANCEL", "TRADE"):
            if event.action == "TRADE" and event.aggressor_side is None:
                raise LOBInvariantError("TRADE events must specify aggressor_side ('BUY'/'SELL').")
            current_qty = book_side.get(px, 0)
            if event.qty > current_qty:
                raise LOBInvariantError(
                    f"{event.action} qty {event.qty} exceeds resting qty {current_qty} "
                    f"at {event.side}@{px}."
                )
            remaining = current_qty - event.qty
            if remaining == 0:
                book_side.pop(px, None)
            else:
                book_side[px] = remaining
        else:
            raise LOBInvariantError(f"Unsupported event action: {event.action}")

        self._check_invariants()
        return self.snapshot(event_id=event.event_id, ts_ns=event.ts_ns, max_levels=max_levels)

    def snapshot(self, *, event_id: int, ts_ns: int, max_levels: int = 5) -> BookSnapshot:
        """Return sorted top-K bid/ask depth, mid-price, and spread."""
        self._check_invariants()
        sorted_bids = sorted(self._bids.items(), key=lambda item: item[0], reverse=True)[
            :max_levels
        ]
        sorted_asks = sorted(self._asks.items(), key=lambda item: item[0])[:max_levels]
        best_bid = sorted_bids[0][0]
        best_ask = sorted_asks[0][0]
        return BookSnapshot(
            event_id=event_id,
            ts_ns=ts_ns,
            bid_prices=tuple(p for p, _ in sorted_bids),
            bid_sizes=tuple(q for _, q in sorted_bids),
            ask_prices=tuple(p for p, _ in sorted_asks),
            ask_sizes=tuple(q for _, q in sorted_asks),
            mid_price=0.5 * (best_bid + best_ask),
            spread=round(best_ask - best_bid, 8),
        )
