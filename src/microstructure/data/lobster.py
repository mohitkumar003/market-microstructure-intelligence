"""Public LOBSTER NASDAQ TotalView-ITCH Level-K message and orderbook CSV loader."""

from __future__ import annotations

import csv
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from microstructure.orderbook.lob import (
    Action,
    AggressorSide,
    BookSnapshot,
    LOBEvent,
    LOBInvariantError,
    Side,
)

LOBSTER_AAPL_5_MSG_URL = (
    "https://huggingface.co/datasets/totalorganfailure/lobster-data/resolve/main/"
    "LOBSTER_SampleFile_AAPL_2012-06-21_5/AAPL_2012-06-21_34200000_57600000_message_5.csv"
)
LOBSTER_AAPL_5_BOOK_URL = (
    "https://huggingface.co/datasets/totalorganfailure/lobster-data/resolve/main/"
    "LOBSTER_SampleFile_AAPL_2012-06-21_5/AAPL_2012-06-21_34200000_57600000_orderbook_5.csv"
)

_LOBSTER_SENTINEL = 9_000_000_000  # LOBSTER uses +/-9999999999 for empty price slots


@dataclass(frozen=True, slots=True)
class LobsterDataset:
    """Synchronized pre/post snapshots and events parsed from public LOBSTER sample CSVs."""

    events: tuple[LOBEvent, ...]
    snapshots: tuple[BookSnapshot, ...]  # length == len(events) when aligned to post-event rows
    source_description: str


def download_lobster_sample(
    raw_dir: Path,
    *,
    timeout_seconds: float = 30.0,
) -> tuple[Path, Path]:
    """Download public AAPL 2012-06-21 5-level LOBSTER sample CSVs if not already cached."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    msg_path = raw_dir / "AAPL_2012-06-21_34200000_57600000_message_5.csv"
    book_path = raw_dir / "AAPL_2012-06-21_34200000_57600000_orderbook_5.csv"

    for url, dest in (
        (LOBSTER_AAPL_5_MSG_URL, msg_path),
        (LOBSTER_AAPL_5_BOOK_URL, book_path),
    ):
        if not dest.exists():
            req = urllib.request.Request(url, headers={"User-Agent": "microstructure-research/0.1"})
            with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                dest.write_bytes(resp.read())
    return msg_path, book_path


def _parse_orderbook_row(
    row: list[str],
    *,
    event_id: int,
    ts_ns: int,
    n_levels: int,
) -> BookSnapshot:
    # LOBSTER orderbook format per level m=1..K: AskPrice_m, AskSize_m, BidPrice_m, BidSize_m
    ask_prices: list[float] = []
    ask_sizes: list[int] = []
    bid_prices: list[float] = []
    bid_sizes: list[int] = []
    for lvl in range(n_levels):
        base = 4 * lvl
        ap_raw = int(row[base])
        aq = int(row[base + 1])
        bp_raw = int(row[base + 2])
        bq = int(row[base + 3])
        if 0 < ap_raw < _LOBSTER_SENTINEL and aq > 0:
            ask_prices.append(ap_raw / 10_000.0)
            ask_sizes.append(aq)
        if 0 < bp_raw < _LOBSTER_SENTINEL and bq > 0:
            bid_prices.append(bp_raw / 10_000.0)
            bid_sizes.append(bq)

    if bid_prices and ask_prices:
        mid = 0.5 * (bid_prices[0] + ask_prices[0])
        spread = round(ask_prices[0] - bid_prices[0], 8)
    else:
        mid = float("nan")
        spread = float("nan")
    return BookSnapshot(
        event_id=event_id,
        ts_ns=ts_ns,
        bid_prices=tuple(bid_prices),
        bid_sizes=tuple(bid_sizes),
        ask_prices=tuple(ask_prices),
        ask_sizes=tuple(ask_sizes),
        mid_price=mid,
        spread=spread,
    )


def _map_lobster_message(
    msg_row: list[str],
    *,
    event_id: int,
    ts_ns: int,
) -> LOBEvent:
    """Convert a LOBSTER message row into a LOBEvent without dropping row indices.

    LOBSTER direction convention: +1 buy limit order, -1 sell limit order.
    For executions (type 4 visible limit, type 5 hidden limit): direction == -1 means
    a resting sell limit order was hit (buyer-initiated ``BUY`` aggressor on passive
    side ``A``); direction == +1 means a resting buy limit order was hit
    (seller-initiated ``SELL`` aggressor on passive side ``B``). Note that type 5
    hidden executions preserve visible L2 depth unchanged (OFI == 0) while contributing
    signed volume to the trade-volume baseline. Unsupported message types (e.g. Type 6
    auction crosses, Type 7 trading halts) or non-positive qty/price rows are explicitly
    tagged ``action="UNSUPPORTED"`` so subsequent event-to-snapshot pairs never shift.
    """
    ev_type = int(msg_row[1])
    raw_qty = int(msg_row[3])
    raw_px = int(msg_row[4]) / 10_000.0
    direction = int(msg_row[5])

    if ev_type not in (1, 2, 3, 4, 5) or raw_qty <= 0 or raw_px <= 0.0:
        safe_side: Side = "A" if direction == -1 else "B"
        return LOBEvent(
            event_id=event_id,
            ts_ns=ts_ns,
            side=safe_side,
            action="UNSUPPORTED",
            price=max(0.0, raw_px),
            qty=max(0, raw_qty),
            aggressor_side=None,
            is_hidden=False,
        )
    if direction not in (-1, 1):
        raise LOBInvariantError(
            f"Invalid LOBSTER direction={direction} for event_type={ev_type} "
            f"(expected -1 or +1)."
        )

    if ev_type == 1:
        action: Action = "ADD"
        side: Side = "B" if direction == 1 else "A"
        aggr: AggressorSide | None = None
        is_hidden = False
    elif ev_type in (2, 3):
        action = "CANCEL"
        side = "B" if direction == 1 else "A"
        aggr = None
        is_hidden = False
    else:
        action = "TRADE"
        is_hidden = ev_type == 5
        if direction == -1:
            side = "A"
            aggr = "BUY"
        else:
            side = "B"
            aggr = "SELL"

    return LOBEvent(
        event_id=event_id,
        ts_ns=ts_ns,
        side=side,
        action=action,
        price=raw_px,
        qty=raw_qty,
        aggressor_side=aggr,
        is_hidden=is_hidden,
    )


def load_lobster_csv_pair(
    message_csv: Path,
    orderbook_csv: Path,
    *,
    n_levels: int = 5,
    start_row: int = 0,
    max_rows: int = 60_000,
) -> LobsterDataset:
    """Load synchronized LOBSTER message and orderbook rows into events and L2 snapshots.

    Reads rows ``[start_row, start_row + max_rows)`` cleanly. Note: in LOBSTER, row ``i`` of
    ``orderbook`` is the post-event state after message ``i``, so ``snapshots[0]`` precedes
    ``events[0]`` and ``snapshots[k+1]`` is the post-state for ``events[k]``.
    """
    if start_row < 0 or max_rows < 20:
        raise ValueError("start_row must be >= 0 and max_rows >= 20.")

    raw_snaps: list[BookSnapshot] = []
    raw_events: list[LOBEvent] = []
    end_row = start_row + max_rows

    with (
        message_csv.open("r", encoding="utf-8", newline="") as f_msg,
        orderbook_csv.open("r", encoding="utf-8", newline="") as f_book,
    ):
        msg_reader = csv.reader(f_msg)
        book_reader = csv.reader(f_book)
        for row_idx, (m_row, b_row) in enumerate(zip(msg_reader, book_reader, strict=False)):
            if row_idx < start_row:
                continue
            if row_idx >= end_row:
                break
            ts_ns = int(round(float(m_row[0]) * 1_000_000_000.0))
            snap = _parse_orderbook_row(b_row, event_id=row_idx, ts_ns=ts_ns, n_levels=n_levels)
            ev = _map_lobster_message(m_row, event_id=row_idx, ts_ns=ts_ns)
            raw_snaps.append(snap)
            raw_events.append(ev)

    if len(raw_snaps) < 10:
        raise ValueError("Insufficient valid LOBSTER events parsed.")

    # snapshots[0] precedes events[0], snapshots[k+1] is post-state for events[k]
    aligned_events = tuple(raw_events[1:])
    aligned_snaps = tuple(raw_snaps)
    return LobsterDataset(
        events=aligned_events,
        snapshots=aligned_snaps,
        source_description=(
            "Public LOBSTER Sample File: AAPL 2012-06-21 NASDAQ TotalView-ITCH (5 levels)"
        ),
    )
