"""Unit tests for public LOBSTER CSV parser and Type 4 vs Type 5 execution handling."""

from __future__ import annotations

from pathlib import Path

import pytest

from microstructure.data.lobster import load_lobster_csv_pair
from microstructure.detectors.events import detect_l2_microstructure_events
from microstructure.flow.baselines import compute_signed_trade_volume_imbalance
from microstructure.flow.ofi import aggregate_ofi_buckets
from microstructure.orderbook.lob import LOBInvariantError


def test_load_lobster_csv_pair_distinguishes_type4_visible_and_type5_hidden(
    tmp_path: Path,
) -> None:
    # Synthetic miniature LOBSTER CSV rows (34200s = 09:30 ET; prices in $ * 10000)
    # ask1 = 225.00 (2250000), bid1 = 224.98 (2249800), midpoint = 224.99 (2249900)
    msg_lines = [
        "34200.001,1,101,100,2250000,-1",  # initial row (sets snapshot[0])
        "34200.002,4,101,25,2250000,-1",   # Type 4 BUY at visible Ask (is_hidden=False)
        "34200.003,4,102,15,2249800,1",    # Type 4 SELL at visible Bid (is_hidden=False)
        "34200.004,5,0,80,2249900,-1",     # Type 5 hidden BUY inside spread
        "34200.005,5,0,40,2249900,1",      # Type 5 hidden SELL inside spread (L2 unchanged)
    ]
    for i in range(18):
        msg_lines.append(f"34200.{100 + i},1,{200 + i},10,2249800,1")

    book_rows = []
    for i in range(len(msg_lines)):
        aq1 = 100 - (25 if i >= 1 else 0)  # Type 4 BUY trade at row 1 reduces ask1 by 25
        bq1 = 50 - (15 if i >= 2 else 0) + (max(0, i - 4) * 10)
        book_rows.append(
            f"2250000,{aq1},2249800,{bq1},"
            "2250200,200,2249600,200,"
            "2250500,300,2249400,300,"
            "2250800,400,2249200,400,"
            "2251000,500,2249000,500"
        )

    msg_csv = tmp_path / "msg.csv"
    book_csv = tmp_path / "book.csv"
    msg_csv.write_text("\n".join(msg_lines) + "\n", encoding="utf-8")
    book_csv.write_text("\n".join(book_rows) + "\n", encoding="utf-8")

    ds = load_lobster_csv_pair(msg_csv, book_csv, n_levels=5, max_rows=30)
    assert len(ds.events) == 22
    assert len(ds.snapshots) == 23

    # events[0] = row 1 (Type 4 BUY at visible Ask)
    assert ds.events[0].action == "TRADE"
    assert ds.events[0].side == "A"
    assert ds.events[0].aggressor_side == "BUY"
    assert ds.events[0].is_hidden is False

    # events[1] = row 2 (Type 4 SELL at visible Bid)
    assert ds.events[1].action == "TRADE"
    assert ds.events[1].side == "B"
    assert ds.events[1].aggressor_side == "SELL"
    assert ds.events[1].is_hidden is False

    # events[2..3] = rows 3..4 (Type 5 hidden inside spread)
    assert ds.events[2].action == "TRADE"
    assert ds.events[2].is_hidden is True
    assert ds.events[2].aggressor_side == "BUY"
    assert ds.events[3].is_hidden is True
    assert ds.events[3].aggressor_side == "SELL"

    # Type 5 inside-spread hidden trades must NOT fire visible partial touch or large-trade flags
    flags = detect_l2_microstructure_events(ds.events, ds.snapshots)
    assert not flags.large_partial_touch_consumption[2]
    assert not flags.large_partial_touch_consumption[3]
    assert not flags.large_trade_vs_median[2]
    assert not flags.large_trade_vs_median[3]
    assert not flags.touch_consuming_trade[2]
    assert not flags.touch_consuming_trade[3]
    assert flags.hidden_execution[2] and flags.hidden_inside_spread[2]
    assert flags.hidden_execution[3] and flags.hidden_inside_spread[3]

    # Signed trade volume includes Type 5 when include_hidden=True and excludes when False
    tvi_all = compute_signed_trade_volume_imbalance(ds.events, bucket_size=4, include_hidden=True)
    tvi_vis = compute_signed_trade_volume_imbalance(ds.events, bucket_size=4, include_hidden=False)
    assert tvi_all[0] == pytest.approx(25 - 15 + 80 - 40)
    assert tvi_vis[0] == pytest.approx(25 - 15)

    buckets = aggregate_ofi_buckets(ds.snapshots, bucket_size=5, max_levels=3)
    assert buckets.ofi_l1.size == 4


def test_load_lobster_csv_pair_rejects_invalid_direction(tmp_path: Path) -> None:
    msg_csv = tmp_path / "bad_msg.csv"
    book_csv = tmp_path / "bad_book.csv"
    msg_csv.write_text("34200.001,4,101,10,2250000,0\n" * 20, encoding="utf-8")
    book_csv.write_text(("2250000,100,2249800,100," * 5).rstrip(",") + "\n" * 20, encoding="utf-8")
    with pytest.raises(LOBInvariantError, match="Invalid LOBSTER direction"):
        load_lobster_csv_pair(msg_csv, book_csv, n_levels=5, max_rows=20)


def test_load_lobster_csv_pair_preserves_alignment_across_type6_and_type7(
    tmp_path: Path,
) -> None:
    # Row 0: seed snapshot (bid1 = 100.00 x 200, ask1 = 100.01 x 200)
    # Row 1: valid Type 1 ADD +50 @ bid 100.00 -> bid1 = 250
    # Row 2: unsupported Type 6 auction cross -> shifts ask1 from 100.01 to 100.02 x 300
    # Row 3: valid Type 1 ADD +40 @ bid 100.00 -> bid1 = 290 (pre ask=100.02, post ask=100.02!)
    # Row 4: unsupported Type 7 trading halt
    # Remaining rows pad to >= 20 rows for loader minimum
    msg_lines = [
        "34200.000,1,1,100,1000000,1",
        "34200.100,1,2,50,1000000,1",
        "34200.200,6,3,100,1000100,-1",
        "34200.300,1,4,40,1000000,1",
        "34200.400,7,5,0,-10000,-1",
    ]
    book_lines = [
        "1000100,200,1000000,200",
        "1000100,200,1000000,250",
        "1000200,300,1000000,250",
        "1000200,300,1000000,290",
        "1000200,300,1000000,290",
    ]
    for k in range(16):
        msg_lines.append(f"34201.{k:03d},1,{10 + k},10,1000000,1")
        book_lines.append(f"1000200,300,1000000,{300 + 10 * k}")

    msg_csv = tmp_path / "msg_t67.csv"
    book_csv = tmp_path / "book_t67.csv"
    msg_csv.write_text("\n".join(msg_lines) + "\n", encoding="utf-8")
    book_csv.write_text("\n".join(book_lines) + "\n", encoding="utf-8")

    ds = load_lobster_csv_pair(msg_csv, book_csv, n_levels=1, max_rows=30)
    assert len(ds.events) == 20
    assert len(ds.snapshots) == 21

    # events[1] corresponds to row 2 (Type 6), events[2] corresponds to row 3 (valid ADD +40)
    assert ds.events[1].event_id == 2
    assert ds.events[1].action == "UNSUPPORTED"
    assert ds.events[2].event_id == 3
    assert ds.events[2].action == "ADD"
    assert ds.events[3].action == "UNSUPPORTED"

    # Second valid ADD (events[2]) must see its true pre-snapshot (post-Type 6: ask=100.02, bid=250)
    # and post-snapshot (ask=100.02, bid=290), NOT row 1's snapshot!
    assert ds.snapshots[2].ask_prices[0] == pytest.approx(100.02)
    assert ds.snapshots[2].bid_sizes[0] == 250
    assert ds.snapshots[3].ask_prices[0] == pytest.approx(100.02)
    assert ds.snapshots[3].bid_sizes[0] == 290

    # Type 6/7 transitions contribute 0 OFI when events are supplied; valid ADDs contribute +50, +40
    buckets = aggregate_ofi_buckets(ds.snapshots, bucket_size=4, max_levels=1, events=ds.events)
    assert buckets.ofi_l1[0] == pytest.approx(50.0 + 0.0 + 40.0 + 0.0)

    flags = detect_l2_microstructure_events(ds.events, ds.snapshots)
    assert not flags.touch_depletion[1]
    assert not flags.hidden_execution[1]
