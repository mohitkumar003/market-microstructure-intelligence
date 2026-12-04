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

    # Type 5 inside-spread hidden trades must NOT fire visible absorption or large_trade_candidate
    flags = detect_l2_microstructure_events(ds.events, ds.snapshots)
    assert not flags.absorption_candidate[2]
    assert not flags.absorption_candidate[3]
    assert not flags.large_trade_candidate[2]
    assert not flags.large_trade_candidate[3]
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
