"""Unit tests for public LOBSTER CSV parser and direction mapping."""

from __future__ import annotations

from pathlib import Path

from microstructure.data.lobster import load_lobster_csv_pair
from microstructure.flow.ofi import aggregate_ofi_buckets


def test_load_lobster_csv_pair_parses_types_and_execution_aggressor(tmp_path: Path) -> None:
    # Synthetic miniature LOBSTER CSV rows (34200s = 09:30 ET; prices in $ * 10000)
    # Direction -1 execution (type 4) -> BUY aggressor on passive Ask; +1 -> SELL aggressor on Bid
    msg_lines = [
        "34200.001,1,101,100,2250000,-1",  # initial row (sets snapshot[0])
        "34200.002,1,102,50,2249800,1",    # ADD bid at 224.98
        "34200.003,4,101,25,2250000,-1",   # TRADE hitting ask -> BUY aggressor
        "34200.004,3,102,50,2249800,1",    # CANCEL bid at 224.98
        "34200.005,4,103,10,2249700,1",    # TRADE hitting bid -> SELL aggressor
    ]
    # Add dummy rows up to 22 rows so min max_rows constraint holds cleanly
    for i in range(18):
        msg_lines.append(f"34200.{100 + i},1,{200 + i},10,2249800,1")

    book_rows = []
    for i in range(len(msg_lines)):
        # 5 levels: ask1=225.00, bid1=224.98 (except after trade/adds slightly shifted)
        aq1 = 100 - (25 if i >= 2 else 0)
        bq1 = 50 + (i * 2)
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

    # Verify LOBSTER execution directions mapped correctly
    assert ds.events[0].action == "ADD"
    assert ds.events[0].side == "B"
    assert ds.events[1].action == "TRADE"
    assert ds.events[1].side == "A"
    assert ds.events[1].aggressor_side == "BUY"
    assert ds.events[3].action == "TRADE"
    assert ds.events[3].side == "B"
    assert ds.events[3].aggressor_side == "SELL"

    buckets = aggregate_ofi_buckets(ds.snapshots, bucket_size=5, max_levels=3)
    assert buckets.ofi_l1.size == 4
