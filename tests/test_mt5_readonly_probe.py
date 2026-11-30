from __future__ import annotations

import sqlite3

import pytest

from scripts.audit_mt5_history_readonly import compare_rates_to_sqlite


@pytest.mark.parametrize("shift", [0, 7200])
def test_readonly_ohlc_clock_comparison_preserves_database_and_does_not_claim_dst(tmp_path, shift):
    path = tmp_path / "bars.db"
    rates = [{"time": 600+i*60, "open": 100+i, "high": 102+i, "low": 99+i, "close": 101+i} for i in range(10)]
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE bars(symbol TEXT, timeframe TEXT, timestamp INTEGER, open REAL, high REAL, low REAL, close REAL)")
        connection.executemany("INSERT INTO bars VALUES (?, ?, ?, ?, ?, ?, ?)", [
            ("XAUUSD", "M1", row["time"]+shift, row["open"], row["high"], row["low"], row["close"]) for row in rates])
    before = path.read_bytes()
    result = compare_rates_to_sqlite(path, "XAUUSD", rates, .01)
    matching = [row for row in result["comparisons"] if row["match_fraction"] == 1]
    assert len(matching) == 1
    assert matching[0]["db_minus_python_seconds"] == shift
    assert matching[0]["ohlc_matches"] == 10
    assert path.read_bytes() == before
    assert result["scope"] == "CURRENT_WEEK_ONLY_NOT_HISTORICAL_DST_PROOF"
