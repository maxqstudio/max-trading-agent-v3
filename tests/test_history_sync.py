from __future__ import annotations

import pytest

from backend.bridge.history_sync import HistoricalGapSync, HISTORY_QUALITY_SQL
from backend.core.models import Bar
from backend.storage.database import Database


@pytest.fixture
async def database(tmp_path):
    db = Database(tmp_path / "history.db")
    await db.connect()
    yield db
    await db.close()


def bar(timestamp, symbol="XAUUSD", spread=12):
    return Bar(symbol=symbol, timestamp=timestamp, open=100, high=101, low=99, close=100, spread_points=spread)


async def test_gap_request_is_bounded_persistent_and_only_acknowledged_queries_advance(database):
    await database.save_bars([bar(60), bar(60*1500)])
    sync = HistoricalGapSync(database)
    request = await sync.synchronize(None, symbols=["XAUUSD"], now_ms=1_000_000)
    assert request["symbol"] == "XAUUSD"
    assert request["from_ts"] == 120
    assert request["to_ts"] - request["from_ts"] == 499*60
    restarted = HistoricalGapSync(database)
    assert await restarted.synchronize(None, symbols=["XAUUSD"], now_ms=1_000_001) == request
    retry = await restarted.synchronize({"request_id": request["request_id"], "copied": -1, "synchronized": False, "error": 4401}, symbols=["XAUUSD"], now_ms=1_000_002)
    assert retry is None
    assert await restarted.synchronize(None, symbols=["XAUUSD"], now_ms=1_030_003) == request
    next_request = await restarted.synchronize({"request_id": request["request_id"], "copied": 0, "synchronized": True, "error": 0}, symbols=["XAUUSD"], now_ms=1_030_004)
    assert next_request["from_ts"] == request["to_ts"] + 60
    assert next_request["request_id"] != request["request_id"]
    assert (await database.get_bar_coverage())[0]["bars"] == 2
    assert restarted.state["last_result"]["status"] == "BROKER_QUERY_RETURNED"


async def test_gap_sync_prioritizes_xau_and_ignores_unknown_response(database):
    for symbol in ("EURUSD", "XAUUSD"):
        await database.save_bars([bar(60, symbol), bar(600, symbol)])
    sync = HistoricalGapSync(database)
    request = await sync.synchronize(None, symbols=["EURUSD", "XAUUSD"], now_ms=1_000_000)
    assert request["symbol"] == "XAUUSD"
    response = await sync.synchronize({"request_id": "foreign", "copied": 500, "synchronized": True}, symbols=["XAUUSD"], now_ms=1_000_001)
    assert response == request


async def test_historical_quality_reports_gaps_and_spread_evidence_without_imputation(database):
    await database.save_bars([bar(60, spread=0), bar(120, spread=-1), bar(3600, spread=30), bar(3661, spread=12)])
    cursor = await database.conn.execute(HISTORY_QUALITY_SQL)
    row = dict((await cursor.fetchall())[0])
    assert row["bars"] == 4
    assert row["zero_spread_bars"] == 1
    assert row["invalid_spread_bars"] == 1
    assert row["off_minute_grid"] == 1
    assert row["observed_gap_intervals"] == 2
    assert row["max_interval_seconds"] == 3480
    assert row["min_spread_points"] == -1

