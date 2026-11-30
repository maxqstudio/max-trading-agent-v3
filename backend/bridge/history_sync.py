"""Durable, bounded MT5 gap queries. Missing intervals are observations, not synthetic bars."""
from __future__ import annotations

import hashlib
import json


class HistoricalGapSync:
    def __init__(self, db):
        self.db = db
        self.state = None

    async def synchronize(self, result, *, symbols, now_ms):
        if self.state is None:
            self.state = await self.db.get_kv("history_gap_sync_v3") or {"pending": None, "queried": {}, "last_scan_ms": 0}
        state = self.state
        before = json.dumps(state, sort_keys=True)
        pending = state["pending"]
        if result and pending and result.get("request_id") == pending["request_id"]:
            successful = (result.get("copied", -1) >= 0 and result.get("synchronized") is True
                          and result.get("error", 0) == 0)
            state["last_result"] = {**result, "observed_at_ms": now_ms,
                                    "status": "BROKER_QUERY_RETURNED" if successful else "RETRY_SYNCHRONIZING"}
            if successful:
                state["queried"][pending["request_id"]] = now_ms
                if pending["to_ts"] < pending["gap_end_ts"]:
                    state["pending"] = self._request(pending["symbol"], pending["to_ts"] + 60, pending["gap_end_ts"])
                else:
                    state["pending"] = None
            else:
                state["retry_after_ms"] = now_ms + 30000
        if not state["pending"] and now_ms - state["last_scan_ms"] >= 900000:
            state["last_scan_ms"] = now_ms
            state["queried"] = {key: stamp for key, stamp in state["queried"].items() if now_ms-stamp < 86400000}
            for symbol in sorted(symbols, key=lambda symbol: (symbol != "XAUUSD", symbol)):
                cursor = await self.db.conn.execute("""WITH ordered AS (
                    SELECT timestamp, LAG(timestamp) OVER (ORDER BY timestamp) AS previous
                    FROM bars WHERE symbol=? AND timeframe='M1')
                    SELECT previous+60 AS first, timestamp-60 AS last FROM ordered
                    WHERE timestamp-previous>60 AND previous%60=0 AND timestamp%60=0
                    ORDER BY timestamp DESC LIMIT 32""", (symbol,))
                for gap in await cursor.fetchall():
                    request = self._request(symbol, int(gap["first"]), int(gap["last"]))
                    if request["request_id"] not in state["queried"]:
                        state["pending"] = request
                        break
                if state["pending"]:
                    break
        if json.dumps(state, sort_keys=True) != before:
            await self.db.set_kv("history_gap_sync_v3", state, now_ms)
        return state["pending"] if now_ms >= state.get("retry_after_ms", 0) else None

    @staticmethod
    def _request(symbol, first, last):
        end = min(last, first + 499*60)
        key = hashlib.sha256(f"{symbol}:{first}:{end}".encode()).hexdigest()[:24]
        return {"request_id": key, "symbol": symbol, "from_ts": first, "to_ts": end, "gap_end_ts": last}


HISTORY_QUALITY_SQL = """
WITH ordered AS (
 SELECT symbol, timestamp, spread_points,
        LAG(timestamp) OVER (PARTITION BY symbol ORDER BY timestamp) AS previous
 FROM bars WHERE timeframe='M1'
)
SELECT symbol, COUNT(*) AS bars, MIN(timestamp) AS min_ts, MAX(timestamp) AS max_ts,
 SUM(CASE WHEN timestamp%60 != 0 THEN 1 ELSE 0 END) AS off_minute_grid,
 SUM(CASE WHEN spread_points IS NULL OR spread_points < 0 THEN 1 ELSE 0 END) AS invalid_spread_bars,
 SUM(CASE WHEN spread_points = 0 THEN 1 ELSE 0 END) AS zero_spread_bars,
 MIN(spread_points) AS min_spread_points, MAX(spread_points) AS max_spread_points,
 AVG(spread_points) AS mean_spread_points,
 SUM(CASE WHEN timestamp-previous > 60 THEN 1 ELSE 0 END) AS observed_gap_intervals,
 MAX(COALESCE(timestamp-previous, 0)) AS max_interval_seconds
FROM ordered GROUP BY symbol ORDER BY symbol
"""
