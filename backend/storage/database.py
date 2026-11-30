from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

import aiosqlite

from backend.core.models import (
    Bar,
    ChallengerCandidate,
    ChampionSnapshot,
    DecisionEvent,
    ReflectionReport,
    TradeRecord,
)

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA busy_timeout=5000;

CREATE TABLE IF NOT EXISTS bars (
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    timestamp INTEGER NOT NULL,
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    volume REAL NOT NULL,
    spread_points REAL NOT NULL,
    PRIMARY KEY (symbol, timeframe, timestamp)
);
CREATE INDEX IF NOT EXISTS idx_bars_sym_tf_ts ON bars(symbol, timeframe, timestamp DESC);

CREATE TABLE IF NOT EXISTS trades (
    trade_id TEXT PRIMARY KEY,
    ticket INTEGER NOT NULL,
    is_shadow INTEGER NOT NULL DEFAULT 0,
    version_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    strategy_id TEXT NOT NULL,
    regime TEXT NOT NULL,
    side TEXT NOT NULL,
    volume REAL NOT NULL,
    entry_price REAL NOT NULL,
    exit_price REAL NOT NULL,
    sl_price REAL NOT NULL,
    tp_price REAL NOT NULL,
    open_time INTEGER NOT NULL,
    close_time INTEGER NOT NULL,
    pnl_money REAL NOT NULL,
    pnl_r REAL NOT NULL,
    mae_r REAL NOT NULL,
    mfe_r REAL NOT NULL,
    spread_at_entry REAL NOT NULL,
    slippage_points REAL NOT NULL,
    commission REAL NOT NULL,
    ml_confidence REAL NOT NULL,
    dl_confidence REAL NOT NULL,
    bandit_weight REAL NOT NULL,
    exit_reason TEXT NOT NULL,
    rl_exit_trace TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_trades_close_time ON trades(close_time DESC);
CREATE INDEX IF NOT EXISTS idx_trades_shadow ON trades(is_shadow, close_time DESC);

CREATE TABLE IF NOT EXISTS decisions (
    id TEXT PRIMARY KEY,
    timestamp_ms INTEGER NOT NULL,
    symbol TEXT NOT NULL,
    category TEXT NOT NULL,
    tag TEXT NOT NULL,
    strategy_id TEXT NOT NULL,
    side TEXT NOT NULL,
    message TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    metadata_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_decisions_ts ON decisions(timestamp_ms DESC);

CREATE TABLE IF NOT EXISTS kv_state (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS human_interventions (
    intervention_id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    snapshot_json TEXT NOT NULL,
    manual_json TEXT NOT NULL,
    state_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'PENDING',
    outcome_json TEXT,
    updated_at_ms INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS human_pending_symbol ON human_interventions(status, symbol);

CREATE TABLE IF NOT EXISTS human_training_consumption (
    intervention_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    model_version TEXT NOT NULL,
    phase TEXT NOT NULL,
    trained_at_ms INTEGER NOT NULL,
    PRIMARY KEY (intervention_id, dataset_id, phase)
);

CREATE TABLE IF NOT EXISTS snapshots (
    version_id TEXT PRIMARY KEY,
    created_at_ms INTEGER NOT NULL,
    status TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS challengers (
    version_id TEXT PRIMARY KEY,
    created_at_ms INTEGER NOT NULL,
    status TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reflections (
    report_id TEXT PRIMARY KEY,
    created_at_ms INTEGER NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS equity_curve (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp_ms INTEGER NOT NULL,
    champion_equity REAL NOT NULL,
    shadow_equity REAL NOT NULL,
    daily_dd_pct REAL NOT NULL,
    event_label TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS experiences (
    exp_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    book TEXT NOT NULL,
    symbol TEXT NOT NULL,
    strategy_id TEXT NOT NULL,
    regime TEXT NOT NULL,
    side TEXT NOT NULL,
    open_time INTEGER NOT NULL,
    close_time INTEGER NOT NULL,
    pnl_r REAL NOT NULL,
    pnl_money REAL NOT NULL,
    mae_r REAL NOT NULL,
    mfe_r REAL NOT NULL,
    spread_points REAL NOT NULL,
    ml_confidence REAL NOT NULL,
    dl_confidence REAL NOT NULL,
    exit_reason TEXT NOT NULL,
    features_json TEXT NOT NULL,
    label INTEGER NOT NULL,
    source_weight REAL NOT NULL,
    created_at_ms INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_exp_source_ts ON experiences(source, open_time DESC);
CREATE INDEX IF NOT EXISTS idx_exp_ts ON experiences(open_time DESC);
"""


def copy_legacy_v3_database(source_path: str | Path, target_path: str | Path) -> bool:
    """Copy a V3 legacy DB into its isolated filename without changing or deleting the source."""
    source = Path(source_path).resolve()
    target = Path(target_path).resolve()
    if source == target:
        raise ValueError("Legacy source and V3 target must be separate files")
    if target.exists() or not source.is_file():
        return False

    target.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".copy", dir=target.parent)
    os.close(handle)
    temporary = Path(tmp_name)
    source_db = sqlite3.connect(f"{source.as_uri()}?mode=ro", uri=True, timeout=5.0)
    target_db = sqlite3.connect(str(temporary), timeout=5.0)
    try:
        source_db.backup(target_db)
        check = target_db.execute("PRAGMA quick_check").fetchone()
        if not check or check[0] != "ok":
            raise RuntimeError("Legacy database copy failed SQLite integrity check")
        target_db.commit()
    finally:
        target_db.close()
        source_db.close()

    try:
        # A same-volume hard link creates the target atomically and refuses to replace an existing DB.
        os.link(temporary, target)
        return True
    except FileExistsError:
        return False
    finally:
        temporary.unlink(missing_ok=True)


class Database:
    """Async SQLite WAL repository for high-frequency M1-M5 telemetry & evolution audit."""

    def __init__(self, db_path: str | Path = "data/max_agent_lite_v3.db") -> None:
        self.db_path = Path(db_path)
        self._conn: aiosqlite.Connection | None = None

    async def connect(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(str(self.db_path))
        self._conn.row_factory = aiosqlite.Row
        app_id = int((await (await self._conn.execute("PRAGMA application_id")).fetchone())[0])
        expected_app_id = 0x4D544133  # ASCII "MTA3", distinguishes this database from V2.
        if app_id not in (0, expected_app_id):
            await self._conn.close()
            self._conn = None
            raise RuntimeError("Database belongs to a different application identity; refusing to open it")
        if app_id == 0:
            await self._conn.execute(f"PRAGMA application_id={expected_app_id}")
        await self._conn.executescript(SCHEMA_SQL)
        columns = {r[1] for r in await (await self._conn.execute("PRAGMA table_info(experiences)")).fetchall()}
        for name, default in (("opportunity_id", ""), ("feature_schema", "legacy_unknown"),
                              ("provenance_json", '{"attribution":"legacy_unknown"}')):
            if name not in columns:
                await self._conn.execute(f"ALTER TABLE experiences ADD COLUMN {name} TEXT NOT NULL DEFAULT '{default}'")
        await self._conn.execute("CREATE INDEX IF NOT EXISTS idx_exp_opportunity ON experiences(opportunity_id)")
        await self._conn.execute("CREATE TABLE IF NOT EXISTS experience_lineage (outcome_id TEXT NOT NULL, provenance_json TEXT NOT NULL, PRIMARY KEY (outcome_id, provenance_json))")
        await self._conn.execute("CREATE TABLE IF NOT EXISTS learning_datasets (dataset_id TEXT PRIMARY KEY, payload_json TEXT NOT NULL)")
        await self._conn.commit()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("Database not connected. Call connect() first.")
        return self._conn

    async def save_bars(self, bars: list[Bar]) -> None:
        if not bars:
            return
        # One SQLite statement per batch avoids reacquiring the Python GIL for every bind/step.
        for start in range(0, len(bars), 100):
            batch = bars[start:start + 100]
            values = [
                value
                for b in batch
                for value in (
                    b.symbol, b.timeframe, b.timestamp, b.open, b.high, b.low,
                    b.close, b.volume, b.spread_points,
                )
            ]
            placeholders = ",".join(["(?, ?, ?, ?, ?, ?, ?, ?, ?)"] * len(batch))
            await self.conn.execute(
                f"""
                INSERT INTO bars (symbol, timeframe, timestamp, open, high, low, close, volume, spread_points)
                VALUES {placeholders}
                ON CONFLICT (symbol, timeframe, timestamp) DO UPDATE SET
                    open=excluded.open, high=excluded.high, low=excluded.low, close=excluded.close,
                    volume=excluded.volume, spread_points=excluded.spread_points
                WHERE (bars.open, bars.high, bars.low, bars.close, bars.volume, bars.spread_points)
                   IS NOT (excluded.open, excluded.high, excluded.low, excluded.close,
                           excluded.volume, excluded.spread_points)
                """,
                values,
            )
        await self.conn.commit()

    async def load_recent_bars(self, symbol: str, timeframe: str = "M1", limit: int = 500) -> list[Bar]:
        cur = await self.conn.execute(
            """
            SELECT symbol, timeframe, timestamp, open, high, low, close, volume, spread_points
            FROM bars
            WHERE symbol = ? AND timeframe = ?
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            (symbol, timeframe, limit),
        )
        rows = await cur.fetchall()
        return [Bar(**dict(r)) for r in reversed(rows)]

    async def get_bar_coverage(self, timeframe: str = "M1") -> list[dict[str, Any]]:
        """Per-symbol historical bar counts and timestamp spans for Training Ground / Research coverage."""
        cur = await self.conn.execute(
            """
            SELECT symbol, COUNT(*) AS bars, MIN(timestamp) AS min_ts, MAX(timestamp) AS max_ts
            FROM bars
            WHERE timeframe = ?
            GROUP BY symbol
            ORDER BY symbol
            """,
            (timeframe,),
        )
        rows = await cur.fetchall()
        return [dict(r) for r in rows]

    async def save_trade(self, trade: TradeRecord, *, experience: tuple[Any, ...] | None = None,
                         kv_updates: dict[str, Any] | None = None,
                         human_intervention: dict[str, Any] | None = None) -> None:
        if experience is None:
            await self._write_trade(self.conn, trade)
            await self.conn.commit()
            return
        async with aiosqlite.connect(str(self.db_path)) as conn:
            await self._write_trade(conn, trade)
            await conn.execute(self._INSERT_EXPERIENCE, experience)
            await conn.execute("INSERT OR IGNORE INTO experience_lineage VALUES (?, ?)", (experience[0], experience[-1]))
            if human_intervention is not None:
                h = human_intervention
                await conn.execute("""INSERT INTO human_interventions
                    (intervention_id, symbol, snapshot_json, manual_json, state_json, updated_at_ms)
                    VALUES (?, ?, ?, ?, ?, ?)""",
                    (h["intervention_id"], trade.symbol, json.dumps(h["snapshot"]),
                     json.dumps(h["manual"]), json.dumps(h["state"]), trade.close_time * 1000))
            for key, value in (kv_updates or {}).items():
                await conn.execute("INSERT OR REPLACE INTO kv_state (key, value_json, updated_at_ms) VALUES (?, ?, ?)",
                                   (key, json.dumps(value), trade.close_time * 1000))
            await conn.commit()

    async def _write_trade(self, conn: aiosqlite.Connection, trade: TradeRecord) -> None:
        await conn.execute(
            """
            INSERT OR REPLACE INTO trades (
                trade_id, ticket, is_shadow, version_id, symbol, strategy_id, regime, side,
                volume, entry_price, exit_price, sl_price, tp_price, open_time, close_time,
                pnl_money, pnl_r, mae_r, mfe_r, spread_at_entry, slippage_points, commission,
                ml_confidence, dl_confidence, bandit_weight, exit_reason, rl_exit_trace
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trade.trade_id,
                trade.ticket,
                1 if trade.is_shadow else 0,
                trade.version_id,
                trade.symbol,
                trade.strategy_id,
                trade.regime.value,
                trade.side.value,
                trade.volume,
                trade.entry_price,
                trade.exit_price,
                trade.sl_price,
                trade.tp_price,
                trade.open_time,
                trade.close_time,
                trade.pnl_money,
                trade.pnl_r,
                trade.mae_r,
                trade.mfe_r,
                trade.spread_at_entry,
                trade.slippage_points,
                trade.commission,
                trade.ml_confidence,
                trade.dl_confidence,
                trade.bandit_weight,
                trade.exit_reason,
                trade.rl_exit_trace,
            ),
        )

    async def list_trades(
        self,
        limit: int = 100,
        is_shadow: bool | None = None,
        symbol: str | None = None,
        version_id: str | None = None,
        exclude_version_id: str | None = None,
        exclude_version_prefix: str | None = None,
        max_close_time: int | None = None,
    ) -> list[TradeRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if max_close_time is not None:
            clauses.append("open_time <= ? AND close_time <= ?")
            params.extend((max_close_time, max_close_time))
        if version_id is not None:
            clauses.append("version_id = ?")
            params.append(version_id)
        if exclude_version_id is not None:
            clauses.append("version_id != ?")
            params.append(exclude_version_id)
        if exclude_version_prefix is not None:
            clauses.append("version_id NOT LIKE ?")
            params.append(exclude_version_prefix + "%")
        if is_shadow is not None:
            clauses.append("is_shadow = ?")
            params.append(1 if is_shadow else 0)
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        cur = await self.conn.execute(
            f"SELECT * FROM trades {where} ORDER BY close_time DESC LIMIT ?",
            params,
        )
        rows = await cur.fetchall()
        results: list[TradeRecord] = []
        for row in rows:
            d = dict(row)
            d["is_shadow"] = bool(d["is_shadow"])
            results.append(TradeRecord.model_validate(d))
        return results

    async def clear_paper_trades(self) -> int:
        """Delete virtual paper & shadow trades while keeping real MT5 trades and bar history intact."""
        cur = await self.conn.execute("DELETE FROM trades WHERE version_id LIKE 'PAPER%' OR is_shadow = 1")
        await self.conn.commit()
        return int(cur.rowcount or 0)

    async def save_decision(self, event: DecisionEvent) -> None:
        await self.conn.execute(
            """
            INSERT OR REPLACE INTO decisions
            (id, timestamp_ms, symbol, category, tag, strategy_id, side, message, latency_ms, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.id,
                event.timestamp_ms,
                event.symbol,
                event.category,
                event.tag,
                event.strategy_id,
                event.side,
                event.message,
                event.latency_ms,
                json.dumps(event.metadata),
            ),
        )
        await self.conn.commit()

    async def list_decisions(self, limit: int = 80, category: str | None = None) -> list[DecisionEvent]:
        if category:
            cur = await self.conn.execute(
                "SELECT * FROM decisions WHERE category = ? ORDER BY timestamp_ms DESC LIMIT ?",
                (category, limit),
            )
        else:
            cur = await self.conn.execute(
                "SELECT * FROM decisions ORDER BY timestamp_ms DESC LIMIT ?",
                (limit,),
            )
        rows = await cur.fetchall()
        out: list[DecisionEvent] = []
        for r in rows:
            d = dict(r)
            d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
            out.append(DecisionEvent.model_validate(d))
        return out

    async def list_human_interventions(self, *, pending_symbol: str | None = None) -> list[dict]:
        where = "WHERE status = 'PENDING' AND symbol = ?" if pending_symbol else ""
        cursor = await self.conn.execute(
            f"SELECT * FROM human_interventions {where} ORDER BY updated_at_ms, intervention_id",
            (pending_symbol,) if pending_symbol else (),
        )
        rows = []
        for raw in await cursor.fetchall():
            row = dict(raw)
            for key in ("snapshot", "manual", "state", "outcome"):
                value = row.pop(key + "_json")
                row[key] = json.loads(value) if value else None
            rows.append(row)
        return rows

    async def record_human_training_consumption(self, dataset: dict, *, model_version: str, phase: str,
                                               trained_at_ms: int) -> None:
        ids = {row["human_intervention_id"] for row in dataset["rows"] if row.get("human_intervention_id")}
        if not ids:
            return
        async with aiosqlite.connect(str(self.db_path)) as conn:
            await conn.executemany("INSERT OR IGNORE INTO human_training_consumption VALUES (?, ?, ?, ?, ?)",
                [(identity, dataset["dataset_id"], model_version, phase, trained_at_ms) for identity in sorted(ids)])
            await conn.commit()

    async def list_human_training_consumption(self) -> list[dict]:
        cursor = await self.conn.execute("SELECT * FROM human_training_consumption ORDER BY trained_at_ms")
        return [dict(row) for row in await cursor.fetchall()]

    async def advance_human_intervention(self, intervention_id: str, *, state: dict,
                                         status: str = "PENDING", outcome: dict | None = None,
                                         updated_at_ms: int) -> None:
        if status not in ("PENDING", "COMPLETE", "CENSORED"):
            raise ValueError("Invalid human comparison status")
        async with aiosqlite.connect(str(self.db_path)) as conn:
            await conn.execute("""UPDATE human_interventions SET state_json=?, status=?, outcome_json=?,
                updated_at_ms=? WHERE intervention_id=? AND status='PENDING'""",
                (json.dumps(state), status, json.dumps(outcome) if outcome else None,
                 updated_at_ms, intervention_id))
            await conn.commit()

    async def set_kv(self, key: str, value: Any, updated_at_ms: int) -> None:
        await self.conn.execute(
            "INSERT OR REPLACE INTO kv_state (key, value_json, updated_at_ms) VALUES (?, ?, ?)",
            (key, json.dumps(value), updated_at_ms),
        )
        await self.conn.commit()

    async def get_kv(self, key: str) -> Any | None:
        cur = await self.conn.execute("SELECT value_json FROM kv_state WHERE key = ?", (key,))
        row = await cur.fetchone()
        return json.loads(row["value_json"]) if row else None

    async def save_snapshot(self, snap: ChampionSnapshot) -> None:
        await self.conn.execute(
            "INSERT OR REPLACE INTO snapshots (version_id, created_at_ms, status, payload_json) VALUES (?, ?, ?, ?)",
            (snap.version_id, snap.created_at_ms, snap.status, snap.model_dump_json()),
        )
        await self.conn.commit()

    async def save_gate_state(
        self, snapshots: list[ChampionSnapshot], candidate: ChallengerCandidate | None = None,
    ) -> None:
        """Commit the active Champion pointer and its candidate transition together."""
        async with aiosqlite.connect(str(self.db_path)) as conn:
            await conn.executemany(
                "INSERT OR REPLACE INTO snapshots (version_id, created_at_ms, status, payload_json) VALUES (?, ?, ?, ?)",
                [(snap.version_id, snap.created_at_ms, snap.status, snap.model_dump_json()) for snap in snapshots],
            )
            if candidate is not None:
                await conn.execute(
                    "INSERT OR REPLACE INTO challengers (version_id, created_at_ms, status, payload_json) VALUES (?, ?, ?, ?)",
                    (candidate.version_id, candidate.created_at_ms, candidate.status, candidate.model_dump_json()),
                )
            await conn.commit()

    async def list_snapshots(self) -> list[ChampionSnapshot]:
        cur = await self.conn.execute("SELECT payload_json FROM snapshots ORDER BY created_at_ms DESC")
        rows = await cur.fetchall()
        return [ChampionSnapshot.model_validate_json(r["payload_json"]) for r in rows]

    async def save_challenger(self, cand: ChallengerCandidate) -> None:
        await self.conn.execute(
            "INSERT OR REPLACE INTO challengers (version_id, created_at_ms, status, payload_json) VALUES (?, ?, ?, ?)",
            (cand.version_id, cand.created_at_ms, cand.status, cand.model_dump_json()),
        )
        await self.conn.commit()

    async def list_challengers(self, limit: int = 20) -> list[ChallengerCandidate]:
        cur = await self.conn.execute(
            "SELECT payload_json FROM challengers ORDER BY created_at_ms DESC LIMIT ?",
            (limit,),
        )
        rows = await cur.fetchall()
        return [ChallengerCandidate.model_validate_json(r["payload_json"]) for r in rows]

    async def save_reflection(self, report: ReflectionReport) -> None:
        await self.conn.execute(
            "INSERT OR REPLACE INTO reflections (report_id, created_at_ms, payload_json) VALUES (?, ?, ?)",
            (report.report_id, report.created_at_ms, report.model_dump_json()),
        )
        await self.conn.commit()

    async def list_reflections(self, limit: int = 20) -> list[ReflectionReport]:
        cur = await self.conn.execute(
            "SELECT payload_json FROM reflections ORDER BY created_at_ms DESC LIMIT ?",
            (limit,),
        )
        rows = await cur.fetchall()
        return [ReflectionReport.model_validate_json(r["payload_json"]) for r in rows]

    async def record_equity_point(
        self,
        timestamp_ms: int,
        champion_equity: float,
        shadow_equity: float,
        daily_dd_pct: float,
        event_label: str = "",
    ) -> None:
        await self.conn.execute(
            """
            INSERT INTO equity_curve (timestamp_ms, champion_equity, shadow_equity, daily_dd_pct, event_label)
            VALUES (?, ?, ?, ?, ?)
            """,
            (timestamp_ms, champion_equity, shadow_equity, daily_dd_pct, event_label),
        )
        await self.conn.commit()

    async def list_equity_curve(self, limit: int = 200) -> list[dict[str, Any]]:
        cur = await self.conn.execute(
            """
            SELECT timestamp_ms, champion_equity, shadow_equity, daily_dd_pct, event_label
            FROM equity_curve ORDER BY id DESC LIMIT ?
            """,
            (limit,),
        )
        rows = await cur.fetchall()
        return [dict(r) for r in reversed(rows)]

    _INSERT_EXPERIENCE = """
        INSERT OR IGNORE INTO experiences (
            exp_id, source, book, symbol, strategy_id, regime, side,
            open_time, close_time, pnl_r, pnl_money, mae_r, mfe_r,
            spread_points, ml_confidence, dl_confidence, exit_reason,
            features_json, label, source_weight, created_at_ms, opportunity_id, feature_schema, provenance_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """

    async def save_experience(self, row: tuple[Any, ...]) -> None:
        await self.conn.execute(self._INSERT_EXPERIENCE, row)
        await self.conn.execute("INSERT OR IGNORE INTO experience_lineage VALUES (?, ?)", (row[0], row[-1]))
        await self.conn.commit()

    async def append_backtest_experiences(self, rows: list[tuple[Any, ...]]) -> None:
        async with aiosqlite.connect(str(self.db_path)) as conn:
            await conn.executemany(self._INSERT_EXPERIENCE, rows)
            await conn.executemany("INSERT OR IGNORE INTO experience_lineage VALUES (?, ?)",
                                   [(row[0], row[-1]) for row in rows])
            await conn.commit()

    async def list_experiences(
        self,
        *,
        sources: list[str] | None = None,
        with_features_only: bool = False,
        train_cut: int | None = None,
        limit: int = 5000,
        before: tuple[int, str] | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if before is not None:
            clauses.append("(open_time, exp_id) < (?, ?)")
            params.extend(before)
        if sources:
            placeholders = ",".join("?" for _ in sources)
            clauses.append(f"source IN ({placeholders})")
            params.extend(sources)
        if with_features_only:
            clauses.append("features_json != '[]' AND features_json != ''")
        if train_cut is not None:
            clauses.append("open_time <= ? AND close_time <= ? AND close_time >= open_time")
            params.extend((train_cut, train_cut))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))
        cur = await self.conn.execute(
            f"SELECT * FROM experiences {where} ORDER BY open_time DESC, exp_id DESC LIMIT ?", params,
        )
        rows = await cur.fetchall()
        return [dict(r) for r in reversed(rows)]

    async def get_experience_stats(self) -> list[dict[str, Any]]:
        cur = await self.conn.execute(
            """
            SELECT
                source,
                COUNT(*) AS total,
                SUM(CASE WHEN features_json != '[]' AND features_json != '' THEN 1 ELSE 0 END) AS with_features,
                SUM(CASE WHEN label = 1 THEN 1 ELSE 0 END) AS wins,
                AVG(pnl_r) AS avg_r,
                AVG(source_weight) AS weight,
                MIN(open_time) AS min_ts,
                MAX(open_time) AS max_ts
            FROM experiences
            GROUP BY source
            ORDER BY source
            """
        )
        rows = await cur.fetchall()
        return [dict(r) for r in rows]

    async def save_learning_dataset(self, payload: dict) -> None:
        encoded = await asyncio.to_thread(json.dumps, payload, sort_keys=True, allow_nan=False)
        async with aiosqlite.connect(str(self.db_path)) as conn:
            await conn.execute("INSERT OR IGNORE INTO learning_datasets VALUES (?, ?)", (payload["dataset_id"], encoded))
            await conn.commit()

    async def load_learning_dataset(self, dataset_id: str) -> dict:
        row = await (await self.conn.execute("SELECT payload_json FROM learning_datasets WHERE dataset_id = ?", (dataset_id,))).fetchone()
        if row is None:
            raise KeyError(dataset_id)
        return json.loads(row[0])
