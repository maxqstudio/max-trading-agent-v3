"""Store labeled experiences with source provenance and enforce chronological training cutoffs."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Sequence

import numpy as np

from backend.core.models import TradeRecord, utc_now_ms
from backend.features.dataset import META_FEATURE_NAMES
from backend.core.config import ExperienceConfig
from backend.evolution.experience_integrity import (
    FEATURE_SCHEMA, EXPERIENCE_COLUMNS, opportunity_id, build_dataset,
    dataset_arrays, canonical_outcome, select_training_rows,
)
from backend.storage.database import Database

ALL_SOURCES: tuple[str, ...] = ("LIVE", "PAPER", "SHADOW", "BACKTEST")


class UnifiedExperienceHub:
    """Single-door ingestion and weighted training-sample provider across all 4 data sources."""

    def __init__(self, db: Database, config: ExperienceConfig | None = None) -> None:
        self.db = db
        self.config = config or ExperienceConfig()
        if set(self.config.source_weights) != set(ALL_SOURCES) or any(
            not np.isfinite(w) or w <= 0 for w in self.config.source_weights.values()
        ):
            raise ValueError("All four source weights must be positive and finite")
        self.last_dataset: dict | None = None

    def weight_for(self, source: str) -> float:
        return self.config.source_weights[source.upper()]

    def _to_row(
        self,
        trade: TradeRecord,
        *,
        source: str,
        book: str,
        features: Sequence[float] | np.ndarray | None = None,
    ) -> tuple[Any, ...]:
        src = source.upper()
        w = self.weight_for(src)
        feat_list = []
        if features is not None:
            vector = np.asarray(features, dtype=np.float64)
            if vector.shape == (len(META_FEATURE_NAMES),) and np.isfinite(vector).all():
                feat_list = vector.tolist()
        if not 0 < trade.open_time <= trade.close_time:
            raise ValueError("Experience requires chronological closed timestamps")
        if not np.isfinite([trade.pnl_r, trade.pnl_money, trade.mae_r, trade.mfe_r]).all():
            raise ValueError("Experience requires finite outcomes")
        provenance = dict(trade.learning_context)
        if src == "LIVE":
            provenance["broker_verified"] = trade.broker_verified
        decision = int(provenance.get("decision_time_utc", trade.open_time // 60 * 60))
        if not 0 <= decision <= trade.open_time:
            raise ValueError("Decision timestamp follows entry")
        provenance.setdefault("attribution", "ingestion_only")
        provenance.setdefault("environment", book if book in ("mt5_demo", "mt5_real") else src.lower())
        provenance.setdefault("model_version", trade.version_id)
        provenance.setdefault("config_hash", "unknown")
        provenance.setdefault("execution_spec", None)
        schema = provenance.get("feature_schema", FEATURE_SCHEMA if feat_list else "unknown")
        oid = opportunity_id(trade.symbol, trade.strategy_id, trade.side.value, decision)
        row = (
            "",
            src,
            book,
            trade.symbol,
            trade.strategy_id,
            trade.regime.value,
            trade.side.value,
            int(trade.open_time),
            int(trade.close_time),
            float(trade.pnl_r),
            float(trade.pnl_money),
            float(trade.mae_r),
            float(trade.mfe_r),
            float(trade.spread_at_entry),
            float(trade.ml_confidence),
            float(trade.dl_confidence),
            str(trade.exit_reason),
            json.dumps(feat_list, separators=(",", ":")),
            1 if trade.pnl_r > 0 else 0,
            float(w),
            utc_now_ms(),
            oid, schema, json.dumps(provenance, sort_keys=True, allow_nan=False),
        )
        canonical = canonical_outcome(dict(zip(EXPERIENCE_COLUMNS, row)))
        return (canonical["exp_id"], *row[1:])

    async def record(
        self,
        trade: TradeRecord,
        *,
        source: str,
        book: str,
        features: Sequence[float] | np.ndarray | None = None,
        journal: bool = False,
    ) -> None:
        """Record a single closed experience from LIVE, PAPER, SHADOW, or BACKTEST."""
        row = self._to_row(trade, source=source, book=book, features=features)
        if journal:
            await self.db.save_trade(trade, experience=row)
        else:
            await self.db.save_experience(row)

    async def record_replay(
        self,
        trades: Sequence[TradeRecord],
        features: np.ndarray,
    ) -> None:
        if len(trades) != len(features):
            raise ValueError("Replay trades and features must align")
        rows = [
            self._to_row(
                trade, source="BACKTEST", book="training_ground", features=vector,
            )
            for trade, vector in zip(trades, features, strict=True)
        ]
        await self.db.append_backtest_experiences(rows)

    async def get_stats(self) -> dict[str, Any]:
        """Per-source experience counts, win rates, avg R, and configured trust weights."""
        raw = await self.db.get_experience_stats()
        if self.last_dataset is None:
            self.last_dataset = await self.db.get_kv("last_learning_dataset")
        by_src = {str(r["source"]): r for r in raw}
        sources_out: list[dict[str, Any]] = []
        total_all = 0
        total_features = 0
        for src in ALL_SOURCES:
            r = by_src.get(src)
            cnt = int(r["total"]) if r else 0
            w_feat = int(r["with_features"] or 0) if r else 0
            wins = int(r["wins"] or 0) if r else 0
            avg_r = round(float(r["avg_r"]), 3) if (r and r["avg_r"] is not None) else 0.0
            total_all += cnt
            total_features += w_feat
            sources_out.append(
                {
                    "source": src,
                    "weight": self.weight_for(src),
                    "total": cnt,
                    "with_features": w_feat,
                    "win_rate": round(wins / cnt, 4) if cnt > 0 else 0.0,
                    "avg_r": avg_r,
                }
            )
        return {
            "last_dataset": self.last_dataset,
            "total": total_all,
            "with_features": total_features,
            "sources": sources_out,
        }

    async def training_samples(
        self,
        *,
        train_cut: int,
        half_life_days: float = 5.0,
        limit: int = 4000,
        replay: tuple[Sequence[TradeRecord], np.ndarray] | None = None,
        config_snapshot: dict | None = None,
        persist_snapshot: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return chronological features, labels, and weights for outcomes known by train_cut."""
        if limit <= 0:
            raise ValueError("Sample limit must be positive")
        if half_life_days <= 0 or not np.isfinite(half_life_days):
            raise ValueError("Half life must be finite and positive")
        rows = []
        for source in ALL_SOURCES:
            rows.extend(await self._stored_training_rows(source, train_cut, limit))
        if replay is not None:
            trades, features = replay
            rows.extend(dict(zip(EXPERIENCE_COLUMNS, self._to_row(
                t, source="BACKTEST", book="training_ground", features=f)))
                for t, f in zip(trades, features, strict=True))
        rows = await asyncio.to_thread(select_training_rows, rows, cutoff=train_cut, limit=limit)
        payload = await asyncio.to_thread(build_dataset, rows, cutoff=train_cut, half_life=half_life_days,
                                source_weights=self.config.source_weights,
                                virtual_cap=self.config.virtual_to_broker_weight_cap,
                                config_snapshot=config_snapshot or {})
        if persist_snapshot:
            await self.db.save_learning_dataset(payload)
        self.last_dataset = {"dataset_id": payload["dataset_id"], **payload["diagnostics"]}
        if persist_snapshot:
            await self.db.set_kv("last_learning_dataset", self.last_dataset, utc_now_ms())
        return dataset_arrays(payload)

    async def _stored_training_rows(self, source: str, cutoff: int, limit: int) -> list[dict]:
        unique = {}
        cursor = None
        while True:
            page = await self.db.list_experiences(sources=[source], train_cut=cutoff, limit=500, before=cursor)
            if not page:
                break
            canonical = await asyncio.to_thread(select_training_rows, page, cutoff=cutoff, limit=500)
            for row in canonical:
                unique.setdefault(row["exp_id"], row)
            newest = sorted(unique.values(), key=lambda r: (r["open_time"], r["exp_id"]))[-limit:]
            unique = {row["exp_id"]: row for row in newest}
            oldest = page[0]  # list_experiences returns each newest-first SQL page in ascending order.
            if len(page) < 500 or (len(newest) >= limit and oldest["open_time"] < newest[0]["open_time"]):
                break
            cursor = (oldest["open_time"], oldest["exp_id"])
        return list(unique.values())
