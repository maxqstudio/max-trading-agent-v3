"""Store labeled experiences with source provenance and enforce chronological training cutoffs."""

from __future__ import annotations

import asyncio
from copy import deepcopy
import json
from collections import Counter, defaultdict
from typing import Any, Sequence

import numpy as np

from backend.core.models import TradeRecord, utc_now_ms
from backend.features.dataset import META_FEATURE_NAMES
from backend.core.config import ExperienceConfig
from backend.evolution.experience_integrity import (
    FEATURE_SCHEMA, STYLE_FEATURE_NAMES, STYLE_FEATURE_SCHEMA, EXPERIENCE_COLUMNS, opportunity_id, build_dataset,
    dataset_arrays, canonical_outcome, fingerprint, select_training_rows,
)
from backend.storage.database import Database

ALL_SOURCES: tuple[str, ...] = ("LIVE", "PAPER", "SHADOW", "BACKTEST")


def new_paired_opportunities_after_watermark(
    rows: Sequence[dict[str, Any]], watermark: int, watermark_opportunities: set[str],
) -> set[str]:
    """Count pairs closed after a persisted timestamp, including same-second arrivals."""
    return {
        str(row["opportunity_id"])
        for row in rows
        if int(row["close_time_utc"]) > watermark
        or (int(row["close_time_utc"]) == watermark and str(row["opportunity_id"]) not in watermark_opportunities)
    }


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
        provenance = dict(trade.learning_context)
        schema = provenance.get("feature_schema", FEATURE_SCHEMA if features is not None else "unknown")
        expected_features = len(STYLE_FEATURE_NAMES) if schema == STYLE_FEATURE_SCHEMA else len(META_FEATURE_NAMES)
        if features is not None:
            vector = np.asarray(features, dtype=np.float64)
            if vector.shape == (expected_features,) and np.isfinite(vector).all():
                feat_list = vector.tolist()
        label_r = float(trade.pnl_r)
        if schema == STYLE_FEATURE_SCHEMA:
            style_experience = provenance.get("shared_style_experience", {})
            try:
                planned_loss = float(style_experience["planned_loss"])
                if (style_experience.get("feature_schema") != STYLE_FEATURE_SCHEMA
                        or not np.isfinite(planned_loss) or planned_loss <= 0
                        or not feat_list):
                    feat_list = []
                else:
                    label_r = float(trade.pnl_money) / planned_loss
            except (KeyError, TypeError, ValueError, OverflowError):
                feat_list = []
        if not 0 < trade.open_time <= trade.close_time:
            raise ValueError("Experience requires chronological closed timestamps")
        if not np.isfinite([trade.pnl_r, trade.pnl_money, trade.mae_r, trade.mfe_r]).all():
            raise ValueError("Experience requires finite outcomes")
        if src == "LIVE":
            provenance["broker_verified"] = trade.broker_verified
        if schema == STYLE_FEATURE_SCHEMA and feat_list:
            close_snapshot = provenance.get("actual_close", {})
            provenance["actual_close"] = {
                "close_time_utc": int(trade.close_time),
                "realized_net_money": float(trade.pnl_money),
                "realized_net_r": float(close_snapshot.get("realized_net_r", label_r)),
                "commission": float(close_snapshot.get("commission", abs(float(trade.commission)))),
                "spread_points": float(close_snapshot.get("spread_points", trade.spread_at_entry)),
                "spread_points_at_entry": float(trade.spread_at_entry),
                "slippage_points": float(close_snapshot.get("slippage_points", trade.slippage_points)),
                "mfe_r": float(trade.mfe_r), "mae_r": float(trade.mae_r),
                "exit_reason": str(trade.exit_reason),
            }
        decision = int(provenance.get("decision_time_utc", trade.open_time // 60 * 60))
        if not 0 <= decision <= trade.open_time:
            raise ValueError("Decision timestamp follows entry")
        provenance.setdefault("attribution", "ingestion_only")
        provenance.setdefault("environment", book if book in ("mt5_demo", "mt5_real") else src.lower())
        provenance.setdefault("model_version", trade.version_id)
        provenance.setdefault("config_hash", "unknown")
        provenance.setdefault("execution_spec", None)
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
            float(label_r),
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
        kv_updates: dict[str, Any] | None = None,
        human_intervention: dict[str, Any] | None = None,
    ) -> None:
        """Record a single closed experience from LIVE, PAPER, SHADOW, or BACKTEST."""
        row = self._to_row(trade, source=source, book=book, features=features)
        if journal:
            await self.db.save_trade(trade, experience=row, kv_updates=kv_updates,
                                     human_intervention=human_intervention)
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

    async def human_supervision_view(self, *, symbol=None, strategy=None, style=None,
                                     regime=None, start_utc=None, end_utc=None, include_records=False):
        rows = await self.db.list_human_interventions()
        selected = []
        for row in rows:
            snap = row["snapshot"]
            if ((symbol and snap["symbol"] != symbol) or (strategy and snap["strategy"] != strategy)
                    or (style and snap["style"] != style) or (regime and snap["entry_regime"] != regime)
                    or (start_utc is not None and snap["decision_time_utc"] < start_utc)
                    or (end_utc is not None and snap["decision_time_utc"] > end_utc)):
                continue
            selected.append(row)
        complete = [r for r in selected if r["status"] == "COMPLETE"]
        comparisons = Counter(r["outcome"]["comparison"] for r in complete)
        selected_ids = {row["intervention_id"] for row in selected}
        consumption = [row for row in await self.db.list_human_training_consumption()
                       if row["intervention_id"] in selected_ids]
        consumed_ids = {row["intervention_id"] for row in consumption}
        original_dataset = await self.paired_style_dataset(cutoff=utc_now_ms() // 1000)
        eligible_original = {row["human_intervention_id"] for row in original_dataset["rows"]
                             if row.get("human_intervention_id") in selected_ids}
        result = {
            "status": "AVAILABLE" if complete else "INSUFFICIENT_EVIDENCE",
            "manual_closes": len(selected), "completed_comparisons": len(complete),
            "pending_counterfactuals": sum(r["status"] == "PENDING" for r in selected),
            "censored_counterfactuals": sum(r["status"] == "CENSORED" for r in selected),
            "human_better": comparisons["HUMAN_EXIT_BETTER"], "robot_better": comparisons["ROBOT_EXIT_BETTER"],
            "equivalent": comparisons["EQUIVALENT"],
            "average_human_advantage_r": sum(r["outcome"]["human_advantage_r"] for r in complete)/len(complete) if complete else None,
            "manual_net_money": sum(r["manual"]["net_money"] for r in selected),
            "compared_manual_net_money": sum(r["manual"]["net_money"] for r in complete),
            "original_policy_net_money": sum(r["outcome"]["net_money"] for r in complete) if complete else None,
            "eligible_exit_training_experiences": 0, "exit_experiences_consumed": 0,
            "exit_training_gate": "RESEARCH_ONLY_EXIT_TARGET_OWNER_APPROVAL_REQUIRED",
            "eligible_original_policy_experiences": len(eligible_original),
            "original_policy_experiences_consumed": len(consumed_ids),
            "last_human_model_training_ms": max((row["trained_at_ms"] for row in consumption), default=None),
            "last_human_dataset_watermark": max((row["outcome"]["close_time_utc"] for row in complete
                                                  if row["intervention_id"] in consumed_ids), default=None),
            "rejected_exit_training": {"pending_outcome": sum(r["status"] == "PENDING" for r in selected),
                "censored_outcome": sum(r["status"] == "CENSORED" for r in selected),
                "exit_target_research_only": len(complete)},
        }
        if include_records:
            result["records"] = selected
            result["training_consumption"] = consumption
        return result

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
            "human_supervision": await self.human_supervision_view(),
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

    async def _human_original_policy_rows(self, cutoff):
        rows = []
        rejected = Counter()
        for human in await self.db.list_human_interventions():
            snap, outcome = human["snapshot"], human["outcome"]
            if human["status"] != "COMPLETE":
                rejected["human_" + human["status"].lower()] += 1
                continue
            if (human["updated_at_ms"] >= cutoff * 1000 or not outcome
                    or outcome.get("source") != "COUNTERFACTUAL_VIRTUAL"
                    or not 0 < outcome["close_time_utc"] < cutoff):
                rejected["human_not_known_at_cutoff"] += 1
                continue
            if snap["book"] not in ("raw", "raw_hitrun") or snap["denominator_source"] != "entry_planned_loss":
                rejected["human_incompatible_entry_target"] += 1
                continue
            context = deepcopy(snap["decision_provenance"])
            context["attribution"] = "counterfactual_original_policy"
            context["human_intervention_id"] = human["intervention_id"]
            context["actual_close"] = {"close_time_utc": outcome["close_time_utc"],
                "realized_net_money": outcome["net_money"], "realized_net_r": outcome["net_r"],
                "commission": outcome["commission"], "spread_points": outcome["spread_points"],
                "slippage_points": outcome["slippage_points"]}
            trade = TradeRecord(is_shadow=True, version_id="HUMAN-ORIGINAL-POLICY",
                symbol=snap["symbol"], strategy_id=snap["strategy"], regime=snap["entry_regime"],
                side=snap["side"], volume=snap["volume"], entry_price=snap["entry_price"],
                exit_price=outcome["exit_price"], sl_price=snap["current_sl"], tp_price=snap["current_tp"],
                open_time=snap["entry_time_utc"], close_time=outcome["close_time_utc"],
                pnl_money=outcome["net_money"], pnl_r=outcome["net_r"],
                commission=-outcome["commission"], spread_at_entry=human["state"]["position"]["spread_pts"],
                slippage_points=outcome["slippage_points"], mfe_r=outcome["mfe_r"], mae_r=outcome["mae_r"],
                exit_reason=outcome["exit_reason"], learning_context=context)
            row = dict(zip(EXPERIENCE_COLUMNS, self._to_row(trade, source="SHADOW",
                book=snap["book"], features=snap["entry_features"])))
            row["human_intervention_id"] = human["intervention_id"]
            rows.append(row)
        return rows, dict(rejected)

    async def paired_style_dataset(
        self, *, cutoff: int, start_utc: int | None = None, limit: int = 20_000,
        reference_equity: float = 10_000.0,
    ) -> dict[str, Any]:
        """Build same-opportunity Normal / Hit & Run pairs from completed paper outcomes.

        Only the raw Normal and raw Fixed Hit & Run books form the training pair. Filtered books
        are comparison duplicates and are deliberately excluded from that same opportunity.
        Missing books, malformed snapshots, duplicates, and unfinished outcomes are never filled.
        """
        if cutoff <= 0 or limit <= 0 or not np.isfinite(reference_equity) or reference_equity <= 0:
            raise ValueError("Invalid paired experience snapshot boundary")
        stored = await self.db.list_experiences(
            sources=["PAPER", "SHADOW", "BACKTEST"], with_features_only=True,
            train_cut=cutoff, limit=limit,
        )
        human_rows, human_rejections = await self._human_original_policy_rows(cutoff)
        stored.extend(human_rows)
        rejected = Counter(human_rejections)
        groups: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        by_source, by_symbol = Counter(), Counter()
        eligible_rows = 0
        max_close_time = 0
        for raw in stored:
            if raw.get("exit_reason") == "MANUAL_OWNER_CLOSE":
                rejected["human_exit_target_semantics"] += 1
                continue
            if raw.get("feature_schema") != STYLE_FEATURE_SCHEMA:
                rejected["feature_schema"] += 1
                continue
            try:
                provenance = json.loads(raw["provenance_json"])
                snapshot = provenance["shared_style_experience"]
                actual_close = provenance.get("actual_close", {})
                style = str(snapshot["style"])
                features = np.asarray(json.loads(raw["features_json"]), dtype=float)
                planned_loss = float(snapshot["planned_loss"])
                decision = int(snapshot["decision_time_utc"])
                close = int(raw["close_time"])
                open_time = int(raw["open_time"])
                net_money = float(raw["pnl_money"])
            except (KeyError, TypeError, ValueError, json.JSONDecodeError, OverflowError):
                rejected["malformed_snapshot"] += 1
                continue
            if (style not in ("normal", "hitrun") or snapshot.get("book") not in ("raw", "raw_hitrun")
                    or snapshot.get("attribution") != "paper_raw_execution"
                    or snapshot.get("feature_schema") != STYLE_FEATURE_SCHEMA
                    or features.shape != (len(STYLE_FEATURE_NAMES),) or not np.isfinite(features).all()
                    or not np.isfinite([planned_loss, net_money]).all() or planned_loss <= 0
                    or not 0 < decision <= open_time < close < cutoff
                    or (start_utc is not None and decision < start_utc)):
                rejected["invalid_or_out_of_window"] += 1
                continue
            if features[-5] != float(style == "hitrun"):
                rejected["style_feature_mismatch"] += 1
                continue
            try:
                estimated_costs = snapshot.get("estimated_costs", {})
                row = {
                    "opportunity_id": str(raw["opportunity_id"]), "symbol": str(raw["symbol"]),
                    "human_intervention_id": raw.get("human_intervention_id"),
                    "execution_provenance": "COUNTERFACTUAL_VIRTUAL" if raw.get("human_intervention_id") else "PAPER_EXECUTION",
                    "strategy_id": str(raw["strategy_id"]), "side": str(raw["side"]),
                    "regime": str(raw["regime"]),
                    "style": style, "decision_time_utc": decision, "open_time_utc": open_time,
                    "close_time_utc": close, "entry": float(snapshot["entry_price"]),
                    "sl": float(snapshot["sl"]), "tp": float(snapshot["tp"]),
                    "volume": float(snapshot["volume"]), "planned_loss": planned_loss,
                    "features": features.tolist(), "net_money": net_money,
                    "net_r": net_money / planned_loss, "source": str(raw["source"]),
                    "source_weight": self.weight_for(str(raw["source"])),
                    "exit_reason": str(raw["exit_reason"]),
                    "commission": float(actual_close.get("commission", estimated_costs.get("commission", 0.0))),
                    "spread_points": float(actual_close.get("spread_points", raw["spread_points"])),
                    "spread_points_at_entry": float(actual_close.get("spread_points_at_entry", raw["spread_points"])),
                    "slippage_points": float(actual_close.get("slippage_points", estimated_costs.get("slippage_points", 0.0))),
                    "mae_r": float(raw["mae_r"]), "mfe_r": float(raw["mfe_r"]),
                    "model_version": str(snapshot.get("model_version", "")),
                    "config_hash": str(snapshot.get("config_hash", "")),
                    "data_provenance": snapshot.get("data_provenance", {}),
                }
            except (KeyError, TypeError, ValueError, OverflowError):
                rejected["malformed_snapshot"] += 1
                continue
            groups[row["opportunity_id"]][style].append(row)
            eligible_rows += 1
            by_source[row["source"]] += 1
            by_symbol[row["symbol"]] += 1
            max_close_time = max(max_close_time, close)

        pairs = []
        incomplete = duplicate = 0
        for _, styles in groups.items():
            if any(len(styles.get(style, [])) > 1 for style in ("normal", "hitrun")):
                duplicate += 1
                rejected["duplicate_opportunity_style"] += 1
                continue
            if set(styles) != {"normal", "hitrun"}:
                incomplete += 1
                rejected["incomplete_pair"] += 1
                continue
            normal, hitrun = styles["normal"][0], styles["hitrun"][0]
            identity = ("symbol", "strategy_id", "side", "decision_time_utc", "open_time_utc")
            if any(normal[key] != hitrun[key] for key in identity):
                rejected["mismatched_pair"] += 1
                continue
            sources = {normal["source"], hitrun["source"]}
            if len(sources) > 1 and not sources <= {"PAPER", "SHADOW"}:
                rejected["mixed_source_pair"] += 1
                continue
            pair_source = "SHADOW" if "SHADOW" in sources else normal["source"]
            pair_weight = min(normal["source_weight"], hitrun["source_weight"])
            for row in (normal, hitrun):
                row["execution_source"] = row["source"]
                row["source"] = pair_source
                row["source_weight"] = pair_weight
            pairs.append([normal, hitrun])

        rows = [row for pair in pairs for row in pair]
        rows.sort(key=lambda row: (row["decision_time_utc"], row["opportunity_id"], row["style"]))
        paired_by_source = Counter(pair[0]["source"] for pair in pairs)
        paired_by_symbol = Counter(pair[0]["symbol"] for pair in pairs)
        diagnostics = {
            "collected_rows": len(stored), "eligible_style_rows": eligible_rows,
            "complete_pairs": len(pairs), "incomplete_pairs": incomplete,
            "duplicate_pairs": duplicate, "rejected": dict(rejected),
            "sources": dict(by_source), "symbols": dict(by_symbol),
            "paired_by_source": dict(paired_by_source), "paired_by_symbol": dict(paired_by_symbol),
            "max_close_time": max_close_time,
            "human_original_policy_rows": len(human_rows),
            "human_eligible_paired_rows": sum(bool(r.get("human_intervention_id")) for r in rows),
        }
        payload = {
            "feature_schema": STYLE_FEATURE_SCHEMA, "feature_names": STYLE_FEATURE_NAMES,
            "cutoff": cutoff, "start_utc": start_utc, "rows": rows, "diagnostics": diagnostics,
            "reference_equity": float(reference_equity), "source": "PAPER_RAW_PAIRED_EXPERIENCE",
            "config": {}, "server_offset_sec": 0,
        }
        payload["dataset_id"] = fingerprint(payload)
        return payload
