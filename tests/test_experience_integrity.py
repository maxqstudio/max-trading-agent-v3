from __future__ import annotations

import json
import sqlite3

import numpy as np
import pytest

from backend.core.config import ExperienceConfig, TradingConfig
from backend.core.models import MarketRegime, Side, TradeRecord
from backend.evolution.experience_hub import UnifiedExperienceHub
from backend.evolution.experience_integrity import (
    FEATURE_SCHEMA, STYLE_FEATURE_NAMES, STYLE_FEATURE_SCHEMA, dataset_arrays, entry_provenance, fingerprint,
)
from backend.features.dataset import META_FEATURE_NAMES
from backend.risk.manager import DEFAULT_SPECS
from backend.storage.database import Database


def trade(**updates):
    values = dict(symbol="XAUUSD", strategy_id="micro_breakout", regime=MarketRegime.RANGING,
                  side=Side.BUY, volume=.1, entry_price=2000, exit_price=2001, sl_price=1999,
                  tp_price=2002, open_time=120, close_time=180, pnl_money=10, pnl_r=1)
    values.update(updates)
    return TradeRecord(**values)


def vector(value=1):
    return [value] * len(META_FEATURE_NAMES)


async def test_retry_restart_and_replay_preserve_lineage_and_counterfactuals(tmp_path):
    path = tmp_path / "hub.db"
    db = Database(path)
    await db.connect()
    hub = UnifiedExperienceHub(db)
    t = trade()
    await hub.record_replay([t], np.array([vector()]))
    await hub.record_replay([trade()], np.array([vector()]))
    assert len(await db.list_experiences()) == 1
    await db.close()
    db = Database(path)
    await db.connect()
    try:
        hub = UnifiedExperienceHub(db)
        await hub.record_replay([trade()], np.array([vector()]))
        await hub.record_replay([trade(pnl_r=-1, pnl_money=-10)], np.array([vector()]))
        rows = await db.list_experiences()
        assert len(rows) == 2
        assert len({r["opportunity_id"] for r in rows}) == 1
        assert {r["pnl_r"] for r in rows} == {-1, 1}
        await hub.record_replay([], np.empty((0, len(META_FEATURE_NAMES))))
        assert len(await db.list_experiences()) == 2
    finally:
        await db.close()


async def test_related_books_and_sources_do_not_multiply_market_evidence(tmp_path):
    db = Database(tmp_path / "hub.db")
    await db.connect()
    try:
        hub = UnifiedExperienceHub(db)
        for book in ("raw", "vetoed", "raw_hitrun", "vetoed_hitrun"):
            await hub.record(trade(), source="PAPER", book=book, features=vector())
        _, _, w = await hub.training_samples(train_cut=180)
        assert len(w) == 4
        assert w.sum() <= .85
        assert hub.last_dataset["unique_opportunities"] == 1
        assert hub.last_dataset["opportunity_ess"] == 1
        assert hub.last_dataset["sample_ess"] == 4
        await hub.record(trade(), source="LIVE", book="mt5_demo", features=vector())
        _, _, w = await hub.training_samples(train_cut=180)
        assert len(w) == 5
        assert w.sum() <= 1
        assert hub.last_dataset["unique_opportunities"] == 1
    finally:
        await db.close()


async def test_paper_style_pairs_are_paired_deduped_and_use_planned_loss(tmp_path):
    db = Database(tmp_path / "paired.db")
    await db.connect()
    try:
        hub = UnifiedExperienceHub(db)

        def paper_trade(style: str, book: str, opp: str, *, money: float, close: int = 180):
            decision_time = 60 if opp == "opp-a" else 61
            vector = np.zeros(len(STYLE_FEATURE_NAMES), dtype=float)
            vector[-5] = float(style == "hitrun")
            vector[-2] = 20.0 / 10_000.0
            context = {
                "decision_time_utc": decision_time, "feature_schema": STYLE_FEATURE_SCHEMA,
                "shared_style_experience": {
                    "opportunity_id": opp, "feature_schema": STYLE_FEATURE_SCHEMA,
                    "style": style, "book": book, "attribution": "paper_raw_execution" if book.startswith("raw") else "paper_filtered_execution",
                    "planned_loss": 20.0, "decision_time_utc": decision_time,
                    "entry_price": 2000.0, "sl": 1999.0, "tp": 2002.0, "volume": 0.1,
                    "estimated_costs": {"commission": 0.7, "slippage_points": 1.0},
                },
            }
            t = trade(trade_id=f"{book}-{opp}-{style}-{money}-{close}", open_time=120, close_time=close,
                      pnl_money=money, pnl_r=99.0, learning_context=context)
            return t, vector

        for style, book in (("normal", "raw"), ("hitrun", "raw_hitrun"),
                            ("normal", "normal"), ("hitrun", "hitrun")):
            t, vector = paper_trade(style, book, "opp-a", money=5.0 if style == "normal" else -3.0)
            await hub.record(t, source="PAPER", book=book, features=vector)
        t, vector = paper_trade("normal", "raw", "opp-b", money=4.0)
        await hub.record(t, source="PAPER", book="raw", features=vector)

        data = await hub.paired_style_dataset(cutoff=200, reference_equity=10_000.0)
        assert data["diagnostics"]["complete_pairs"] == 1
        assert data["diagnostics"]["incomplete_pairs"] == 1
        assert len(data["rows"]) == 2
        assert {row["net_r"] for row in data["rows"]} == {0.25, -0.15}
        assert {row["source"] for row in data["rows"]} == {"PAPER"}
    finally:
        await db.close()


async def test_broker_mass_cap_recency_shift_and_weight_configuration(tmp_path):
    db = Database(tmp_path / "hub.db")
    await db.connect()
    try:
        hub = UnifiedExperienceHub(db, ExperienceConfig(source_weights={
            "LIVE": 1., "PAPER": .5, "SHADOW": .5, "BACKTEST": .2}))
        await hub.record(trade(broker_verified=True), source="LIVE", book="mt5_real", features=vector())
        for i in range(20):
            await hub.record(trade(open_time=240 + i * 60, close_time=300 + i * 60),
                             source="PAPER", book="raw", features=vector(2))
        await hub.training_samples(train_cut=10000)
        diag = hub.last_dataset
        assert diag["sources"]["PAPER"]["weight_mass"] <= diag["sources"]["LIVE"]["weight_mass"] + 1e-12
        assert diag["virtual_scale"] < 1
        assert diag["sources"]["PAPER"]["max_standardized_mean_shift"] > 0
        assert diag["sources"]["SHADOW"]["max_standardized_mean_shift"] is None
        assert diag["sources"]["LIVE"]["weight_mass"] < 1
        assert hub.weight_for("PAPER") == .5
    finally:
        await db.close()


async def test_manifest_reproduces_dataset_after_config_changes_and_new_ingestion(tmp_path):
    path = tmp_path / "hub.db"
    db = Database(path)
    await db.connect()
    hub = UnifiedExperienceHub(db)
    cfg = TradingConfig()
    t = trade(learning_context=entry_provenance(cfg, "v2.2", 60, DEFAULT_SPECS["XAUUSD"], environment="paper"))
    await hub.record(t, source="PAPER", book="raw", features=vector())
    arrays = await hub.training_samples(train_cut=180, config_snapshot=cfg.model_dump(mode="json"))
    dataset_id = hub.last_dataset["dataset_id"]
    await hub.training_samples(train_cut=180, config_snapshot=cfg.model_dump(mode="json"))
    assert hub.last_dataset["dataset_id"] == dataset_id
    await db.close()
    db = Database(path)
    await db.connect()
    try:
        hub = UnifiedExperienceHub(db)
        await hub.record(trade(open_time=240, close_time=300), source="PAPER", book="raw", features=vector(2))
        cfg.risk.risk_per_trade_pct = .25
        payload = await db.load_learning_dataset(dataset_id)
        for expected, actual in zip(arrays, dataset_arrays(payload)):
            np.testing.assert_array_equal(expected, actual)
        row = payload["rows"][0]
        provenance = json.loads(row["provenance_json"])
        assert provenance["config_hash"] == fingerprint(provenance["config_snapshot"])
        assert provenance["model_version"] == "v2.2"
        assert provenance["environment"] == "paper"
        assert row["feature_schema"] == FEATURE_SCHEMA
        assert payload["config_snapshot"]["risk"]["risk_per_trade_pct"] == .5
    finally:
        await db.close()


async def test_future_schema_and_invalid_features_are_excluded(tmp_path):
    db = Database(tmp_path / "hub.db")
    await db.connect()
    try:
        hub = UnifiedExperienceHub(db)
        await hub.record(trade(close_time=181), source="PAPER", book="future", features=vector())
        await hub.record(trade(learning_context={"feature_schema": "another-schema"}),
                         source="PAPER", book="schema", features=vector())
        await hub.record(trade(), source="PAPER", book="nan", features=vector(float("nan")))
        x, y, w = await hub.training_samples(train_cut=180)
        assert len(x) == len(y) == len(w) == 0
        assert len(await db.list_experiences()) == 3
        for t in (trade(close_time=119), trade(pnl_r=float("nan")),
                  trade(learning_context={"decision_time_utc": 121})):
            with pytest.raises(ValueError):
                await hub.record(t, source="PAPER", book="bad", features=vector())
    finally:
        await db.close()


async def test_additive_legacy_migration_is_idempotent_and_preserves_unknowns(tmp_path):
    from backend.storage.database import SCHEMA_SQL
    path = tmp_path / "legacy.db"
    with sqlite3.connect(path) as conn:
        conn.executescript(SCHEMA_SQL)
        conn.execute("INSERT INTO experiences VALUES (" + ",".join(["?"] * 21) + ")",
                     ("legacy", "PAPER", "raw", "XAUUSD", "s", "RANGING", "BUY", 100, 200,
                      1, 10, 0, 1, 1, .5, .5, "TP", json.dumps(vector()), 1, .85, 1))
    for _ in range(2):
        db = Database(path)
        await db.connect()
        try:
            row, = await db.list_experiences()
            assert row["exp_id"] == "legacy"
            assert row["feature_schema"] == "legacy_unknown"
            assert json.loads(row["provenance_json"])["attribution"] == "legacy_unknown"
            x, _, _ = await UnifiedExperienceHub(db).training_samples(train_cut=200)
            assert len(x) == 0
        finally:
            await db.close()


async def test_dry_run_replay_is_deterministic_and_does_not_persist(tmp_path):
    db = Database(tmp_path / "hub.db")
    await db.connect()
    try:
        hub = UnifiedExperienceHub(db)
        ids = []
        for _ in range(2):
            await hub.training_samples(train_cut=180, replay=([trade()], np.array([vector()])), persist_snapshot=False)
            ids.append(hub.last_dataset["dataset_id"])
        assert ids[0] == ids[1]
        assert await db.list_experiences() == []
        with pytest.raises(KeyError):
            await db.load_learning_dataset(ids[0])
    finally:
        await db.close()


async def test_failed_experience_write_rolls_back_journal_atomically(tmp_path):
    db = Database(tmp_path / "hub.db")
    await db.connect()
    try:
        with pytest.raises(sqlite3.ProgrammingError):
            await db.save_trade(trade(), experience=("invalid_tuple",))
        assert await db.list_trades() == []
        assert await db.list_experiences() == []
    finally:
        await db.close()


def test_entry_provenance_survives_position_tracking_restart():
    from backend.bridge.state_machine import IdempotentOrderStateMachine
    from backend.core.models import OrderAction, OrderCommand, OrderAck, OrderStatus, LivePosition

    config = TradingConfig()
    spec = DEFAULT_SPECS["XAUUSD"]
    context = entry_provenance(config, "entry-champion", 60, spec, environment="mt5_demo")
    sm = IdempotentOrderStateMachine()
    cmd = OrderCommand(action=OrderAction.OPEN, symbol="XAUUSD", side=Side.BUY, volume=.1, sl=1999, tp=2002)
    sm.enqueue(cmd, entry_features=vector(), learning_context=context)
    sm.process_acks([OrderAck(client_order_id=cmd.client_order_id, status=OrderStatus.FILLED,
                             ticket=7, fill_price=2000)])
    config.risk.risk_per_trade_pct = .1
    restored = IdempotentOrderStateMachine()
    restored.import_tracking(sm.export_tracking())
    meta = restored.active_positions[7]
    assert meta.learning_context["config_snapshot"]["risk"]["risk_per_trade_pct"] == .5
    assert meta.learning_context["model_version"] == "entry-champion"
    assert meta.entry_features == vector()


def test_invalid_weight_configuration_fails_closed(tmp_path):
    for weights in ({"PAPER": .85}, {"LIVE": float("nan"), "PAPER": .85, "SHADOW": .85, "BACKTEST": .3}):
        with pytest.raises(ValueError):
            UnifiedExperienceHub(Database(tmp_path / "unused.db"), ExperienceConfig(source_weights=weights))


async def test_very_old_history_has_finite_decay_diagnostics(tmp_path):
    db = Database(tmp_path / "hub.db")
    await db.connect()
    try:
        hub = UnifiedExperienceHub(db)
        await hub.record(trade(), source="PAPER", book="raw", features=vector())
        await hub.training_samples(train_cut=180 + 3650 * 86400)
        assert np.isfinite(hub.last_dataset["opportunity_ess"])
    finally:
        await db.close()


@pytest.mark.parametrize("verified,environment", [(False, "mt5_demo"), (True, "simulator")])
async def test_only_verified_broker_environments_count_as_broker_evidence(tmp_path, verified, environment):
    db = Database(tmp_path / "hub.db")
    await db.connect()
    try:
        hub = UnifiedExperienceHub(db)
        t = trade(broker_verified=verified, learning_context={"environment": environment})
        await hub.record(t, source="LIVE", book="mt5_demo", features=vector())
        await hub.training_samples(train_cut=180)
        assert hub.last_dataset["broker_evidence"] is False
    finally:
        await db.close()


async def test_cross_window_replay_has_one_outcome_and_all_lineage(tmp_path):
    db = Database(tmp_path / "hub.db")
    await db.connect()
    try:
        hub = UnifiedExperienceHub(db)
        ids = []
        for window in ("window-28d", "window-90d", "window-28d"):
            await hub.record_replay([trade(learning_context={"dataset_hash": window})], np.array([vector()]))
            await hub.training_samples(train_cut=180)
            ids.append(hub.last_dataset["dataset_id"])
        assert len(set(ids)) == 1
        assert len(await db.list_experiences()) == 1
        rows = await db.list_experiences()
        lineage = await (await db.conn.execute(
            "SELECT provenance_json FROM experience_lineage WHERE outcome_id = ?", (rows[0]["exp_id"],))).fetchall()
        assert {json.loads(r[0])["dataset_hash"] for r in lineage} == {"window-28d", "window-90d"}
        x, _, _ = await hub.training_samples(train_cut=180)
        assert len(x) == 1
    finally:
        await db.close()


async def test_replay_run_settings_do_not_define_policy_but_trading_settings_do(tmp_path):
    db = Database(tmp_path / "hub.db")
    await db.connect()
    try:
        hub = UnifiedExperienceHub(db)
        cfg = TradingConfig()
        for window in (40320, 100000):
            cfg.evolution.train_window_bars = window
            ctx = entry_provenance(cfg, "v2.2", 60, DEFAULT_SPECS["XAUUSD"], environment="historical_replay")
            ctx["dataset_hash"] = str(window)
            await hub.record_replay([trade(learning_context=ctx)], np.array([vector()]))
        assert len(await db.list_experiences()) == 1
        cfg.exits.be_at_r = .95
        ctx = entry_provenance(cfg, "v2.2", 60, DEFAULT_SPECS["XAUUSD"], environment="historical_replay")
        await hub.record_replay([trade(learning_context=ctx)], np.array([vector()]))
        assert len(await db.list_experiences()) == 2
    finally:
        await db.close()


@pytest.mark.parametrize("limit", [1, 2, 10])
async def test_pre_hardening_replay_aliases_are_preserved_but_not_learned_twice(tmp_path, limit):
    from backend.evolution.experience_integrity import EXPERIENCE_COLUMNS

    db = Database(tmp_path / "hub.db")
    await db.connect()
    try:
        hub = UnifiedExperienceHub(db)
        await hub.record_replay([trade(open_time=60, close_time=120)], np.array([vector(2)]))
        for window in ("old-28d", "old-90d"):
            row = dict(zip(EXPERIENCE_COLUMNS, hub._to_row(
                trade(learning_context={"dataset_hash": window}), source="BACKTEST", book="training_ground", features=vector())))
            row["exp_id"] = window  # Simulate rows already stored under the baseline window-dependent IDs.
            await db.save_experience(tuple(row[c] for c in EXPERIENCE_COLUMNS))
        before = [line async for line in db.conn.iterdump()]
        dry = await hub.training_samples(train_cut=180, replay=([trade()], np.array([vector()])),
                                         limit=limit, persist_snapshot=False)
        dry_id = hub.last_dataset["dataset_id"]
        assert [line async for line in db.conn.iterdump()] == before
        await hub.record_replay([trade()], np.array([vector()]))
        normal = await hub.training_samples(train_cut=180, limit=limit)
        assert len(await db.list_experiences()) == 4
        assert len(normal[0]) == min(limit, 2)
        assert dry_id == hub.last_dataset["dataset_id"]
        for a, b in zip(dry, normal):
            np.testing.assert_array_equal(a, b)
    finally:
        await db.close()


async def test_aliases_across_pages_do_not_crowd_out_distinct_training_outcomes(tmp_path):
    from backend.evolution.experience_integrity import EXPERIENCE_COLUMNS

    db = Database(tmp_path / "hub.db")
    await db.connect()
    try:
        hub = UnifiedExperienceHub(db)
        await hub.record_replay([trade(open_time=60, close_time=120)], np.array([vector(2)]))
        aliases = []
        for i in range(510):
            row = dict(zip(EXPERIENCE_COLUMNS, hub._to_row(trade(learning_context={"dataset_hash": str(i)}),
                       source="BACKTEST", book="training_ground", features=vector())))
            row["exp_id"] = f"old-{i:04}"
            aliases.append(tuple(row[c] for c in EXPERIENCE_COLUMNS))
        await db.conn.executemany(db._INSERT_EXPERIENCE, aliases)
        await db.conn.commit()
        x, _, _ = await hub.training_samples(train_cut=180, limit=2)
        assert set(x[:, 0]) == {1, 2}
        assert len(await db.list_experiences()) == 511
    finally:
        await db.close()


@pytest.mark.parametrize("virtual_cap", [1.0, 10.0])
async def test_source_flooding_does_not_dilute_broker_opportunity_share(tmp_path, virtual_cap):
    db = Database(tmp_path / "hub.db")
    await db.connect()
    try:
        hub = UnifiedExperienceHub(db, ExperienceConfig(virtual_to_broker_weight_cap=virtual_cap))
        await hub.record(trade(broker_verified=True), source="LIVE", book="mt5_real", features=vector())
        await hub.record(trade(), source="PAPER", book="raw", features=vector())
        await hub.record_replay([trade(learning_context={"policy": 0})], np.array([vector()]))
        await hub.training_samples(train_cut=180)
        before = hub.last_dataset["sources"]
        for policy in range(1, 100):
            await hub.record_replay([trade(learning_context={"policy": policy})], np.array([vector()]))
        await hub.training_samples(train_cut=180)
        after = hub.last_dataset["sources"]
        assert after["BACKTEST"]["count"] == 100
        for source in ("LIVE", "PAPER", "BACKTEST"):
            assert after[source]["weight_mass"] == pytest.approx(before[source]["weight_mass"])
        assert after["LIVE"]["weight_mass"] > .4
        assert sum(after[s]["weight_mass"] for s in ("PAPER", "BACKTEST")) <= virtual_cap * after["LIVE"]["weight_mass"] + 1e-12
    finally:
        await db.close()


async def test_dry_run_and_normal_merge_identical_history_and_replay(tmp_path):
    db = Database(tmp_path / "hub.db")
    await db.connect()
    try:
        hub = UnifiedExperienceHub(db)
        await hub.record_replay([trade(open_time=60, close_time=120)], np.array([vector(2)]))
        replay = ([trade(), trade(close_time=181)], np.array([vector(1), vector(3)]))
        before = [line async for line in db.conn.iterdump()]
        dry = await hub.training_samples(train_cut=180, replay=replay, persist_snapshot=False)
        dry_id = hub.last_dataset["dataset_id"]
        assert [line async for line in db.conn.iterdump()] == before
        assert len(await db.list_experiences()) == 1
        await hub.record_replay(*replay)
        normal = await hub.training_samples(train_cut=180)
        assert len(normal[0]) == 2
        for a, b in zip(dry, normal):
            np.testing.assert_array_equal(a, b)
        assert dry_id == hub.last_dataset["dataset_id"]
    finally:
        await db.close()
