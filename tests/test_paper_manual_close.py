from __future__ import annotations

import asyncio
import time

import pytest

from backend.core.config import TradingConfig, EnvSettings
from backend.core.models import MarketRegime, Side, SymbolSpec, TickSnapshot
from backend.engine.orchestrator import TradingOrchestrator, ShadowPosition
from backend.storage.database import Database


@pytest.fixture
async def arena(tmp_path):
    config = TradingConfig()
    config.app.database_path = str(tmp_path / "paper.db")
    config.app.snapshots_dir = str(tmp_path / "snapshots")
    config.app.kill_switch_path = str(tmp_path / "kill.json")
    config.evolution.auto_warmup_on_backfill = False
    db = Database(config.app.database_path)
    await db.connect()
    orch = TradingOrchestrator(config, EnvSettings(_env_file=None), db)
    await orch.initialize_from_storage()
    orch.specs["XAUUSD"] = SymbolSpec(symbol="XAUUSD", broker_symbol="XAUUSD", point=.01,
        digits=2, tick_size=.01, tick_value=1, volume_min=.01, volume_step=.01, volume_max=10)
    orch.ticks["XAUUSD"] = TickSnapshot(symbol="XAUUSD", bid=101, ask=101.2,
        spread_points=20, timestamp_ms=int(time.time()*1000))
    yield orch
    await db.close()


def position(side=Side.BUY):
    return ShadowPosition(symbol="XAUUSD", strategy_id="micro_breakout", regime=MarketRegime.RANGING,
        side=side, entry_price=100, sl=98 if side==Side.BUY else 102, tp=105 if side==Side.BUY else 95,
        risk_dist=2, open_time=int(time.time())-120, ml_conf=.5, dl_conf=0, spread_pts=20, volume=.1)


@pytest.mark.parametrize("side", [Side.BUY, Side.SELL])
async def test_manual_close_uses_executable_side_and_costs_and_restores(arena, side):
    p = position(side)
    arena.paper_books["normal"].positions[p.symbol] = p
    other = position(side)
    arena.paper_books["raw"].positions[p.symbol] = other
    await arena._save_paper()
    pid = arena._paper_position_id("normal", p)
    tick = arena.ticks[p.symbol]
    px = tick.bid if side == Side.BUY else tick.ask
    expected_exit = arena._paper_exit_px(p, px)
    expected_net = round(arena._paper_money(p, expected_exit) - arena._net_take(p.symbol).commission_per_lot*p.volume, 2)
    result = await arena.close_paper_position(pid)
    assert result["status"] == "CLOSED"
    assert result["net_pnl"] == expected_net
    assert arena.paper_books["normal"].equity == 10000 + expected_net
    assert not arena.paper_books["normal"].positions
    assert arena.paper_books["raw"].positions[p.symbol] is other
    trades = await arena.db.list_trades()
    assert len(trades) == 1
    assert trades[0].exit_reason == "MANUAL_OWNER_CLOSE"
    assert trades[0].exit_price == round(expected_exit, 2)
    restored = TradingOrchestrator(arena.config, arena.env, arena.db)
    await restored.initialize_from_storage()
    assert not restored.paper_books["normal"].positions
    assert restored.paper_books["normal"].equity == 10000 + expected_net
    assert p.symbol in restored.paper_books["raw"].positions


async def test_duplicate_close_and_sl_race_settle_once(arena):
    p = position()
    p.sl = 101.5
    arena.paper_books["normal"].positions[p.symbol] = p
    pid = arena._paper_position_id("normal", p)
    await asyncio.gather(arena.close_paper_position(pid), arena.close_paper_position(pid),
                         arena._update_paper_positions_on_tick(arena.ticks[p.symbol], int(time.time())))
    trades = await arena.db.list_trades()
    assert len(trades) == 1
    assert arena.paper_books["normal"].equity == round(10000 + trades[0].pnl_money, 2)
    assert not arena.order_sm.pop_commands_for_dispatch()


async def test_stale_quote_and_failed_persistence_keep_position(arena, monkeypatch):
    p = position()
    arena.paper_books["normal"].positions[p.symbol] = p
    pid = arena._paper_position_id("normal", p)
    arena.ticks[p.symbol].timestamp_ms -= 60000
    assert (await arena.close_paper_position(pid))["reason"] == "FRESH_EXECUTABLE_QUOTE_REQUIRED"
    arena.ticks[p.symbol].timestamp_ms = int(time.time()*1000)
    async def fail(*args, **kwargs):
        raise RuntimeError("disk unavailable")
    monkeypatch.setattr(arena.experiences, "record", fail)
    with pytest.raises(RuntimeError, match="disk unavailable"):
        await arena.close_paper_position(pid)
    assert arena.paper_books["normal"].positions[p.symbol] is p
    assert arena.paper_books["normal"].equity == 10000


async def test_authenticated_close_all_scope_and_partial_failure(arena):
    import httpx
    from backend.api.routes import create_app
    arena.env.control_api_token = "paper_control_test_token_123456789"
    for name in ("normal", "raw"):
        p = position()
        arena.paper_books[name].positions[p.symbol] = p
    eur = position()
    eur.symbol = "EURUSD"
    arena.paper_books["normal"].positions[eur.symbol] = eur
    positions = arena.paper_snapshot()["positions"]
    payload = {"scope": "book", "book": "normal", "confirm_code": "CLOSE_PAPER",
               "position_ids": [p["position_id"] for p in positions]}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(arena)), base_url="http://test") as client:
        assert (await client.post("/api/paper/close-all", json=payload)).status_code == 401
        response = await client.post("/api/paper/close-all", json=payload,
                                    headers={"X-Control-Token": arena.env.control_api_token})
    assert response.status_code == 200
    results = response.json()["results"]
    assert {r["status"] for r in results} == {"CLOSED", "FAILED", "SKIPPED"}
    assert "XAUUSD" in arena.paper_books["raw"].positions
    assert "EURUSD" in arena.paper_books["normal"].positions
    assert "XAUUSD" not in arena.paper_books["normal"].positions


async def test_human_snapshot_counterfactual_restart_and_independent_ledger(arena):
    p = position()
    p.learning_context = {"original_bracket": {"sl": 98, "tp": 105}}
    arena.paper_books["hitrun"].positions[p.symbol] = p
    pid = arena._paper_position_id("hitrun", p)
    await arena.close_paper_position(pid)
    rows = await arena.db.list_human_interventions()
    assert len(rows) == 1 and rows[0]["status"] == "PENDING"
    original_snapshot = rows[0]["snapshot"]
    assert original_snapshot["original_bracket"] == {"sl": 98, "tp": 105}
    assert rows[0]["manual"]["exit_source"] == "MANUAL_OWNER_CLOSE"
    paper_equity = arena.paper_books["hitrun"].equity
    restarted = TradingOrchestrator(arena.config, arena.env, arena.db)
    await restarted.initialize_from_storage()
    tick = arena.ticks[p.symbol].model_copy(update={"bid": 103, "ask": 103.2, "timestamp_ms": arena.ticks[p.symbol].timestamp_ms+1000})
    await restarted._update_paper_positions_on_tick(tick, int(time.time())+1)
    assert (await arena.db.list_human_interventions())[0]["status"] == "PENDING"
    tick = tick.model_copy(update={"bid": 105, "ask": 105.2, "timestamp_ms": tick.timestamp_ms+1000})
    await restarted._update_paper_positions_on_tick(tick, int(time.time())+2)
    row = (await arena.db.list_human_interventions())[0]
    assert row["snapshot"] == original_snapshot
    assert row["status"] == "COMPLETE"
    assert row["outcome"]["exit_reason"] == "TP"
    assert row["outcome"]["source"] == "COUNTERFACTUAL_VIRTUAL"
    assert row["outcome"]["comparison"] == "ROBOT_EXIT_BETTER"
    assert row["outcome"]["human_advantage_r"] == pytest.approx(row["manual"]["net_r"]-row["outcome"]["net_r"])
    assert restarted.paper_books["hitrun"].equity == paper_equity
    assert len(await arena.db.list_trades()) == 1
    await restarted._update_paper_positions_on_tick(tick, int(time.time())+2)
    assert (await arena.db.list_human_interventions())[0] == row
    assert not restarted.order_sm.pop_commands_for_dispatch()


async def test_human_counterfactual_observation_gap_is_censored(arena):
    p = position()
    arena.paper_books["hitrun"].positions[p.symbol] = p
    await arena.close_paper_position(arena._paper_position_id("hitrun", p))
    tick = arena.ticks[p.symbol].model_copy(update={"bid": 110, "ask": 110.2, "timestamp_ms": arena.ticks[p.symbol].timestamp_ms+180000})
    await arena._update_paper_positions_on_tick(tick, int(time.time())+180)
    row = (await arena.db.list_human_interventions())[0]
    assert row["status"] == "CENSORED"
    assert row["outcome"]["net_r"] is None
    assert row["outcome"]["reason"] == "UNOBSERVED_MARKET_INTERVAL"


async def test_failed_human_transaction_has_no_partial_close(arena, monkeypatch):
    p = position()
    arena.paper_books["normal"].positions[p.symbol] = p
    await arena._save_paper()
    def bad(*args, **kwargs):
        return {"intervention_id": "broken", "snapshot": {}, "manual": {}}
    monkeypatch.setattr(arena, "_human_intervention", bad)
    with pytest.raises(KeyError):
        await arena.close_paper_position(arena._paper_position_id("normal", p))
    assert await arena.db.list_trades() == []
    assert await arena.db.list_human_interventions() == []
    assert arena.paper_books["normal"].positions[p.symbol] is p
    stored = await arena.db.get_kv("paper_books_v3_fixed")
    assert len(stored["normal"]["positions"]) == 1


async def test_counterfactual_freezes_fixed_bracket_costs_and_spec(arena):
    p = position(Side.SELL)
    arena.paper_books["hitrun"].positions[p.symbol] = p
    await arena.close_paper_position(arena._paper_position_id("hitrun", p))
    original = (await arena.db.list_human_interventions())[0]
    arena.specs[p.symbol].tick_value = 1000
    arena.config.paper.hit_run.fixed_tp_money = 99999
    tick = arena.ticks[p.symbol].model_copy(update={"bid": 94.8, "ask": 95, "timestamp_ms": arena.ticks[p.symbol].timestamp_ms+1000})
    await arena._update_paper_positions_on_tick(tick, int(time.time())+1)
    result = (await arena.db.list_human_interventions())[0]
    assert result["status"] == "COMPLETE"
    assert result["outcome"]["exit_reason"] == "TP"
    assert result["state"]["position"]["tp"] == 95
    assert result["state"]["position"]["sl"] == 102
    assert result["outcome"]["net_money"] < 100
    assert result["snapshot"] == original["snapshot"]


async def test_human_features_exclude_future_bars_and_manual_deduplicates(arena):
    from backend.core.models import Bar
    p = position()
    now = int(time.time())
    arena.bars[p.symbol].append(Bar(symbol=p.symbol, timestamp=now+3600, open=500, high=501, low=499, close=500))
    arena.paper_books["hitrun"].positions[p.symbol] = p
    pid = arena._paper_position_id("hitrun", p)
    await asyncio.gather(arena.close_paper_position(pid), arena.close_paper_position(pid))
    rows = await arena.db.list_human_interventions()
    assert len(rows) == 1
    assert rows[0]["snapshot"]["close_indicators"] is None
    assert rows[0]["snapshot"]["last_closed_bar_utc"] is None


async def test_human_diagnostics_filters_and_research_target_gate(arena):
    p = position()
    arena.paper_books["hitrun"].positions[p.symbol] = p
    await arena.close_paper_position(arena._paper_position_id("hitrun", p))
    before = await arena.experiences.human_supervision_view(symbol="XAUUSD", style="hitrun")
    assert before["manual_closes"] == 1
    assert before["pending_counterfactuals"] == 1
    assert before["status"] == "INSUFFICIENT_EVIDENCE"
    assert before["average_human_advantage_r"] is None
    assert before["eligible_exit_training_experiences"] == 0
    assert before["exit_experiences_consumed"] == 0
    tick = arena.ticks[p.symbol].model_copy(update={"bid": 105, "ask": 105.2, "timestamp_ms": arena.ticks[p.symbol].timestamp_ms+1000})
    await arena._update_paper_positions_on_tick(tick, int(time.time())+1)
    after = await arena.experiences.human_supervision_view()
    assert after["completed_comparisons"] == 1
    assert after["robot_better"] == 1
    assert after["average_human_advantage_r"] < 0
    assert after["rejected_exit_training"]["exit_target_research_only"] == 1
    assert (await arena.experiences.human_supervision_view(symbol="EURUSD"))["manual_closes"] == 0
    assert (await arena.experiences.human_supervision_view(strategy="not_this_strategy"))["manual_closes"] == 0
    assert (await arena.experiences.human_supervision_view(style="normal"))["manual_closes"] == 0
    assert (await arena.experiences.human_supervision_view(start_utc=int(time.time())+500))["manual_closes"] == 0


@pytest.mark.parametrize("manual_hitrun", [True, False])
async def test_completed_original_policy_pair_enters_shared_dataset_with_lineage(arena, manual_hitrun):
    import numpy as np
    from backend.evolution.experience_integrity import STYLE_FEATURE_NAMES, STYLE_FEATURE_SCHEMA
    from backend.evolution.meta_labeler import merge_style_training_sources
    now = int(time.time())
    for style, book in (("normal", "raw"), ("hitrun", "raw_hitrun")):
        p = position()
        p.open_time = now - 120
        features = np.zeros(len(STYLE_FEATURE_NAMES))
        features[-5] = float(style == "hitrun")
        features[-2] = 20 / 10000
        p.entry_features = features.tolist()
        p.learning_context = {"feature_schema": STYLE_FEATURE_SCHEMA, "decision_time_utc": now-180,
            "shared_style_experience": {"feature_schema": STYLE_FEATURE_SCHEMA, "style": style,
                "book": book, "attribution": "paper_raw_execution", "planned_loss": 20,
                "decision_time_utc": now-180, "entry_price": 100, "sl": 98, "tp": 105, "volume": .1}}
        arena.paper_books[book].positions[p.symbol] = p
        if style == "normal" or manual_hitrun:
            await arena.close_paper_position(arena._paper_position_id(book, p))
    assert (await arena.experiences.paired_style_dataset(cutoff=now+10))["rows"] == []
    tick = arena.ticks["XAUUSD"].model_copy(update={"bid": 97, "ask": 97.2, "timestamp_ms": (now+1)*1000})
    await arena._update_paper_positions_on_tick(tick, now+1)
    if not manual_hitrun:
        arena.experiences.config.source_weights["SHADOW"] = .95
    data = await arena.experiences.paired_style_dataset(cutoff=now+10)
    assert data["diagnostics"]["complete_pairs"] == 1
    assert len(data["rows"]) == 2
    assert {r["source"] for r in data["rows"]} == {"SHADOW"}
    human_count = 2 if manual_hitrun else 1
    assert sum(bool(r["human_intervention_id"]) for r in data["rows"]) == human_count
    assert all(r["execution_provenance"] == "COUNTERFACTUAL_VIRTUAL" for r in data["rows"] if r["human_intervention_id"])
    assert {r["execution_source"] for r in data["rows"]} == ({"SHADOW"} if manual_hitrun else {"PAPER", "SHADOW"})
    assert all(r["net_r"] < 0 for r in data["rows"])
    assert (await arena.experiences.paired_style_dataset(cutoff=now+1))["rows"] == []
    empty_history = {**data, "rows": []}
    merged = merge_style_training_sources(empty_history, data, source_weights=arena.config.experiences.source_weights)
    assert len(merged["rows"]) == 2
    assert all(r["source_weight"] == .85 for r in merged["rows"])
    await arena.db.record_human_training_consumption(merged, model_version="fixture-model", phase="fixture-fit", trained_at_ms=(now+20)*1000)
    await arena.db.record_human_training_consumption(merged, model_version="fixture-model", phase="fixture-fit", trained_at_ms=(now+20)*1000)
    ledger = await arena.db.list_human_training_consumption()
    assert len(ledger) == human_count
    assert {r["intervention_id"] for r in ledger} == {r["human_intervention_id"] for r in data["rows"] if r["human_intervention_id"]}
    assert all(r["dataset_id"] == merged["dataset_id"] for r in ledger)
    await arena.db.close()
    await arena.db.connect()
    assert await arena.db.list_human_training_consumption() == ledger
    # Exercise the exact fit/consumption path used by both scheduled WFO and final fit.
    from test_shared_return import dataset, signed
    historical = dataset(now-20000, 120)
    historical["cutoff"] = data["cutoff"]
    signed(historical)
    training = merge_style_training_sources(historical, data, source_weights=arena.config.experiences.source_weights)
    prior_model = arena.shared_preview_model
    validation, gate = dataset(now+1000, 40), dataset(now+5000, 40)
    dry_model, _ = await arena._fit_shared_partition(training, validation, gate, phase="dry-fit", dry_run=True)
    assert dry_model.trained
    assert len(await arena.db.list_human_training_consumption()) == human_count
    model, _ = await arena._fit_shared_partition(training, validation, gate, phase="synthetic-cpu-fit", dry_run=False)
    assert model.trained and model.train_pairs == 121
    after_fit = await arena.db.list_human_training_consumption()
    fitted = [row for row in after_fit if row["phase"] == "synthetic-cpu-fit"]
    assert len(fitted) == human_count
    assert all(row["dataset_id"] == training["dataset_id"] and row["model_version"] == model.dataset_id for row in fitted)
    assert arena.shared_preview_model is prior_model



async def test_paper_close_and_counterfactual_continue_during_cpu_fitting(arena):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingRegressor
    entered, release = threading.Event(), threading.Event()
    def fit():
        entered.set()
        assert release.wait(10)
        x = np.arange(800, dtype=float).reshape(200, 4) / 800
        return HistGradientBoostingRegressor(max_iter=10, early_stopping=False).fit(x, np.sin(x[:, 0]))
    p = position()
    arena.paper_books["hitrun"].positions[p.symbol] = p
    previous_model = arena.shared_preview_model
    with ThreadPoolExecutor(max_workers=1) as executor:
        arena.training_executor = executor
        task = asyncio.create_task(arena._training_compute(fit))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            result = await asyncio.wait_for(arena.close_paper_position(arena._paper_position_id("hitrun", p)), 3)
            assert result["status"] == "CLOSED"
            tick = arena.ticks[p.symbol].model_copy(update={"bid": 105, "ask": 105.2, "timestamp_ms": arena.ticks[p.symbol].timestamp_ms+1000})
            await asyncio.wait_for(arena._update_paper_positions_on_tick(tick, int(time.time())+1), 3)
            assert (await arena.db.list_human_interventions())[0]["status"] == "COMPLETE"
            assert not task.done()
            assert arena.shared_preview_model is previous_model
        finally:
            release.set()
            model = await task
        assert len(model.predict([[0, 0, 0, 0]])) == 1


async def test_human_exit_snapshot_contains_causal_structure_and_normalized_momentum(arena):
    from backend.core.models import Bar
    p = position()
    end = int(time.time()) // 60 * 60
    for index in range(90):
        price = 100 + index * .1
        arena.bars[p.symbol].append(Bar(symbol=p.symbol, timestamp=end-(90-index)*60,
            open=price, high=price+.4, low=price-.3, close=price+.2, volume=100, spread_points=20))
    arena.bars[p.symbol].append(Bar(symbol=p.symbol, timestamp=end+3600, open=900, high=1000, low=800, close=999))
    arena.paper_books["normal"].positions[p.symbol] = p
    await arena.close_paper_position(arena._paper_position_id("normal", p))
    snapshot = (await arena.db.list_human_interventions())[0]["snapshot"]
    assert snapshot["market_structure_status"] == "AVAILABLE"
    assert "demand_near" in snapshot["market_structure"]
    assert snapshot["close_feature_schema"] == "human_exit_features_v1"
    assert snapshot["close_features"]["momentum_5_atr"] > 0
    assert 0 < snapshot["close_features"]["atr_close"] < .1
    assert snapshot["last_closed_bar_utc"] == end
    assert snapshot["close_indicators"]["close"] < 200


@pytest.mark.parametrize("final_bid,expected", [(97, "HUMAN_EXIT_BETTER"), (101, "EQUIVALENT")])
async def test_counterfactual_comparison_human_better_and_equivalent(arena, final_bid, expected):
    p = position()
    if expected == "EQUIVALENT":
        p.tp = 101
    arena.paper_books["hitrun"].positions[p.symbol] = p
    await arena.close_paper_position(arena._paper_position_id("hitrun", p))
    tick = arena.ticks[p.symbol].model_copy(update={"bid": final_bid, "ask": final_bid+.2,
        "timestamp_ms": arena.ticks[p.symbol].timestamp_ms+1000})
    await arena._update_paper_positions_on_tick(tick, int(time.time())+1)
    row = (await arena.db.list_human_interventions())[0]
    assert row["status"] == "COMPLETE"
    assert row["outcome"]["comparison"] == expected
    if expected == "HUMAN_EXIT_BETTER":
        assert row["outcome"]["human_advantage_r"] > 0
    else:
        assert row["outcome"]["human_advantage_r"] == pytest.approx(0)


async def test_close_all_all_scope_includes_each_book_once(arena):
    import httpx
    from backend.api.routes import create_app
    arena.env.control_api_token = "paper_control_test_token_123456789"
    for name in ("normal", "hitrun", "raw", "raw_hitrun"):
        p = position()
        arena.paper_books[name].positions[p.symbol] = p
    selected = arena.paper_snapshot()["positions"]
    ids = [row["position_id"] for row in selected]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(arena)), base_url="http://test",
                                headers={"X-Control-Token": arena.env.control_api_token}) as client:
        payload = {"scope": "all", "position_ids": ids+ids, "confirm_code": "CLOSE_PAPER"}
        response = await client.post("/api/paper/close-all", json=payload)
    assert response.status_code == 200
    assert len(response.json()["results"]) == 4
    assert all(row["status"] == "CLOSED" for row in response.json()["results"])
    assert len(await arena.db.list_trades()) == 4
    assert len(await arena.db.list_human_interventions()) == 4
    assert not arena.order_sm.pop_commands_for_dispatch()


async def test_chart_display_utc_does_not_mutate_stored_bars_and_identifies_close(arena):
    from backend.core.models import Bar
    offset = 7200
    arena.server_offset_sec = offset
    stamp = (int(time.time()) // 60 - 2)*60
    native = Bar(symbol="XAUUSD", timestamp=stamp+offset, open=100, high=101, low=99, close=100)
    arena.bars[native.symbol].append(native)
    p = position()
    arena.paper_books["normal"].positions[p.symbol] = p
    await arena.close_paper_position(arena._paper_position_id("normal", p))
    state = arena.get_live_state_snapshot()
    market = next(row for row in state["radar"] if row["symbol"] == p.symbol)
    assert market["bars"][-1]["timestamp"] == stamp
    assert native.timestamp == stamp+offset
    event = next(row for row in state["decisions"] if row["metadata"].get("exit_reason") == "MANUAL_OWNER_CLOSE")
    assert event["metadata"]["paper_book"] == "normal"
    assert event["metadata"]["position_id"] == arena._paper_position_id("normal", p)
    assert abs(event["metadata"]["close_time"] - int(time.time())) < 5


async def test_manual_settlement_pushes_telemetry_without_waiting_for_market_tick(arena):
    received = asyncio.Event()
    frames = []
    class Socket:
        async def send_json(self, payload):
            frames.append(payload)
            received.set()
    socket = Socket()
    arena.ws_clients.add(socket)
    p = position()
    arena.paper_books["normal"].positions[p.symbol] = p
    result = await arena.close_paper_position(arena._paper_position_id("normal", p))
    assert result["status"] == "CLOSED"
    await asyncio.wait_for(received.wait(), 2)
    assert frames[-1]["paper"]["positions"] == []
    assert frames[-1]["paper"]["books"]["normal"]["equity"] == arena.paper_books["normal"].equity
    assert frames[-1]["decisions"][0]["metadata"]["exit_reason"] == "MANUAL_OWNER_CLOSE"
    arena.ws_clients.clear()
