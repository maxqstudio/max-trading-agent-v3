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
