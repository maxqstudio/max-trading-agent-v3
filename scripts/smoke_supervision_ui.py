"""Isolated synthetic UI fixture. Never loads Owner configuration or broker credentials."""
from __future__ import annotations

import asyncio
import contextlib
import tempfile
import time
from pathlib import Path

import uvicorn

from backend.api.routes import create_app
from backend.bridge.simulator import SimulatedMT5Bridge
from backend.core.config import TradingConfig, EnvSettings
from backend.core.models import TradingMode, MarketRegime, Side
from backend.engine.orchestrator import TradingOrchestrator, ShadowPosition, PAPER_BASELINE_BOOKS
from backend.storage.database import Database

TOKEN = "synthetic_ui_fixture_control_token"
PORT = 8878


async def main():
    with tempfile.TemporaryDirectory(prefix="mta3-ui-fixture-") as folder:
        root = Path(folder)
        config = TradingConfig()
        config.app.name = "V3 Lite SYNTHETIC UI FIXTURE"
        config.app.database_path = str(root / "synthetic.db")
        config.app.snapshots_dir = str(root / "snapshots")
        config.app.kill_switch_path = str(root / "kill.json")
        config.app.trading_mode = TradingMode.SHADOW_ONLY
        config.evolution.auto_warmup_on_backfill = False
        env = EnvSettings(_env_file=None, api_port=PORT, control_api_token=TOKEN,
                          bridge_auth_token="synthetic_ui_fixture_bridge_token", allow_live_trading=False,
                          telegram_bot_token="", telegram_chat_id="")
        db = Database(config.app.database_path)
        await db.connect()
        orch = TradingOrchestrator(config, env, db)
        await orch.initialize_from_storage()
        bridge = SimulatedMT5Bridge(seed=32)
        for symbol, bars in bridge.generate_bootstrap_bars(240).items():
            await db.save_bars(bars)
            orch.bars[symbol].extend(bars)
        first = bridge.step_and_build_sync()
        await orch.handle_bridge_sync(first)
        for name in PAPER_BASELINE_BOOKS:
            tick = orch.ticks["XAUUSD"]
            orch.paper_books[name].positions["XAUUSD"] = ShadowPosition(
                symbol="XAUUSD", strategy_id="micro_breakout", regime=MarketRegime.RANGING,
                side=Side.BUY, entry_price=tick.ask, sl=tick.bid-20, tp=tick.ask+30,
                risk_dist=20, open_time=int(time.time())-30, ml_conf=0, dl_conf=0,
                spread_pts=tick.spread_points, volume=.01)
        await orch._save_paper()
        async def ticks():
            while True:
                await asyncio.sleep(.5)
                await orch.handle_bridge_sync(bridge.step_and_build_sync(close_bar_every=20))
        task = asyncio.create_task(ticks())
        def tick_status(done):
            if not done.cancelled() and done.exception():
                import traceback
                traceback.print_exception(done.exception())
        task.add_done_callback(tick_status)
        app = create_app(orch)
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=PORT, log_level="warning"))
        print(f"SYNTHETIC FIXTURE ONLY: http://127.0.0.1:{PORT}/#token={TOKEN}", flush=True)
        try:
            await server.serve()
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            await db.close()


if __name__ == "__main__":
    asyncio.run(main())
