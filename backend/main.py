from __future__ import annotations

import argparse
import asyncio
import contextlib
import multiprocessing
import time
import logging
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from threadpoolctl import threadpool_limits

from backend.api.routes import create_app
from backend.bridge.simulator import SimulatedMT5Bridge
from backend.core.config import PROJECT_ROOT, EnvSettings, load_trading_config
from backend.core.models import TradingMode
from backend.engine.orchestrator import TradingOrchestrator
from backend.notifications.telegram_bot import TelegramControlBot
from backend.storage.database import Database, copy_legacy_v3_database


def build_runtime(sim_mode: bool = False, config_path: str = "config/default.yaml"):
    config_file = Path(config_path)
    if not config_file.is_absolute():
        config_file = PROJECT_ROOT / config_file
    config = load_trading_config(config_file)
    for field in ("database_path", "snapshots_dir", "kill_switch_path"):
        value = Path(getattr(config.app, field))
        if not value.is_absolute():
            setattr(config.app, field, str(PROJECT_ROOT / value))
    env = EnvSettings()
    if env.api_port != 8766:
        raise ValueError("V3_API_PORT must be 8766 to match the isolated V3 EA and frontend")
    if sim_mode:
        config.app.trading_mode = TradingMode.SIMULATOR
        db_file = Path(config.app.database_path)
        config.app.database_path = str(db_file.with_stem(f"{db_file.stem}-simulator"))
        snapshots = Path(config.app.snapshots_dir)
        config.app.snapshots_dir = str(snapshots.with_name(f"{snapshots.name}-simulator"))
        kill_switch = Path(config.app.kill_switch_path)
        config.app.kill_switch_path = str(kill_switch.with_name(f"{kill_switch.stem}-simulator{kill_switch.suffix}"))
    else:
        target_db = Path(config.app.database_path)
        legacy_db = PROJECT_ROOT / "data" / "max_agent.db"
        if target_db == PROJECT_ROOT / "data" / "max_agent_lite_v3.db":
            if copy_legacy_v3_database(legacy_db, target_db):
                logging.getLogger(__name__).info(
                    "Copied existing V3 history into isolated database %s; legacy source preserved",
                    target_db.name,
                )
    db = Database(config.app.database_path)
    orchestrator = TradingOrchestrator(config=config, env=env, db=db)
    tg = TelegramControlBot(env.telegram_bot_token, env.telegram_chat_id, orchestrator)
    if tg.configured:
        orchestrator.alert_callback = tg.send_message

    sim_bridge = SimulatedMT5Bridge(symbols=config.instruments.symbols) if sim_mode else None

    @asynccontextmanager
    async def lifespan(_app):
        await db.connect()
        await orchestrator.initialize_from_storage()
        tg.start()
        worker = ProcessPoolExecutor(
            max_workers=1,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=threadpool_limits,
            initargs=(1,),
        )
        orchestrator.training_executor = worker

        bg_tasks: list[asyncio.Task] = []

        if sim_bridge is not None:
            # Bootstrap historical M1 bars if DB is fresh for offline research
            if len(orchestrator.bars[config.instruments.symbols[0]]) < 150:
                boot = sim_bridge.generate_bootstrap_bars(count=260)
                for sym, blist in boot.items():
                    await db.save_bars(blist)
                    orchestrator.bars[sym].extend(blist)

            async def _sim_loop() -> None:
                while True:
                    req = sim_bridge.step_and_build_sync(close_bar_every=6)
                    resp = await orchestrator.handle_bridge_sync(req)
                    if resp.commands:
                        sim_bridge.execute_commands(resp.commands)
                    await asyncio.sleep(0.45)

            bg_tasks.append(asyncio.create_task(_sim_loop()))

        # Scheduled self-improvement loop
        async def _evolution_scheduler() -> None:
            interval_sec = max(300, orchestrator.config.evolution.schedule_interval_minutes * 60)
            next_ms = int(orchestrator.training_state.get("next_scheduled_training_ms") or 0)
            if next_ms <= 0:
                next_ms = int(time.time() * 1000) + interval_sec * 1000
                await orchestrator.persist_training_state(next_scheduled_training_ms=next_ms)
            while True:
                remaining = max(0.0, (next_ms - int(time.time() * 1000)) / 1000)
                if remaining:
                    await asyncio.sleep(min(remaining, 60.0))
                    continue
                next_ms = int(time.time() * 1000) + interval_sec * 1000
                await orchestrator.persist_training_state(next_scheduled_training_ms=next_ms)
                try:
                    await orchestrator.run_evolution_cycle(scheduled=True)
                except Exception:
                    logging.getLogger(__name__).exception("Scheduled Shared ML research failed")

        bg_tasks.append(asyncio.create_task(_evolution_scheduler()))

        try:
            yield
        finally:
            for task in bg_tasks:
                task.cancel()
            await asyncio.gather(*bg_tasks, return_exceptions=True)
            await orchestrator.stop_background_tasks()
            if hasattr(worker, "terminate_workers"):
                worker.terminate_workers()
            else:
                worker.shutdown(wait=False, cancel_futures=True)
            await tg.stop()
            await db.close()

    app = create_app(orchestrator)
    app.router.lifespan_context = lifespan
    return app, orchestrator, env


def main() -> None:
    parser = argparse.ArgumentParser(description="Max Trading Agent V3 Lite")
    parser.add_argument("--sim", action="store_true", help="Run with built-in multi-regime MT5 Simulator")
    parser.add_argument("--config", default="config/default.yaml", help="Path to YAML config file")
    parser.add_argument("--host", default=None, help="Bind host override")
    parser.add_argument("--port", type=int, default=None, help="Bind port override")
    args = parser.parse_args()
    if args.port is not None and args.port != 8766:
        parser.error("V3 bridge port is fixed at 8766; use the isolated UI fixture for alternate-port tests")

    app, _, env = build_runtime(sim_mode=args.sim, config_path=args.config)
    host = args.host or env.api_host
    port = args.port or env.api_port
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
