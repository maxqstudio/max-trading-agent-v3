import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from backend.core.config import EnvSettings, TradingConfig
from backend.engine.orchestrator import TradingOrchestrator
from backend.evolution.experience_hub import new_paired_opportunities_after_watermark
from backend.storage.database import Database


def test_new_pair_watermark_includes_same_second_arrivals_without_recounting_old_ids():
    rows = [
        {"opportunity_id": "old", "close_time_utc": 100},
        {"opportunity_id": "same-second-new", "close_time_utc": 100},
        {"opportunity_id": "later", "close_time_utc": 101},
    ]

    assert new_paired_opportunities_after_watermark(rows, 100, {"old"}) == {
        "same-second-new", "later",
    }


@pytest.mark.asyncio
async def test_restart_marks_in_progress_training_interrupted_and_keeps_watermark(tmp_path):
    config = TradingConfig()
    config.app.database_path = str(tmp_path / "restart.db")
    config.app.snapshots_dir = str(tmp_path / "snapshots")
    config.app.kill_switch_path = str(tmp_path / "kill.json")
    db = Database(config.app.database_path)
    await db.connect()
    try:
        first = TradingOrchestrator(config, EnvSettings(), db)
        await first.persist_training_state(
            status="RUNNING", phase="wfo_fold_2_training", dataset_watermark=100,
            dataset_watermark_opportunities=["opp-100"],
            next_scheduled_training_ms=1_900_000_000_000,
        )

        restarted = TradingOrchestrator(config, EnvSettings(), db)
        await restarted.initialize_from_storage()

        assert restarted.training_state["status"] == "INTERRUPTED"
        assert restarted.training_state["phase"] is None
        assert restarted.training_state["last_error"] == "PROCESS_RESTARTED"
        assert restarted.training_state["dataset_watermark"] == 100
        assert restarted.training_state["dataset_watermark_opportunities"] == ["opp-100"]
        assert restarted.training_state["next_scheduled_training_ms"] == 1_900_000_000_000
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_training_failure_does_not_replace_model_or_overlap_another_run(tmp_path):
    config = TradingConfig()
    config.app.database_path = str(tmp_path / "concurrency.db")
    config.app.snapshots_dir = str(tmp_path / "snapshots")
    config.app.kill_switch_path = str(tmp_path / "kill.json")
    db = Database(config.app.database_path)
    await db.connect()
    try:
        orch = TradingOrchestrator(config, EnvSettings(), db)
        prior_model = SimpleNamespace(trained=True, train_pairs=24, dataset_id="prior-model")
        orch.shared_preview_model = prior_model
        entered = asyncio.Event()
        release = asyncio.Event()

        async def fail_after_yield(_limit):
            entered.set()
            await release.wait()
            raise RuntimeError("simulated training failure")

        orch._training_bars = fail_after_yield
        task = asyncio.create_task(orch.run_evolution_cycle())
        await entered.wait()

        overlap = await orch.run_evolution_cycle()
        assert overlap["status"] == "already_running"
        assert orch.training_status_view()["running"] is True

        release.set()
        with pytest.raises(RuntimeError, match="simulated training failure"):
            await task

        assert orch.shared_preview_model is prior_model
        assert orch.training_state["status"] == "FAILED"
        assert orch.training_state["last_error"] == "RuntimeError"
        assert orch.evolution_running is False
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_training_compute_runs_in_executor_without_blocking_async_loop():
    orch = TradingOrchestrator(TradingConfig(), EnvSettings(), Database(":memory:"))
    main_thread = threading.get_ident()
    paper_tick_seen = asyncio.Event()

    with ThreadPoolExecutor(max_workers=1) as executor:
        orch.training_executor = executor
        training = asyncio.create_task(orch._training_compute(threading.get_ident))
        await asyncio.sleep(0)
        paper_tick_seen.set()
        worker_thread = await training

    assert paper_tick_seen.is_set()
    assert worker_thread != main_thread


@pytest.mark.asyncio
async def test_active_challenger_does_not_skip_a_scheduled_training_attempt(tmp_path):
    config = TradingConfig()
    config.app.database_path = str(tmp_path / "challenger.db")
    config.app.snapshots_dir = str(tmp_path / "snapshots")
    config.app.kill_switch_path = str(tmp_path / "kill.json")
    db = Database(config.app.database_path)
    await db.connect()
    try:
        orch = TradingOrchestrator(config, EnvSettings(), db)
        orch.gate.active_challenger = SimpleNamespace(status="AWAITING_REVIEW")
        attempted = False

        async def empty_local_history(_limit):
            nonlocal attempted
            attempted = True
            return {}

        orch._training_bars = empty_local_history
        result = await orch.run_evolution_cycle(scheduled=True)

        assert attempted is True
        assert result["status"] == "INSUFFICIENT_COVERAGE"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_research_dry_run_reports_short_history_without_persisting_training_state(tmp_path):
    config = TradingConfig()
    config.app.database_path = str(tmp_path / "dry-run.db")
    config.app.snapshots_dir = str(tmp_path / "snapshots")
    config.app.kill_switch_path = str(tmp_path / "kill.json")
    db = Database(config.app.database_path)
    await db.connect()
    try:
        original_state = {"status": "IDLE", "dataset_watermark": 12, "owner_note": "keep"}
        await db.set_kv("shared_training_state", original_state, 1)
        orch = TradingOrchestrator(config, EnvSettings(), db)
        orch._training_bars = lambda _limit: asyncio.sleep(0, result={})

        result = await orch.run_evolution_cycle(research=True, dry_run=True, persist_audit=False)

        assert result["status"] == "INSUFFICIENT_COVERAGE"
        assert result["walk_forward"]["status"] == "INSUFFICIENT_COVERAGE"
        assert "Model fitting: not attempted" in result["audit"]["markdown_report"]
        assert await db.get_kv("shared_training_state") == original_state
        assert await db.get_kv("last_research_audit") is None
        assert await db.get_kv("last_shared_evolution") is None
    finally:
        await db.close()


def test_model_availability_reports_the_failed_research_gate():
    orch = TradingOrchestrator(TradingConfig(), EnvSettings(), Database(":memory:"))
    orch.last_shared_evolution = {
        "status": "RESEARCH_REJECTED",
        "walk_forward": {"status": "RESEARCH_REJECTED"},
    }
    assert orch.shared_model_unavailable_reason() == "WFO_RESEARCH_GATE_FAILED"

    orch.last_shared_evolution = {
        "status": "RESEARCH_REJECTED",
        "walk_forward": {"status": "WFO_PASS"},
    }
    assert orch.shared_model_unavailable_reason() == "FINAL_HOLDOUT_GATE_FAILED"
