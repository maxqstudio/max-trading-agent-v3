"""Dashboard Setup: MT5, risk and local strategy configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.core.config import save_local_config
from backend.engine.orchestrator import TradingOrchestrator



class ExitSetupRequest(BaseModel):
    be_at_r: float | None = Field(default=None, ge=0.1, le=3.0)
    trail_start_r: float | None = Field(default=None, ge=0.2, le=5.0)
    trail_dist_r: float | None = Field(default=None, ge=0.05, le=3.0)
    hit_min_net_profit: float | None = Field(default=None, ge=0.0, le=100.0)
    hit_min_cost_multiple: float | None = Field(default=None, ge=0.0, le=10.0)
    hit_own_stop: bool | None = None
    hit_max_loss_mult: float | None = Field(default=None, ge=1.0, le=20.0)
    hit_sl_atr_mult: float | None = Field(default=None, ge=0.2, le=5.0)
    hit_sl_min_spread_mult: float | None = Field(default=None, ge=0.0, le=20.0)
    hit_time_stop_bars: int | None = Field(default=None, ge=0, le=120)
    hit_adaptive: bool | None = None
    adaptive: bool | None = None


class FilterSetupRequest(BaseModel):
    htf_mode: Literal["off", "on", "auto"] | None = None
    htf_timeframe: Literal["M15", "H1", "BOTH"] | None = None
    trend_strategies_require_htf: bool | None = None
    block_breakout_in_ranging: bool | None = None
    session_mode: Literal["off", "on", "auto"] | None = None
    blocked_sessions: list[Literal["asia", "london", "overlap", "newyork", "late"]] | None = None
    ichimoku_mode: Literal["off", "on", "auto"] | None = None
    ichimoku_threshold: Literal[2, 3, 4] | None = None
    min_samples: int | None = Field(default=None, ge=10, le=1000)
    news_enabled: bool | None = None
    news_buffer_minutes: int | None = Field(default=None, ge=0, le=240)


class CostSetupRequest(BaseModel):
    # null = automatic (learned from closed MT5 trades, symbol default until then)
    commission_per_lot: float | None = Field(default=None, ge=0.0, le=200.0)
    slippage_points: float | None = Field(default=None, ge=0.0, le=500.0)


def _mask(key: str) -> str:
    return f"...{key[-4:]}" if len(key) >= 8 else ("(set)" if key else "")


def register_setup_routes(api: APIRouter, orch: TradingOrchestrator, env_path: str | Path = ".env") -> None:
    env_path = Path(env_path)

    def mt5_view() -> dict[str, Any]:
        return {
            "bridge_connected": bool(orch.last_bridge_sync_ms) and orch.get_live_state_snapshot()["bridge_connected"],
            "bridge_url": "http://127.0.0.1:8765/api/bridge/sync",
            "bridge_token_masked": _mask(orch.env.bridge_auth_token),
            "symbols": list(orch.config.instruments.symbols),
            "account_is_demo": orch.account.is_demo,
            "account_currency": orch.account.currency,
        }

    def costs_view() -> dict[str, Any]:
        p = orch.config.paper
        return {
            "manual": {"commission_per_lot": p.commission_per_lot, "slippage_points": p.slippage_points},
            "symbols": [orch.paper_costs(s) for s in orch.config.instruments.symbols],
        }

    def safety_view() -> dict[str, Any]:
        return {
            "trading_mode": orch.config.app.trading_mode.value,
            "live_trading_enabled": orch.env.allow_live_trading,
            "entry_block_reason": orch.entry_block_reason(),
            "how_to_enable_live": "Set ALLOW_LIVE_TRADING=true in .env by hand and restart. It cannot be changed here.",
        }

    @api.get("/setup")
    async def get_setup() -> dict[str, Any]:
        return {"mt5": mt5_view(), "safety": safety_view(), "costs": costs_view(),
                "hit_run": orch.config.paper.hit_run.model_dump(), "filters": orch.filters_view()}

    @api.put("/setup/filters")
    async def put_filters(req: FilterSetupRequest) -> dict[str, Any]:
        changes = req.model_dump(exclude_none=True)
        news_enabled = changes.pop("news_enabled", None)
        news_buffer = changes.pop("news_buffer_minutes", None)
        orch.config.filters = orch.config.filters.model_copy(update=changes)
        save_local_config("filters", orch.config.filters.model_dump())
        if news_enabled is not None or news_buffer is not None:
            sh = orch.config.shields  # shared with the live MarketShields: change it in place
            if news_enabled is not None:
                sh.news_blackout_enabled = news_enabled
            if news_buffer is not None:
                sh.news_buffer_minutes = news_buffer
            save_local_config("shields", sh.model_dump())
        return orch.filters_view()

    @api.put("/setup/costs")
    async def put_costs(req: CostSetupRequest) -> dict[str, Any]:
        orch.config.paper = orch.config.paper.model_copy(
            update={"commission_per_lot": req.commission_per_lot, "slippage_points": req.slippage_points}
        )
        save_local_config("paper", orch.config.paper.model_dump())
        return costs_view()

    @api.put("/setup/exits")
    async def put_exits(req: ExitSetupRequest) -> dict[str, Any]:
        ex = orch.config.exits.model_copy(update={
            k: v for k, v in {"be_at_r": req.be_at_r, "trail_start_r": req.trail_start_r, "trail_dist_r": req.trail_dist_r, "adaptive": req.adaptive}.items()
            if v is not None
        })
        hr = orch.config.paper.hit_run.model_copy(update={
            k[4:]: v for k, v in req.model_dump().items()
            if k.startswith("hit_") and v is not None
        })
        orch.config.exits = ex
        orch.config.paper = orch.config.paper.model_copy(update={"hit_run": hr})
        save_local_config("exits", ex.model_dump())
        save_local_config("paper", orch.config.paper.model_dump())
        return {"exits": ex.model_dump(), "hit_run": hr.model_dump()}
