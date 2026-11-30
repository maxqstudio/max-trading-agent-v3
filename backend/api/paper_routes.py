"""Side-by-side comparison of baseline, Shared ML paper, shadow, and MT5 accounts."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from backend.core.models import TradeRecord
from backend.engine.orchestrator import PAPER_BOOKS, PAPER_LABELS, TradingOrchestrator


class PaperResetRequest(BaseModel):
    reset_learners: bool = True


class PaperCloseRequest(BaseModel):
    position_id: str


class PaperCloseAllRequest(BaseModel):
    scope: Literal["market", "book", "all"]
    symbol: str | None = None
    book: str | None = None
    position_ids: list[str]
    confirm_code: Literal["CLOSE_PAPER"]


def summarize(trades: list[TradeRecord], start_equity: float) -> dict[str, Any]:
    """Win rate, profit factor, max drawdown and averages from closed trades (oldest first)."""
    trades = sorted(trades, key=lambda t: t.close_time)
    wins = [t.pnl_money for t in trades if t.pnl_money > 0]
    losses = [t.pnl_money for t in trades if t.pnl_money <= 0]
    gross_win, gross_loss = sum(wins), -sum(losses)
    eq = peak = start_equity
    max_dd = 0.0
    for t in trades:
        eq += t.pnl_money
        peak = max(peak, eq)
        max_dd = max(max_dd, (peak - eq) / peak * 100.0 if peak > 0 else 0.0)
    n = len(trades)
    avg_win = gross_win / len(wins) if wins else 0.0
    avg_loss = gross_loss / len(losses) if losses else 0.0
    return {
        "trades": n,
        "win_rate": round(len(wins) / n * 100.0, 1) if n else 0.0,
        "profit_factor": round(gross_win / gross_loss, 2) if gross_loss > 0 else (None if not wins else 99.0),
        "net_pnl": round(gross_win - gross_loss, 2),
        "avg_win": round(gross_win / len(wins), 2) if wins else 0.0,
        "avg_loss": round(-gross_loss / len(losses), 2) if losses else 0.0,
        "avg_r": round(sum(t.pnl_r for t in trades) / n, 3) if n else 0.0,
        "max_dd_pct": round(max_dd, 2),
        "losers_after_half_r": sum(1 for t in trades if t.pnl_money <= 0 and t.mfe_r >= 0.5),
        # Win rate needed to break even with these average win and loss sizes.
        "breakeven_win_rate": round(avg_loss / (avg_win + avg_loss) * 100.0, 1) if avg_win > 0 and avg_loss > 0 else None,
    }


def register_paper_routes(api: APIRouter, orch: TradingOrchestrator) -> None:
    @api.get("/paper/human-experiences")
    async def human_experiences(symbol: str | None = None, strategy: str | None = None,
            style: Literal["normal", "hitrun"] | None = None, regime: str | None = None,
            start_utc: int | None = Query(default=None, ge=0),
            end_utc: int | None = Query(default=None, ge=0)) -> dict[str, Any]:
        if start_utc is not None and end_utc is not None and start_utc > end_utc:
            raise HTTPException(422, "Date range is reversed")
        result = await orch.experiences.human_supervision_view(symbol=symbol, strategy=strategy,
            style=style, regime=regime, start_utc=start_utc, end_utc=end_utc, include_records=True)
        return {**result, "training": orch.training_status_view()}

    @api.post("/paper/close")
    async def close_paper(req: PaperCloseRequest) -> dict[str, Any]:
        return await orch.close_paper_position(req.position_id)

    @api.post("/paper/close-all")
    async def close_all_paper(req: PaperCloseAllRequest) -> dict[str, Any]:
        if req.scope == "market" and req.symbol not in orch.config.instruments.symbols:
            raise HTTPException(422, "A supported market is required")
        if req.scope == "book" and req.book not in PAPER_BOOKS:
            raise HTTPException(422, "A paper book is required")
        positions = orch.paper_snapshot()["positions"]
        eligible = {p["position_id"] for p in positions
                    if (req.scope != "market" or p["symbol"] == req.symbol)
                    and (req.scope != "book" or p["book"] == req.book)}
        results = []
        for position_id in dict.fromkeys(req.position_ids):
            if position_id not in eligible:
                results.append({"position_id": position_id, "status": "SKIPPED", "reason": "OUTSIDE_SCOPE_OR_CLOSED"})
                continue
            try:
                results.append(await orch.close_paper_position(position_id))
            except Exception:
                results.append({"position_id": position_id, "status": "FAILED", "reason": "SETTLEMENT_FAILED"})
        return {"scope": req.scope, "results": results}

    @api.get("/paper/compare")
    async def compare() -> dict[str, Any]:
        start = orch.config.paper.start_equity
        rows = []
        for name, version in PAPER_BOOKS.items():
            book = orch.paper_books[name]
            trades = await orch.db.list_trades(limit=5000, version_id=version)
            rows.append({
                "book": name,
                "label": PAPER_LABELS[name],
                "equity": book.equity,
                "open_positions": len(book.positions),
                **summarize(trades, start),
            })
        mt5 = await orch.db.list_trades(limit=5000, is_shadow=False, exclude_version_prefix="PAPER")
        rows.append({
            "book": "mt5",
            "label": "MT5 (account)",
            "equity": orch.account.equity,
            "open_positions": len(orch.open_positions),
            **summarize(mt5, orch.account.balance or start),
        })
        all_shadow = await orch.db.list_trades(limit=5000, is_shadow=True)
        shadow_veto = [t for t in all_shadow if not t.version_id.endswith("-raw")]
        shadow_raw = [t for t in all_shadow if t.version_id.endswith("-raw")]
        challengers = [
            {
                "book": "shadow",
                "label": "Challenger (Filtered)",
                "equity": orch.shadow_equity,
                "open_positions": len(orch.shadow_positions),
                **summarize(shadow_veto, start),
            },
            {
                "book": "shadow_raw",
                "label": "Challenger (Raw)",
                "equity": orch.shadow_raw_equity,
                "open_positions": len(orch.shadow_raw_positions),
                **summarize(shadow_raw, start),
            },
        ]
        return {
            "rows": rows,
            "challengers": challengers,
            "shared_ml": orch.shared_model_status(),
            "note": "Four quant baselines remain independent: Normal, Fixed Hit & Run, Raw Normal, and Raw Fixed Hit & Run. Shared ML opens only its selected paper action when a valid research model is available; it cannot dispatch MT5 orders.",
            "learning": {
                "adaptive": False,  # old selector is comparison-only, not an MT5 decision
                "min_samples": orch.exit_selector.min_samples,
                "groups": orch.exit_selector.table(),
            },
            "settings": {"exits": orch.config.exits.model_dump(), "hit_run": orch.config.paper.hit_run.model_dump()},
        }

    @api.post("/paper/reset")
    async def reset_paper(req: PaperResetRequest | None = None) -> dict[str, Any]:
        reset_learners = True if req is None else req.reset_learners
        return await orch.reset_paper_books(reset_learners=reset_learners)
