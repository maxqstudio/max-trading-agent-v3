from __future__ import annotations

import asyncio
import logging
import hashlib
from uuid import uuid4
import math
import time
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from dataclasses import asdict, dataclass, field
from typing import Any

from backend.bridge.state_machine import IdempotentOrderStateMachine
from backend.core.safety import KillSwitchStore, entry_block_reason
from backend.core.config import EnvSettings, TradingConfig
from backend.core.models import (
    AccountState,
    Bar,
    BridgeSyncRequest,
    BridgeSyncResponse,
    DecisionEvent,
    DLPrediction,
    LivePosition,
    MarketRegime,
    MQLHardGuardTelemetry,
    OrderAction,
    OrderCommand,
    Side,
    SymbolSpec,
    TickSnapshot,
    TradeRecord,
    TradingMode,
    utc_now_ms,
)
from backend.evolution.champion_gate import ChampionChallengerGate
from backend.evolution.experience_hub import UnifiedExperienceHub
from backend.evolution.experience_integrity import entry_provenance, fingerprint
from backend.engine.exit_policy import NetTake, ProfitLock, evaluate, net_take, stage_stop
from backend.engine.exit_selector import ExitStyleSelector
from backend.engine.filters import HTF_BUCKETS, ICHI_BUCKETS, SESSIONS, FilterLearner, decide
from backend.engine.hitrun_stop import FixedHitRunPlan, plan_fixed_bracket
from backend.evolution.meta_labeler import CalibratedMetaLabeler, effective_ml_cutoff, SharedReturnModel, predict_style_action, read_shared_research, shared_config_hash, validate_style_dataset
from backend.evolution.optimizer import PurgedWalkForwardOptimizer
from backend.evolution.pretrain import build_training_audit
from backend.features.dataset import extract_meta_features
from backend.features.htf import alignment, htf_bias, session_of
from backend.features import ichimoku
from backend.features.daylevels import prev_day_range
from backend.features.structure import structure_context
from backend.features.regime import classify_regime
from backend.risk.manager import DEFAULT_SPECS, PortfolioRiskManager
from backend.risk.shields import MarketShields
from backend.storage.database import Database
from backend.strategies.registry import StrategySuite


@dataclass
class ShadowPosition:
    symbol: str
    strategy_id: str
    regime: MarketRegime
    side: Side
    entry_price: float
    sl: float
    tp: float
    risk_dist: float
    open_time: int
    ml_conf: float
    dl_conf: float
    spread_pts: float
    mae_r: float = 0.0
    mfe_r: float = 0.0
    version_id: str = "shadow"
    volume: float = 0.10
    veto: str = ""  # No Veto book: what the supervisor said about this setup (evaluation only)
    time_stop_bars: int = 0  # Hit & Run book: close if not in net profit after this many M1 bars
    htf_m15: int = 0  # entry context: +1 with the M15 direction, -1 against, 0 none
    htf_h1: int = 0
    session: str = ""
    ichi_m15: int = 0  # M15 Ichimoku checklist score signed with the trade (-5..+5)
    tp_stages: list[float] = field(default_factory=list)  # staged targets before tp (Normal and No Veto books)
    entry_features: list[float] = field(default_factory=list)
    learning_context: dict = field(default_factory=dict)


PAPER_VERSION = "PAPER"  # Normal book (kept for journal compatibility)
HITRUN_VERSION = "PAPER-FIXED-HITRUN"
RAW_VERSION = "PAPER-RAW"
RAW_HITRUN_VERSION = "PAPER-RAW-FIXED-HITRUN"
PAPER_BOOKS: dict[str, str] = {
    "normal": PAPER_VERSION,
    "hitrun": HITRUN_VERSION,
    "raw": RAW_VERSION,
    "raw_hitrun": RAW_HITRUN_VERSION,
}
PAPER_LABELS: dict[str, str] = {
    "normal": "Normal",
    "hitrun": "Hit & Run",
    "raw": "Raw (Normal)",
    "raw_hitrun": "Raw (Hit & Run)",
}
# Normal and Hit & Run open only what the supervisor + filters allowed.
# Raw books ("raw" and "raw_hitrun") open every risk-approved setup (2x2 matrix).
VETOED_BOOKS = ("normal", "hitrun")
RAW_BOOKS = ("raw", "raw_hitrun")
HITRUN_BOOK_NAMES = frozenset({"hitrun", "raw_hitrun"})
VETO_KEYS = ("APPROVE", "REDUCE", "REJECT", "NONE")
PAPER_START_EQUITY = 10000.0
BAR_BUFFER = 3000  # M1 bars kept per symbol: about 50 hours (H1 direction, M15 Ichimoku, yesterday's range)
SIGNAL_BARS = 600  # what the strategies, regime and models look at


@dataclass
class PaperBook:
    equity: float = PAPER_START_EQUITY
    positions: dict[str, ShadowPosition] = field(default_factory=dict)


def _pos_to_dict(p: ShadowPosition) -> dict[str, Any]:
    return {**asdict(p), "side": p.side.value, "regime": p.regime.value}


def _pos_from_dict(d: dict[str, Any]) -> ShadowPosition | None:
    try:
        known = {k: v for k, v in d.items() if k in ShadowPosition.__dataclass_fields__}
        return ShadowPosition(**{**known, "side": Side(d["side"]), "regime": MarketRegime(d["regime"])})
    except (KeyError, TypeError, ValueError):
        return None


class TradingOrchestrator:
    """Central real-time brain uniting MT5 Bridge, quantitative trading, Shadow Arena & Evolution Loop."""

    def __init__(
        self,
        config: TradingConfig,
        env: EnvSettings,
        db: Database,
        llm_router: Any | None = None,  # legacy constructor compatibility; never used
    ) -> None:
        self.config = config
        self.env = env
        self.db = db
        self.experiences = UnifiedExperienceHub(db, config.experiences)

        # Core state & specs
        self.specs: dict[str, SymbolSpec] = {
            s: DEFAULT_SPECS.get(s, DEFAULT_SPECS["XAUUSD"]).model_copy(deep=True)
            for s in config.instruments.symbols
        }
        self.account = AccountState()
        self.hard_guard = MQLHardGuardTelemetry()
        self.last_bridge_sync_ms: int = 0
        self.bridge_latency_ms: float = 0.0
        self.ticks_per_sec: float = 0.0
        self._tick_timestamps: deque[int] = deque(maxlen=60)
        self.scans_count: int = 0
        self.active_thought: str = "Initializing quantitative engine & awaiting live MT5 ticks..."

        # Market buffers & live per-symbol cockpit telemetry
        self.bars: dict[str, deque[Bar]] = {s: deque(maxlen=BAR_BUFFER) for s in config.instruments.symbols}
        self.ticks: dict[str, TickSnapshot] = {}
        self.regimes: dict[str, MarketRegime] = {s: MarketRegime.RANGING for s in config.instruments.symbols}
        self.readiness: dict[str, int] = {s: 35 for s in config.instruments.symbols}
        self.buy_pressure: dict[str, int] = {s: 50 for s in config.instruments.symbols}
        self.shield_status: dict[str, str] = {s: "CLEAR" for s in config.instruments.symbols}
        self.ichi_scores: dict[str, int] = {s: 0 for s in config.instruments.symbols}
        self.open_positions: list[LivePosition] = []
        self.recent_decisions: deque[DecisionEvent] = deque(maxlen=120)

        # Subsystems
        self.shields = MarketShields(config.shields)
        self.risk = PortfolioRiskManager(config.risk)
        # Persistent kill switch: survives restarts and crashes.
        self.kill_store = KillSwitchStore(config.app.kill_switch_path)
        self.kill_state = self.kill_store.load()
        if self.kill_state.engaged:
            self.risk.killed = True
            self.risk.paused = True
        self.order_sm = IdempotentOrderStateMachine(order_ttl_ms=config.instruments.order_ttl_ms)
        self.suite = StrategySuite.from_config(config)

        # Existing model components (further Lite pruning pending)
        self.ml_labeler = CalibratedMetaLabeler()
        self.shared_preview_model: SharedReturnModel | None = None
        self.shared_preview_context: dict = {}
        self.shared_previews: dict[str, dict] = {}
        self.shared_registry_error: str | None = None
        self.shadow_ml_labeler: CalibratedMetaLabeler | None = None
        self.optimizer = PurgedWalkForwardOptimizer()
        self.training_executor: ProcessPoolExecutor | None = None
        self._research_task: asyncio.Task | None = None
        self._research_job: dict[str, Any] | None = None
        self.training_phase: str | None = None
        self._recent_closed: deque[TradeRecord] = deque(maxlen=60)
        self.gate = ChampionChallengerGate(config, initial_equity=self.account.equity)

        # Parallel Live Shadow Arena (1 = with discretionary filters & filters, 1 = pure raw Challenger)
        self.shadow_positions: dict[str, ShadowPosition] = {}
        self.shadow_equity: float = 10000.0
        self.shadow_raw_positions: dict[str, ShadowPosition] = {}
        self.shadow_raw_equity: float = 10000.0
        # Paper trading (SHADOW_ONLY mode): the champion's approved trades, filled virtually.
        # Paper books run side by side on the same approved setups, in every mode:
        # "normal" = existing exits + profit lock, "hitrun" = take profit fast.
        self.exit_selector = ExitStyleSelector(min_samples=config.exits.adaptive_min_samples)
        self.filter_learner = FilterLearner(min_samples=config.filters.min_samples)
        self.server_offset_sec = 0  # broker server time minus UTC (bar timestamps are server time)
        self.veto_stats: dict[str, dict[str, float]] = {}
        self.learned_costs: dict[str, dict[str, float]] = {}  # per symbol, from closed MT5 trades
        self.paper_books: dict[str, PaperBook] = {
            k: PaperBook(equity=config.paper.start_equity) for k in PAPER_BOOKS
        }
        self._tracking_sig: tuple[int, ...] = ()
        self.shadow_suite: StrategySuite | None = None

        # Async callbacks / subscribers (Telegram + WebSocket)
        self.ws_clients: set[Any] = set()
        self.alert_callback: Any | None = None
        self.evolution_running: bool = False
        self._champion_lock = asyncio.Lock()
        self.last_research_audit: dict[str, Any] | None = None
        self.last_shared_evolution: dict[str, Any] | None = None
        self._warmup_triggered: bool = False
        self._bg_tasks: set[asyncio.Task] = set()
        self._last_eq_record_ms: int = 0

    async def initialize_from_storage(self) -> None:
        """Crash recovery & state restoration on startup."""
        for sym in self.config.instruments.symbols:
            saved_bars = await self.db.load_recent_bars(sym, "M1", limit=BAR_BUFFER)
            if saved_bars:
                self.bars[sym].extend(saved_bars)

        snaps = await self.db.list_snapshots()
        if snaps:
            self.gate.snapshots = snaps
            active_snap = self.gate.active_snapshot
            # Only restore evolved champion parameters if this snapshot actually came from an evolution promotion;
            # never let a legacy baseline snapshot clobber user Setup/local.yaml settings.
            if active_snap.config_snapshot and active_snap.note != "Initial Champion baseline":
                self.apply_champion_config(TradingConfig.model_validate(active_snap.config_snapshot))
            else:
                self.gate.active_config = self.config
        else:
            await self.db.save_snapshot(self.gate.active_snapshot)

        challs = await self.db.list_challengers(limit=10)
        if challs:
            self.gate.challenger_history = challs
            for c in challs:
                if c.status in ("SHADOWING", "PENDING_APPROVAL"):
                    self.gate.active_challenger = c
                    self.shadow_suite = StrategySuite.from_config(TradingConfig.model_validate(c.config_snapshot))
                    break

        arena = await self.db.get_kv("shadow_arena")
        if arena:
            self.shadow_equity = float(arena.get("equity", self.shadow_equity))
            for d in arena.get("positions", []):
                p = _pos_from_dict(d)
                if p:
                    self.shadow_positions[p.symbol] = p
            self.shadow_raw_equity = float(arena.get("raw_equity", self.shadow_raw_equity))
            for d in arena.get("raw_positions", []):
                p = _pos_from_dict(d)
                if p:
                    self.shadow_raw_positions[p.symbol] = p
        books = await self.db.get_kv("paper_books_v3_fixed")
        if books is None:
            # Keep old dynamic Hit & Run positions and equity archived in their original key.
            old = await self.db.get_kv("paper_books") or {}
            books = {name: value for name, value in old.items() if name not in HITRUN_BOOK_NAMES}
        if not books:
            legacy = await self.db.get_kv("paper_book")  # single book from the previous version
            books = {"normal": legacy} if legacy else {}
        for name, data in (books or {}).items():
            if name not in self.paper_books or not isinstance(data, dict):
                continue
            book = self.paper_books[name]
            book.equity = float(data.get("equity", book.equity))
            for d in data.get("positions", []):
                p = _pos_from_dict(d)
                if p:
                    book.positions[p.symbol] = p
        await self._rebuild_exit_selector()
        self.veto_stats = await self.db.get_kv("veto_stats") or {}
        self.filter_learner.load(await self.db.get_kv("filter_stats"))
        self.server_offset_sec = int(await self.db.get_kv("server_offset_sec") or 0)
        await self._learn_broker_costs()
        self.order_sm.import_tracking(await self.db.get_kv("mt5_tracking"))
        self._tracking_sig = tuple(sorted(self.order_sm.active_positions))

        saved_decs = await self.db.list_decisions(limit=120)
        for ev in reversed(saved_decs):
            self.recent_decisions.appendleft(ev)

        active_version = self.gate.active_snapshot.version_id
        self.ml_labeler = self._read_version_models(active_version)
        if (candidate := self.gate.active_challenger) is not None:
            self.shadow_ml_labeler = self._read_version_models(candidate.version_id)
            if candidate.status == "SHADOWING":
                trades = await self.db.list_trades(
                    is_shadow=True, version_id=candidate.version_id,
                    limit=self.config.evolution.shadow_min_trades,
                )
                self.gate._shadow_trades_for_challenger = list(reversed(trades[:candidate.shadow_trades]))
        self.last_research_audit = await self.db.get_kv("last_research_audit")
        self.last_shared_evolution = await self.db.get_kv("last_shared_evolution")
        await self._restore_shared_preview()

    def apply_active_config(self, cfg: TradingConfig) -> None:
        self.config = cfg
        self.experiences.config = cfg.experiences
        self.risk.config = cfg.risk
        self.shields.config = cfg.shields
        self.suite = StrategySuite.from_config(cfg)

    def apply_champion_config(self, champion_cfg: TradingConfig) -> TradingConfig:
        """Apply evolved strategy/AI/risk params while preserving user Setup settings (local.yaml)."""
        ops = self.config
        merged = champion_cfg.model_copy(
            update={
                "app": ops.app.model_copy(update={"version": champion_cfg.app.version}),
                "supervisor": ops.supervisor,
                "exits": ops.exits,
                "paper": ops.paper,
                "filters": ops.filters,
                "shields": ops.shields,
                "risk": champion_cfg.risk.model_copy(
                    update={"max_cost_to_risk_ratio": ops.risk.max_cost_to_risk_ratio}
                ),
            }
        )
        self.apply_active_config(merged)
        self.gate.active_config = merged
        return merged

    async def _log_decision(self, event: DecisionEvent) -> None:
        self.recent_decisions.appendleft(event)
        await self.db.save_decision(event)

    async def _notify(self, text: str) -> None:
        if self.alert_callback is not None:
            try:
                await self.alert_callback(text)
            except Exception:
                pass

    def ensure_symbol(self, sym: str) -> None:
        """Start tracking a symbol the EA reports that is not in the config watchlist.

        The EA maps broker names (XAUUSD.m, EURUSDm, ...) to plain names and can add the chart's
        own symbol, so the set of symbols comes from MT5 instead of a fixed list.
        """
        if not sym or sym in self.config.instruments.symbols:
            return
        self.config.instruments.symbols.append(sym)
        self.specs.setdefault(sym, DEFAULT_SPECS.get(sym, DEFAULT_SPECS["XAUUSD"]).model_copy(deep=True))
        self.bars.setdefault(sym, deque(maxlen=BAR_BUFFER))
        self.regimes.setdefault(sym, MarketRegime.RANGING)
        self.readiness.setdefault(sym, 35)
        self.buy_pressure.setdefault(sym, 50)
        self.shield_status.setdefault(sym, "CLEAR")

    async def handle_bridge_sync(self, req: BridgeSyncRequest) -> BridgeSyncResponse:
        """Primary real-time execution heartbeat called by MQL5 EA or Simulator."""
        t0 = time.perf_counter()
        now_ms = utc_now_ms()
        now_sec = int(now_ms // 1000)

        self.last_bridge_sync_ms = now_ms
        self._tick_timestamps.append(now_ms)
        if len(self._tick_timestamps) >= 2:
            span = max((self._tick_timestamps[-1] - self._tick_timestamps[0]) / 1000.0, 0.25)
            self.ticks_per_sec = round(len(self._tick_timestamps) / span, 1)

        # 0. Drop data for symbols the broker doesn't offer (an EA asking for "XAUUSD" on an
        #    "XAUUSD.m" broker gets zeros back); zeros would poison the models and sizing.
        req.symbol_specs = [sp for sp in req.symbol_specs if sp.point > 0]
        req.ticks = [t for t in req.ticks if t.bid > 0 and t.ask > 0]
        req.closed_bars = [b for b in req.closed_bars if b.close > 0 and b.high >= b.low > 0]
        req.history_bars = [b for b in req.history_bars if b.close > 0 and b.high >= b.low > 0]

        # 1. Update specs, account, hard guard
        for sym in (
            {sp.symbol for sp in req.symbol_specs}
            | {t.symbol for t in req.ticks}
            | {b.symbol for b in req.closed_bars}
            | {b.symbol for b in req.history_bars}
        ):
            self.ensure_symbol(sym)
        for sp in req.symbol_specs:
            self.specs[sp.symbol] = sp
        self.account = req.account
        if req.hard_guard is not None:
            self.hard_guard = req.hard_guard
        if req.server_utc_offset_sec is not None and req.server_utc_offset_sec != self.server_offset_sec:
            self.server_offset_sec = int(req.server_utc_offset_sec)
            await self.db.set_kv("server_offset_sec", self.server_offset_sec, now_ms)
        if req.calendar is not None:
            self.shields.set_live_news(
                [
                    {
                        "title": f"{ev.currency} {ev.title}",
                        "currencies": ["XAU", "USD"] if ev.currency == "USD" else [ev.currency],
                        "timestamp_utc": datetime.fromtimestamp(ev.time_utc, timezone.utc).isoformat(),
                        "impact": ev.impact,
                    }
                    for ev in req.calendar
                ],
                now_sec,
            )

        # 2. Process order ACKs & reconcile MT5 positions (Single Source of Truth)
        acks = self.order_sm.process_acks(req.acks)
        for ack in acks:
            await self._log_decision(
                DecisionEvent(
                    symbol="MT5",
                    category="EXEC" if ack.status.value == "FILLED" else "BLOCK",
                    tag=f"ACK {ack.status.value}",
                    message=f"Order {ack.client_order_id} -> {ack.status.value} (tk={ack.ticket}, px={ack.fill_price}, slip={ack.slippage_points}pt) {ack.message}",
                )
            )

        self.open_positions, closed_trades = self.order_sm.reconcile_positions(
            req.positions,
            self.specs,
            self.gate.active_snapshot.version_id,
            now_sec,
            req.broker_closes,
        )
        # 3. Online learning on every newly closed live trade and rollback guard
        if closed_trades:
            await self._learn_broker_costs(closed_trades)
        for tr in closed_trades:
            if tr.broker_verified:
                tr.learning_context = {**tr.learning_context, "broker_execution": {
                    "position_ticket": tr.ticket, "trade_id": tr.trade_id,
                    "verified_close": True, "commission": tr.commission,
                    "slippage_points": tr.slippage_points}}
                await self.experiences.record(
                    tr, source="LIVE", book="mt5_demo" if req.account.is_demo else "mt5_real",
                    features=tr.entry_features, journal=True,
                )
                self.order_sm.mark_close_persisted(tr.ticket)
            else:
                await self.db.save_trade(tr)
            self._recent_closed.append(tr)
            self.risk.record_trade_outcome(tr.pnl_money, now_sec)
            await self._log_decision(
                DecisionEvent(
                    symbol=tr.symbol,
                    category="EXEC",
                    tag=f"CLOSED {tr.exit_reason}",
                    strategy_id=tr.strategy_id,
                    side=tr.side.value,
                    message=f"#{tr.ticket} {tr.side.value} {tr.pnl_money:+.2f}$ ({tr.pnl_r:+.2f}R) | MAE {tr.mae_r:.2f}R / MFE +{tr.mfe_r:.2f}R",
                    metadata={"pnl": round(tr.pnl_money, 2), "pnl_r": round(tr.pnl_r, 3)},
                )
            )
            await self._notify(
                f"Trade Closed: {tr.symbol} {tr.side.value} ({tr.strategy_id})\n"
                f"PnL: {tr.pnl_money:+.2f}$ ({tr.pnl_r:+.2f}R) | Reason: {tr.exit_reason}"
            )

            rolled = await self._check_champion_rollback()
            if rolled is not None:
                await self._log_decision(
                    DecisionEvent(
                        symbol="SYSTEM",
                        category="EVOLUTION",
                        tag="AUTO ROLLBACK",
                        message=f"Post-promotion drawdown triggered automatic rollback to Champion {rolled.version_id} (config + ML weights)",
                    )
                )
                await self._notify(f"AUTO-ROLLBACK TRIGGERED! Restored Champion {rolled.version_id} (config + ML)")

        # 4. Ingest live ticks & update Shadow Arena positions
        for tk in req.ticks:
            prev = self.ticks.get(tk.symbol)
            self.ticks[tk.symbol] = tk
            self.shields.record_spread(tk.symbol, tk.spread_points)
            if prev is not None:
                cur_p = self.buy_pressure.get(tk.symbol, 50)
                delta = 3 if tk.bid > prev.bid else (-3 if tk.bid < prev.bid else 0)
                self.buy_pressure[tk.symbol] = max(18, min(84, cur_p + delta))
            await self._update_shadow_positions_on_tick(tk, now_sec)
            await self._update_paper_positions_on_tick(tk, now_sec)

        # Persist what we know about open MT5 positions whenever the set changes, so a position
        # that closes while the bot is off is still recorded on the next start.
        sig = tuple(sorted(self.order_sm.active_positions))
        if sig != self._tracking_sig:
            await self.db.set_kv("mt5_tracking", self.order_sm.export_tracking(), now_ms)
            self._tracking_sig = sig

        # 4b. Ingest startup historical backfill bars (buffer & DB only — never fire live trades on old bars!)
        if req.history_bars:
            await self.db.save_bars(req.history_bars)
            by_sym: dict[str, list[Bar]] = {}
            for hb in req.history_bars:
                by_sym.setdefault(hb.symbol, []).append(hb)
            for sym, new_hist in by_sym.items():
                buf = self.bars.setdefault(sym, deque(maxlen=BAR_BUFFER))
                merged = {b.timestamp: b for b in buf}
                for hb in new_hist:
                    merged[hb.timestamp] = hb
                ordered = [merged[k] for k in sorted(merged.keys())][-BAR_BUFFER:]
                buf.clear()
                buf.extend(ordered)
            self._last_backfill_ts = time.monotonic()

        # 5. Ingest newly closed bars & run strategy and model scan on closed bars
        if req.closed_bars:
            await self.db.save_bars(req.closed_bars)
            for bar in req.closed_bars:
                buf = self.bars.setdefault(bar.symbol, deque(maxlen=BAR_BUFFER))
                if not buf or bar.timestamp > buf[-1].timestamp:
                    buf.append(bar)
                    await self._evaluate_symbol_on_bar_close(bar, now_sec)

        # 5b. Auto-train ML once startup backfill finishes streaming (or enough live bars accumulate)
        self._maybe_trigger_auto_warmup()

        # 6. Deterministic exits are independent of retired RL configuration.
        if not self.risk.killed:
            await self._manage_open_positions_deterministic(now_ms)

        # 7. Periodically record equity curve
        if now_ms - self._last_eq_record_ms >= 5000:
            self._last_eq_record_ms = now_ms
            await self.db.record_equity_point(
                now_ms,
                self.account.equity,
                self.shadow_equity,
                self.account.daily_dd_pct,
            )

        commands = self.order_sm.pop_commands_for_dispatch(
            now_ms, block_entries_reason=self.entry_block_reason()
        )
        for blocked_cmd, why in self.order_sm.last_blocked:
            await self._log_decision(
                DecisionEvent(
                    symbol=blocked_cmd.symbol,
                    category="BLOCK",
                    tag="SAFETY RAIL",
                    strategy_id=blocked_cmd.strategy_id,
                    side=blocked_cmd.side.value if blocked_cmd.side else "",
                    message=f"Entry {blocked_cmd.client_order_id} withheld: {why}",
                )
            )
        self.bridge_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Broadcast live frame to WebSocket dashboards
        if self.ws_clients:
            asyncio.create_task(self.broadcast_state())

        live_ids = {position.ticket for position in req.positions}
        return BridgeSyncResponse(
            pending_close_ids=[
                meta.position_id for ticket, meta in self.order_sm.active_positions.items()
                if ticket not in live_ids and meta.position_id
            ],
            commands=commands,
            server_time_ms=now_ms,
            paused=self.risk.paused,
            killed=self.risk.killed,
        )

    async def _evaluate_symbol_on_bar_close(self, bar: Bar, now_sec: int) -> None:
        t0 = time.perf_counter()
        sym = bar.symbol
        self.scans_count += 1
        self._set_shared_preview(sym, "NO_SETUP_OR_MARKET_BLOCK")
        all_bars = list(self.bars.get(sym, ()))
        bar_list = all_bars[-SIGNAL_BARS:]
        if len(bar_list) < 40:
            return

        assess = classify_regime(bar_list)
        if assess is None:
            return
        self.regimes[sym] = assess.regime
        spec = self.specs.get(sym, DEFAULT_SPECS["XAUUSD"])

        # Shock bar detection
        self.shields.record_bar_for_shock(sym, bar, assess.indicators.atr14, now_sec)

        # Reserved legacy vector slots: constants, not a CNN prediction.
        dl_pred = DLPrediction(prob_up=0.0, prob_down=0.0, prob_flat=0.0, vol_expansion=0.0)

        # Market Shields evaluation
        tick = self.ticks.get(sym)
        spread_pts = tick.spread_points if tick else bar.spread_points
        verdict = self.shields.evaluate(sym, spread_pts)
        self.shield_status[sym] = verdict.reason_code
        if verdict.should_flatten and self.open_positions:
            await self.trigger_flatten_all("FRIDAY_CLOSE_FLATTEN")
            return
        if not verdict.allowed:
            self.readiness[sym] = 15
            self.active_thought = f"{sym} shielded ({verdict.reason_code}): {verdict.detail}"
            return

        # Market facts from the full buffer: M15/H1 direction, M15 Ichimoku, yesterday's range
        htf = (htf_bias(all_bars, 15), htf_bias(all_bars, 60))
        ichi_m15 = ichimoku.htf_score(all_bars, 15)  # M15 Ichimoku checklist, needs ~26 h of M1 bars
        self.ichi_scores[sym] = ichi_m15
        prev_day = prev_day_range(all_bars)
        mkt = {"prev_day": prev_day, "htf_m15": htf[0], "htf_h1": htf[1]}

        try:
            self._evaluate_shared_preview(sym, all_bars, spec, tick, now_sec, htf, ichi_m15, prev_day)
        except Exception:
            logging.getLogger(__name__).exception("Shared preview rejected invalid runtime input")
            self._set_shared_preview(sym, "PREVIEW_INPUT_FAILED")

        signals = self.suite.scan_all(sym, bar_list, assess.indicators, assess.regime, context=mkt)

        # Also evaluate Challenger in parallel Live Shadow Arena!
        await self._scan_shadow_challenger(
            sym, bar_list, assess.indicators, assess.regime, dl_pred, spread_pts, spec, now_sec, htf, ichi_m15, prev_day,
        )

        if not signals:
            # Compute live hunting readiness from indicator alignment so Cockpit always shows active hunt progress
            adx_score = min(45, int(assess.indicators.adx14 * 1.4))
            self.readiness[sym] = max(18, min(79, adx_score))
            self.active_thought = (
                f"{sym} [{assess.regime.value}] hunting M1 setups — ADX {assess.indicators.adx14:.1f} • "
                f"Readiness {self.readiness[sym]}%"
            )
            return

        # Deterministic confidence ranking; no stochastic exploration or learned strategy weights.
        best_sig = max(signals, key=lambda s: (s.confidence, s.strategy_id, s.side.value))
        b_weight = 0.25  # neutral legacy journal field, not a learned weight

        # Pillar 2 (ML): Calibrated Meta-Labeler predicts P(win)
        spread_price = spread_pts * spec.point
        feat_vec = extract_meta_features(
            best_sig, assess.indicators, spread_price, dl_pred, bar.timestamp, htf=htf, server_offset_sec=self.server_offset_sec,
            structure=structure_context(bar_list, ichi_m15, prev_day),
        )
        side_sign = 1.0 if best_sig.side == Side.BUY else -1.0
        entry_ctx = {
            "htf_m15": alignment(side_sign, htf[0]),
            "htf_h1": alignment(side_sign, htf[1]),
            "session": session_of(bar.timestamp, self.server_offset_sec),
            "ichi_m15": int(ichi_m15 * side_sign),
        }
        entry_features = feat_vec.tolist()
        learning_context = entry_provenance(
            self.config, self.gate.active_snapshot.version_id, bar.timestamp - self.server_offset_sec,
            spec, environment="simulator" if self.config.app.trading_mode == TradingMode.SIMULATOR else
            ("mt5_demo" if self.account.is_demo else "mt5_real"))
        learning_context["model_components"] = {"ml": self.gate.active_snapshot.version_id if self.ml_labeler.trained else "untrained"}
        ml_prob = self.ml_labeler.predict_win_probability(feat_vec)
        dl_align = dl_pred.prob_up if best_sig.side == Side.BUY else dl_pred.prob_down
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        sig_sl_dist = max(abs(best_sig.entry_price - best_sig.sl_price), spec.point)
        sig_rr = abs(best_sig.tp_price - best_sig.entry_price) / sig_sl_dist
        ml_cutoff = effective_ml_cutoff(self.config.ai.ml_min_probability, sig_rr)
        self.readiness[sym] = min(98, int(ml_prob * 100))

        if ml_prob < ml_cutoff:
            self.active_thought = f"{sym} {best_sig.strategy_id} {best_sig.side.value} filtered by ML Meta-Labeler (P={ml_prob:.2f} < {ml_cutoff:.2f}, RR {sig_rr:.1f})"
            await self._log_decision(
                DecisionEvent(
                    symbol=sym,
                    category="BLOCK",
                    tag="ML FILTER",
                    strategy_id=best_sig.strategy_id,
                    side=best_sig.side.value,
                    message=f"Rejected: Calibrated P(win) {ml_prob:.2f} < {ml_cutoff:.2f} (RR {sig_rr:.1f})",
                    latency_ms=lat_ms,
                )
            )
            return

        # Portfolio Risk Guard & Broker-Spec Position Sizing (uses real learned broker commission!)
        risk_dec = self.risk.evaluate_entry(
            signal=best_sig,
            account=self.account,
            open_positions=self.open_positions,
            spec=spec,
            spread_points=spread_pts,
            ml_probability=ml_prob,
            bandit_weight=b_weight,
            now_ts=now_sec,
            commission_per_lot=self.paper_costs(sym)["commission_per_lot"],
        )
        if not risk_dec.approved:
            self.active_thought = f"{sym} {best_sig.strategy_id} blocked by Risk Guard ({risk_dec.reason_code})"
            await self._log_decision(
                DecisionEvent(
                    symbol=sym,
                    category="BLOCK",
                    tag=risk_dec.reason_code,
                    strategy_id=best_sig.strategy_id,
                    side=best_sig.side.value,
                    message=risk_dec.detail,
                    latency_ms=lat_ms,
                )
            )
            return

        if self.config.paper.enabled:
            # Raw comparison retains all risk-approved setups before discretionary filters.
            await self._open_paper_position(
                sym, best_sig, risk_dec, assess, spec, ml_prob, dl_align, spread_pts,
                books=RAW_BOOKS, veto="NONE", context=entry_ctx, entry_features=entry_features,
                learning_context=learning_context,
            )
        block = self._entry_filter(entry_ctx, strategy_id=best_sig.strategy_id, regime=assess.regime.value)
        if block.code:
            self.active_thought = f"{sym} {best_sig.strategy_id} {best_sig.side.value} filtered: {block.detail}"
            await self._log_decision(
                DecisionEvent(symbol=sym, category="BLOCK", tag=block.code.replace("_", " "),
                              strategy_id=best_sig.strategy_id, side=best_sig.side.value,
                              message=block.detail, latency_ms=lat_ms)
            )
            return
        await self._finalize_entry(sym, best_sig, risk_dec, assess, spec, ml_prob, dl_align,
                                   b_weight, spread_pts, lat_ms, entry_features=entry_features,
                                   learning_context=learning_context, comparison_only=True)

    def _set_shared_preview(self, sym: str, reason: str, **fields) -> None:
        self.shared_previews[sym] = {"action": "no_trade", "reason": reason, "scores": {},
                                    "timestamp_ms": utc_now_ms(), "execution_allowed": False, **fields}

    def shared_preview_view(self, sym: str) -> dict:
        context = self.shared_preview_context
        if self.shared_registry_error:
            return {"action": "no_trade", "reason": self.shared_registry_error, "scores": {}, "execution_allowed": False}
        if self.shared_preview_model is None or not self.shared_preview_model.trained:
            return {"action": "no_trade", "reason": "SHARED_MODEL_UNAVAILABLE", "scores": {},
                    "execution_allowed": False}
        if context.get("config_hash") != shared_config_hash(self.config.model_dump(mode="json")):
            return {"action": "no_trade", "reason": "CONFIG_CHANGED", "scores": {}, "execution_allowed": False}
        if self.risk.killed or self.risk.paused:
            return {"action": "no_trade", "reason": "RISK_LOCKED", "scores": {}, "execution_allowed": False}
        result = self.shared_previews.get(sym)
        if result is None or utc_now_ms() - result["timestamp_ms"] > 120_000:
            return {"action": "no_trade", "reason": "NO_FRESH_DECISION", "scores": {}, "execution_allowed": False}
        return result

    def _evaluate_shared_preview(self, sym, bars, spec, tick, now_sec, htf, ichi, prev_day) -> None:
        """Read-only research decision using the same plans/features as paired replay.
        Never queues commands, and never creates or modifies a broker position.
        """
        model, ctx = self.shared_preview_model, self.shared_preview_context
        def reject(reason):
            self._set_shared_preview(sym, reason)
        if model is None or not model.trained:
            return reject("SHARED_MODEL_UNAVAILABLE")
        if ctx.get("config_hash") != shared_config_hash(self.config.model_dump(mode="json")):
            return reject("CONFIG_CHANGED")
        if ctx.get("specs", {}).get(sym) != spec.model_dump(mode="json"):
            return reject("BROKER_SPEC_CHANGED")
        if self.server_offset_sec != ctx.get("server_offset_sec"):
            return reject("SERVER_OFFSET_CHANGED")
        if self.risk.killed or self.risk.paused:
            return reject("RISK_LOCKED")
        if not bars or tick is None or tick.symbol != sym:
            return reject("NO_MARKET_DATA")
        decision = bars[-1].timestamp + 60 - self.server_offset_sec
        age_ms = utc_now_ms() - tick.timestamp_ms
        if not -2000 <= age_ms <= 6000 or not 0 <= now_sec - decision <= 120:
            return reject("STALE_MARKET_DATA")
        if decision < ctx["not_before"]:
            return reject("RESEARCH_WINDOW_OVERLAP")
        if not all(math.isfinite(v) for v in (tick.bid, tick.ask, tick.spread_points)) or not 0 < tick.bid <= tick.ask:
            return reject("INVALID_QUOTE")
        if len(bars) < 49 or any(a.timestamp >= b.timestamp for a, b in zip(bars, bars[1:])):
            return reject("INVALID_BAR_CONTEXT")
        costs = self.paper_costs(sym)
        comm = spec.commission_per_lot if self.config.paper.commission_per_lot is None else self.config.paper.commission_per_lot
        slip = ctx["slippage_points"] if self.config.paper.slippage_points is None else self.config.paper.slippage_points
        if not math.isclose(costs["commission_per_lot"], comm, abs_tol=1e-9):
            return reject("BROKER_COST_CHANGED")
        if costs["slippage_source"] != "default" and not math.isclose(costs["slippage_points"], slip, abs_tol=1e-9):
            return reject("BROKER_COST_CHANGED")
        bt = self.optimizer.backtester
        if bt.initial_equity != ctx["reference_equity"]:
            return reject("REFERENCE_EQUITY_CHANGED")
        i = len(bars) - 1
        setup = bt._scan_setup(sym, bars, i, self.config, spec, self.suite,
                               {i: htf[0]}, {i: htf[1]}, {i: ichi}, {i: prev_day})
        if setup is None:
            return reject("NO_ELIGIBLE_SETUP")
        sig, assess, spread, _, _, base = setup
        if abs((tick.ask - tick.bid) - spread) > spec.point:
            return reject("SPREAD_CHANGED")
        verdict = self.risk.evaluate_entry(signal=sig, account=self.account, open_positions=self.open_positions,
            spec=spec, spread_points=tick.spread_points, ml_probability=.5, bandit_weight=.25,
            now_ts=now_sec, commission_per_lot=comm)
        if not verdict.approved:
            return reject(verdict.reason_code)
        sign = 1.0 if sig.side == Side.BUY else -1.0
        filt = self._entry_filter({"htf_m15": alignment(sign, htf[0]), "htf_h1": alignment(sign, htf[1]),
                                   "session": session_of(bars[-1].timestamp, self.server_offset_sec),
                                   "ichi_m15": int(ichi * sign)},
                                  strategy_id=sig.strategy_id, regime=assess.regime.value)
        if filt.code:
            return reject(filt.code)
        candidates = bt.style_candidates(sig, assess.indicators.atr14, base, tick.bid, tick.ask,
                                         spread, spec, self.config, comm, slip)
        if not candidates:
            return reject("PAIR_INFEASIBLE")
        if any(c["planned_loss"] > self.account.equity * self.config.risk.max_risk_pct / 100 for c in candidates):
            return reject("ACTUAL_ACCOUNT_RISK_CAP")
        result = predict_style_action(model, candidates)
        self._set_shared_preview(sym, result["reason"], action=result["action"], scores=result["scores"],
                                 model_dataset_id=model.dataset_id, strategy_id=sig.strategy_id,
                                 side=sig.side.value, decision_time_utc=decision, reference_equity=bt.initial_equity)

    async def _finalize_entry(
        self, sym: str, best_sig: Any, risk_dec: Any, assess: Any, spec: SymbolSpec,
        ml_prob: float, dl_align: float, b_weight: float, spread_pts: float, lat_ms: float, note: str = "",
        *, entry_features: list[float] | None = None, learning_context: dict | None = None,
        comparison_only: bool = False,
    ) -> None:
        tick = self.ticks.get(sym)
        if self.config.paper.enabled:
            await self._open_paper_position(sym, best_sig, risk_dec, assess, spec, ml_prob, dl_align, spread_pts, books=VETOED_BOOKS, entry_features=entry_features, learning_context=learning_context)
        # The automatic scanner is comparison-only until the joint policy passes portfolio validation.
        if comparison_only:
            return
        # In SHADOW_ONLY mode, log & skip real MT5 dispatch
        if self.config.app.trading_mode == TradingMode.SHADOW_ONLY:
            await self._log_decision(
                DecisionEvent(
                    symbol=sym,
                    category="AI",
                    tag="SHADOW ONLY",
                    strategy_id=best_sig.strategy_id,
                    side=best_sig.side.value,
                    message=f"Paper trade {best_sig.side.value} {risk_dec.volume} lot (ML {ml_prob:.0%}) — no MT5 order in SHADOW_ONLY{note}",
                    latency_ms=lat_ms,
                )
            )
            return

        # Exit style is fixed at entry: a Hit & Run position gets its own SL and lot from the start.
        volume, sl, tp = risk_dec.volume, risk_dec.adjusted_sl, risk_dec.adjusted_tp
        style = self._mt5_exit_style(sym, assess.regime)
        if style == "hitrun":
            plan = self._hitrun_plan(sym, best_sig.side, tick, spec, risk_dec, self.account.equity)
            if plan is None:
                await self._log_decision(DecisionEvent(symbol=sym, category="BLOCK", tag="FIXED BRACKET INVALID",
                    strategy_id=best_sig.strategy_id, message="Fixed Hit & Run is not broker/risk feasible; no order"))
                return
            volume, sl, tp = plan.volume, plan.sl, plan.tp
        learning_context = {**(learning_context or {}), "entry_execution": {
            "exit_style": style, "volume": volume, "sl": sl, "tp": tp, "time_stop_bars": 0,
            "ea_version": self.hard_guard.ea_version}}
        if style == "hitrun":
            learning_context["feature_schema"] = "fixed-hitrun-pending-shared-ml"
        # Dispatch idempotent OrderCommand to MT5 EA
        now_ms = utc_now_ms()
        cmd = OrderCommand(
            action=OrderAction.OPEN,
            symbol=sym,
            broker_symbol=spec.broker_symbol,
            side=best_sig.side,
            volume=volume,
            sl=sl,
            tp=tp,
            magic=self.config.instruments.magic_number,
            strategy_id=best_sig.strategy_id,
            expected_price=tick.ask if (tick and best_sig.side == Side.BUY) else (tick.bid if tick else best_sig.entry_price),
            created_at_ms=now_ms,
            expires_at_ms=now_ms + self.config.instruments.order_ttl_ms,
        )
        queued = self.order_sm.enqueue(
            cmd,
            strategy_id=best_sig.strategy_id,
            regime=assess.regime,
            ml_confidence=ml_prob,
            dl_confidence=dl_align,
            bandit_weight=b_weight,
            spread_at_entry=spread_pts,
            exit_style=style,
            entry_features=entry_features, learning_context=learning_context,
            time_stop_bars=0,
            tp_stages=self._stages_inside(best_sig, best_sig.entry_price, tp) if style != "hitrun" else [],
        )
        if queued:
            self.active_thought = (
                f"FIRING {sym} {best_sig.side.value} {volume} lot via {best_sig.strategy_id} "
                f"(ML {ml_prob:.0%})"
            )
            await self._log_decision(
                DecisionEvent(
                    symbol=sym,
                    category="EXEC",
                    tag="ORDER SENT",
                    strategy_id=best_sig.strategy_id,
                    side=best_sig.side.value,
                    message=f"{best_sig.side.value} {volume} lot | ML {ml_prob:.0%} • {best_sig.reason}{note}",
                    latency_ms=lat_ms,
                )
            )

    async def _save_arena(self) -> None:
        await self.db.set_kv(
            "shadow_arena",
            {
                "equity": self.shadow_equity,
                "positions": [_pos_to_dict(p) for p in self.shadow_positions.values()],
                "raw_equity": self.shadow_raw_equity,
                "raw_positions": [_pos_to_dict(p) for p in self.shadow_raw_positions.values()],
            },
            utc_now_ms(),
        )

    async def _save_paper(self) -> None:
        await self.db.set_kv(
            "paper_books_v3_fixed",
            {
                name: {"equity": b.equity, "positions": [_pos_to_dict(p) for p in b.positions.values()]}
                for name, b in self.paper_books.items()
            },
            utc_now_ms(),
        )

    async def _open_paper_position(
        self, sym: str, sig: Any, risk_dec: Any, assess: Any, spec: SymbolSpec,
        ml_prob: float, dl_align: float, spread_pts: float,
        books: tuple[str, ...] = VETOED_BOOKS, veto: str = "", context: dict[str, Any] | None = None,
        *, entry_features: list[float] | None = None, learning_context: dict | None = None,
    ) -> None:
        """Fill a trade virtually at bid/ask in the given paper books (one position per symbol)."""
        ctx = context or {}
        tick = self.ticks.get(sym)
        if tick is None or risk_dec.volume <= 0:
            return
        slip = self.paper_costs(sym)["slippage_points"] * spec.point
        entry = (tick.ask + slip) if sig.side == Side.BUY else (tick.bid - slip)
        sl, tp = risk_dec.adjusted_sl, risk_dec.adjusted_tp
        spread_px = max(tick.ask - tick.bid, 0.0)
        opened = False
        for name in books:
            book = self.paper_books[name]
            if sym in book.positions:
                continue
            p_entry, p_sl, p_tp, p_vol, p_risk = entry, sl, tp, risk_dec.volume, max(abs(entry - sl), spec.point)
            policy = dict(learning_context or {})
            if name in HITRUN_BOOK_NAMES:
                plan = self._hitrun_plan(sym, sig.side, tick, spec, risk_dec, book.equity, paper=True)
                if plan is None:
                    continue
                p_entry, p_sl, p_tp, p_vol, p_risk = plan.entry, plan.sl, plan.tp, plan.volume, plan.risk_dist
                policy["feature_schema"] = "fixed-hitrun-pending-shared-ml"
                policy["entry_execution"] = {"exit_style": "hitrun", "volume": p_vol, "sl": p_sl, "tp": p_tp}
            book.positions[sym] = ShadowPosition(
                symbol=sym,
                strategy_id=sig.strategy_id,
                regime=assess.regime,
                side=sig.side,
                entry_price=round(p_entry, spec.digits),
                sl=p_sl,
                tp=p_tp,
                risk_dist=p_risk,
                open_time=int(utc_now_ms() // 1000),
                ml_conf=ml_prob,
                dl_conf=dl_align,
                spread_pts=spread_pts,
                version_id=PAPER_BOOKS[name],
                entry_features=list(entry_features or []),
                learning_context={**policy, "environment": "simulator" if self.config.app.trading_mode == TradingMode.SIMULATOR else "paper", "policy_book": name},
                volume=p_vol,
                veto=veto if name == "raw" else "",
                time_stop_bars=0,
                htf_m15=int(ctx.get("htf_m15", 0)),
                htf_h1=int(ctx.get("htf_h1", 0)),
                session=str(ctx.get("session", "")),
                ichi_m15=int(ctx.get("ichi_m15", 0)),
                tp_stages=self._stages_inside(sig, entry, tp) if name not in HITRUN_BOOK_NAMES else [],
            )
            opened = True
        if opened:
            await self._save_paper()

    @staticmethod
    def _stages_inside(sig: Any, entry: float, tp: float) -> list[float]:
        """The signal's staged targets that lie between the entry and the final TP."""
        stages = list(getattr(sig, "tp_stages", None) or [])
        lo, hi = min(entry, tp), max(entry, tp)
        return [float(x) for x in stages if lo < x < hi]

    def _paper_money(self, p: ShadowPosition, exit_px: float) -> float:
        spec = self.specs.get(p.symbol)
        move = (exit_px - p.entry_price) if p.side == Side.BUY else (p.entry_price - exit_px)
        if spec is None or spec.tick_size <= 0:
            return 0.0
        return round(move / spec.tick_size * spec.tick_value * p.volume, 2)

    async def _rebuild_exit_selector(self) -> None:
        """Re-learn the exit-style comparison from every closed paper trade in the journal."""
        self.exit_selector = ExitStyleSelector(min_samples=self.config.exits.adaptive_min_samples)
        for name, version in PAPER_BOOKS.items():
            trades = await self.db.list_trades(limit=20000, version_id=version)
            for t in sorted(trades, key=lambda t: t.close_time):
                self.exit_selector.record(name, t.symbol, t.regime.value, t.pnl_r)

    def _mt5_exit_style(self, symbol: str, regime: MarketRegime) -> str:
        # Until shared style-conditioned ML is validated, do not use the retired selector for MT5.
        return "normal"

    async def _learn_broker_costs(self, new_trades: list[TradeRecord] | None = None) -> None:
        """Commission per lot and slippage per symbol, from the last closed MT5 trades.

        MT5 reports the entry deal's commission; the exit side usually costs the same, so the
        round trip is taken as twice the entry commission."""
        trades = await self.db.list_trades(limit=2000, is_shadow=False, exclude_version_prefix="PAPER")
        if new_trades:
            seen = {t.trade_id for t in trades}
            trades += [t for t in new_trades if t.trade_id not in seen]
        by_sym: dict[str, list[TradeRecord]] = {}
        for t in sorted(trades, key=lambda t: t.close_time):
            if t.volume > 0:
                by_sym.setdefault(t.symbol, []).append(t)
        out: dict[str, dict[str, float]] = {}
        for sym, ts in by_sym.items():
            last = ts[-30:]
            comm = sorted(abs(t.commission) * 2 / t.volume for t in last)
            slip = sorted(abs(t.slippage_points) for t in last)
            out[sym] = {
                "commission_per_lot": round(comm[len(comm) // 2], 2),
                "slippage_points": round(slip[len(slip) // 2], 1),
                "trades": float(len(last)),
            }
        self.learned_costs = out

    def paper_costs(self, symbol: str) -> dict[str, Any]:
        """Costs used for paper trades on ``symbol``, and where each number comes from."""
        p = self.config.paper
        learned = self.learned_costs.get(symbol)
        spec = self.specs.get(symbol)
        if p.commission_per_lot is not None:
            comm, comm_src = p.commission_per_lot, "manual"
        elif learned:
            comm, comm_src = learned["commission_per_lot"], "mt5"
        else:
            comm, comm_src = (spec.commission_per_lot if spec else 0.0), "default"
        if p.slippage_points is not None:
            slip, slip_src = p.slippage_points, "manual"
        elif learned:
            slip, slip_src = learned["slippage_points"], "mt5"
        else:
            slip, slip_src = 0.0, "default"
        return {
            "symbol": symbol,
            "commission_per_lot": float(comm),
            "commission_source": comm_src,
            "slippage_points": float(slip),
            "slippage_source": slip_src,
            "mt5_trades": int(learned["trades"]) if learned else 0,
        }

    def _paper_exit_px(self, p: ShadowPosition, px: float) -> float:
        spec = self.specs.get(p.symbol)
        slip = self.paper_costs(p.symbol)["slippage_points"] * (spec.point if spec else 0.0)
        return px - slip if p.side == Side.BUY else px + slip

    def _hitrun_plan(self, sym: str, side: Side, tick: TickSnapshot | None, spec: SymbolSpec,
                     risk_dec: Any, equity: float, *, paper: bool = False) -> FixedHitRunPlan | None:
        if tick is None or risk_dec.volume < spec.volume_min or equity <= 0:
            return None
        h = self.config.paper.hit_run
        costs = self.paper_costs(sym)
        normal_risk = abs((tick.ask if side == Side.BUY else tick.bid) - risk_dec.adjusted_sl)
        if spec.tick_size <= 0:
            return None
        budget = min(equity * self.config.risk.max_risk_pct / 100,
                     risk_dec.volume * (normal_risk / spec.tick_size * spec.tick_value + costs["commission_per_lot"]))
        return plan_fixed_bracket(side=side, bid=tick.bid, ask=tick.ask, spec=spec,
            sl_money=h.fixed_sl_money, tp_money=h.fixed_tp_money, commission_per_lot=costs["commission_per_lot"],
            slippage_points=costs["slippage_points"], authorized_risk_money=budget,
            max_cost_to_risk_ratio=self.config.risk.max_cost_to_risk_ratio, paper=paper)

    def _net_take(self, symbol: str) -> NetTake:
        h = self.config.paper.hit_run
        return NetTake(
            min_net_profit=h.min_net_profit,
            commission_per_lot=self.paper_costs(symbol)["commission_per_lot"],
            min_cost_multiple=h.min_cost_multiple,
        )

    def _commission_price(
        self,
        symbol: str,
        spec: SymbolSpec | None,
        live_comm: float | None = None,
        live_vol: float = 0.0,
    ) -> float:
        """Convert round-trip broker commission into exact price distance so Breakeven truly breaks even."""
        if spec is None or spec.tick_size <= 0 or spec.tick_value <= 0:
            return 0.0
        money_per_px = spec.tick_value / spec.tick_size
        if live_comm is not None and live_comm != 0 and live_vol > 0:
            comm_per_lot = abs(live_comm) * 2.0 / live_vol
        else:
            comm_per_lot = self.paper_costs(symbol)["commission_per_lot"]
        return max(0.0, comm_per_lot / money_per_px)

    def _exit_policy(self) -> ProfitLock:
        e = self.config.exits
        return ProfitLock(be_at_r=e.be_at_r, be_offset_r=e.be_offset_r, trail_start_r=e.trail_start_r, trail_dist_r=e.trail_dist_r)

    async def _update_paper_positions_on_tick(self, tk: TickSnapshot, now_sec: int) -> None:
        changed = False
        for name, book in self.paper_books.items():
            p = book.positions.get(tk.symbol)
            if p is None:
                continue
            px = tk.bid if p.side == Side.BUY else tk.ask
            cur_r = ((px - p.entry_price) if p.side == Side.BUY else (p.entry_price - px)) / max(p.risk_dist, 1e-12)
            p.mae_r = min(p.mae_r, cur_r)
            p.mfe_r = max(p.mfe_r, cur_r)
            spec = self.specs.get(p.symbol)
            spread_px = (tk.ask - tk.bid) if tk.ask > tk.bid else (tk.spread_points * (spec.point if spec else 0.0))
            comm_px = self._commission_price(p.symbol, spec)
            spread_money = (spread_px / spec.tick_size * spec.tick_value * p.volume) if (spec and spec.tick_size > 0) else 0.0
            close_reason = ""
            if name in HITRUN_BOOK_NAMES:
                action, new_sl = "HOLD", p.sl
            else:
                action, new_sl = evaluate(
                    self._exit_policy(), side=p.side, entry=p.entry_price, risk=p.risk_dist,
                    price=px, peak_r=p.mfe_r, sl=p.sl, spread_px=spread_px, commission_px=comm_px,
                )
            if name not in HITRUN_BOOK_NAMES and p.tp_stages:
                peak_px = p.entry_price + p.mfe_r * p.risk_dist if p.side == Side.BUY else p.entry_price - p.mfe_r * p.risk_dist
                staged = stage_stop(side=p.side, entry=p.entry_price, stages=p.tp_stages, peak_price=peak_px,
                                    sl=new_sl if action == "MOVE_SL" else p.sl, cost_px=spread_px + comm_px)
                if staged is not None and action != "CLOSE":
                    action, new_sl = "MOVE_SL", staged
            if action == "MOVE_SL":
                p.sl = round(new_sl, spec.digits if spec else 5)
                changed = True
            hit_sl = p.sl > 0 and ((p.side == Side.BUY and px <= p.sl) or (p.side == Side.SELL and px >= p.sl))
            hit_tp = p.tp > 0 and ((p.side == Side.BUY and px >= p.tp) or (p.side == Side.SELL and px <= p.tp))
            timed_out = name not in HITRUN_BOOK_NAMES and now_sec - p.open_time >= self.config.paper.max_hold_min * 60
            if not (action == "CLOSE" or hit_sl or hit_tp or timed_out):
                continue
            # All paper books pay the same round-trip commission so every comparison is fair (including Net R).
            exit_px = self._paper_exit_px(p, px)
            if name in HITRUN_BOOK_NAMES and hit_tp and not hit_sl:
                exit_px = min(exit_px, p.tp) if p.side == Side.BUY else max(exit_px, p.tp)
            pnl = round(self._paper_money(p, exit_px) - self._net_take(p.symbol).commission_per_lot * p.volume, 2)
            exit_r = ((exit_px - p.entry_price) if p.side == Side.BUY else (p.entry_price - exit_px)) / max(p.risk_dist, 1e-12)
            net_r = round(exit_r - (comm_px / max(p.risk_dist, 1e-12)), 4)
            in_profit_stop = hit_sl and cur_r > 0
            reason = close_reason or (
                "TP" if hit_tp else "TAKE" if action == "CLOSE" else "LOCK" if in_profit_stop
                else "SL" if hit_sl else "TIME_EXPIRY"
            )
            trade = TradeRecord(
                is_shadow=False,
                version_id=PAPER_BOOKS[name],
                trade_id=f"{PAPER_BOOKS[name]}-{p.symbol}-{p.open_time}",
                symbol=p.symbol,
                strategy_id=p.strategy_id,
                regime=p.regime,
                side=p.side,
                volume=p.volume,
                entry_price=p.entry_price,
                exit_price=round(exit_px, spec.digits if spec else 5),
                sl_price=p.sl,
                tp_price=p.tp,
                open_time=p.open_time,
                close_time=now_sec,
                pnl_money=pnl,
                commission=-round(self._net_take(p.symbol).commission_per_lot * p.volume, 2),
                slippage_points=self.paper_costs(p.symbol)["slippage_points"],
                pnl_r=net_r,
                mae_r=round(p.mae_r, 4),
                mfe_r=round(p.mfe_r, 4),
                spread_at_entry=p.spread_pts,
                ml_confidence=p.ml_conf,
                dl_confidence=p.dl_conf,
                exit_reason=reason,
            )
            trade.learning_context = p.learning_context
            await self.experiences.record(trade, source="PAPER", book=name, features=p.entry_features, journal=True)
            changed = True
            book.positions.pop(tk.symbol, None)
            book.equity = round(book.equity + pnl, 2)
            self.exit_selector.record(name, p.symbol, p.regime.value, net_r)
            if name == "raw":
                await self._learn_from_unvetoed(p, net_r, pnl, now_sec)
            await self._log_decision(
                DecisionEvent(
                    symbol=p.symbol,
                    category="EXEC",
                    tag=f"{PAPER_LABELS[name].upper()} {reason}",
                    strategy_id=p.strategy_id,
                    side=p.side.value,
                    message=f"Paper {PAPER_LABELS[name]} {p.side.value} {p.volume} lot closed @ {px} ({net_r:+.2f}R, ${pnl:+.2f}). Equity ${book.equity:,.2f}",
                    metadata={"pnl": pnl, "pnl_r": round(net_r, 3)},
                )
            )
        if changed:
            await self._save_paper()

    async def _learn_from_unvetoed(self, p: ShadowPosition, r: float, pnl: float, now_sec: int) -> None:
        """Online learning from a closed "No Veto" trade. The labels are market results only;
        the historical veto metadata is never a training target (it is only counted for the scoreboard)."""
        if p.session:
            self.filter_learner.record(p.htf_m15, p.htf_h1, p.session, r, ichi=p.ichi_m15)
            await self.db.set_kv("filter_stats", self.filter_learner.to_dict(), utc_now_ms())
        key = p.veto if p.veto in VETO_KEYS else "NONE"
        st = self.veto_stats.setdefault(key, {"n": 0, "wins": 0, "sum_r": 0.0, "sum_money": 0.0})
        st["n"] += 1
        st["wins"] += int(pnl > 0)
        st["sum_r"] = round(st["sum_r"] + r, 4)
        st["sum_money"] = round(st["sum_money"] + pnl, 2)
        now_ms = utc_now_ms()
        await self.db.set_kv("veto_stats", self.veto_stats, now_ms)

    def _entry_filter(self, ctx: dict[str, Any], *, strategy_id: str = "", regime: str = ""):
        f = self.config.filters
        self.filter_learner.min_samples = f.min_samples
        session_mode = "on" if self.config.shields.preferred_sessions_only and f.session_mode == "off" else f.session_mode
        return decide(
            self.filter_learner, htf_mode=f.htf_mode, htf_timeframe=f.htf_timeframe, session_mode=session_mode,
            blocked_sessions=f.blocked_sessions, m15=ctx["htf_m15"], h1=ctx["htf_h1"], session=ctx["session"],
            ichimoku_mode=f.ichimoku_mode, ichi=int(ctx.get("ichi_m15", 0)), ichi_threshold=f.ichimoku_threshold,
            strategy_id=strategy_id, regime=regime,
            trend_strategies_require_htf=f.trend_strategies_require_htf,
            block_breakout_in_ranging=f.block_breakout_in_ranging,
        )

    def _maybe_trigger_auto_warmup(self) -> None:
        """Auto-run the first ML training cycle once historical backfill settles or enough bars exist."""
        if (
            self._warmup_triggered
            or self.evolution_running
            or not self.config.evolution.auto_warmup_on_backfill
            or self.shared_preview_model is not None
            or self.gate.active_challenger is not None
        ):
            return
        last_bf = getattr(self, "_last_backfill_ts", 0.0)
        if last_bf > 0.0:
            # Wait 2.5s after the last history_bars chunk so multi-symbol chunked backfill completes first.
            if (time.monotonic() - last_bf) < 2.5:
                return
            min_req = max(120, self.config.evolution.min_bars_for_wfo)
        else:
            # Without explicit MT5 history backfill, require a deeper live bar cushion (600+ M1 bars).
            min_req = max(600, self.config.evolution.min_bars_for_wfo)
        ready = sum(1 for buf in self.bars.values() if len(buf) >= min_req)
        if ready == 0:
            return
        self._warmup_triggered = True
        try:
            task = asyncio.create_task(self._run_auto_warmup())
            self._bg_tasks.add(task)
            task.add_done_callback(self._bg_tasks.discard)
        except RuntimeError:
            self._warmup_triggered = False

    async def _run_auto_warmup(self) -> None:
        try:
            await self.run_evolution_cycle()
        except Exception:
            self._warmup_triggered = False

    async def reset_paper_books(self, reset_learners: bool = True) -> dict[str, Any]:
        """Archive/wipe pre-fix virtual paper & shadow history for a clean forward test marathon."""
        deleted = await self.db.clear_paper_trades()
        start = self.config.paper.start_equity
        self.paper_books = {k: PaperBook(equity=start) for k in PAPER_BOOKS}
        self.shadow_positions.clear()
        self.shadow_equity = start
        self.shadow_raw_positions.clear()
        self.shadow_raw_equity = start
        self.veto_stats = {}
        self.exit_selector = ExitStyleSelector(min_samples=self.config.exits.adaptive_min_samples)
        self.filter_learner = FilterLearner(min_samples=self.config.filters.min_samples)
        now_ms = utc_now_ms()
        await self._save_paper()
        await self._save_arena()
        await self.db.set_kv("veto_stats", self.veto_stats, now_ms)
        await self.db.set_kv("filter_stats", self.filter_learner.to_dict(), now_ms)
        await self._log_decision(
            DecisionEvent(
                symbol="PAPER",
                category="EVOLUTION",
                tag="PAPER RESET",
                message=f"Cleared {deleted} old paper/shadow trades and reset paper books to ${start:,.0f} (learners reset={reset_learners})",
            )
        )
        return {"cleared_trades": deleted, "start_equity": start, "reset_learners": reset_learners}

    def filters_view(self) -> dict[str, Any]:
        f = self.config.filters
        self.filter_learner.min_samples = f.min_samples
        now_ts = int(utc_now_ms() // 1000)
        upcoming = []
        for ev in self.shields.news_events():
            try:
                ts = int(datetime.fromisoformat(str(ev["timestamp_utc"]).replace("Z", "+00:00")).timestamp())
            except (KeyError, ValueError):
                continue
            if -3600 <= ts - now_ts <= 36 * 3600:
                upcoming.append({"title": ev.get("title", ""), "time_utc": ts})
        upcoming.sort(key=lambda e: e["time_utc"])
        return {
            "settings": f.model_dump(),
            "news": {
                "enabled": self.config.shields.news_blackout_enabled,
                "buffer_minutes": self.config.shields.news_buffer_minutes,
                "from_mt5": bool(self.shields.live_news_updated_ts),
                "mt5_updated_ts": self.shields.live_news_updated_ts,
                "upcoming": upcoming[:12],
            },
            "htf": {tf: self.filter_learner.table(f"htf:{tf}", HTF_BUCKETS) for tf in ("M15", "H1", "BOTH")},
            "session": self.filter_learner.table("session", SESSIONS),
            "ichimoku": self.filter_learner.table(f"ichi:{f.ichimoku_threshold}", ICHI_BUCKETS),
            "server_offset_sec": self.server_offset_sec,
        }

    def veto_scoreboard(self) -> list[dict[str, Any]]:
        rows = []
        for k in VETO_KEYS:
            st = self.veto_stats.get(k)
            if not st or not st["n"]:
                continue
            rows.append({
                "verdict": k, "trades": st["n"], "win_rate": round(st["wins"] / st["n"] * 100, 1),
                "avg_r": round(st["sum_r"] / st["n"], 3), "net_pnl": st["sum_money"],
            })
        return rows

    def paper_snapshot(self) -> dict[str, Any]:
        books = {}
        for name, book in self.paper_books.items():
            out = []
            for p in book.positions.values():
                tk = self.ticks.get(p.symbol)
                px = (tk.bid if p.side == Side.BUY else tk.ask) if tk else p.entry_price
                out.append({
                    "book": name, "label": PAPER_LABELS[name],
                    "symbol": p.symbol, "side": p.side.value, "volume": p.volume, "entry_price": p.entry_price,
                    "current_price": px, "sl": p.sl, "tp": p.tp, "strategy_id": p.strategy_id,
                    "profit": self._paper_money(p, px), "open_time": p.open_time,
                })
            books[name] = {"label": PAPER_LABELS[name], "equity": book.equity, "positions": out}
        normal = books["normal"]
        # "equity"/"positions" keep the earlier shape (Normal book) for older dashboard code.
        return {"equity": normal["equity"], "positions": [p for b in books.values() for p in b["positions"]], "books": books}

    async def _manage_open_positions_deterministic(self, now_ms: int) -> None:
        for pos in self.open_positions:
            meta = self.order_sm.active_positions.get(pos.ticket)
            if meta is None:
                continue
            spec = self.specs.get(pos.symbol, DEFAULT_SPECS["XAUUSD"])
            cur_r = (
                (pos.current_price - meta.entry_price) / meta.initial_risk_price
                if meta.side == Side.BUY
                else (meta.entry_price - pos.current_price) / meta.initial_risk_price
            )
            # Deterministic profit lock: BE and trailing use the configured exit policy.
            tk = self.ticks.get(pos.symbol)
            spread_px = (tk.ask - tk.bid) if tk and tk.ask > tk.bid else 0.0
            comm_px = self._commission_price(pos.symbol, spec, live_comm=meta.commission, live_vol=pos.volume)
            spread_money = (spread_px / spec.tick_size * spec.tick_value * pos.volume) if spec.tick_size > 0 else 0.0
            style = meta.exit_style or "normal"
            if style == "hitrun":
                # The broker owns both immutable brackets; only external emergency controls may close.
                continue
            else:
                lock_action, lock_sl = evaluate(
                    self._exit_policy(), side=meta.side, entry=meta.entry_price, risk=meta.initial_risk_price,
                    price=pos.current_price, peak_r=meta.mfe_r, sl=pos.sl, spread_px=spread_px, commission_px=comm_px,
                )
                if meta.tp_stages:
                    risk = meta.initial_risk_price
                    peak_px = meta.entry_price + meta.mfe_r * risk if meta.side == Side.BUY else meta.entry_price - meta.mfe_r * risk
                    staged = stage_stop(side=meta.side, entry=meta.entry_price, stages=meta.tp_stages, peak_price=peak_px,
                                        sl=lock_sl if lock_action == "MOVE_SL" else pos.sl, cost_px=spread_px + comm_px)
                    if staged is not None:
                        lock_action, lock_sl = "MOVE_SL", staged
            if lock_action == "MOVE_SL":
                lock_sl = round(lock_sl, spec.digits)
                ref = meta.last_sl_request or pos.sl
                moved_enough = ref <= 0 or abs(lock_sl - ref) >= spec.point * 5
                better_than_ref = ref <= 0 or ((lock_sl > ref) if meta.side == Side.BUY else (lock_sl < ref))
                if moved_enough and better_than_ref:
                    first = not meta.already_at_be
                    meta.already_at_be = True
                    meta.last_sl_request = lock_sl
                    if meta.rl_trace[-1] != "PROFIT_LOCK":
                        meta.rl_trace.append("PROFIT_LOCK")
                    self.order_sm.enqueue(
                        OrderCommand(
                            action=OrderAction.MODIFY,
                            symbol=pos.symbol,
                            broker_symbol=spec.broker_symbol,
                            ticket=pos.ticket,
                            sl=lock_sl,
                            tp=pos.tp,
                            expires_at_ms=now_ms + 3000,
                        )
                    )
                    if first:
                        await self._log_decision(
                            DecisionEvent(
                                symbol=pos.symbol,
                                category="EXEC",
                                tag="PROFIT LOCK",
                                strategy_id=meta.strategy_id,
                                message=f"#{pos.ticket} reached +{meta.mfe_r:.2f}R: SL moved to {lock_sl} (breakeven + costs)",
                            )
                        )
                    continue


    async def _scan_shadow_challenger(
        self,
        sym: str,
        bars: list[Bar],
        snap: Any,
        regime: MarketRegime,
        dl_pred: DLPrediction,
        spread_pts: float,
        spec: SymbolSpec,
        now_sec: int,
        htf: tuple[int, int] = (0, 0),
        ichi_m15: int = 0,
        prev_day: tuple[float, float] | None = None,
    ) -> None:
        if sym in self.shadow_positions and sym in self.shadow_raw_positions:
            return
        cand = self.gate.active_challenger
        if cand is None or cand.status != "SHADOWING" or self.shadow_suite is None:
            return
        shadow_cfg = TradingConfig.model_validate(cand.config_snapshot)
        sigs = self.shadow_suite.scan_all(sym, bars, snap, regime, context={"prev_day": prev_day, "htf_m15": htf[0], "htf_h1": htf[1]})
        if not sigs:
            return
        best = max(sigs, key=lambda s: (s.confidence, s.strategy_id, s.side.value))
        spread_px = spread_pts * spec.point
        if (spread_px / max(snap.atr14, 1e-9)) > shadow_cfg.risk.max_spread_atr_ratio:
            return

        # Mirror Champion's Cost-to-Risk Gate using real broker commission
        entry = best.entry_price + (spread_px if best.side == Side.BUY else 0.0)
        risk_d = max(abs(entry - best.sl_price), snap.atr14 * 0.5, spec.point)
        comm_px = self._commission_price(sym, spec)
        max_cost_ratio = self.config.risk.max_cost_to_risk_ratio
        if max_cost_ratio > 0 and (spread_px + comm_px) / risk_d > max_cost_ratio:
            return

        # Mirror Champion's RR-aware ML Meta-Labeler gate using Challenger's staged ML bundle when present
        sh_ml = self.shadow_ml_labeler if (self.shadow_ml_labeler is not None and self.shadow_ml_labeler.trained) else self.ml_labeler
        sh_dl_pred = DLPrediction(prob_up=0.0, prob_down=0.0, prob_flat=0.0, vol_expansion=0.0)
        feat = extract_meta_features(
            best, snap, spread_px, sh_dl_pred, bars[-1].timestamp, htf=htf, server_offset_sec=self.server_offset_sec,
            structure=structure_context(bars, ichi_m15, prev_day),
        )
        ml_p = sh_ml.predict_win_probability(feat)
        sig_rr = abs(best.tp_price - best.entry_price) / max(abs(best.entry_price - best.sl_price), spec.point)
        if ml_p < effective_ml_cutoff(shadow_cfg.ai.ml_min_probability, sig_rr):
            return

        learning_context = entry_provenance(
            shadow_cfg, cand.version_id, bars[-1].timestamp - self.server_offset_sec, spec,
            environment="simulator" if self.config.app.trading_mode == TradingMode.SIMULATOR else "shadow")
        learning_context["model_components"] = {"ml": cand.version_id if sh_ml is self.shadow_ml_labeler else self.gate.active_snapshot.version_id}
        base_ver = cand.version_id
        stages = self._stages_inside(best, entry, best.tp_price)
        changed = False

        # 1) Pure Challenger (Raw): opens before filters & discretionary filters for direct A/B comparison
        if sym not in self.shadow_raw_positions:
            self.shadow_raw_positions[sym] = ShadowPosition(
                symbol=sym,
                strategy_id=best.strategy_id,
                regime=regime,
                side=best.side,
                entry_price=round(entry, spec.digits),
                sl=round(best.sl_price, spec.digits),
                tp=round(best.tp_price, spec.digits),
                risk_dist=risk_d,
                open_time=now_sec,
                ml_conf=ml_p,
                dl_conf=sh_dl_pred.prob_up if best.side == Side.BUY else sh_dl_pred.prob_down,
                spread_pts=spread_pts,
                volume=1.0,
                version_id=f"{base_ver}-raw",
                entry_features=feat.tolist(),
                learning_context=learning_context,
                tp_stages=list(stages),
            )
            changed = True

        # 2) Filtered Challenger: passes P0 Entry Filters
        if sym not in self.shadow_positions:
            side_sign = 1.0 if best.side == Side.BUY else -1.0
            entry_ctx = {
                "htf_m15": alignment(side_sign, htf[0]),
                "htf_h1": alignment(side_sign, htf[1]),
                "session": session_of(bars[-1].timestamp, self.server_offset_sec),
                "ichi_m15": int(ichi_m15 * side_sign),
            }
            if not self._entry_filter(entry_ctx, strategy_id=best.strategy_id, regime=regime.value).code:
                size_mult = 1.0
                allowed = True
                if allowed:
                    self.shadow_positions[sym] = ShadowPosition(
                        symbol=sym,
                        strategy_id=best.strategy_id,
                        regime=regime,
                        side=best.side,
                        entry_price=round(entry, spec.digits),
                        sl=round(best.sl_price, spec.digits),
                        tp=round(best.tp_price, spec.digits),
                        risk_dist=risk_d,
                        open_time=now_sec,
                        ml_conf=ml_p,
                        dl_conf=sh_dl_pred.prob_up if best.side == Side.BUY else sh_dl_pred.prob_down,
                        spread_pts=spread_pts,
                        volume=round(size_mult, 2),
                        version_id=base_ver,
                        entry_features=feat.tolist(),
                        learning_context=learning_context,
                        tp_stages=list(stages),
                    )
                    changed = True

        if changed:
            await self._save_arena()

    async def _update_shadow_positions_on_tick(self, tk: TickSnapshot, now_sec: int) -> None:
        spec = self.specs.get(tk.symbol)
        spread_px = (tk.ask - tk.bid) if tk.ask > tk.bid else (tk.spread_points * (spec.point if spec else 0.0))
        comm_px = self._commission_price(tk.symbol, spec)
        arena_changed = False

        for is_raw, pos_map in ((False, self.shadow_positions), (True, self.shadow_raw_positions)):
            spos = pos_map.get(tk.symbol)
            if spos is None:
                continue
            px = tk.bid if spos.side == Side.BUY else tk.ask
            cur_r = (
                (px - spos.entry_price) / spos.risk_dist
                if spos.side == Side.BUY
                else (spos.entry_price - px) / spos.risk_dist
            )
            spos.mae_r = min(spos.mae_r, cur_r)
            spos.mfe_r = max(spos.mfe_r, cur_r)

            action, new_sl = evaluate(
                self._exit_policy(), side=spos.side, entry=spos.entry_price, risk=spos.risk_dist,
                price=px, peak_r=spos.mfe_r, sl=spos.sl, spread_px=spread_px, commission_px=comm_px,
            )
            if spos.tp_stages:
                peak_px = spos.entry_price + spos.mfe_r * spos.risk_dist if spos.side == Side.BUY else spos.entry_price - spos.mfe_r * spos.risk_dist
                staged = stage_stop(
                    side=spos.side, entry=spos.entry_price, stages=spos.tp_stages, peak_price=peak_px,
                    sl=new_sl if action == "MOVE_SL" else spos.sl, cost_px=spread_px + comm_px,
                )
                if staged is not None:
                    action, new_sl = "MOVE_SL", staged
            if action == "MOVE_SL":
                spos.sl = round(new_sl, spec.digits if spec else 5)
                arena_changed = True

            hit_sl = (spos.side == Side.BUY and px <= spos.sl) or (spos.side == Side.SELL and px >= spos.sl)
            hit_tp = (spos.side == Side.BUY and px >= spos.tp) or (spos.side == Side.SELL and px <= spos.tp)
            timed_out = (now_sec - spos.open_time) >= self.config.paper.max_hold_min * 60

            if not (hit_sl or hit_tp or timed_out):
                continue

            comm_r = (comm_px / max(spos.risk_dist, 1e-12)) if comm_px > 0 else 0.04
            net_r = cur_r - comm_r
            size_scale = spos.volume if 0.05 <= spos.volume <= 1.0 else 1.0
            base_eq = self.shadow_raw_equity if is_raw else self.shadow_equity
            risk_money = base_eq * (self.config.risk.risk_per_trade_pct / 100.0) * size_scale
            pnl = round(risk_money * net_r, 2)
            in_profit_stop = hit_sl and cur_r > 0
            tr = TradeRecord(
                is_shadow=True,
                version_id=spos.version_id,
                trade_id=f"SHADOW-{spos.version_id}-{spos.symbol}-{spos.open_time}",
                symbol=spos.symbol,
                strategy_id=spos.strategy_id,
                regime=spos.regime,
                side=spos.side,
                volume=round(0.10 * size_scale, 2),
                entry_price=spos.entry_price,
                exit_price=px,
                sl_price=spos.sl,
                tp_price=spos.tp,
                open_time=spos.open_time,
                close_time=now_sec,
                pnl_money=pnl,
                pnl_r=round(net_r, 4),
                mae_r=round(spos.mae_r, 4),
                mfe_r=round(spos.mfe_r, 4),
                spread_at_entry=spos.spread_pts,
                ml_confidence=spos.ml_conf,
                dl_confidence=spos.dl_conf,
                exit_reason="TP" if hit_tp else ("LOCK" if in_profit_stop else ("SL" if hit_sl else "TIME_EXPIRY")),
            )
            tr.learning_context = spos.learning_context
            await self.experiences.record(
                tr, source="SHADOW", book="shadow_raw" if is_raw else "shadow", features=spos.entry_features, journal=True,
            )
            pos_map.pop(tk.symbol, None)
            arena_changed = True
            if is_raw:
                self.shadow_raw_equity = round(self.shadow_raw_equity + pnl, 2)
            else:
                self.shadow_equity = round(self.shadow_equity + pnl, 2)
            if not is_raw:
                async with self._champion_lock:
                    candidate = self.gate.active_challenger
                    if candidate and candidate.status == "SHADOWING" and candidate.version_id == tr.version_id:
                        gate = deepcopy(self.gate)
                        updated = gate.active_challenger
                        transition = gate.record_shadow_trade(tr)
                        await self.db.save_challenger(updated)
                        self.gate = gate
                    else:
                        transition = None
                if transition == "PENDING_APPROVAL":
                    await self._notify("Challenger passed Live Shadow Arena! Ready for /approve on Dashboard or Telegram.")

        if arena_changed:
            await self._save_arena()

    async def _training_bars(self, limit: int | None = None) -> dict[str, list[Bar]]:
        """Several days of M1 bars per symbol from the database (falls back to the live buffer)."""
        if limit is None:
            limit = max(600, self.config.evolution.train_window_bars)
        out: dict[str, list[Bar]] = {}
        coverage = await self.db.get_bar_coverage("M1")
        symbols = dict.fromkeys([*self.bars, *(str(row["symbol"]) for row in coverage)])
        for sym in symbols:
            buf = self.bars.get(sym, ())
            stored = await self.db.load_recent_bars(sym, "M1", limit=limit)
            live = list(buf)
            if live and stored and live[-1].timestamp > stored[-1].timestamp:
                stored += [b for b in live if b.timestamp > stored[-1].timestamp]
            bars = stored if len(stored) >= len(live) else live
            if len(bars) >= 120:
                out[sym] = bars[-limit:]
        return out

    async def _training_compute(self, function, *args, **kwargs):
        if self.training_executor is None:
            return await asyncio.to_thread(function, *args, **kwargs)
        return await asyncio.get_running_loop().run_in_executor(
            self.training_executor, partial(function, *args, **kwargs),
        )

    async def stop_background_tasks(self) -> None:
        tasks = self._bg_tasks
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def run_evolution_cycle(
        self, *, window_bars: int | None = None, research: bool = False, dry_run: bool = False,
        persist_audit: bool = True,
    ) -> dict[str, Any]:
        """All triggers train Shared ML. Explicit Research retains a legacy comparison audit temporarily."""
        if self.evolution_running:
            return {"status": "already_running", "message": "Training or evolution cycle already in progress"}
        if self.gate.active_challenger is not None and not research:
            return {"status": "candidate_in_review", "challenger": self.gate.active_challenger.model_dump(mode="json")}
        self.evolution_running = True
        self.training_phase = "loading_bars"
        try:
            limit = max(300 if research else 600, window_bars or self.config.evolution.train_window_bars)
            bars_map = await self._training_bars(limit)
            if not bars_map:
                return {"status": "insufficient_bars", "message": "Need at least 120 closed M1 bars per symbol"}

            config = self.config.model_copy(deep=True)
            specs = {symbol: spec.model_copy(deep=True) for symbol, spec in self.specs.items()}
            config_hash = shared_config_hash(config.model_dump(mode="json"))
            spec_hash = fingerprint({symbol: spec.model_dump(mode="json") for symbol, spec in specs.items()})
            champion_version = self.gate.active_snapshot.version_id
            champion_ml = self.ml_labeler
            offset = self.server_offset_sec
            self.optimizer.backtester.server_offset_sec = offset
            replay_trades, replay_x = [], None
            # Legacy compatibility audit is explicitly requested only by Training Ground.
            # Scheduler, backfill warmup and Evolution never fit the old classifier.
            if research:
                self.training_phase = "replaying"
                _, replay_trades, (replay_x, _) = await self._training_compute(
                    self.optimizer.backtester.run, bars_map, config, specs=specs, collect_meta_samples=True,
                )
                for trade in replay_trades:
                    trade.open_time -= offset
                    trade.close_time -= offset
                if not dry_run:
                    await self.experiences.record_replay(replay_trades, replay_x)

            cutoff = self.optimizer.train_cutoff(bars_map) - offset
            paired_summary = None
            shared_report = None
            preview_candidate = None
            self.training_phase = "paired_replay"
            paired = await self._training_compute(
                self.optimizer.backtester.collect_style_pairs, bars_map, config,
                specs, cutoff_utc=cutoff,
            )
            if not dry_run:
                await self.db.save_learning_dataset(paired)
            paired_summary = {
                "dataset_id": paired["dataset_id"], "feature_schema": paired["feature_schema"],
                "cutoff": cutoff, "persisted": not dry_run, **paired["diagnostics"],
                "status": "RESEARCH_ONLY",
            }
            # Global chronological boundaries come from bars, never selected outcomes.
            validation_end = self.optimizer.train_cutoff(bars_map, train_ratio=.825) - offset
            gate_end = min(bars[-1].timestamp + 61 - offset for bars in bars_map.values())
            embargo = 12 * 60
            if cutoff + embargo < validation_end and validation_end + embargo < gate_end:
                validation = await self._training_compute(
                    self.optimizer.backtester.collect_style_pairs, bars_map, config,
                    specs, start_utc=cutoff + embargo, cutoff_utc=validation_end,
                )
                gate_data = await self._training_compute(
                    self.optimizer.backtester.collect_style_pairs, bars_map, config,
                    specs, start_utc=validation_end + embargo, cutoff_utc=gate_end,
                )
                self.training_phase = "shared_return_training"
                from backend.evolution.meta_labeler import train_shared_return
                shared_model, shared_report = await self._training_compute(
                    train_shared_return, paired, validation, gate_data,
                )
                shared_report["portfolio"] = None
                if shared_model.trained:
                    from backend.evolution.portfolio import run_portfolio
                    self.training_phase = "portfolio_replay"
                    portfolio = await self._training_compute(
                        run_portfolio, self.optimizer.backtester, bars_map, config,
                        specs, shared_model, start_utc=validation_end + embargo,
                        cutoff_utc=gate_end,
                    )
                    # Keep full replay ledger in the existing immutable dataset store.
                    if not dry_run:
                        await self.db.save_learning_dataset({**portfolio, "dataset_id": portfolio["report_id"]})
                    shared_report["portfolio"] = {
                        **{k: v for k, v in portfolio.items() if k != "books"},
                        "books": {name: {k: v for k, v in book.items() if k != "trade_log"}
                                  for name, book in portfolio["books"].items()},
                        "persisted": not dry_run,
                    }
                if not dry_run:
                    for dataset in (validation, gate_data):
                        await self.db.save_learning_dataset(dataset)
                    if (shared_report["status"] == "RESEARCH_PASS"
                            and shared_report["portfolio"] is not None
                            and shared_report["portfolio"]["status"] == "PORTFOLIO_RESEARCH_PASS"):
                        artifact_id = uuid4().hex
                        artifact_path = Path(config.app.snapshots_dir) / f"ml_shared_research_{artifact_id}.pkl"
                        await self._training_compute(shared_model.save_research, artifact_path)
                        digest = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
                        shared_report["artifact_saved"] = True
                        shared_report["artifact_id"] = artifact_id
                        preview_candidate = {
                            "kind": "SHARED_PREVIEW_ONLY", "activation_allowed": False,
                            "artifact_id": artifact_id, "sha256": digest,
                            "dataset_ids": shared_report["dataset_ids"], "train_pairs": shared_report["train_pairs"],
                            "portfolio_id": portfolio["report_id"],
                            "config_hash": shared_config_hash(paired["config"]),
                            "specs": {s: row["spec"] for s, row in paired["input"].items()},
                            "server_offset_sec": paired["server_offset_sec"],
                            "reference_equity": paired["reference_equity"],
                            "slippage_points": paired["slippage_points_default"],
                            "not_before": gate_end,
                        }
                        evidence = {"manifest": preview_candidate, "report": shared_report}
                        evidence_id = fingerprint(evidence)
                        await self.db.save_learning_dataset({**evidence, "dataset_id": evidence_id})
                        preview_candidate = {**preview_candidate, "evidence_id": evidence_id}
            else:
                shared_report = {"status": "INSUFFICIENT_TIME_COVERAGE", "activation_allowed": False,
                                 "artifact_saved": False, "train_pairs": paired["diagnostics"]["complete_pairs"],
                                 "validation_pairs": 0, "gate_pairs": 0, "validation": None, "gate": None}
            wfo = None
            if research:
                samples = await self.experiences.training_samples(
                    train_cut=cutoff, half_life_days=config.evolution.recency_half_life_days,
                    replay=(replay_trades, replay_x) if dry_run else None,
                    config_snapshot=config.model_dump(mode="json"), persist_snapshot=not dry_run,
                )
                self.training_phase = "training_and_validation"
                wfo = await self._training_compute(
                    self.optimizer.run, bars_map, config, None,
                    specs, None, champion_ml, config.evolution.param_window_bars,
                    ml_samples=samples,
                )

            self.training_phase = "saving_results"
            candidate = None
            candidate_status = None
            if not dry_run:
                async with self._champion_lock:
                    if self.gate.active_challenger is not None:
                        candidate_status = "CANDIDATE_IN_REVIEW"
                    elif (self.gate.active_snapshot.version_id != champion_version
                          or shared_config_hash(self.config.model_dump(mode="json")) != config_hash
                          or fingerprint({s: spec.model_dump(mode="json") for s, spec in self.specs.items()}) != spec_hash
                          or self.server_offset_sec != offset):
                        candidate_status = "CHAMPION_OR_CONTEXT_CHANGED"
                    elif preview_candidate is not None:
                        candidate_gate = deepcopy(self.gate)
                        candidate = candidate_gate.submit_shared_research(config, preview_candidate)
                        await self.db.save_challenger(candidate)
                        self.gate = candidate_gate
                        candidate_status = candidate.status
                    else:
                        candidate_status = "SHARED_RESEARCH_NOT_PASSED"

            result = {
                "status": "completed",
                "challenger_status": candidate_status,
                "challenger": candidate.model_dump(mode="json") if candidate else None,
                "reflection": None,  # legacy response field; no reflection is generated
                "ml_train": wfo.ml_train_summary if wfo is not None else None,
                "ml_decision": wfo.ml_decision if wfo is not None else None,
                "training_bars": {symbol: len(bars) for symbol, bars in bars_map.items()},
                "train_cut_utc": cutoff,
                "learning_dataset": self.experiences.last_dataset if research else None,
                "paired_dataset": paired_summary,
                "shared_return": shared_report,
            }
            if research and wfo is not None:
                audit = await self._training_compute(
                    build_training_audit,
                    result=wfo, bars_by_symbol=bars_map, config=config,
                    champion_ml=champion_ml, server_offset_sec=offset, window_bars=limit,
                    dry_run=dry_run, challenger_status=candidate_status,
                )
                audit["train_cut_utc"] = cutoff
                audit["learning_dataset"] = self.experiences.last_dataset
                audit["paired_dataset"] = paired_summary
                audit["shared_return"] = shared_report
                if paired_summary is not None:
                    audit["markdown_report"] += (
                        "\n\n## Paired Normal / Fixed Hit & Run dataset (research only)\n\n"
                        f"- Dataset: {paired_summary['dataset_id']}\n"
                        f"- Complete pairs: {paired_summary['complete_pairs']}\n"
                        f"- Infeasible: {paired_summary['infeasible']}; censored: {paired_summary['censored']}\n"
                        "- Not consumed by the current binary classifier or used to authorize orders.\n"
                    )
                if shared_report is not None:
                    audit["markdown_report"] += (
                        "\n## Shared expected-return model — research only\n\n"
                        f"- Status: {shared_report['status']}\n"
                        f"- Pairs train / validation / final holdout: {shared_report['train_pairs']} / "
                        f"{shared_report['validation_pairs']} / {shared_report['gate_pairs']}\n"
                        f"- Saved research artifact: {shared_report['artifact_saved']}\n"
                        "- No authority to activate or dispatch orders. Portfolio validation pending.\n"
                    )
                    for partition in ("validation", "gate"):
                        stats = shared_report.get(partition)
                        if stats:
                            policy = stats["policy"]
                            audit["markdown_report"] += (
                                f"\n{partition}: mean realized money per opportunity "
                                f"{policy['mean_net_money_per_opportunity']:.4f}; "
                                f"Normal / Hit & Run / No Trade = {policy['normal']} / {policy['hitrun']} / {policy['no_trade']}\n"
                            )
                if shared_report is not None and shared_report.get("portfolio"):
                    p = shared_report["portfolio"]
                    audit["markdown_report"] += (
                        "\n## Portfolio replay — final holdout (research only)\n\n"
                        f"- Status: {p['status']}\n"
                        f"- Report: {p['report_id']}\n"
                        "- Margin is a fixed hypothetical proxy, not broker margin.\n"
                    )
                    for name, book in p["books"].items():
                        audit["markdown_report"] += (
                            f"- {name}: net {book['net_money']:.4f}; closed {book['closed_trades']}; "
                            f"open {book['open_positions']}; max DD {book['max_drawdown_pct']:.3f}%\n"
                        )
                if persist_audit:
                    if not dry_run:
                        await self.db.set_kv("last_research_audit", audit, utc_now_ms())
                    self.last_research_audit = audit
                result["audit"] = audit
                # Research cannot replace the active preview; explicit registry approval is required.
            if not dry_run:
                summary = {"status": shared_report["status"], "challenger_status": candidate_status,
                           "train_pairs": shared_report["train_pairs"],
                           "validation_pairs": shared_report["validation_pairs"],
                           "gate_pairs": shared_report["gate_pairs"],
                           "portfolio_status": (shared_report.get("portfolio") or {}).get("status"),
                           "updated_at_ms": utc_now_ms(), "activation_allowed": False}
                await self.db.set_kv("last_shared_evolution", summary, utc_now_ms())
                self.last_shared_evolution = summary
            if candidate is not None:
                await self._log_decision(DecisionEvent(
                    symbol="EVOLUTION", category="EVOLUTION", tag=f"SHARED {candidate.status}",
                    message=f"{candidate.version_id} | Offline research passed; preview approval only",
                ))
                await self._notify(f"Evolution cycle {candidate.version_id}: {candidate.status}")
            return result
        finally:
            self.evolution_running = False
            self.training_phase = None

    async def _load_shared_bundle(self, manifest: dict) -> SharedReturnModel:
        if manifest.get("kind") != "SHARED_PREVIEW_ONLY" or manifest.get("activation_allowed") is not False:
            raise ValueError("Invalid shared manifest")
        artifact_id = manifest["artifact_id"]
        if len(artifact_id) != 32 or any(c not in "0123456789abcdef" for c in artifact_id):
            raise ValueError("Invalid artifact identity")
        evidence = await self.db.load_learning_dataset(manifest["evidence_id"])
        payload = {k: v for k, v in evidence.items() if k != "dataset_id"}
        if fingerprint(payload) != manifest["evidence_id"] or payload["manifest"] != {
            k: v for k, v in manifest.items() if k != "evidence_id"
        }:
            raise ValueError("Research evidence mismatch")
        report = evidence["report"]
        if report["status"] != "RESEARCH_PASS" or report["activation_allowed"] is not False:
            raise ValueError("Opportunity gate not passed")
        if report["dataset_ids"] != manifest["dataset_ids"] or len(set(manifest["dataset_ids"])) != 3:
            raise ValueError("Dataset identity mismatch")
        for did in manifest["dataset_ids"]:
            dataset = await self.db.load_learning_dataset(did)
            await self._training_compute(validate_style_dataset, dataset)
            if dataset["dataset_id"] != did or shared_config_hash(dataset["config"]) != manifest["config_hash"]:
                raise ValueError("Dataset/config mismatch")
        portfolio = await self.db.load_learning_dataset(manifest["portfolio_id"])
        if (portfolio["report_id"] != manifest["portfolio_id"]
                or fingerprint({k: v for k, v in portfolio.items() if k not in ("report_id", "dataset_id")}) != manifest["portfolio_id"]
                or portfolio["status"] != "PORTFOLIO_RESEARCH_PASS"
                or not portfolio["checks"] or not all(portfolio["checks"].values())
                or portfolio["train_dataset_id"] != manifest["dataset_ids"][0]
                or portfolio["cutoff_utc"] != manifest["not_before"]):
            raise ValueError("Portfolio evidence mismatch")
        path = Path(self.config.app.snapshots_dir) / f"ml_shared_research_{artifact_id}.pkl"
        return await self._training_compute(read_shared_research, path, manifest)

    def _install_shared_preview(self, model=None, manifest=None, error=None) -> None:
        self.shared_preview_model = model
        self.shared_preview_context = dict(manifest or {})
        self.shared_registry_error = error
        self.shared_previews.clear()

    async def _restore_shared_preview(self) -> None:
        manifest = self.gate.active_snapshot.shared_research
        self._install_shared_preview()
        if manifest is None:
            return
        try:
            if shared_config_hash(self.config.model_dump(mode="json")) != manifest["config_hash"]:
                raise ValueError("Config mismatch")
            model = await self._load_shared_bundle(manifest)
        except Exception:
            logging.getLogger(__name__).exception("Shared registry restore rejected")
            self._install_shared_preview(error="SHARED_SNAPSHOT_INVALID")
            return
        self._install_shared_preview(model, manifest)

    def _version_model_path(self, version_id: str) -> str:
        safe = "".join(ch if (ch.isalnum() or ch in ".-_") else "_" for ch in version_id)
        return f"{self.config.app.snapshots_dir}/ml_lite_{safe}.pkl"

    def _save_version_models(self, version_id: str, ml_labeler: CalibratedMetaLabeler | None) -> None:
        if ml_labeler is not None and ml_labeler.trained:
            ml_labeler.save(self._version_model_path(version_id))

    def _read_version_models(self, version_id: str) -> CalibratedMetaLabeler:
        # V2 models used CNN features. Never load them as Lite models.
        ml_path = self._version_model_path(version_id)
        ml = CalibratedMetaLabeler()
        if Path(ml_path).exists() and not ml.load(ml_path):
            raise RuntimeError(f"Unable to load Lite ML snapshot {version_id}")
        return ml

    async def promote_active_challenger(self, note: str = "Approved by operator") -> Any:
        """Publish the approved config and staged models together."""
        async with self._champion_lock:
            gate = deepcopy(self.gate)
            candidate = gate.active_challenger
            shared_model = None
            manifest = candidate.shared_research if candidate else None
            if manifest is not None:
                if candidate.status != "PENDING_APPROVAL" or candidate.parent_version_id != gate.active_snapshot.version_id:
                    return None
                if shared_config_hash(self.config.model_dump(mode="json")) != manifest["config_hash"]:
                    return None
                try:
                    shared_model = await self._load_shared_bundle(manifest)
                except Exception:
                    logging.getLogger(__name__).exception("Shared candidate approval rejected")
                    return None
            snapshot = gate.promote_active_challenger(note=note, current_equity=self.account.equity)
            if snapshot is None:
                return None
            ml = self.shadow_ml_labeler if self.shadow_ml_labeler is not None else self.ml_labeler
            self._save_version_models(self.gate.active_snapshot.version_id, self.ml_labeler)
            self._save_version_models(snapshot.version_id, ml)
            await self.db.save_gate_state(gate.snapshots, candidate)
            self.gate = gate
            self.ml_labeler = ml
            self.apply_champion_config(gate.active_config)
            self.shadow_ml_labeler = None
            self.shadow_suite = None
            self._install_shared_preview(shared_model, manifest)
            return snapshot

    async def reject_active_challenger(self, reason: str) -> bool:
        async with self._champion_lock:
            gate = deepcopy(self.gate)
            candidate = gate.active_challenger
            if not gate.reject_active_challenger(reason):
                return False
            await self.db.save_challenger(candidate)
            self.gate = gate
            self.shadow_ml_labeler = None
            self.shadow_suite = None
            return True

    async def _commit_rollback(self, gate: ChampionChallengerGate, version_id: str) -> None:
        ml = self._read_version_models(version_id)
        manifest = gate.active_snapshot.shared_research
        shared_model = await self._load_shared_bundle(manifest) if manifest is not None else None
        candidate = gate.active_challenger
        if candidate is not None:
            gate.reject_active_challenger("Champion changed during Shadow Arena")
        await self.db.save_gate_state(gate.snapshots, candidate)
        self.gate = gate
        self.ml_labeler = ml
        self.apply_champion_config(gate.active_config)
        self.shadow_suite = None
        self.shadow_ml_labeler = None
        self._install_shared_preview(shared_model, manifest)

    async def _check_champion_rollback(self) -> Any:
        async with self._champion_lock:
            if len(self.gate.snapshots) < 2:
                return None
            gate = deepcopy(self.gate)
            restored = gate.check_live_rollback_guard(self.account.equity, trade_closed=True)
            if restored is not None:
                await self._commit_rollback(gate, restored.version_id)
            else:
                await self.db.save_snapshot(gate.active_snapshot)
                self.gate = gate
            return restored

    async def rollback_champion(self, version_id: str, auto: bool = False) -> Any:
        async with self._champion_lock:
            gate = deepcopy(self.gate)
            restored = gate.rollback_to(version_id, auto=auto)
            if restored is not None:
                await self._commit_rollback(gate, restored.version_id)
            return restored

    async def get_research_status(self) -> dict[str, Any]:
        """Training Ground / Research Lab status: DB M1 bar coverage, active ML champions, and last OOS audit."""
        raw_cov = await self.db.get_bar_coverage("M1")
        target_bars = max(600, self.config.evolution.train_window_bars)
        offset = self.server_offset_sec
        coverage = []
        seen: set[str] = set()
        for row in raw_cov:
            sym = str(row["symbol"])
            seen.add(sym)
            n_bars = int(row["bars"] or 0)
            min_ts = int(row["min_ts"] or 0)
            max_ts = int(row["max_ts"] or 0)
            dur = round(max(0.0, (max_ts - min_ts) / 86400.0), 2) if n_bars > 1 else 0.0
            from_utc = (
                datetime.fromtimestamp(min_ts - offset, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                if min_ts
                else "—"
            )
            to_utc = (
                datetime.fromtimestamp(max_ts - offset, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                if max_ts
                else "—"
            )
            coverage.append(
                {
                    "symbol": sym,
                    "bars": n_bars,
                    "from_utc": from_utc,
                    "to_utc": to_utc,
                    "duration_days": dur,
                    "pct_of_window": round(min(100.0, (n_bars / target_bars) * 100.0), 1),
                }
            )
        for sym in self.config.instruments.symbols:
            if sym not in seen:
                coverage.append(
                    {
                        "symbol": sym,
                        "bars": 0,
                        "from_utc": "—",
                        "to_utc": "—",
                        "duration_days": 0.0,
                        "pct_of_window": 0.0,
                    }
                )
        return {
            "running": self.evolution_running or (
                self._research_task is not None and not self._research_task.done()
            ),
            "phase": self.training_phase,
            "last_job": self._research_job,
            "experiences": await self.experiences.get_stats(),
            "window_bars_default": target_bars,
            "recency_half_life_days": self.config.evolution.recency_half_life_days,
            "ml_min_oos_gain": self.config.evolution.ml_min_oos_gain,
            "server_offset_sec": offset,
            "coverage": coverage,
            "ml_champion": self.ml_labeler.diagnostics(),
            "last_audit": self.last_research_audit,
        }

    async def import_research_csv(self, filename: str, content: str) -> dict[str, Any]:
        """Import an MT5 History Center CSV/TSV file into SQLite bars without triggering live entries."""
        from backend.evolution.pretrain import parse_mt5_csv_text

        parsed = await asyncio.to_thread(
            parse_mt5_csv_text, filename, content, self.server_offset_sec
        )
        if not parsed.bars:
            raise ValueError(f"No valid M1 OHLC bars found in '{filename}' (skipped {parsed.skipped_rows} rows)")
        await self.db.save_bars(parsed.bars)
        self.ensure_symbol(parsed.symbol)
        # Refresh in-memory tail buffer cleanly (historical backfill only, zero live entries)
        recent = await self.db.load_recent_bars(parsed.symbol, "M1", limit=BAR_BUFFER)
        buf = self.bars.setdefault(parsed.symbol, deque(maxlen=BAR_BUFFER))
        buf.clear()
        buf.extend(recent)
        await self._log_decision(
            DecisionEvent(
                symbol=parsed.symbol,
                category="EVOLUTION",
                tag="CSV IMPORT",
                message=f"Imported {len(parsed.bars):,} M1 bars for {parsed.symbol} from {filename} (skipped {parsed.skipped_rows})",
            )
        )
        return {
            "ok": True,
            "symbol": parsed.symbol,
            "imported": len(parsed.bars),
            "skipped": parsed.skipped_rows,
        }

    def start_research_job(self, *, window_bars: int | None, dry_run: bool) -> dict[str, Any]:
        if self.evolution_running or (self._research_task is not None and not self._research_task.done()):
            return {"status": "already_running", "message": "Training or evolution cycle already in progress"}

        self._research_job = {"status": "running", "window_bars": window_bars, "dry_run": dry_run}

        async def run() -> None:
            try:
                result = await self.run_research_pretrain(window_bars=window_bars, dry_run=dry_run)
                self._research_job = {
                    **self._research_job,
                    **{key: result[key] for key in ("status", "message", "challenger_status") if key in result},
                }
            except Exception:
                logging.getLogger(__name__).exception("Training Ground job failed")
                self._research_job = {
                    **self._research_job, "status": "failed",
                    "message": "Training failed. See the backend log for details.",
                }

        self._research_task = asyncio.create_task(run(), name="training-ground")
        self._bg_tasks.add(self._research_task)
        self._research_task.add_done_callback(self._bg_tasks.discard)
        return {"status": "started"}

    async def run_research_pretrain(
        self,
        *,
        window_bars: int | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Run the Evolution trainer from Training Ground."""
        return await self.run_evolution_cycle(window_bars=window_bars, research=True, dry_run=dry_run)

    def entry_block_reason(self) -> str | None:
        """Final, non-tunable gate checked right before any OPEN command leaves for MT5."""
        reason = entry_block_reason(
            mode=self.config.app.trading_mode,
            account_is_demo=self.account.is_demo,
            allow_live_trading=self.env.allow_live_trading,
            killed=self.risk.killed,
        )
        if reason:
            return reason
        if self.config.app.trading_mode == TradingMode.MT5_LIVE or not self.account.is_demo:
            return "V3_PORTFOLIO_VALIDATION_REQUIRED"
        return None

    def release_kill_switch(self) -> None:
        """Clear the kill lock. The engine stays PAUSED until the operator resumes it."""
        self.kill_state = self.kill_store.release()
        self.risk.killed = False
        self.risk.paused = True

    async def trigger_flatten_all(self, reason: str = "MANUAL_KILL") -> None:
        self.risk.killed = True
        self.risk.paused = True
        self.kill_state = self.kill_store.engage(reason)
        now_ms = utc_now_ms()
        self.order_sm.enqueue(
            OrderCommand(
                action=OrderAction.FLATTEN_ALL,
                symbol="ALL",
                expires_at_ms=now_ms + 10000,
            )
        )
        await self._log_decision(
            DecisionEvent(
                symbol="SYSTEM",
                category="RISK",
                tag="KILL SWITCH",
                message=f"FLATTEN_ALL dispatched ({reason}) — Engine locked.",
            )
        )
        await self._notify(f"EMERGENCY KILL-SWITCH ACTIVATED ({reason})! Flattening all positions.")

    async def trigger_manual_close(self, ticket: int) -> bool:
        pos = next((p for p in self.open_positions if p.ticket == ticket), None)
        if pos is None:
            return False
        spec = self.specs.get(pos.symbol, DEFAULT_SPECS["XAUUSD"])
        self.order_sm.enqueue(
            OrderCommand(
                action=OrderAction.CLOSE,
                symbol=pos.symbol,
                broker_symbol=spec.broker_symbol,
                ticket=ticket,
                expires_at_ms=utc_now_ms() + 5000,
            )
        )
        await self._log_decision(
            DecisionEvent(symbol=pos.symbol, category="EXEC", tag="MANUAL CLOSE", message=f"Dispatched close for #{ticket}")
        )
        return True

    async def force_demo_signal(self, symbol: str) -> dict[str, Any]:
        """Allow operator in Simulator/Demo mode to trigger a live validated signal immediately."""
        # This path bypasses the risk manager, so it is only allowed on simulated/demo money.
        if self.config.app.trading_mode == TradingMode.MT5_LIVE or not self.account.is_demo:
            return {"ok": False, "reason": "Demo signal is disabled on live / real-money accounts"}
        if self.risk.killed:
            return {"ok": False, "reason": "Kill switch active"}
        sym = symbol if symbol in self.specs else self.config.instruments.symbols[0]
        spec = self.specs[sym]
        tick = self.ticks.get(sym)
        if tick is None:
            return {"ok": False, "reason": "No tick data yet"}
        bars = list(self.bars.get(sym, ()))
        side = Side.BUY if not bars or bars[-1].close >= bars[-1].open else Side.SELL
        atr_est = (bars[-1].high - bars[-1].low) * 1.5 if bars else spec.point * 120
        atr_est = max(atr_est, spec.point * 40)
        entry = tick.ask if side == Side.BUY else tick.bid
        sl = round(entry - 1.4 * atr_est if side == Side.BUY else entry + 1.4 * atr_est, spec.digits)
        tp = round(entry + 2.2 * atr_est if side == Side.BUY else entry - 2.2 * atr_est, spec.digits)
        cmd = OrderCommand(
            action=OrderAction.OPEN,
            symbol=sym,
            broker_symbol=spec.broker_symbol,
            side=side,
            volume=max(spec.volume_min, 0.10),
            sl=sl,
            tp=tp,
            magic=self.config.instruments.magic_number,
            strategy_id="liquidity_sweep",
            expected_price=entry,
            expires_at_ms=utc_now_ms() + 4000,
        )
        ok = self.order_sm.enqueue(
            cmd,
            strategy_id="liquidity_sweep",
            regime=self.regimes.get(sym, MarketRegime.RANGING),
            ml_confidence=0.72,
            dl_confidence=0.0,
            bandit_weight=0.25,
            spread_at_entry=tick.spread_points,
        )
        if ok:
            self.readiness[sym] = 96
            await self._log_decision(
                DecisionEvent(
                    symbol=sym,
                    category="EXEC",
                    tag="DEMO SIGNAL",
                    strategy_id="liquidity_sweep",
                    side=side.value,
                    message=f"Operator triggered {side.value} {cmd.volume} lot @ {entry} (SL {sl} / TP {tp})",
                )
            )
        return {"ok": ok, "client_order_id": cmd.client_order_id}

    def get_live_state_snapshot(self) -> dict[str, Any]:
        now_ms = utc_now_ms()
        stale_sec = round((now_ms - self.last_bridge_sync_ms) / 1000.0, 1) if self.last_bridge_sync_ms else 999.0
        radar = []
        for sym in self.config.instruments.symbols:
            tk = self.ticks.get(sym)
            spec = self.specs.get(sym, DEFAULT_SPECS["XAUUSD"])
            b_list = list(self.bars.get(sym, ()))
            last_bars = [b.model_dump() for b in b_list[-110:]]
            atr_approx = max((b_list[-1].high - b_list[-1].low), spec.point * 25) if b_list else spec.point * 50
            sp_atr_pct = round(((tk.spread_points * spec.point) / atr_approx) * 100.0, 1) if tk else 0.0
            radar.append(
                {
                    "symbol": sym,
                    "digits": spec.digits,
                    "point": spec.point,
                    "bid": tk.bid if tk else 0.0,
                    "ask": tk.ask if tk else 0.0,
                    "spread_points": tk.spread_points if tk else 0.0,
                    "spread_atr_pct": min(99.0, sp_atr_pct),
                    "regime": self.regimes.get(sym, MarketRegime.RANGING).value,
                    "readiness": self.readiness.get(sym, 30),
                    "buy_pressure": self.buy_pressure.get(sym, 50),
                    "shield": self.shield_status.get(sym, "CLEAR"),
                    "ichi_m15": self.ichi_scores.get(sym, 0),
                    "bars": last_bars,
                }
            )

        return {
            "server_time_ms": now_ms,
            "trading_mode": self.config.app.trading_mode.value,
            "champion_version": self.gate.active_snapshot.version_id,
            "auto_promote": False,
            "paused": self.risk.paused,
            "killed": self.risk.killed,
            "kill_reason": self.kill_state.reason if self.risk.killed else "",
            "live_trading_enabled": self.env.allow_live_trading,
            "entry_block_reason": self.entry_block_reason(),
            "evolution_running": self.evolution_running,
            "bridge_connected": stale_sec < 6.0,
            "bridge_stale_sec": stale_sec,
            "bridge_latency_ms": self.bridge_latency_ms,
            "ticks_per_sec": self.ticks_per_sec,
            "scans_count": self.scans_count,
            "active_thought": self.active_thought,
            "account": self.account.model_dump(),
            "shadow_equity": self.shadow_equity,
            "shadow_raw_equity": self.shadow_raw_equity,
            "paper": self.paper_snapshot(),
            "hard_guard": self.hard_guard.model_dump(),
            "radar": radar,
            "positions": [p.model_dump(mode="json") for p in self.open_positions],
            "decisions": [d.model_dump(mode="json") for d in list(self.recent_decisions)[:40]],
            "active_challenger": self.gate.active_challenger.model_dump(mode="json") if self.gate.active_challenger else None,
            "manual_shield_override": self.shields.manual_shock_override,
        }

    async def broadcast_state(self) -> None:
        if not self.ws_clients:
            return
        payload = self.get_live_state_snapshot()
        dead = []
        for ws in list(self.ws_clients):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.ws_clients.discard(ws)
