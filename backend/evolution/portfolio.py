"""Chronological, shared-capital M1 portfolio research using the existing replay primitives.

Not a broker-certified margin model. All books see the same observations and proposals;
only the selected book's past outcomes affect its admission and equity.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import math

from backend.core.models import Side
from backend.engine.filters import FilterLearner, decide
from backend.evolution.meta_labeler import predict_style_action
from backend.evolution.experience_integrity import fingerprint
from backend.features import ichimoku
from backend.features.daylevels import prev_day_series
from backend.features.htf import alignment, htf_bias_series, session_of
from backend.risk.shields import MarketShields
from backend.strategies.registry import StrategySuite

# Explicit, fixed research assumptions, not inferred broker leverage.
MARGIN_PROXY_LEVERAGE = 20.0
MARGIN_CAP_FRACTION = .50
TOTAL_RISK_CAP_FRACTION = .01
TOTAL_DD_LIMIT_PCT = 10.0
DAY_SECONDS = 86_400


def _daily_sharpe(values):
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    deviation = math.sqrt(variance)
    return (mean / deviation) * math.sqrt(252) if deviation > 1e-12 else 0.0


def _trade_metrics(trades, initial_equity):
    n = len(trades)
    if not n:
        return {"total_trades": 0, "net_money": 0.0, "profit_factor": None, "win_rate": 0.0,
                "sharpe_ratio": None, "max_drawdown_pct": 0.0, "expected_r": None,
                "realized_r": None, "prediction_mae_r": None,
                "transaction_costs": {"commission": 0.0, "spread": 0.0, "slippage": 0.0}}
    profits = [max(0.0, float(trade["net_money"])) for trade in trades]
    losses = [max(0.0, -float(trade["net_money"])) for trade in trades]
    daily_profit = defaultdict(float)
    by_day = sorted(trades, key=lambda trade: int(trade.get("close_time_utc", 0)))
    for trade in by_day:
        daily_profit[int(trade.get("close_time_utc", 0)) // DAY_SECONDS] += float(trade["net_money"])
    day_returns = [daily_profit[day] / max(initial_equity, 1e-12)
                   for day in range(min(daily_profit), max(daily_profit) + 1)]
    equity = peak = float(initial_equity)
    max_dd = 0.0
    for trade in by_day:
        equity += float(trade["net_money"])
        peak = max(peak, equity)
        max_dd = max(max_dd, 100.0 * (peak - equity) / max(peak, 1e-12))
    predicted = [float(trade["expected_net_r"]) for trade in trades
                 if trade.get("expected_net_r") is not None]
    realized = [float(trade["net_r"]) for trade in trades]
    errors = [abs(float(trade["expected_net_r"]) - float(trade["net_r"])) for trade in trades
              if trade.get("expected_net_r") is not None]
    gross_profit, gross_loss = sum(profits), sum(losses)
    costs = {name: sum(float(trade.get("estimated_costs", {}).get(name, 0.0)) for trade in trades)
             for name in ("commission", "spread", "slippage")}
    return {
        "total_trades": n, "net_money": sum(float(trade["net_money"]) for trade in trades),
        "profit_factor": gross_profit / gross_loss if gross_loss > 0 else None,
        "win_rate": sum(float(trade["net_money"]) > 0 for trade in trades) / n,
        "sharpe_ratio": _daily_sharpe(day_returns), "max_drawdown_pct": max_dd,
        "expected_r": sum(predicted) / len(predicted) if predicted else None,
        "realized_r": sum(realized) / n,
        "prediction_mae_r": sum(errors) / len(errors) if errors else None,
        "transaction_costs": costs,
    }


class PortfolioBook:
    def __init__(self, name, equity):
        self.name = name
        self.initial = self.balance = self.peak = self.equity = equity
        self.day_start = equity
        self.day = None
        self.daily_locked = self.total_locked = False
        self.liquidate = set()
        self.positions = {}
        self.closed = []
        self.rejections = Counter()
        self.entries = Counter()
        self.dd = self.daily_dd = self.max_margin = self.max_risk = 0.
        self.gaps = self.loss_streak = self.cooldown_until = 0
        self.max_positions = self.max_usd = 0
        self.daily_equity = {}

    def begin_day(self, now):
        if self.day != now // 86400:
            self.day = now // 86400
            self.day_start = self.equity
            self.daily_equity.setdefault(self.day, self.equity)
            self.daily_locked = False

    def mark(self, now, config):
        self.begin_day(now)
        self.equity = self.balance + sum(p["mark"] for p in self.positions.values())
        self.daily_equity[self.day] = self.equity
        self.peak = max(self.peak, self.equity)
        self.dd = max(self.dd, 100 * (self.peak - self.equity) / self.peak)
        daily = 100 * (self.day_start - self.equity) / max(self.day_start, 1e-9)
        self.daily_dd = max(self.daily_dd, daily)
        if daily >= config.risk.max_daily_drawdown_pct:
            self.daily_locked = True
        if self.dd >= TOTAL_DD_LIMIT_PCT:
            self.total_locked = True
        if self.daily_locked or self.total_locked:
            self.liquidate.update(self.positions)
        self.max_positions = max(self.max_positions, len(self.positions))
        self.max_usd = max(self.max_usd, sum("USD" in s for s in self.positions))
        self.max_margin = max(self.max_margin, sum(p["margin"] for p in self.positions.values()))
        self.max_risk = max(self.max_risk, sum(p["plan"].estimated_loss for p in self.positions.values()))

    def settle(self, symbol, outcome, now, config):
        p = self.positions.pop(symbol)
        self.liquidate.discard(symbol)
        self.balance += outcome["net_money"]
        self.closed.append({"symbol": symbol, "style": p["style"], "open_time_utc": p["opened"],
                            "strategy_id": p["signal"].strategy_id, "regime": p["signal"].regime.value,
                            "side": p["signal"].side.value, "model_dataset_id": p.get("model_dataset_id"),
                            "expected_net_r": p.get("expected_net_r"), "estimated_costs": p["estimated_costs"],
                            "planned_loss": p["plan"].estimated_loss, "volume": p["plan"].volume, **outcome})
        self.loss_streak = self.loss_streak + 1 if outcome["net_money"] < 0 else 0
        if self.loss_streak >= config.risk.consecutive_loss_limit:
            self.cooldown_until = now + config.risk.consecutive_loss_cooldown_min * 60
            self.loss_streak = 0

    def admit(self, symbol, candidate, sig, spec, quote, now, config, commission, slip,
              spread_px=0.0, expected_net_r=None):
        if self.daily_locked or self.total_locked or self.liquidate or self.equity <= 0:
            return "DRAWDOWN_OR_LIQUIDATION"
        if now < self.cooldown_until:
            return "LOSS_COOLDOWN"
        if symbol in self.positions:
            return "SYMBOL_ALREADY_OPEN"
        if len(self.positions) >= config.risk.max_concurrent_positions:
            return "MAX_POSITIONS"
        if "USD" in symbol and sum("USD" in s for s in self.positions) >= config.risk.max_usd_correlated_positions:
            return "USD_CORRELATION_CAP"
        plan = candidate["plan"]
        if plan.estimated_loss > self.equity * config.risk.max_risk_pct / 100:
            return "PER_TRADE_RISK"
        if sum(p["plan"].estimated_loss for p in self.positions.values()) + plan.estimated_loss > self.equity * TOTAL_RISK_CAP_FRACTION:
            return "AGGREGATE_RISK"
        # Account-currency sensitivity proxy, not MT5 OrderCalcMargin.
        margin = plan.entry / spec.tick_size * spec.tick_value * plan.volume / MARGIN_PROXY_LEVERAGE
        if not math.isfinite(margin) or margin <= 0:
            return "MARGIN_UNKNOWN"
        if sum(p["margin"] for p in self.positions.values()) + margin > self.equity * MARGIN_CAP_FRACTION:
            return "MARGIN_PROXY_CAP"
        pos = {"signal": sig, "plan": plan, "style": candidate["style"], "sl": plan.sl,
               "peak": 0., "held": 0, "opened": now, "margin": margin, "last_close": now,
               "mark": 0., "stale": False, "model_dataset_id": candidate.get("model_dataset_id"),
               "expected_net_r": expected_net_r,
               "estimated_costs": {
                   "commission": commission * plan.volume,
                   "spread": spread_px / spec.tick_size * spec.tick_value * plan.volume,
                   "slippage": 2.0 * slip * spec.point / spec.tick_size * spec.tick_value * plan.volume,
               }}
        pos["mark"] = mark_money(pos, quote, spec, commission, slip)
        self.positions[symbol] = pos
        self.entries[candidate["style"]] += 1
        self.mark(now, config)
        return None

    def report(self):
        wins = sum(max(0., x["net_money"]) for x in self.closed)
        losses = sum(max(0., -x["net_money"]) for x in self.closed)
        equity_curve = [{"day_utc": day, "equity": value}
                        for day, value in sorted(self.daily_equity.items())]
        daily_returns = []
        previous = self.initial
        for point in equity_curve:
            daily_returns.append((point["equity"] - previous) / max(previous, 1e-12))
            previous = point["equity"]
        fields = ("symbol", "strategy_id", "regime", "style")
        grouped = defaultdict(list)
        for trade in self.closed:
            grouped[tuple(trade[field] for field in fields)].append(trade)
        by_dimension = [
            {**dict(zip(fields, key, strict=True)), **_trade_metrics(trades, self.initial)}
            for key, trades in sorted(grouped.items())
        ]
        expected_rows = [x for x in self.closed if x.get("expected_net_r") is not None]
        return {"closed_trades": len(self.closed), "entries": dict(self.entries), "rejections": dict(self.rejections),
                "balance": self.balance, "end_marked_equity": self.equity, "net_money": self.equity-self.initial,
                "realized_money": self.balance-self.initial, "open_positions": len(self.positions),
                "max_drawdown_pct": self.dd, "max_daily_drawdown_pct": self.daily_dd,
                "max_reserved_risk_money": self.max_risk, "max_margin_proxy_money": self.max_margin,
                "max_positions": self.max_positions, "max_usd_positions": self.max_usd,
                "data_gaps_with_exposure": self.gaps, "total_dd_locked": self.total_locked,
                "profit_factor": wins/losses if losses else None, "gross_profit": wins, "gross_loss": losses,
                "win_rate": sum(x["net_money"] > 0 for x in self.closed) / len(self.closed) if self.closed else 0.0,
                "sharpe_ratio": _daily_sharpe(daily_returns), "equity_curve": equity_curve,
                "by_dimension": by_dimension,
                "expected_r": (sum(x["expected_net_r"] for x in expected_rows) / len(expected_rows)
                               if expected_rows else None),
                "realized_r": (sum(x["net_r"] for x in self.closed) / len(self.closed) if self.closed else None),
                "prediction_mae_r": (sum(abs(x["expected_net_r"] - x["net_r"]) for x in expected_rows) /
                                     len(expected_rows) if expected_rows else None),
                "transaction_costs": {name: sum(float(x["estimated_costs"].get(name, 0.0)) for x in self.closed)
                                      for name in ("commission", "spread", "slippage")},
                "trade_log": self.closed}


def mark_money(pos, closing_quote, spec, commission, slip):
    plan = pos["plan"]
    sign = 1 if pos["signal"].side == Side.BUY else -1
    return (sign * (closing_quote-plan.entry)/spec.tick_size * spec.tick_value
            - commission - slip*spec.point/spec.tick_size*spec.tick_value) * plan.volume


def run_portfolio(backtester, bars_map, config, specs, model, *, start_utc, cutoff_utc, model_schedule=None):
    if not model.trained or not 0 < start_utc < cutoff_utc:
        raise ValueError("Portfolio requires a trained model and forward period")
    schedule = sorted(model_schedule or [], key=lambda row: row["start_utc"])
    if any(not row["model"].trained or row["start_utc"] >= row["cutoff_utc"] for row in schedule):
        raise ValueError("Invalid walk-forward model schedule")
    if any(a["cutoff_utc"] > b["start_utc"] for a, b in zip(schedule, schedule[1:])):
        raise ValueError("Overlapping walk-forward model schedule")
    equity = backtester.initial_equity
    if not math.isfinite(equity) or equity <= 0:
        raise ValueError("Invalid portfolio equity")
    if not (0 < config.risk.max_risk_pct <= 100 and 0 < config.risk.max_daily_drawdown_pct <= 100):
        raise ValueError("Invalid risk limits")
    offset = backtester.server_offset_sec
    books = {name: PortfolioBook(name, equity) for name in ("shared", "normal", "hitrun", "no_trade")}
    opens, closes = defaultdict(list), defaultdict(list)
    contexts = {}
    inputs = {}
    phases = set()
    # No use of post-cutoff bars, including future spread.
    for symbol in sorted(bars_map):
        if symbol not in specs:
            raise ValueError("Missing broker specification: " + symbol)
        spec = specs[symbol]
        bars = [b for b in bars_map[symbol] if b.timestamp+60-offset < cutoff_utc]
        phases.update(b.timestamp % 60 for b in bars)
        if len(phases) > 1:
            raise ValueError("Portfolio requires a common M1 timestamp grid")
        if any(b.symbol != symbol or b.timeframe != "M1" for b in bars) or any(a.timestamp >= b.timestamp for a,b in zip(bars,bars[1:])):
            raise ValueError("Invalid M1 series")
        if any(not all(math.isfinite(v) for v in (b.open,b.high,b.low,b.close,b.spread_points))
               or b.spread_points < 0 or not 0 < b.low <= min(b.open,b.close) <= max(b.open,b.close) <= b.high for b in bars):
            raise ValueError("Invalid OHLC/spread")
        if min(spec.tick_size, spec.tick_value, spec.point) <= 0:
            raise ValueError("Invalid execution specification")
        comm = spec.commission_per_lot if config.paper.commission_per_lot is None else config.paper.commission_per_lot
        slip = backtester.slippage_points if config.paper.slippage_points is None else config.paper.slippage_points
        if not all(math.isfinite(v) and v >= 0 for v in (comm, slip)):
            raise ValueError("Invalid costs")
        contexts[symbol] = (bars, spec, comm, slip, htf_bias_series(bars,15), htf_bias_series(bars,60),
                            ichimoku.htf_score_series(bars,15), prev_day_series(bars))
        inputs[symbol] = {"hash": fingerprint([b.model_dump(mode="json") for b in bars]),
                          "bars": len(bars), "spec": spec.model_dump(mode="json")}
        for j,b in enumerate(bars):
            t = b.timestamp-offset
            if t >= start_utc:
                opens[t].append((symbol,j))
                closes[t+60].append((symbol,j))
    # Historical news snapshot is not available: deliberately omit calendar, report the limitation.
    shield_cfg = config.shields.model_copy(update={"news_blackout_enabled": False})
    shields = MarketShields(shield_cfg)
    suite = StrategySuite.from_config(config)
    learner = FilterLearner(min_samples=config.filters.min_samples)
    coverage = Counter()
    times = sorted(set(opens)|set(closes))
    for now in times:
        closing = sorted(closes.get(now, []))
        opening = sorted(opens.get(now, []))
        for book in books.values():
            book.begin_day(now)
        # First finish all completed bars, then consider fresh opens. Never release
        # capital from a future close to fund an earlier entry.
        for book in books.values():
            # Conservative adverse marks before recognizing any same-minute exits;
            # joint lows/highs need not have occurred simultaneously.
            for symbol,j in closing:
                p = book.positions.get(symbol)
                if p is None:
                    continue
                bars,spec,comm,slip,*_ = contexts[symbol]
                b = bars[j]
                spread = bars[j-1].spread_points*spec.point
                adverse = b.low if p["signal"].side == Side.BUY else b.high+spread
                p["mark"] = mark_money(p, adverse, spec, comm, slip)
            book.mark(now,config)
            for symbol,j in closing:
                p = book.positions.get(symbol)
                if p is None:
                    continue
                bars,spec,comm,slip,*_ = contexts[symbol]
                b=bars[j]
                spread=bars[j-1].spread_points*spec.point
                result=backtester._position_bar(p,b,spread,spec,config,comm,slip)
                if result:
                    book.settle(symbol,result,now,config)
                else:
                    q=b.close if p["signal"].side==Side.BUY else b.close+spread
                    p["mark"]=mark_money(p,q,spec,comm,slip)
                    p["last_close"]=now
            book.mark(now,config)
        present = {s for s,_ in opening}
        completed = {s for s,_ in closing}
        for book in books.values():
            for symbol,p in book.positions.items():
                # An absent next bar while a position is open is not a flat quote.
                if symbol in completed and symbol not in present and now < times[-1] and not p["stale"]:
                    p["stale"]=True
                    book.gaps+=1
                    book.liquidate.add(symbol)
            # Refresh all opening marks before evaluating any new entries.
            for symbol,j in opening:
                p=book.positions.get(symbol)
                if p is None:
                    continue
                bars,spec,comm,slip,*_=contexts[symbol]
                spread=bars[j-1].spread_points*spec.point
                q=bars[j].open if p["signal"].side==Side.BUY else bars[j].open+spread
                p["mark"]=mark_money(p,q,spec,comm,slip)
                if now != p["last_close"] and not p["stale"]:
                    p["stale"]=True
                    book.gaps+=1
                    book.liquidate.add(symbol)
            book.mark(now,config)
            for symbol,j in opening:
                p=book.positions.get(symbol)
                if p is None:
                    continue
                bars,spec,comm,slip,*_=contexts[symbol]
                verdict=shields.evaluate(symbol,bars[j-1].spread_points,datetime.fromtimestamp(now,timezone.utc))
                if symbol in book.liquidate or verdict.should_flatten:
                    sign=1 if p["signal"].side==Side.BUY else -1
                    q=bars[j].open+(bars[j-1].spread_points*spec.point if sign==-1 else 0.)
                    reason="DATA_GAP" if p["stale"] else "FRIDAY_FLATTEN" if verdict.should_flatten else "DD_FLATTEN"
                    outcome=backtester._position_close(p,q-sign*slip*spec.point,reason,now,spec,comm)
                    book.settle(symbol,outcome,now,config)
            book.mark(now,config)
        for symbol,j in opening:
            bars,spec,comm,slip,m15,h1,ichi,days=contexts[symbol]
            if j<49 or bars[j].timestamp != bars[j-1].timestamp+60:
                coverage["no_contiguous_setup"]+=1
                continue
            i=j-1
            prev=bars[i]
            shields.record_spread(symbol,prev.spread_points)
            setup=backtester._scan_setup(symbol,bars,i,config,spec,suite,m15,h1,ichi,days)
            if setup is None:
                continue
            sig,assess,spread,_,_,base=setup
            coverage["setups"]+=1
            shields.record_bar_for_shock(symbol,prev,assess.indicators.atr14,now)
            verdict=shields.evaluate(symbol,prev.spread_points,datetime.fromtimestamp(now,timezone.utc))
            if not verdict.allowed:
                coverage[verdict.reason_code]+=1
                continue
            flt=config.filters
            sign=1 if sig.side==Side.BUY else -1
            block=decide(learner,htf_mode=flt.htf_mode,htf_timeframe=flt.htf_timeframe,
                         session_mode=flt.session_mode,blocked_sessions=flt.blocked_sessions,
                         m15=alignment(sign,m15[i]),h1=alignment(sign,h1[i]),session=session_of(prev.timestamp,offset),
                         ichimoku_mode=flt.ichimoku_mode,ichi=sign*ichi[i],ichi_threshold=flt.ichimoku_threshold,
                         strategy_id=sig.strategy_id,regime=sig.regime.value,
                         trend_strategies_require_htf=flt.trend_strategies_require_htf,
                         block_breakout_in_ranging=flt.block_breakout_in_ranging)
            if block.code:
                coverage[block.code]+=1
                continue
            bid,ask=bars[j].open,bars[j].open+spread
            candidates=backtester.style_candidates(sig,assess.indicators.atr14,base,bid,ask,spread,spec,config,comm,slip)
            if not candidates:
                coverage["pair_infeasible"]+=1
                continue
            coverage["eligible"]+=1
            active_model = model
            if schedule:
                active_model = next((row["model"] for row in schedule
                                     if row["start_utc"] <= now < row["cutoff_utc"]), None)
                if active_model is None:
                    coverage["outside_model_schedule"] += 1
                    continue
            action=predict_style_action(active_model,candidates)
            by_style={c["style"]:c for c in candidates}
            for name,book in books.items():
                style=action["action"] if name=="shared" else name
                if style=="no_trade":
                    book.rejections["NO_TRADE"]+=1
                    continue
                q=bid if sig.side==Side.BUY else ask
                candidate = dict(by_style[style])
                candidate["model_dataset_id"] = active_model.dataset_id if name == "shared" else None
                expected = action.get("scores", {}).get(style, {}).get("expected_r")
                reason=book.admit(symbol,candidate,sig,spec,q,now,config,comm,slip,
                                  spread_px=spread, expected_net_r=expected)
                if reason:
                    book.rejections[reason]+=1
    reports={name:book.report() for name,book in books.items()}
    shared=reports["shared"]
    # Point-estimate research gate; never execution authority.
    checks={"enough_closed_trades": shared["closed_trades"]>=config.evolution.oos_min_trades,
            "beats_all_baselines": shared["net_money"]>max(reports[k]["net_money"] for k in ("normal","hitrun","no_trade")),
            "drawdown": shared["max_drawdown_pct"]<=config.evolution.oos_max_drawdown_pct,
            "profit_factor": shared["gross_profit"]>0 and (shared["gross_loss"]==0 or shared["profit_factor"]>=config.evolution.oos_min_profit_factor),
            "all_books_observed": all(v["data_gaps_with_exposure"]==0 and v["open_positions"]==0 for v in reports.values())}
    report={"status":"PORTFOLIO_RESEARCH_PASS" if all(checks.values()) else "PORTFOLIO_RESEARCH_REJECTED",
            "activation_allowed":False,"checks":checks,"books":reports,"coverage":dict(coverage),
            "start_utc":start_utc,"cutoff_utc":cutoff_utc,"train_dataset_id":model.dataset_id,
            "reference_equity":equity,"server_offset_sec":offset,"input":inputs,
            "policy_config":config.model_dump(mode="json"),
            "model_schedule":[{"start_utc":row["start_utc"],"cutoff_utc":row["cutoff_utc"],
                               "model_dataset_id":row["model"].dataset_id} for row in schedule],
            "assumptions":{"margin_proxy_leverage":MARGIN_PROXY_LEVERAGE,"margin_cap_fraction":MARGIN_CAP_FRACTION,
                           "total_risk_cap_fraction":TOTAL_RISK_CAP_FRACTION,"total_dd_limit_pct":TOTAL_DD_LIMIT_PCT,
                           "slippage_points_default":backtester.slippage_points},
            "limitations":["M1 stop-first; joint adverse extrema are conservative, not synchronized tick drawdown",
                           "fixed reference-equity plans; current-equity admission limits, not compounding sizing",
                           "margin proxy, not broker margin; no swaps or historical news snapshot",
                           "auto filters cold-start; shock/spread sampled on eligible M1 context",
                           "stable alphabetical admission at simultaneous opens; unfinished exposure marked, not force-settled"]}
    report["report_id"]=fingerprint(report)
    return report
