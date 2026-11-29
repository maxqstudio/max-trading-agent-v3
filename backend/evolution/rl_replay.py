"""Offline adaptive-policy laboratory. No broker, network or Champion write path."""
from collections import Counter, deque
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
import platform
from importlib.metadata import version

from backend.core.models import AccountState, MarketRegime, RLExitAction, Side, TradeSignal
from backend.engine.exit_policy import ProfitLock, evaluate
from backend.engine.hitrun_stop import HitRunArm, HitRunPlan, authorize_plan, floor_volume, money_per_price, plan_stop
from backend.engine.filters import decide
from backend.evolution.experience_integrity import FEATURE_SCHEMA, fingerprint, opportunity_id
from backend.evolution.replay_market import ReplayMarket
from backend.evolution.replay_metrics import empty_metrics, record_metrics, report_metrics
from backend.evolution.replay_policies import ReplayPolicies
from backend.evolution.rl_exit_agent import ExitTransition
from backend.features.htf import alignment, htf_bias_series, session_of
from backend.features import ichimoku
from backend.features.daylevels import prev_day_series
from backend.features.regime import classify_regime
from backend.risk.manager import PortfolioRiskManager
from backend.risk.shields import MarketShields
from backend.strategies.registry import StrategySuite

REPLAY_VERSION = 3


class HistoricalRLReplay:
    def __init__(self, config, bars, specs, *, seed=42, mode="TRAIN", baseline=None,
                 ticks=None, news_events=(), slippage_points=2., exploration=.1):
        if mode not in ("TRAIN", "VALIDATION") or not 0 <= exploration <= 1 or not math.isfinite(slippage_points) or slippage_points < 0:
            raise ValueError("Invalid replay settings")
        self.config = config.model_copy(deep=True)
        if not math.isfinite(self.config.paper.start_equity) or self.config.paper.start_equity <= 0:
            raise ValueError("Replay requires positive initial capital")
        self.market = ReplayMarket(bars, deepcopy(specs), ticks)
        self.specs = self.market.specs
        for spec in self.specs.values():
            values = (spec.tick_size, spec.tick_value, spec.point, spec.volume_min, spec.volume_step, spec.volume_max)
            if not all(math.isfinite(v) and v > 0 for v in values) or spec.volume_max < spec.volume_min:
                raise ValueError("Replay needs positive broker specification")
            if self.config.paper.commission_per_lot is not None:
                spec.commission_per_lot = self.config.paper.commission_per_lot
            if not math.isfinite(spec.commission_per_lot) or spec.commission_per_lot < 0:
                raise ValueError("Replay needs finite nonnegative commission")
        self.seed, self.mode = seed, mode
        self.slippage = slippage_points
        self.exploration = exploration
        self.news = deepcopy(list(news_events))
        self.initial_policy = ReplayPolicies(self.config, seed, baseline).snapshot()
        self.manifest = dict(version=REPLAY_VERSION, market=self.market.manifest, config=self.config.model_dump(mode="json"),
            runtime={"python": platform.python_version(), "numpy": version("numpy"), "pydantic": version("pydantic")},
            feature_schema=FEATURE_SCHEMA, exit_state_schema="r4:bars3:regime3:dl2-v1",
            specs={s: spec.model_dump(mode="json") for s, spec in sorted(self.specs.items())}, seed=seed,
            mode=mode, initial_policy=self.initial_policy, news=self.news, slippage_points=slippage_points,
            exploration=exploration, reward={"adverse_increment": .1, "drawdown_increment": .1,
                                           "exposure_per_minute": .001, "invalid_action": .1},
            q_discount=.95, inference="quant strategy + neutral ML sizing p=0.5; no DL/ML/LLM inference",
            decision_cadence_ms=60000, discount_period_ms=60000,
            account_assumption="independent per-symbol research accounts; no portfolio eligibility claim")
        self.run_id = fingerprint(self.manifest)
        self.suite = StrategySuite.from_config(self.config)
        self.context = {s: dict(m15=htf_bias_series(bs, 15), h1=htf_bias_series(bs, 60),
                               ichi=ichimoku.htf_score_series(bs, 15), previous_day=prev_day_series(bs))
                        for s, bs in self.market.bars.items()}

    def initial_state(self):
        return dict(policy=deepcopy(self.initial_policy), books={}, pending={}, scanned={}, accounts={},
                    spreads={}, shocks={}, completed=False, counts={}, net_money=0., trades=0, metrics=empty_metrics())

    def run(self, store, *, max_events=None):
        if max_events is not None and max_events < 0:
            raise ValueError("Event batch cannot be negative")
        manifest, cursor, state = store.start(self.run_id, self.manifest, self.initial_state())
        if manifest != self.manifest or not 0 <= cursor <= len(self.market.events):
            raise ValueError("Replay checkpoint does not match the dataset/configuration")
        end = len(self.market.events) if max_events is None else min(len(self.market.events), cursor + max_events)
        for index in range(cursor, end):
            state, events = self.step(state, index)
            store.checkpoint(self.run_id, index, state, events)
            # Use the same serialization boundary on uninterrupted and resumed runs.
            state = json.loads(json.dumps(state, sort_keys=True, allow_nan=False))
        return self.report(state, end)

    def report(self, state, cursor):
        return dict(run_id=self.run_id, mode=self.mode, completed=state["completed"], cursor=cursor,
                    trades=state["trades"], net_money=state["net_money"], counts=state["counts"],
                    policy_hash=fingerprint(state["policy"]), evidence="INSUFFICIENT_EVIDENCE",
                    candidate_status="OFFLINE_ONLY", market=self.market.manifest["modes"], **report_metrics(state["metrics"]))

    def _shields(self, state):
        shield = MarketShields(self.config.shields)
        shield._news_events = deepcopy(self.news)  # Historical calendar snapshot, never today's mutable file.
        shield._spread_history = {s: deque(v, maxlen=120) for s, v in state["spreads"].items()}
        shield._shock_until_ts = dict(state["shocks"])
        return shield

    def step(self, previous, index):
        state = deepcopy(previous)
        event = self.market.events[index]
        symbol, spec = event["symbol"], self.specs[event["symbol"]]
        policies = ReplayPolicies(self.config, self.seed, state["policy"])
        shield = self._shields(state)
        spread_points = event["spread"] / spec.point
        shield.record_spread(symbol, spread_points)
        now = event["time_ms"] // 1000
        account = state["accounts"].setdefault(symbol, dict(balance=self.config.paper.start_equity,
            day="", day_start=self.config.paper.start_equity, losses=0, cooldown=0, peak=self.config.paper.start_equity))
        day = datetime.fromtimestamp(event["start_ms"] / 1000, timezone.utc).date().isoformat()
        if account["day"] != day:
            account.update(day=day, day_start=account["balance"])
        events = []
        pending = state["pending"].pop(symbol, None)
        if pending:
            self._open(state, pending, event, shield, policies, events)
        positions = state["books"].get(symbol, [])
        keep = []
        for position in positions:
            closed = self._advance(position, event, policies, account, events, bool(event.get("last")))
            if not closed:
                keep.append(position)
            elif position["account_role"]:
                account["balance"] += position["net_money"]
                account["peak"] = max(account["peak"], account["balance"])
                account["losses"] = account["losses"] + 1 if position["net_money"] < 0 else 0
                if account["losses"] >= self.config.risk.consecutive_loss_limit:
                    account["cooldown"] = now + self.config.risk.consecutive_loss_cooldown_min * 60
                state["net_money"] += position["net_money"]
                state["trades"] += 1
                record_metrics(state["metrics"], net=position["net_money"], pnl_r=position["value_r"],
                    initial_risk=position["initial_risk_money"], costs=position["total_cost_money"])
        state["books"][symbol] = keep
        bars, end = self.market.closed_bars(event)
        if bars and end != state["scanned"].get(symbol):
            state["scanned"][symbol] = end
            assessment = classify_regime(bars)
            if assessment:
                shield.record_bar_for_shock(symbol, bars[-1], assessment.indicators.atr14, now)
                if not any(p["account_role"] for p in keep) and not event.get("last"):
                    self._scan(state, event, bars, assessment, policies, shield, events)
        state["spreads"] = {s: list(v) for s, v in shield._spread_history.items()}
        state["shocks"] = dict(shield._shock_until_ts)
        if self.mode == "TRAIN":
            state["policy"] = policies.snapshot()
        state["completed"] = index + 1 == len(self.market.events)
        counts = Counter(state["counts"])
        counts.update(e["kind"] for e in events)
        state["counts"] = dict(counts)
        return state, events

    def _scan(self, state, event, bars, assessment, policies, shield, events):
        symbol = event["symbol"]
        verdict = shield.evaluate(symbol, event["spread"] / self.specs[symbol].point,
                                  datetime.fromtimestamp(event["time_ms"] / 1000, timezone.utc))
        if not verdict.allowed:
            events.append(dict(kind="BLOCK", symbol=symbol, reason=verdict.reason_code))
            return
        context_index = state["scanned"][symbol] - 1
        history = self.context[symbol]
        m15, h1 = history["m15"][context_index], history["h1"][context_index]
        previous_day = history["previous_day"][context_index]
        signals = self.suite.scan_all(symbol, bars, assessment.indicators, assessment.regime,
                                     context={"prev_day": previous_day, "htf_m15": m15, "htf_h1": h1})
        if not signals:
            return
        bandit = policies.bandit if self.mode == "TRAIN" else deepcopy(policies.bandit)
        weights = bandit.get_weights(symbol, assessment.regime, explore=self.mode == "TRAIN")
        signal = max(signals, key=lambda s: s.confidence * weights.get(s.strategy_id, 0.))
        sign = 1 if signal.side == Side.BUY else -1
        context = dict(m15=alignment(sign, m15), h1=alignment(sign, h1),
                       session=session_of(bars[-1].timestamp), ichi=int(sign * history["ichi"][context_index]))
        if self.mode == "VALIDATION":
            f = self.config.filters
            decision = decide(policies.filters, htf_mode=f.htf_mode, htf_timeframe=f.htf_timeframe,
                session_mode="on" if self.config.shields.preferred_sessions_only and f.session_mode == "off" else f.session_mode,
                blocked_sessions=f.blocked_sessions, m15=context["m15"],
                h1=context["h1"], session=context["session"], ichimoku_mode=f.ichimoku_mode, ichi=context["ichi"],
                ichi_threshold=f.ichimoku_threshold, strategy_id=signal.strategy_id, regime=signal.regime.value,
                trend_strategies_require_htf=f.trend_strategies_require_htf, block_breakout_in_ranging=f.block_breakout_in_ranging)
            if decision.code:
                events.append(dict(kind="BLOCK", symbol=symbol, reason=decision.code))
                return
        h = self.config.paper.hit_run
        default_arm = HitRunArm(h.sl_atr_mult, h.time_stop_bars)
        style = policies.styles.choose(symbol, signal.regime.value).style if self.mode == "VALIDATION" and self.config.exits.adaptive else "normal"
        arm = policies.tuner.choose(symbol, signal.regime.value, default_arm).arm if self.mode == "VALIDATION" and h.adaptive else default_arm
        state["pending"][symbol] = dict(signal=signal.model_dump(mode="json"),
            decision_ms=event["time_ms"], opportunity=opportunity_id(symbol, signal.strategy_id,
                signal.side.value, bars[-1].timestamp), weight=weights.get(signal.strategy_id, .25),
            context=context, selected_style=style, selected_arm=arm.key)

    def _open(self, state, pending, event, shield, policies, events):
        symbol, spec = event["symbol"], self.specs[event["symbol"]]
        if event["start_ms"] < pending["decision_ms"]:
            raise ValueError("Replay fill precedes the decision")
        if event["start_ms"] - pending["decision_ms"] > self.config.instruments.order_ttl_ms:
            events.append(dict(kind="BLOCK", symbol=symbol, reason="ORDER_EXPIRED"))
            return
        sig = TradeSignal.model_validate(pending["signal"])
        sign = 1 if sig.side == Side.BUY else -1
        entry = event["open"] + (event["spread"] if sign == 1 else 0) + sign * self.slippage * spec.point
        account = state["accounts"][symbol]
        risk = PortfolioRiskManager(self.config.risk)
        risk.consecutive_losses, risk.cooldown_until_ts = account["losses"], account["cooldown"]
        verdict = shield.evaluate(symbol, event["spread"] / spec.point,
                                  datetime.fromtimestamp(event["start_ms"] / 1000, timezone.utc))
        decision = risk.evaluate_entry(sig.model_copy(update={"entry_price": entry}),
            AccountState(balance=account["balance"], equity=account["balance"], day_start_equity=account["day_start"]),
            [], spec, event["spread"] / spec.point, .5, pending["weight"], event["start_ms"] // 1000)
        risk_money = abs(entry - decision.adjusted_sl) * money_per_price(spec) * decision.volume + spec.commission_per_lot * decision.volume
        authorized = account["balance"] * decision.risk_pct_used / 100
        if not verdict.allowed or not decision.approved or risk_money > authorized + 1e-8:
            events.append(dict(kind="BLOCK", symbol=symbol, reason=verdict.reason_code if not verdict.allowed else decision.reason_code if not decision.approved else "ACTUAL_RISK_BUDGET"))
            return
        base = dict(symbol=symbol, side=sig.side.value, strategy=sig.strategy_id, regime=sig.regime.value,
            opportunity=pending["opportunity"], entry=entry, sl=decision.adjusted_sl, tp=decision.adjusted_tp,
            risk=abs(entry - decision.adjusted_sl), initial_risk_money=risk_money, initial_volume=decision.volume,
            authorized_risk_money=authorized,
            volume=decision.volume, open_ms=event["start_ms"], state_ms=event["start_ms"], context=pending["context"],
            entry_spread=event["spread"], entry_cost_recorded=False,
            realized=0., value_r=0., peak=0., adverse=0., partial=False, at_be=False,
            action="HOLD", action_pending=False, eligible=["HOLD", "EXIT_NOW"],
            state=policies.exit.encode_state(0, 0, sig.regime, False),
            style="normal", account_role=pending["selected_style"] == "normal")
        positions = [base]
        h = self.config.paper.hit_run
        default = HitRunArm(h.sl_atr_mult, h.time_stop_bars)
        for arm in (policies.tuner.arms(default) if h.own_stop else [default]):
            plan = plan_stop(side=sig.side, entry=entry, atr=sig.atr, spread_px=event["spread"], spec=spec,
                normal_sl=decision.adjusted_sl, normal_volume=decision.volume, commission_per_lot=spec.commission_per_lot,
                min_net_profit=h.min_net_profit, max_loss_mult=h.max_loss_mult, sl_min_spread_mult=h.sl_min_spread_mult, arm=arm)
            if not h.own_stop:
                plan = HitRunPlan(decision.adjusted_sl, decision.volume, base["risk"], risk_money, arm)
            cap = min(authorized, max(h.max_loss_mult, 0.) * max(h.min_net_profit, .01)) if h.own_stop else authorized
            if plan:
                plan = authorize_plan(plan, side=sig.side, entry=entry, spec=spec,
                                      commission_per_lot=spec.commission_per_lot, authorized_risk_money=cap)
            if plan:
                positions.append({**deepcopy(base), "style": "hitrun", "arm": arm.key,
                    "account_role": pending["selected_style"] == "hitrun" and arm.key == pending["selected_arm"],
                    "default_arm": arm == default, "sl": plan.sl, "risk": plan.risk_dist,
                    "authorized_risk_money": cap,
                    "volume": plan.volume, "initial_volume": plan.volume,
                    "initial_risk_money": plan.max_loss})
        if not any(p["account_role"] for p in positions):
            events.append(dict(kind="BLOCK", symbol=symbol, reason="SELECTED_HITRUN_PLAN_UNSAFE"))
            return
        state["books"].setdefault(symbol, []).extend(positions)
        reference = next(p for p in positions if p["account_role"])
        events.append(dict(kind="OPEN", opportunity=pending["opportunity"], time_ms=event["start_ms"],
                           decision_ms=pending["decision_ms"], symbol=symbol, volume=reference["initial_volume"],
                           initial_risk_money=reference["initial_risk_money"],
                           authorized_risk_money=reference["authorized_risk_money"], style=reference["style"]))

    def _net(self, p, price, volume):
        spec = self.specs[p["symbol"]]
        sign = 1 if p["side"] == "BUY" else -1
        execution = price - sign * self.slippage * spec.point
        return ((execution - p["entry"]) * sign * money_per_price(spec) - spec.commission_per_lot) * volume

    def _advance(self, p, event, policies, account, events, force_end):
        spec = self.specs[p["symbol"]]
        sign = 1 if p["side"] == "BUY" else -1
        ask_spread = event["spread"] if sign == -1 else 0
        opening, low, high, close = [event[k] + ask_spread for k in ("open", "low", "high", "close")]
        stopped_at_open = opening <= p["sl"] if sign == 1 else opening >= p["sl"]
        previous_volume = p["volume"]
        invalid = False
        reason, exit_price = "", close
        # An existing stop gets priority over a newly requested action after a gap.
        if stopped_at_open:
            reason, exit_price = "STOP_GAP", opening
        elif p["style"] == "normal" and p.get("action_pending", False):
            p["action_pending"] = False
            action = RLExitAction(p["action"])
            if action == RLExitAction.EXIT_NOW:
                reason, exit_price = "RL_EXIT", opening
            elif action == RLExitAction.PARTIAL_50:
                part = floor_volume(p["volume"] / 2, spec)
                if part >= spec.volume_min and p["volume"] - part >= spec.volume_min and not p["partial"]:
                    p["realized"] += self._net(p, opening, part)
                    p["volume"] -= part
                    p["partial"] = True
                else:
                    invalid = True
            desired = p.pop("pending_sl", p["sl"])
            if action == RLExitAction.MOVE_BE:
                desired = p["entry"] + sign * spec.commission_per_lot / money_per_price(spec)
            elif action == RLExitAction.TIGHT_TRAIL:
                desired = p["entry"] + sign * max(0., p["peak"] - self.config.exits.trail_dist_r) * p["risk"]
            if (desired - p["sl"]) * sign > 0:
                if (opening - desired) * sign > spec.stops_level * spec.point:
                    p["sl"] = desired
                    p["at_be"] = (desired - p["entry"]) * sign >= 0
                else:
                    invalid = True
        if not reason:
            stop_hit = low <= p["sl"] if sign == 1 else high >= p["sl"]
            target_hit = high >= p["tp"] if sign == 1 else low <= p["tp"]
            if stop_hit:
                reason, exit_price = "STOP", p["sl"]
            elif target_hit:
                reason, exit_price = "TARGET", p["tp"]
        held = max(0, (event["time_ms"] - p["open_ms"]) // 60000)
        mark = p["realized"] + self._net(p, exit_price, p["volume"])
        if not reason and p["style"] == "hitrun":
            h = self.config.paper.hit_run
            arm = HitRunArm.from_key(p["arm"])
            cost = (spec.commission_per_lot + event["spread"] * money_per_price(spec)) * p["initial_volume"]
            if mark >= max(h.min_net_profit, h.min_cost_multiple * cost):
                reason = "NET_TAKE"
            elif arm.time_stop_bars > 0 and held >= arm.time_stop_bars and mark <= 0:
                reason = "TIME_STOP"
        day_dd = max(0, (account["day_start"] - account["balance"] - mark) / account["day_start"] * 100)
        friday = datetime.fromtimestamp(event["start_ms"] / 1000, timezone.utc)
        flat_at = self.config.shields.friday_flatten_utc
        flatten = self.config.shields.friday_flatten_enabled and friday.weekday() == 4 and friday.strftime("%H:%M") >= flat_at
        if not reason and (force_end or flatten or held >= self.config.paper.max_hold_min or day_dd >= self.config.risk.max_daily_drawdown_pct):
            reason = "DATA_END" if force_end else "RISK_OR_TIME_FLATTEN"
        terminal = bool(reason)
        raw_r = (exit_price - p["entry"]) * sign / p["risk"]
        adverse = max(p["adverse"], max(0., -raw_r))
        peak = max(p["peak"], raw_r)
        current_r = mark / p["initial_risk_money"]
        drawdown = max(0., peak - raw_r)
        elapsed_minutes = max(0, event["time_ms"] - p["state_ms"]) / 60000
        penalty = self.manifest["reward"]
        reward = (current_r - p["value_r"] - penalty["adverse_increment"] * (adverse - p["adverse"])
                  - penalty["drawdown_increment"] * max(0., drawdown - p.get("drawdown", 0.))
                  - penalty["exposure_per_minute"] * elapsed_minutes - penalty["invalid_action"] * invalid)
        regime = MarketRegime(p["regime"])
        allowed = policies.exit.eligible_actions(raw_r, p["at_be"], p["partial"])
        if not self.config.ai.rl_exit_enabled:
            allowed = (RLExitAction.HOLD,)
        half = floor_volume(p["volume"] / 2, spec)
        if half < spec.volume_min or p["volume"] - half < spec.volume_min:
            allowed = tuple(a for a in allowed if a != RLExitAction.PARTIAL_50)
        next_state = None if terminal else policies.exit.encode_state(raw_r, int(held), regime, False)
        # Report incurred friction once; reward uses changes in net liquidation value.
        entry_cost = 0. if p["entry_cost_recorded"] else (
            ((p["entry_spread"] if sign == 1 else 0) + self.slippage * spec.point)
            * money_per_price(spec) + spec.commission_per_lot / 2) * p["initial_volume"]
        closed_volume = previous_volume - p["volume"] + (p["volume"] if terminal else 0)
        exit_cost = (((event["spread"] if sign == -1 else 0) + self.slippage * spec.point)
                     * money_per_price(spec) + spec.commission_per_lot / 2) * closed_volume
        p["total_cost_money"] = p.get("total_cost_money", 0.) + entry_cost + exit_cost
        if p["style"] == "normal":
            cost_r = (entry_cost + exit_cost) / p["initial_risk_money"]
            p["q_reward"] = p.get("q_reward", 0.) + reward
            p["q_cost"] = p.get("q_cost", 0.) + cost_r
            p["q_invalid"] = p.get("q_invalid", False) or invalid
            source_ms = p.get("rl_time_ms", p["open_ms"])
            elapsed_ms = event["time_ms"] - source_ms
            decision_due = elapsed_ms >= self.manifest["decision_cadence_ms"]
            if terminal or decision_due:
                transition = ExitTransition(p["state"], RLExitAction(p["action"]), p["q_reward"], next_state, terminal,
                    tuple(RLExitAction(a) for a in p["eligible"]), () if terminal else allowed, regime,
                    source_ms, event["time_ms"], p["q_cost"])
                if self.mode == "TRAIN":
                    policies.exit.update_transition(transition, discount=self.manifest["q_discount"],
                                                    discount_period_ms=self.manifest["discount_period_ms"])
                effective = 0. if terminal else self.manifest["q_discount"] ** (elapsed_ms / self.manifest["discount_period_ms"])
                events.append(dict(kind="TRANSITION", opportunity=p["opportunity"], symbol=p["symbol"],
                    transition=asdict(transition), net_value_r=current_r, invalid_execution=p["q_invalid"],
                    effective_discount=effective, elapsed_ms=elapsed_ms))
                p.update(q_reward=0., q_cost=0., q_invalid=False, rl_time_ms=event["time_ms"])
            if not terminal and decision_due:
                action = policies.exit.select_action(raw_r, int(held), regime, False, p["at_be"], p["partial"])
                if action not in allowed:
                    action = RLExitAction.HOLD
                if self.mode == "TRAIN" and self.config.ai.rl_exit_enabled and policies.bandit.rng.random() < self.exploration:
                    action = allowed[int(policies.bandit.rng.integers(len(allowed)))]
                p.update(action=action.value, action_pending=True, eligible=[a.value for a in allowed], state=next_state)
                _, new_sl = evaluate(ProfitLock(self.config.exits.be_at_r, self.config.exits.be_offset_r,
                    self.config.exits.trail_start_r, self.config.exits.trail_dist_r),
                    side=Side(p["side"]), entry=p["entry"], risk=p["risk"], price=close, peak_r=peak, sl=p["sl"],
                    spread_px=event["spread"], commission_px=spec.commission_per_lot / money_per_price(spec))
                p["pending_sl"] = new_sl
        p.update(value_r=current_r, peak=peak, adverse=adverse, drawdown=drawdown,
                 state_ms=event["time_ms"], entry_cost_recorded=True)
        if terminal:
            p["net_money"] = mark
            if self.mode == "TRAIN":
                if p["style"] == "normal":
                    policies.bandit.update(p["symbol"], regime, p["strategy"], current_r)
                    c = p["context"]
                    policies.filters.record(c["m15"], c["h1"], c["session"], current_r, c["ichi"])
                    policies.styles.record("normal", p["symbol"], regime.value, current_r)
                else:
                    policies.tuner.record(p["symbol"], regime.value, HitRunArm.from_key(p["arm"]), mark)
                    if p["default_arm"]:
                        policies.styles.record("hitrun", p["symbol"], regime.value, current_r)
            events.append(dict(kind="CLOSE", opportunity=p["opportunity"], symbol=p["symbol"], style=p["style"],
                               arm=p.get("arm"), net_money=mark, net_r=current_r, reason=reason,
                               initial_risk_money=p["initial_risk_money"], transaction_costs=p["total_cost_money"],
                               authorized_risk_money=p["authorized_risk_money"],
                               account_role=p["account_role"], time_ms=event["time_ms"]))
        return terminal
