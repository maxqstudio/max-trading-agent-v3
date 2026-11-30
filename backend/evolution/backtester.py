from __future__ import annotations

import math
from decimal import Decimal, ROUND_FLOOR, ROUND_CEILING

import numpy as np

from backend.core.config import TradingConfig
from backend.core.models import (
    BacktestMetrics,
    Bar,
    DLPrediction,
    Side,
    SymbolSpec,
    TradeRecord,
)
from backend.engine.filters import TREND_STRATEGIES, htf_bucket
from backend.evolution.meta_labeler import CalibratedMetaLabeler, effective_ml_cutoff
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from backend.evolution.sequence_net import SequenceConvNet
from backend.evolution.experience_integrity import entry_provenance, fingerprint, opportunity_id, STYLE_FEATURE_NAMES, STYLE_FEATURE_SCHEMA
from backend.features.dataset import META_FEATURE_NAMES, extract_meta_features
from backend.features import ichimoku
from backend.features.daylevels import prev_day_series
from backend.features.structure import structure_context
from backend.features.htf import alignment, htf_bias_series
from backend.features.regime import classify_regime
from backend.risk.manager import DEFAULT_SPECS
from backend.engine.hitrun_stop import FixedHitRunPlan, plan_fixed_bracket
from backend.engine.exit_policy import ProfitLock, evaluate, stage_stop
from backend.strategies.registry import StrategySuite


LOOKBACK_BARS = 300


class CausalBacktester:
    """Realistic M1-M5 bar-by-bar backtester with ZERO lookahead bias.

    - Signals evaluated strictly on closed bar i.
    - Entries filled on next bar (i+1) open + Bid/Ask spread + slippage penalty.
    - Intrabar SL/TP evaluated pessimistically (SL checked before TP if both touched).
    - Tracks exact MAE/MFE in R-multiples and applies deterministic BE / R-distance trailing exits.
    """

    def __init__(
        self,
        slippage_points: float = 2.0,
        initial_equity: float = 10000.0,
    ) -> None:
        self.slippage_points = slippage_points
        self.initial_equity = initial_equity
        self.server_offset_sec = 0  # broker server time minus UTC, for the session features

    @staticmethod
    def train_cutoff(bars_by_symbol, train_ratio=.65):
        return min(bars[int(len(bars) * train_ratio) - 1].timestamp + 60
                   for bars in bars_by_symbol.values() if len(bars) >= 120)

    def _scan_setup(self, symbol, bars, i, config, spec, suite, m15_bias, h1_bias, ichi_m15, prev_days):
        max_sp_atr = config.risk.max_spread_atr_ratio
        # Indicators only look back a few hundred bars (the live engine keeps 600), so a
        # trailing window keeps each step O(1) instead of re-reading days of history.
        window = bars[max(0, i + 1 - LOOKBACK_BARS) : i + 1]
        assess = classify_regime(window)
        if assess is None:
            return None

        spread_price = bars[i].spread_points * spec.point
        if (spread_price / max(assess.indicators.atr14, 1e-9)) > max_sp_atr:
            return None

        sigs = suite.scan_all(
            symbol, window, assess.indicators, assess.regime,
            context={"prev_day": prev_days[i], "htf_m15": m15_bias[i], "htf_h1": h1_bias[i]},
        )
        if not sigs:
            return None

        # Select strongest signal on bar i
        best_sig = max(sigs, key=lambda s: (s.confidence, s.strategy_id, s.side.value))

        # Mirror live P0 entry guards so ML meta-samples & WFO train on clean setups
        flt = config.filters
        if flt.block_breakout_in_ranging and best_sig.strategy_id == "micro_breakout" and assess.regime.value == "RANGING":
            return None
        if flt.trend_strategies_require_htf and best_sig.strategy_id in TREND_STRATEGIES:
            side_sign = 1.0 if best_sig.side == Side.BUY else -1.0
            bkt = htf_bucket(alignment(side_sign, m15_bias[i]), alignment(side_sign, h1_bias[i]), flt.htf_timeframe)
            if bkt == "against":
                return None

        # Mirror live Cost-to-Risk Gate using real symbol commission
        money_per_px = (spec.tick_value / spec.tick_size) if spec.tick_size > 0 else 0.0
        comm_px = (spec.commission_per_lot / money_per_px) if money_per_px > 0 else 0.0
        sig_sl_dist = max(abs(best_sig.entry_price - best_sig.sl_price), assess.indicators.atr14 * 0.5, 1e-12)
        if config.risk.max_cost_to_risk_ratio > 0 and (spread_price + comm_px) / sig_sl_dist > config.risk.max_cost_to_risk_ratio:
            return None

        # Legacy feature slots are neutral constants, never model predictions.
        dl_pred = DLPrediction(prob_up=0.0, prob_down=0.0, prob_flat=0.0, vol_expansion=0.0)
        feat_vec = extract_meta_features(
            best_sig, assess.indicators, spread_price, dl_pred, bars[i].timestamp + 60,
            htf=(m15_bias[i], h1_bias[i]), server_offset_sec=self.server_offset_sec,
            structure=structure_context(window, ichi_m15[i], prev_days[i]), bars=window, point=spec.point,
        )

        return best_sig, assess, spread_price, comm_px, sig_sl_dist, feat_vec

    def run(
        self,
        bars_by_symbol: dict[str, list[Bar]],
        config: TradingConfig,
        specs: dict[str, SymbolSpec] | None = None,
        dl_net: SequenceConvNet | None = None,
        ml_labeler: CalibratedMetaLabeler | None = None,
        collect_meta_samples: bool = False,
    ) -> tuple[BacktestMetrics, list[TradeRecord], tuple[np.ndarray, np.ndarray]]:
        suite = StrategySuite.from_config(config)
        sym_specs = specs or DEFAULT_SPECS
        trades: list[TradeRecord] = []
        meta_x: list[np.ndarray] = []
        meta_y: list[int] = []

        equity = self.initial_equity
        peak_equity = equity
        max_dd_pct = 0.0
        risk_pct = config.risk.risk_per_trade_pct
        max_sp_atr = config.risk.max_spread_atr_ratio
        be_r = config.exits.be_at_r
        trail_r = config.exits.trail_start_r

        for symbol, bars in bars_by_symbol.items():
            if len(bars) < 60:
                continue
            spec = sym_specs.get(symbol, DEFAULT_SPECS["XAUUSD"])
            replay_provenance = entry_provenance(config, config.app.version, 0, spec, environment="historical_replay")
            replay_provenance["model_components"] = {"ml_used": bool(ml_labeler and ml_labeler.trained)}
            replay_provenance["dataset_hash"] = fingerprint([b.model_dump(mode="json") for b in bars])
            # Higher-timeframe direction known at each bar (completed M15/H1 bars only).
            m15_bias = htf_bias_series(bars, 15)
            h1_bias = htf_bias_series(bars, 60)
            ichi_m15 = ichimoku.htf_score_series(bars, 15)
            prev_days = prev_day_series(bars)
            i = 48
            while i < len(bars) - 2:
                setup = self._scan_setup(symbol, bars, i, config, spec, suite, m15_bias, h1_bias, ichi_m15, prev_days)
                if setup is None:
                    i += 1
                    continue
                best_sig, assess, spread_price, comm_px, sig_sl_dist, feat_vec = setup
                dl_pred = DLPrediction(prob_up=0.0, prob_down=0.0, prob_flat=0.0, vol_expansion=0.0)

                # ML Meta-Labeler filter (RR-aware EV cutoff; skipped when collecting raw training data)
                ml_prob = ml_labeler.predict_win_probability(feat_vec) if (ml_labeler and ml_labeler.trained) else 0.62
                if not collect_meta_samples and ml_labeler and ml_labeler.trained:
                    sig_rr = abs(best_sig.tp_price - best_sig.entry_price) / sig_sl_dist
                    if ml_prob < effective_ml_cutoff(config.ai.ml_min_probability, sig_rr):
                        i += 1
                        continue

                # Fill on NEXT bar open + spread + slippage (strictly causal!)
                fill_bar = bars[i + 1]
                slip = self.slippage_points * spec.point
                if best_sig.side == Side.BUY:
                    entry = fill_bar.open + spread_price + slip
                    risk_dist = max(entry - best_sig.sl_price, assess.indicators.atr14 * 0.5)
                    sl = entry - risk_dist
                    tp = entry + max(best_sig.tp_price - best_sig.entry_price, risk_dist * config.risk.min_rr_ratio)
                else:
                    entry = fill_bar.open - slip
                    risk_dist = max(best_sig.sl_price - entry, assess.indicators.atr14 * 0.5)
                    sl = entry + risk_dist
                    tp = entry - max(best_sig.entry_price - best_sig.tp_price, risk_dist * config.risk.min_rr_ratio)

                # Simulate forward bar-by-bar lifecycle (max 24 bars for M1-M5 scalping)
                cur_sl = sl
                mae_r = 0.0
                mfe_r = 0.0
                exit_price = fill_bar.close
                exit_bar_idx = i + 1
                exit_reason = "TIME_EXPIRY"
                rl_trace = ["HOLD"]

                for j in range(i + 1, min(len(bars), i + 25)):
                    b = bars[j]
                    if best_sig.side == Side.BUY:
                        adv_r = (b.low - entry) / risk_dist
                        fav_r = (b.high - entry) / risk_dist
                        mae_r = min(mae_r, adv_r)
                        mfe_r = max(mfe_r, fav_r)
                        # Pessimistic order: check SL first
                        if b.low <= cur_sl:
                            exit_price = cur_sl - slip * 0.5
                            exit_bar_idx = j
                            exit_reason = "SL" if cur_sl <= sl + 1e-9 else "TRAIL_BE"
                            break
                        if b.high >= tp:
                            exit_price = tp
                            exit_bar_idx = j
                            exit_reason = "TP"
                            break
                        # Dynamic BE / Trailing update at bar close for subsequent bar
                        close_r = (b.close - entry) / risk_dist
                        if close_r >= trail_r:
                            new_sl = b.close - config.exits.trail_dist_r * risk_dist
                            if new_sl > cur_sl:
                                cur_sl = new_sl
                                if rl_trace[-1] != "TIGHT_TRAIL":
                                    rl_trace.append("TIGHT_TRAIL")
                        elif close_r >= be_r and cur_sl < entry:
                            cur_sl = entry + config.exits.be_offset_r * risk_dist + spread_price + comm_px
                            rl_trace.append("MOVE_BE")
                    else:
                        adv_r = (entry - b.high) / risk_dist
                        fav_r = (entry - b.low) / risk_dist
                        mae_r = min(mae_r, adv_r)
                        mfe_r = max(mfe_r, fav_r)
                        if b.high + spread_price >= cur_sl:
                            exit_price = cur_sl + slip * 0.5
                            exit_bar_idx = j
                            exit_reason = "SL" if cur_sl >= sl - 1e-9 else "TRAIL_BE"
                            break
                        if b.low + spread_price <= tp:
                            exit_price = tp
                            exit_bar_idx = j
                            exit_reason = "TP"
                            break
                        close_r = (entry - (b.close + spread_price)) / risk_dist
                        if close_r >= trail_r:
                            new_sl = b.close + spread_price + config.exits.trail_dist_r * risk_dist
                            if new_sl < cur_sl:
                                cur_sl = new_sl
                                if rl_trace[-1] != "TIGHT_TRAIL":
                                    rl_trace.append("TIGHT_TRAIL")
                        elif close_r >= be_r and cur_sl > entry:
                            cur_sl = entry - (config.exits.be_offset_r * risk_dist + spread_price + comm_px)
                            rl_trace.append("MOVE_BE")
                    exit_price = b.close
                    exit_bar_idx = j

                raw_pnl_r = (
                    (exit_price - entry) / risk_dist
                    if best_sig.side == Side.BUY
                    else (entry - exit_price) / risk_dist
                )
                # Deduct realistic commission impact in R-units from actual broker spec
                comm_r = max(0.01, min(0.35, comm_px / max(risk_dist, 1e-12))) if comm_px > 0 else 0.04
                net_r = raw_pnl_r - comm_r
                risk_money = equity * (risk_pct / 100.0)
                pnl_money = risk_money * net_r
                equity = max(100.0, equity + pnl_money)
                peak_equity = max(peak_equity, equity)
                dd = ((peak_equity - equity) / peak_equity) * 100.0
                max_dd_pct = max(max_dd_pct, dd)

                dl_align = dl_pred.prob_up if best_sig.side == Side.BUY else dl_pred.prob_down
                trades.append(
                    TradeRecord(
                        is_shadow=True,
                        learning_context={**replay_provenance,
                            "decision_time_utc": bars[i].timestamp - self.server_offset_sec,
                            "replay_assumptions": {"slippage_points": self.slippage_points, "data": "M1_OHLC"}},
                        version_id=config.app.version,
                        symbol=symbol,
                        strategy_id=best_sig.strategy_id,
                        regime=best_sig.regime,
                        side=best_sig.side,
                        volume=round(max(spec.volume_min, risk_money / 100.0), 2),
                        entry_price=round(entry, spec.digits),
                        exit_price=round(exit_price, spec.digits),
                        sl_price=round(sl, spec.digits),
                        tp_price=round(tp, spec.digits),
                        open_time=fill_bar.timestamp,
                        close_time=bars[exit_bar_idx].timestamp + 60,
                        pnl_money=round(pnl_money, 2),
                        pnl_r=round(net_r, 4),
                        mae_r=round(mae_r, 4),
                        mfe_r=round(mfe_r, 4),
                        spread_at_entry=bars[i].spread_points,
                        slippage_points=self.slippage_points,
                        commission=round(risk_money * comm_r, 2),
                        ml_confidence=ml_prob,
                        dl_confidence=round(dl_align, 4),
                        exit_reason=exit_reason,
                        rl_exit_trace=" -> ".join(rl_trace),
                    )
                )
                if collect_meta_samples:
                    meta_x.append(feat_vec)
                    meta_y.append(1 if net_r > 0 else 0)

                # Advance past exit bar to prevent overlapping position distortion
                i = exit_bar_idx + 1

        metrics = self._summarize_metrics(trades, equity, max_dd_pct)
        x_arr = np.stack(meta_x, axis=0) if meta_x else np.empty((0, len(META_FEATURE_NAMES)), dtype=np.float64)
        y_arr = np.array(meta_y, dtype=np.int64) if meta_y else np.empty((0,), dtype=np.int64)
        return metrics, trades, (x_arr, y_arr)


    def _normal_research_plan(self, sig, bid, ask, spec, config, commission, slip_points, budget):
        """Price and size a Normal bracket from the same next-open quote as fixed Hit & Run."""
        vals = (bid, ask, spec.tick_size, spec.tick_value, spec.volume_min, spec.volume_step,
                spec.volume_max, spec.point, budget, commission, slip_points, sig.sl_price,
                sig.tp_price, sig.entry_price)
        if not all(math.isfinite(v) for v in vals) or min(vals[:9]) <= 0 or min(vals[9:]) < 0:
            return None
        if bid > ask or spec.volume_min > spec.volume_max or min(spec.stops_level, spec.freeze_level) < 0:
            return None
        d = lambda x: Decimal(str(x))
        tick, point = d(spec.tick_size), d(spec.point)
        sign = 1 if sig.side == Side.BUY else -1
        slip = d(slip_points) * point
        entry = d(ask if sign == 1 else bid) + sign * slip
        entry = (entry / tick).to_integral_value(rounding=ROUND_CEILING if sign == 1 else ROUND_FLOOR) * tick
        spread = d(ask) - d(bid)
        minimum = max(d(max(spec.stops_level, spec.freeze_level)) * point + spread, tick)
        distance = max(sign * (entry - d(sig.sl_price)), minimum)
        risk_ticks = (distance / tick).to_integral_value(rounding=ROUND_CEILING)
        reward = max(sign * (d(sig.tp_price) - d(sig.entry_price)), risk_ticks * tick * d(config.risk.min_rr_ratio))
        reward_ticks = (reward / tick).to_integral_value(rounding=ROUND_CEILING)
        sl, tp = entry - sign * risk_ticks * tick, entry + sign * reward_ticks * tick
        if min(entry, sl, tp) <= 0 or any(d(round(float(v), spec.digits)) != v for v in (entry, sl, tp)):
            return None
        risk_per_lot = risk_ticks * d(spec.tick_value)
        friction_per_lot = (spread + 2 * slip) / tick * d(spec.tick_value) + d(commission)
        ratio = config.risk.max_cost_to_risk_ratio
        if ratio > 0 and friction_per_lot / risk_per_lot > d(ratio):
            return None
        loss_per_lot = risk_per_lot + slip / tick * d(spec.tick_value) + d(commission)
        step = d(spec.volume_step)
        volume = (min(d(spec.volume_max), d(budget) / loss_per_lot) / step).to_integral_value(rounding=ROUND_FLOOR) * step
        if volume < d(spec.volume_min):
            return None
        return FixedHitRunPlan(float(entry), float(sl), float(tp), float(volume),
                               float(risk_ticks * tick), float(volume * loss_per_lot))

    def _position_bar(self, pos, bar, spread, spec, config, commission, slip_points):
        """Advance one observed M1 bar. Used by labels and portfolio; no future read."""
        sig, plan, style = pos["signal"], pos["plan"], pos["style"]
        sign = 1 if sig.side == Side.BUY else -1
        sl, tp, entry = pos["sl"], plan.tp, plan.entry
        slip = slip_points * spec.point
        if not all(math.isfinite(v) for v in (bar.open, bar.high, bar.low, bar.close, spread)) or spread < 0:
            raise ValueError("Invalid bar or spread")
        if not 0 < bar.low <= min(bar.open, bar.close) <= max(bar.open, bar.close) <= bar.high:
            raise ValueError("Invalid OHLC")
        shift = spread if sign == -1 else 0.0
        opening, high, low, close = (v + shift for v in (bar.open, bar.high, bar.low, bar.close))
        adverse, favorable = (low, high) if sign == 1 else (high, low)
        reason = None
        pos["held"] += 1
        if sign * (opening - sl) <= 0:
            exit_px, reason = opening - sign * slip, "SL" if sl == plan.sl else "LOCK"
        elif sign * (opening - tp) >= 0:
            exit_px, reason = tp - sign * slip, "TP"
        elif sign * (adverse - sl) <= 0:
            exit_px, reason = sl - sign * slip, "SL" if sl == plan.sl else "LOCK"
        elif sign * (favorable - tp) >= 0:
            exit_px, reason = tp - sign * slip, "TP"
        elif style == "normal" and pos["held"] >= max(1, config.paper.max_hold_min):
            exit_px, reason = close - sign * slip, "TIME_EXPIRY"
        if reason:
            return self._position_close(pos, exit_px, reason, bar.timestamp + 60 - self.server_offset_sec,
                                        spec, commission)
        if style == "normal":
            pos["peak"] = max(pos["peak"], sign * (favorable - entry) / plan.risk_dist)
            ex = config.exits
            lock = ProfitLock(ex.be_at_r, ex.be_offset_r, ex.trail_start_r, ex.trail_dist_r)
            comm_px = commission * spec.tick_size / spec.tick_value
            action, candidate = evaluate(lock, side=sig.side, entry=entry, risk=plan.risk_dist,
                                          price=close, peak_r=pos["peak"], sl=sl,
                                          spread_px=spread, commission_px=comm_px)
            stages = [v for v in (getattr(sig, "tp_stages", None) or []) if min(entry, tp) < v < max(entry, tp)]
            staged = stage_stop(side=sig.side, entry=entry, stages=stages,
                                peak_price=entry + sign * pos["peak"] * plan.risk_dist,
                                sl=candidate if action == "MOVE_SL" else sl, cost_px=spread + comm_px)
            if staged is not None:
                candidate, action = staged, "MOVE_SL"
            if action == "MOVE_SL":
                minimum = max(spec.stops_level, spec.freeze_level) * spec.point
                boundary = close - sign * max(minimum, spec.tick_size)
                candidate = min(candidate, boundary) if sign == 1 else max(candidate, boundary)
                tick = Decimal(str(spec.tick_size))
                candidate = float((Decimal(str(candidate)) / tick).to_integral_value(
                    rounding=ROUND_FLOOR if sign == 1 else ROUND_CEILING) * tick)
                if sign * (candidate - sl) > 0:
                    pos["sl"] = candidate
        return None

    @staticmethod
    def _position_close(pos, exit_px, reason, close_time, spec, commission):
        plan = pos["plan"]
        sign = 1 if pos["signal"].side == Side.BUY else -1
        money = sign * (exit_px - plan.entry) / spec.tick_size * spec.tick_value * plan.volume - commission * plan.volume
        return {"close_time_utc": close_time, "exit_price": round(exit_px, spec.digits),
                "exit_reason": reason, "net_money": round(money, 8),
                "net_r": round(money / plan.estimated_loss, 8)}

    def _paired_outcome(self, bars, start, sig, plan, spec, config, commission, slip_points, style, cutoff):
        """Incomplete fixed brackets are censored for learning, never labelled as time exits."""
        pos = {"signal": sig, "plan": plan, "style": style, "sl": plan.sl, "peak": 0., "held": 0}
        for j in range(start, min(len(bars), start + max(1, config.paper.max_hold_min))):
            b, prev = bars[j], bars[j - 1]
            if b.timestamp != prev.timestamp + 60 or b.timestamp + 60 - self.server_offset_sec >= cutoff:
                return None
            try:
                outcome = self._position_bar(pos, b, prev.spread_points * spec.point,
                                              spec, config, commission, slip_points)
            except ValueError:
                return None
            if outcome is not None:
                return outcome
        return None

    def style_candidates_with_rejections(self, sig, atr, base_features, bid, ask, spread, spec, config, comm, slip_points):
        """Return paired plans and explicit reasons when either exit style is infeasible."""
        reasons = {}
        if (not math.isfinite(atr) or atr <= 0 or not math.isfinite(spread) or spread < 0
                or spec.tick_size <= 0 or not math.isfinite(self.initial_equity) or self.initial_equity <= 0):
            return [], {"normal": "INVALID_SHARED_INPUT", "hitrun": "INVALID_SHARED_INPUT"}
        base = np.asarray(base_features, dtype=float)
        if base.shape != (len(META_FEATURE_NAMES),) or not np.isfinite(base).all():
            return [], {"normal": "INVALID_FEATURE_VECTOR", "hitrun": "INVALID_FEATURE_VECTOR"}
        budget = self.initial_equity * min(config.risk.risk_per_trade_pct, config.risk.max_risk_pct) / 100
        normal = self._normal_research_plan(sig, bid, ask, spec, config, comm, slip_points, budget)
        if normal is None:
            reasons["normal"] = "NORMAL_PLAN_INFEASIBLE"
        h = config.paper.hit_run
        fixed = plan_fixed_bracket(side=sig.side, bid=bid, ask=ask, spec=spec,
            sl_money=h.fixed_sl_money, tp_money=h.fixed_tp_money, commission_per_lot=comm,
            slippage_points=slip_points, authorized_risk_money=min(budget, normal.estimated_loss) if normal else budget,
            max_cost_to_risk_ratio=config.risk.max_cost_to_risk_ratio, paper=True)
        if fixed is None:
            reasons["hitrun"] = "FIXED_HITRUN_PLAN_INFEASIBLE"
        if normal is None or fixed is None:
            return [], reasons
        rows = []
        atr = max(atr, spec.tick_size)
        for style, plan in (("normal", normal), ("hitrun", fixed)):
            friction = ((spread + 2 * slip_points * spec.point) / spec.tick_size * spec.tick_value + comm) * plan.volume
            features = np.concatenate((base[:20], base[24:], [
                float(style == "hitrun"), plan.risk_dist / atr, abs(plan.tp - plan.entry) / atr,
                plan.estimated_loss / self.initial_equity, friction / plan.estimated_loss,
            ]))
            if not np.isfinite(features).all():
                return [], {"normal": "INVALID_STYLE_FEATURES", "hitrun": "INVALID_STYLE_FEATURES"}
            rows.append({"style": style, "plan": plan, "planned_loss": plan.estimated_loss,
                         "features": features.tolist()})
        return rows, reasons

    def style_candidates(self, sig, atr, base_features, bid, ask, spread, spec, config, comm, slip_points):
        """Construct the two pre-outcome plans/features identically in research and preview."""
        return self.style_candidates_with_rejections(
            sig, atr, base_features, bid, ask, spread, spec, config, comm, slip_points,
        )[0]

    def collect_style_pairs(self, bars_by_symbol, config, specs, *, cutoff_utc, start_utc=None):
        """Same V2 scanner, two independent outcomes, one immutable research dataset.

        Opportunity study only: fixed reference equity; no claim of executable portfolio results.
        All labels must be known strictly before the cutoff. No historical model prediction is used.
        """
        rows = []
        counts = {"setups": 0, "infeasible": 0, "censored": 0, "complete_pairs": 0}
        provenance = {}
        for symbol in sorted(bars_by_symbol):
            spec = specs.get(symbol)
            if spec is None:
                continue
            bars = [b for b in bars_by_symbol[symbol] if b.timestamp + 60 - self.server_offset_sec < cutoff_utc]
            if len(bars) < 60:
                continue
            if any(b.symbol != symbol or b.timeframe != "M1" for b in bars) or any(
                a.timestamp >= b.timestamp for a, b in zip(bars, bars[1:])
            ):
                raise ValueError("Paired replay requires ordered, unique M1 bars per symbol")
            provenance[symbol] = {"bars": len(bars), "hash": fingerprint([b.model_dump(mode="json") for b in bars]),
                                  "spec": spec.model_dump(mode="json")}
            suite = StrategySuite.from_config(config)
            m15, h1 = htf_bias_series(bars, 15), htf_bias_series(bars, 60)
            ichi, days = ichimoku.htf_score_series(bars, 15), prev_day_series(bars)
            comm = spec.commission_per_lot if config.paper.commission_per_lot is None else config.paper.commission_per_lot
            slip_points = self.slippage_points if config.paper.slippage_points is None else config.paper.slippage_points
            for i in range(48, len(bars) - 1):
                if start_utc is not None and bars[i].timestamp + 60 - self.server_offset_sec < start_utc:
                    continue
                setup = self._scan_setup(symbol, bars, i, config, spec, suite, m15, h1, ichi, days)
                if setup is None:
                    continue
                sig, assess, spread, _, _, base_features = setup
                counts["setups"] += 1
                fill = bars[i + 1]
                if fill.timestamp != bars[i].timestamp + 60:
                    counts["censored"] += 1
                    continue
                bid, ask = fill.open, fill.open + spread
                candidates, style_rejections = self.style_candidates_with_rejections(
                    sig, assess.indicators.atr14, base_features, bid, ask, spread,
                    spec, config, comm, slip_points,
                )
                if not candidates:
                    counts["infeasible"] += 1
                    for style, reason in style_rejections.items():
                        counts[f"{style}_infeasible"] = counts.get(f"{style}_infeasible", 0) + 1
                    continue
                decision = bars[i].timestamp + 60 - self.server_offset_sec
                oid = opportunity_id(symbol, sig.strategy_id, sig.side.value, decision)
                pair = []
                for candidate in candidates:
                    style, plan = candidate["style"], candidate["plan"]
                    outcome = self._paired_outcome(bars, i + 1, sig, plan, spec, config, comm, slip_points, style, cutoff_utc)
                    if outcome is None:
                        break
                    pair.append({"opportunity_id": oid, "symbol": symbol, "strategy_id": sig.strategy_id,
                                 "side": sig.side.value, "regime": sig.regime.value, "style": style, "decision_time_utc": decision,
                                 "open_time_utc": fill.timestamp - self.server_offset_sec,
                                 "entry": plan.entry, "sl": plan.sl, "tp": plan.tp, "volume": plan.volume,
                                 "planned_loss": plan.estimated_loss, "commission": comm * plan.volume,
                                 "features": candidate["features"], **outcome})
                if len(pair) == 2:
                    rows.extend(pair)
                    counts["complete_pairs"] += 1
                else:
                    counts["censored"] += 1
        rows.sort(key=lambda row: (row["decision_time_utc"], row["opportunity_id"], row["style"]))
        payload = {"feature_schema": STYLE_FEATURE_SCHEMA, "feature_names": STYLE_FEATURE_NAMES,
                   "cutoff": cutoff_utc, "start_utc": start_utc, "rows": rows, "diagnostics": counts,
                   "reference_equity": self.initial_equity, "server_offset_sec": self.server_offset_sec,
                   "source": "M1_OHLC_PAIRED_RESEARCH", "config": config.model_dump(mode="json"),
                   "input": provenance, "slippage_points_default": self.slippage_points,
                   "limitations": ["fixed reference equity; no portfolio simulation", "lagged M1 spread",
                                   "stop-first ambiguity; gaps in data censor", "swap not modeled",
                                   "unfinished or infeasible pairs excluded; selection bias must be audited"]}
        payload["dataset_id"] = fingerprint(payload)
        return payload

    def _summarize_metrics(
        self,
        trades: list[TradeRecord],
        final_equity: float,
        max_dd_pct: float,
    ) -> BacktestMetrics:
        n = len(trades)
        if n == 0:
            return BacktestMetrics()
        rs = np.array([t.pnl_r for t in trades], dtype=np.float64)
        wins = rs[rs > 0]
        losses = -rs[rs <= 0]
        gross_win = float(np.sum(wins))
        gross_loss = float(np.sum(losses))
        pf = gross_win / gross_loss if gross_loss > 1e-9 else (3.0 if gross_win > 0 else 0.0)
        win_rate = float(np.mean(rs > 0))
        expectancy = float(np.mean(rs))
        std_r = float(np.std(rs))
        sharpe = (expectancy / std_r) * math.sqrt(min(n, 252)) if std_r > 1e-9 else 0.0
        net_ret = ((final_equity - self.initial_equity) / self.initial_equity) * 100.0

        return BacktestMetrics(
            total_trades=n,
            win_rate=round(win_rate, 4),
            profit_factor=round(min(pf, 9.99), 4),
            sharpe_ratio=round(sharpe, 4),
            expectancy_r=round(expectancy, 4),
            max_drawdown_pct=round(max_dd_pct, 4),
            net_return_pct=round(net_ret, 4),
            avg_mae_r=round(float(np.mean([t.mae_r for t in trades])), 4),
            avg_mfe_r=round(float(np.mean([t.mfe_r for t in trades])), 4),
        )
