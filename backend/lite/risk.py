"""Research-only risk planner. Bid/ask prices, gross fixed money targets, costs explicit."""
from decimal import Decimal, ROUND_FLOOR, ROUND_CEILING
import math
from backend.core.models import Side, TradeSignal, SymbolSpec
from backend.core.config import TradingConfig
from backend.lite.contracts import Plan, Style

def validate_spec(s):
    positive=(s.point,s.tick_size,s.tick_value,s.volume_min,s.volume_max,s.volume_step)
    if not all(math.isfinite(v) and v>0 for v in positive) or s.volume_max<s.volume_min:
        raise ValueError("invalid symbol spec")
    if not math.isfinite(s.commission_per_lot) or s.commission_per_lot<0 or s.stops_level<0:
        raise ValueError("invalid cost/stops")
    if Decimal(str(s.volume_min)) % Decimal(str(s.volume_step)):
        raise ValueError("minimum lot off grid")

def plan(signal: TradeSignal, style: Style, spec: SymbolSpec, bid: float, ask: float,
         equity: float, cfg: TradingConfig, decision_time: int) -> Plan | None:
    validate_spec(spec)
    if signal.symbol != spec.symbol or not all(math.isfinite(v) for v in
        (bid,ask,equity,signal.atr,signal.sl_price,signal.tp_price)) or not 0<bid<=ask or equity<=0 or signal.atr<=0:
        return None
    if ask-bid>signal.atr*cfg.max_spread_atr:
        return None
    d=lambda x: Decimal(str(x))
    tick=d(spec.tick_size); step=d(spec.volume_step); value=d(spec.tick_value)/tick
    slip=d(cfg.slippage_points)*d(spec.point)
    commission=d(spec.commission_per_lot)
    sign=1 if signal.side==Side.BUY else -1
    entry=d(ask if sign==1 else bid)+sign*slip
    if style==Style.HIT_RUN:
        volume=d(spec.volume_min)
        sl=entry-sign*d(cfg.fixed_sl_money)/(volume*value)
        tp=entry+sign*d(cfg.fixed_tp_money)/(volume*value)
    else:
        sl=d(signal.sl_price); tp=d(signal.tp_price)
    # Round SL toward entry, TP away from entry; reject illegal bracket rather than widening risk.
    sl=(sl/tick).to_integral_value(rounding=ROUND_CEILING if sign==1 else ROUND_FLOOR)*tick
    tp=(tp/tick).to_integral_value(rounding=ROUND_CEILING if sign==1 else ROUND_FLOOR)*tick
    distance=sign*(entry-sl)
    minimum=d(spec.stops_level)*d(spec.point)
    close_quote=d(bid if sign==1 else ask)
    if min(sl,tp,entry)<=0 or distance<=0 or sign*(tp-entry)<=0 or sign*(close_quote-sl)<minimum or sign*(tp-close_quote)<minimum:
        return None
    per_lot=(distance+slip)*value+commission
    budget=d(equity)*d(cfg.risk_fraction)
    if style==Style.NORMAL:
        volume=(min(budget/per_lot,d(spec.volume_max))/step).to_integral_value(rounding=ROUND_FLOOR)*step
    risk=per_lot*volume
    if volume<d(spec.volume_min) or volume>d(spec.volume_max) or risk>budget:
        return None
    if (sign*(tp-entry)-slip)*value*volume-commission*volume<=0:
        return None
    return Plan(signal.symbol,signal.strategy_id,signal.side,style,decision_time,float(entry),float(sl),float(tp),float(volume),float(risk))
