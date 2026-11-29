"""Deterministic candidate -> plan -> score -> abstain pipeline. No broker transport."""
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from backend.core.config import TradingConfig
from backend.core.models import Bar, SymbolSpec, Side, TradeSignal
from backend.features.regime import classify_regime
from backend.features.htf import htf_bias, session_of
from backend.features.daylevels import prev_day_range
from backend.strategies.registry import StrategySuite, STRATEGY_CLASSES
from backend.lite.risk import plan
from backend.lite.contracts import Style, Plan

STRATEGIES=tuple(STRATEGY_CLASSES)
FEATURE_SCHEMA="v3-action-1"

def fingerprint(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

@dataclass(frozen=True)
class Candidate:
    opportunity: str
    action_id: str
    plan: Plan
    features: tuple[float,...]
    signal: TradeSignal

class Orchestrator:
    def __init__(self,cfg: TradingConfig):
        self.cfg=cfg
        self.suite=StrategySuite.from_config(cfg)

    def candidates(self, bars: list[Bar], spec: SymbolSpec, equity: float, now: int, quote: tuple[float, float] | None = None) -> list[Candidate]:
        if not bars or any(b.symbol!=spec.symbol or b.timeframe!="M1" or b.timestamp+60>now for b in bars):
            raise ValueError("only completed matching M1 bars allowed")
        if any(a.timestamp>=b.timestamp for a,b in zip(bars,bars[1:])):
            raise ValueError("unordered bars")
        for b in bars:
            if not all(math.isfinite(v) for v in (b.open,b.high,b.low,b.close,b.volume,b.spread_points)) or min(b.low,b.open,b.close)<=0 or b.low>min(b.open,b.close) or b.high<max(b.open,b.close) or b.spread_points<0 or b.volume<0:
                raise ValueError("invalid market input")
        if now-(bars[-1].timestamp+60)>self.cfg.max_order_age_seconds:
            return []
        assessment=classify_regime(bars[-300:])
        if assessment is None:
            return []
        snap=assessment.indicators
        b=bars[-1]; atr=snap.atr14
        if atr<=0 or not math.isfinite(atr):
            return []
        context=dict(prev_day=prev_day_range(bars),htf_m15=htf_bias(bars,15),htf_h1=htf_bias(bars,60))
        bid,ask=quote if quote is not None else (b.close,b.close+b.spread_points*spec.point)
        signals=self.suite.scan_all(spec.symbol,bars[-300:],snap,assessment.regime,context)
        out=[]
        for sig in signals:
            for style in Style:
                p=plan(sig,style,spec,bid,ask,equity,self.cfg,now)
                if p is None: continue
                sign=1 if p.side==Side.BUY else -1
                features=(float(style==Style.HIT_RUN),float(sign),sig.confidence,
                    (b.close-snap.ema21)/atr,(snap.ema9-snap.ema50)/atr,
                    snap.rsi14/100,snap.adx14/100,snap.rel_volume,snap.body_atr_ratio,
                    (ask-bid)/atr,abs(p.entry-p.sl)/atr,abs(p.tp-p.entry)/atr,
                    float(htf_bias(bars,5)),float(context["htf_m15"]),
                    *tuple(float(sig.strategy_id==s) for s in STRATEGIES))
                if not all(math.isfinite(v) for v in features): continue
                opp=fingerprint([spec.symbol,b.timestamp+60])
                aid=fingerprint([opp,sig.strategy_id,p.side.value,style.value,FEATURE_SCHEMA,self.cfg.model_dump(mode="json")])
                out.append(Candidate(opp,aid,p,features,sig.model_copy(deep=True)))
        return sorted(out,key=lambda c:c.action_id)

    @staticmethod
    def select(candidates, predictor=None, *, minimum_net_r=.05):
        # Untrained agents abstain; no default artificial confidence.
        if predictor is None or not candidates:
            return None
        scores=predictor.predict([c.features for c in candidates])
        if any(not math.isfinite(float(s)) for s in scores):
            return None
        ranked=sorted(zip(candidates,scores,strict=True),key=lambda x:(-float(x[1]),x[0].action_id))
        winner,score=ranked[0]
        return winner if math.isfinite(float(score)) and score>minimum_net_r else None
