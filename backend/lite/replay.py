"""Two isolated research portfolios, one causal market timeline. No broker dispatch."""
from dataclasses import asdict, dataclass, field
from decimal import Decimal, ROUND_FLOOR, ROUND_CEILING
from collections import Counter
import math
from pydantic import BaseModel, ConfigDict, Field
from backend.core.models import Side
from backend.lite.contracts import Plan, Style, Outcome
from backend.lite.orchestrator import Orchestrator, fingerprint, FEATURE_SCHEMA
from backend.lite.risk import plan

ENGINE="v3-m02-portfolio-1"

class Assumptions(BaseModel):
    model_config=ConfigDict(extra="forbid",frozen=True,allow_inf_nan=False)
    dataset_namespace: str = Field(min_length=1)
    account_currency: str = Field(min_length=1)
    margin_per_lot: dict[str,float]
    max_total_risk_fraction: float = Field(default=.01,gt=0,le=.05)
    max_margin_fraction: float = Field(default=.5,gt=0,lt=1)
    max_positions: int = Field(default=3,ge=1,le=20)
    max_quote_age_ms: int = Field(default=90000,gt=0)
    max_daily_dd_fraction: float = Field(default=.03,gt=0,le=.2)
    max_total_dd_fraction: float = Field(default=.10,gt=0,le=.5)
    kill_at_ms: int | None = Field(default=None,ge=0)
    blackout_ms: tuple[tuple[int,int],...] = ()
    normal_be_at_r: float = Field(default=.5,gt=0)
    normal_trail_start_r: float = Field(default=1.,gt=0)
    normal_trail_distance_r: float = Field(default=.5,gt=0)

@dataclass
class Position:
    candidate: object
    plan: Plan
    open_ms: int
    sl: float
    peak_r: float = 0.

@dataclass
class Pending:
    candidate: object
    decision_ms: int

@dataclass
class Book:
    balance: float
    equity: float
    peak: float
    day_start: float
    day: int | None = None
    daily_locked: bool = False
    killed: bool = False
    positions: dict = field(default_factory=dict)
    pending: dict = field(default_factory=dict)
    max_dd: float = 0.
    max_margin: float = 0.
    max_positions: int = 0
    liquidation_due: set = field(default_factory=set)

class PortfolioReplay:
    def __init__(self,market,cfg,assumptions):
        self.market=market; self.cfg=cfg
        self.a=Assumptions.model_validate(assumptions)
        if set(self.a.margin_per_lot)!=set(market.specs) or any(
            not math.isfinite(v) or v<=0 for v in self.a.margin_per_lot.values()):
            raise ValueError("explicit positive account-currency margin required")
        if any(not 0<=start<end for start,end in self.a.blackout_ms):
            raise ValueError("invalid blackout interval")
        self.orchestrator=Orchestrator(cfg)
        self.manifest={"engine":ENGINE,"feature_schema":FEATURE_SCHEMA,"market":market.manifest,
                       "config":cfg.model_dump(mode="json"),"assumptions":self.a.model_dump(mode="json"),
                       "policy":"highest quant confidence per style; deterministic ties; no trained model"}
        self.run_id=fingerprint(self.manifest)
        self._reset()

    def _reset(self):
        capital=self.cfg.starting_equity
        self.books={s:Book(capital,capital,capital,capital) for s in Style}
        self.quotes={}; self.scanned={}; self.finished=set()
        self.outcomes=[]; self.details=[]; self.events=[]; self.blocks=Counter()

    def _event(self,kind,style,symbol,now,**fields):
        self.events.append(dict(kind=kind,style=style.value,symbol=symbol,time_ms=now,**fields))

    def _block(self,style,symbol,now,reason):
        self.blocks[reason]+=1; self._event("BLOCK",style,symbol,now,reason=reason)

    def _pnl(self,p,quote):
        sp=self.market.specs[p.plan.symbol]; sign=1 if p.plan.side==Side.BUY else -1
        exit_price=quote-sign*self.cfg.slippage_points*sp.point
        net=(exit_price-p.plan.entry)*sign*sp.tick_value/sp.tick_size*p.plan.volume-sp.commission_per_lot*p.plan.volume
        return net,exit_price

    def _mark_price(self,p,o):
        return o.bid if p.plan.side==Side.BUY else o.ask

    def _totals(self,book):
        equity=book.balance; margin=risk=0.
        for symbol,p in book.positions.items():
            equity+=self._pnl(p,self._mark_price(p,self.quotes[symbol]))[0]
            margin+=p.plan.volume*self.a.margin_per_lot[symbol]
            risk+=p.plan.initial_risk
        return equity,margin,risk

    def _refresh(self,now):
        for style,b in self.books.items():
            equity,margin,_=self._totals(b)
            b.equity=equity; b.peak=max(b.peak,equity)
            b.max_dd=max(b.max_dd,(b.peak-equity)/b.peak)
            b.max_margin=max(b.max_margin,margin); b.max_positions=max(b.max_positions,len(b.positions))
            b.daily_locked |= equity<=b.day_start*(1-self.a.max_daily_dd_fraction)
            b.killed |= (equity<=0 or equity<=margin or equity<=b.peak*(1-self.a.max_total_dd_fraction) or
                         (self.a.kill_at_ms is not None and now>=self.a.kill_at_ms))
            if b.killed or b.daily_locked:
                b.pending.clear()
                b.liquidation_due.update(b.positions)

    def _new_day(self,now):
        for b in self.books.values():
            day=now//86400000
            if day!=b.day:
                b.day=day; b.day_start=b.equity; b.daily_locked=False

    def _close(self,style,b,symbol,now,quote,reason):
        p=b.positions.pop(symbol)
        b.liquidation_due.discard(symbol)
        net,exit_price=self._pnl(p,quote)
        b.balance+=net
        c=p.candidate; sp=self.market.specs[symbol]
        opportunity=fingerprint([self.a.dataset_namespace,c.opportunity])
        data={"opportunity":opportunity,"candidate":c.action_id,"plan":asdict(p.plan),
              "spec":sp.model_dump(mode="json"),"open_ms":p.open_ms,"close_ms":now,
              "exit_price":exit_price,"reason":reason,"net":net,"features":c.features,
              "engine":ENGINE,"mode":self.market.modes[symbol],"currency":self.a.account_currency}
        action=fingerprint(data)
        outcome=Outcome(opportunity=opportunity,action_id=action,style=style,
            decision_time=p.plan.decision_time,open_time=p.open_ms//1000,close_time=now//1000,
            net_money=net,net_r=net/p.plan.initial_risk,reason=reason,features=c.features)
        self.outcomes.append(outcome)
        self.details.append(dict(action_id=action,**data,final_sl=p.sl,
            commission=sp.commission_per_lot*p.plan.volume,training_eligible=reason!="DATA_END",
            simulated=True,source="BACKTEST"))
        self._event("CLOSE",style,symbol,now,reason=reason,net=net,action_id=action)

    def _advance(self,style,b,o):
        p=b.positions.get(o.symbol)
        if p is None: return
        quote=self._mark_price(p,o)
        if b.killed or b.daily_locked or o.symbol in b.liquidation_due:
            self._close(style,b,o.symbol,o.time_ms,quote,"KILL" if b.killed else "DAILY_DD")
            return
        buy=p.plan.side==Side.BUY
        spread=o.ask-o.bid
        # M1 highs/lows are observed only when that interval has completed.
        if o.kind=="CLOSE" and p.open_ms<=o.start_ms:
            low=o.low+(0 if buy else spread); high=o.high+(0 if buy else spread)
            stop=low<=p.sl if buy else high>=p.sl
            target=high>=p.plan.tp if buy else low<=p.plan.tp
            if stop:
                # Normal stop/target execution within observed interval. Gaps handled at OPEN.
                self._close(style,b,o.symbol,o.time_ms,p.sl,"STOP"); return
            if target:
                self._close(style,b,o.symbol,o.time_ms,p.plan.tp,"TARGET"); return
        else:
            if (quote<=p.sl if buy else quote>=p.sl):
                self._close(style,b,o.symbol,o.time_ms,quote,"STOP"); return
            if (quote>=p.plan.tp if buy else quote<=p.plan.tp):
                self._close(style,b,o.symbol,o.time_ms,p.plan.tp,"TARGET"); return
        if o.last:
            self._close(style,b,o.symbol,o.time_ms,quote,"DATA_END"); return
        if style==Style.NORMAL:
            if o.time_ms-p.open_ms>=self.cfg.normal_max_hold_bars*60000:
                self._close(style,b,o.symbol,o.time_ms,quote,"TIME"); return
            sign=1 if buy else -1
            risk=abs(p.plan.entry-p.plan.sl)
            p.peak_r=max(p.peak_r,sign*(quote-p.plan.entry)/risk)
            if p.peak_r>=self.a.normal_be_at_r:
                sp=self.market.specs[o.symbol]
                costs=sp.commission_per_lot*sp.tick_size/sp.tick_value+self.cfg.slippage_points*sp.point
                lock=max(costs,(p.peak_r-self.a.normal_trail_distance_r)*risk
                         if p.peak_r>=self.a.normal_trail_start_r else costs)
                desired=p.plan.entry+sign*lock
                tick=Decimal(str(sp.tick_size))
                desired=float((Decimal(str(desired))/tick).to_integral_value(
                    rounding=ROUND_FLOOR if buy else ROUND_CEILING)*tick)
                minimum=max(sp.stops_level,sp.freeze_level)*sp.point
                if sign*(desired-p.sl)>0 and sign*(quote-desired)>minimum and sign*(p.plan.tp-desired)>0:
                    p.sl=desired
                    self._event("MOVE_SL",style,o.symbol,o.time_ms,sl=desired)

    def _safety_close(self,observations,now):
        # Only fresh observations may execute forced liquidation.
        for symbol in sorted(observations):
            o=observations[symbol]
            for style,b in self.books.items():
                if symbol in b.positions and (b.killed or b.daily_locked or symbol in b.liquidation_due):
                    self._close(style,b,symbol,now,self._mark_price(b.positions[symbol],o),
                                "KILL" if b.killed else "DAILY_DD")

    def _observe(self,observations,now):
        fresh={}
        for o in observations:
            self.quotes[o.symbol]=o; fresh[o.symbol]=o
            for style,b in self.books.items():
                self._advance(style,b,o)
                if o.last:
                    b.pending.pop(o.symbol,None)
            if o.last: self.finished.add(o.symbol)
        self._refresh(now); self._safety_close(fresh,now); self._refresh(now)
        return fresh

    def _admit(self,b,p,now,*,fill=False):
        if b.killed or b.daily_locked or b.liquidation_due: return "LOCKED"
        if any(start<=now<end for start,end in self.a.blackout_ms): return "BLACKOUT"
        if p.symbol in b.positions or len(b.positions)+len(b.pending)>=self.a.max_positions:
            return "POSITION_CAP"
        if any(now-self.quotes[s].time_ms>self.a.max_quote_age_ms for s in b.positions):
            return "STALE_PORTFOLIO"
        equity,margin,risk=self._totals(b)
        for pending in b.pending.values():
            other=pending.candidate.plan
            risk+=other.initial_risk; margin+=other.volume*self.a.margin_per_lot[other.symbol]
        if fill:
            # Reserve actual immediate liquidation friction before admission.
            o=self.quotes[p.symbol]
            equity+=self._pnl(Position(None,p,now,p.sl),o.bid if p.side==Side.BUY else o.ask)[0]
        if equity<=0 or margin+p.volume*self.a.margin_per_lot[p.symbol]>equity*self.a.max_margin_fraction:
            return "MARGIN"
        if risk+p.initial_risk>equity*self.a.max_total_risk_fraction+1e-8:
            return "TOTAL_RISK"
        if p.initial_risk>equity*self.cfg.risk_fraction+1e-8: return "INDIVIDUAL_RISK"
        return ""

    def _scan(self,o):
        symbol=o.symbol; now=o.time_ms
        if symbol in self.finished: return
        bars,end=self.market.closed_bars(symbol,now)
        if not bars or end==self.scanned.get(symbol): return
        self.scanned[symbol]=end
        for style,b in self.books.items():
            if symbol in b.positions or symbol in b.pending or b.killed or b.daily_locked or b.liquidation_due: continue
            cs=self.orchestrator.candidates(bars,self.market.specs[symbol],b.equity,now//1000,(o.bid,o.ask))
            choices=sorted((c for c in cs if c.plan.style==style),
                           key=lambda c:(-c.signal.confidence,c.plan.strategy,c.plan.side.value,c.action_id))
            # One deterministic candidate per style/symbol/opportunity. Do not inflate evidence.
            if not choices: continue
            c=choices[0]
            reason=self._admit(b,c.plan,now)
            if reason: self._block(style,symbol,now,reason); continue
            b.pending[symbol]=Pending(c,now)
            self._event("RESERVE",style,symbol,now,opportunity=c.opportunity,risk=c.plan.initial_risk)

    def _expire(self,now):
        for style,b in self.books.items():
            for symbol,p in list(b.pending.items()):
                if now-p.decision_ms>self.cfg.max_order_age_seconds*1000:
                    del b.pending[symbol]; self._block(style,symbol,now,"EXPIRED")

    def _fill(self,o):
        symbol=o.symbol; now=o.time_ms
        if o.last or symbol in self.finished: return
        for style,b in self.books.items():
            pending=b.pending.get(symbol)
            if pending is None: continue
            # Same-timestamp M1 close -> next interval OPEN is causal; ticks strictly later.
            if now<pending.decision_ms or (o.kind=="TICK" and now<=pending.decision_ms): continue
            del b.pending[symbol]
            c=pending.candidate
            p=plan(c.signal,style,self.market.specs[symbol],o.bid,o.ask,b.equity,self.cfg,c.plan.decision_time)
            if p is None: self._block(style,symbol,now,"REAUTHORIZE"); continue
            reason=self._admit(b,p,now,fill=True)
            if reason: self._block(style,symbol,now,reason); continue
            b.positions[symbol]=Position(c,p,now,p.sl)
            self._event("OPEN",style,symbol,now,decision_ms=pending.decision_ms,entry=p.entry,sl=p.sl,tp=p.tp,
                        volume=p.volume,risk=p.initial_risk,opportunity=c.opportunity)
            self._refresh(now)
            self._safety_close({symbol:o},now); self._refresh(now)

    def run(self):
        self._reset()
        for now,closes,quotes in self.market.timeline():
            self._new_day(now); self._refresh(now); self._expire(now)
            close_marks=self._observe(closes,now)
            for o in close_marks.values(): self._scan(o)
            quote_marks=self._observe(quotes,now)
            for symbol in sorted(quote_marks):
                self._fill(quote_marks[symbol])
            for symbol in sorted(quote_marks):
                o=quote_marks[symbol]
                if o.kind=="TICK": self._scan(o)
        for b in self.books.values():
            if b.positions: raise RuntimeError("unsettled replay position")
            b.pending.clear()
        reports={}
        eligible=[o for o,d in zip(self.outcomes,self.details,strict=True) if d["training_eligible"]]
        coverage={s:{o.opportunity for o in eligible if o.style==s} for s in Style}
        for style,b in self.books.items():
            rs=[o for o in self.outcomes if o.style==style]
            gains=sum(max(o.net_money,0.) for o in rs); losses=sum(max(-o.net_money,0.) for o in rs)
            reports[style.value]={"balance":b.balance,"net_money":b.balance-self.cfg.starting_equity,
                "trades":len(rs),"expectancy_r":sum(o.net_r for o in rs)/len(rs) if rs else None,
                "profit_factor":gains/losses if losses else None,"max_dd_fraction":b.max_dd,
                "max_margin":b.max_margin,"max_positions":b.max_positions,"killed":b.killed}
        return {"run_id":self.run_id,"simulation_only":True,"profitability":"INSUFFICIENT_EVIDENCE",
                "books":reports,"no_trade":{"net_money":0.,"trades":0},"blocks":dict(self.blocks),
                "training_eligible":len(eligible),"paired_opportunities":len(set.intersection(*coverage.values())),
                "unique_opportunities":len(set.union(*coverage.values()))}
