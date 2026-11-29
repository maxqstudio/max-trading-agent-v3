"""Offline UTC market observations. Never expose incomplete bars to the scanner."""
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
import math
from backend.lite.orchestrator import fingerprint
from backend.lite.risk import validate_spec

@dataclass(frozen=True, slots=True)
class Observation:
    symbol: str
    time_ms: int
    kind: str
    bid: float
    ask: float
    high: float
    low: float
    start_ms: int
    ordinal: int
    last: bool = False

class Market:
    def __init__(self, bars, specs, ticks=None):
        self.bars={s:tuple(b.model_copy(deep=True) for b in bs) for s,bs in sorted(bars.items())}
        self.specs={s:sp.model_copy(deep=True) for s,sp in specs.items()}
        if not self.bars or set(self.bars)!=set(self.specs) or set(ticks or {})-set(self.bars):
            raise ValueError("explicit matching bars and specs required")
        self.ends={}; self.modes={}; self.groups=defaultdict(list)
        tick_manifest={}
        for s,bs in self.bars.items():
            sp=self.specs[s]; validate_spec(sp)
            if sp.symbol!=s or not bs:
                raise ValueError("missing or mismatched symbol")
            for i,b in enumerate(bs):
                if (b.symbol!=s or b.timeframe!="M1" or b.timestamp<0 or b.timestamp%60 or
                    (i and b.timestamp<bs[i-1].timestamp+60) or
                    not all(math.isfinite(v) for v in (b.open,b.high,b.low,b.close,b.volume,b.spread_points)) or
                    min(b.low,b.open,b.close)<=0 or b.low>min(b.open,b.close) or
                    b.high<max(b.open,b.close) or b.volume<0 or b.spread_points<0):
                    raise ValueError("invalid UTC M1 bars")
            self.ends[s]=[(b.timestamp+60)*1000 for b in bs]
            ts=tuple((ticks or {}).get(s,()))
            if ts:
                self.modes[s]="BID_ASK_TICKS"
                tick_manifest[s]=fingerprint([t.model_dump(mode="json") for t in ts])
                prev=-1
                for i,t in enumerate(ts):
                    if (t.symbol!=s or t.timestamp_ms<prev or
                        not bs[0].timestamp*1000<=t.timestamp_ms<=self.ends[s][-1] or
                        not all(math.isfinite(v) for v in (t.bid,t.ask)) or not 0<t.bid<=t.ask):
                        raise ValueError("invalid tick")
                    prev=t.timestamp_ms
                    self.groups[prev].append(Observation(s,prev,"TICK",t.bid,t.ask,t.bid,t.bid,prev,i,i==len(ts)-1))
            else:
                self.modes[s]="M1_STOP_FIRST"
                for i,b in enumerate(bs):
                    start=b.timestamp*1000; end=start+60000
                    # Previous completed bar's recorded spread, not the current bar's future spread.
                    spread=(bs[i-1].spread_points if i else 0.)*sp.point
                    self.groups[start].append(Observation(s,start,"OPEN",b.open,b.open+spread,b.open,b.open,start,i))
                    self.groups[end].append(Observation(s,end,"CLOSE",b.close,b.close+spread,b.high,b.low,start,i,i==len(bs)-1))
        self.manifest={"bars":{s:fingerprint([b.model_dump(mode="json") for b in bs]) for s,bs in self.bars.items()},
            "ticks":tick_manifest,"specs":{s:sp.model_dump(mode="json") for s,sp in sorted(self.specs.items())},
            "modes":self.modes,"timestamps":"UTC","m1_spread":"previous completed bar; constant within interval",
            "start_ms":min(self.groups),"end_ms":max(self.groups)}

    def timeline(self):
        for stamp in sorted(self.groups):
            observations=self.groups[stamp]
            yield stamp, sorted((o for o in observations if o.kind=="CLOSE"),key=lambda o:o.symbol), sorted(
                (o for o in observations if o.kind!="CLOSE"),key=lambda o:(o.symbol,o.ordinal))

    def closed_bars(self,symbol,time_ms):
        end=bisect_right(self.ends[symbol],time_ms)
        # Three calendar days of trading bars are enough for bounded causal context.
        return list(self.bars[symbol][max(0,end-4320):end]),end
