"""Observed historical quotes first; conservative candle intervals when ticks are absent."""
from bisect import bisect_right
from copy import deepcopy
import math

from backend.evolution.experience_integrity import fingerprint


class ReplayMarket:
    def __init__(self, bars: dict, specs: dict, ticks: dict | None = None):
        self.bars = {symbol: deepcopy(list(values)) for symbol, values in sorted(bars.items())}
        if set(ticks or {}) - set(self.bars):
            raise ValueError("Historical ticks require matching bar context")
        self.specs = specs
        self.ends = {}
        self.events = []
        modes = {}
        for symbol, values in self.bars.items():
            if symbol not in specs or not values:
                raise ValueError("Every symbol requires explicit specification and bars")
            if any(b.symbol != symbol or b.timeframe != "M1" or b.timestamp < 0 for b in values):
                raise ValueError("Replay requires matching UTC M1 bars")
            if any(a.timestamp >= b.timestamp for a, b in zip(values, values[1:])):
                raise ValueError("Bars must be strictly chronological and unique")
            for b in values:
                if not all(math.isfinite(v) for v in (b.open, b.high, b.low, b.close, b.spread_points)):
                    raise ValueError("Nonfinite market input")
                if min(b.open, b.close, b.low) <= 0 or b.high < max(b.open, b.close) or b.low > min(b.open, b.close) or b.spread_points < 0:
                    raise ValueError("Invalid OHLC/spread")
            self.ends[symbol] = [(b.timestamp + 60) * 1000 for b in values]
            quotes = (ticks or {}).get(symbol, [])
            modes[symbol] = "BID_ASK_TICKS" if quotes else "M1_OHLC_STOP_FIRST"
            previous = -1
            if quotes:
                for i, tick in enumerate(quotes):
                    if tick.symbol != symbol or tick.timestamp_ms < previous or not (0 < tick.bid <= tick.ask):
                        raise ValueError("Invalid or unordered historical tick")
                    if not all(math.isfinite(v) for v in (tick.bid, tick.ask)):
                        raise ValueError("Nonfinite historical quote")
                    previous = tick.timestamp_ms
                    self.events.append(dict(symbol=symbol, ordinal=i, time_ms=tick.timestamp_ms,
                        start_ms=tick.timestamp_ms, open=tick.bid, high=tick.bid, low=tick.bid,
                        close=tick.bid, spread=tick.ask - tick.bid, mode=modes[symbol]))
            else:
                for i, b in enumerate(values):
                    self.events.append(dict(symbol=symbol, ordinal=i, time_ms=(b.timestamp + 60) * 1000,
                        start_ms=b.timestamp * 1000, open=b.open, high=b.high, low=b.low, close=b.close,
                        spread=b.spread_points * specs[symbol].point, mode=modes[symbol]))
        self.events.sort(key=lambda e: (e["time_ms"], e["symbol"], e["ordinal"]))
        last = {}
        for i, event in enumerate(self.events):
            last[event["symbol"]] = i
        for i in last.values():
            self.events[i]["last"] = True
        if not self.events:
            raise ValueError("Replay requires historical events")
        self.manifest = {"bars": {s: fingerprint([b.model_dump(mode="json") for b in bs]) for s, bs in self.bars.items()},
                         "events_hash": fingerprint(self.events), "modes": modes, "event_count": len(self.events),
                         "data_start_ms": min(e["start_ms"] for e in self.events),
                         "data_end_ms": max(e["time_ms"] for e in self.events),
                         "timestamps": "UTC", "ohlc_assumptions": "constant recorded spread, adverse gap fills, stop before target"}

    def closed_bars(self, event):
        values = self.bars[event["symbol"]]
        end = bisect_right(self.ends[event["symbol"]], event["time_ms"])
        return values[max(0, end - 300):end], end
