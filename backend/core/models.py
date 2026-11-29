from __future__ import annotations
from enum import Enum
from typing import Literal
from datetime import datetime, timezone
from pydantic import BaseModel, Field
def utc_now_ms():
    return int(datetime.now(timezone.utc).timestamp()*1000)

class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class MarketRegime(str, Enum):
    TRENDING_BULL = "TRENDING_BULL"
    TRENDING_BEAR = "TRENDING_BEAR"
    RANGING = "RANGING"
    HIGH_VOL_SPIKE = "HIGH_VOL_SPIKE"
    LOW_VOL_CHOP = "LOW_VOL_CHOP"



class Bar(BaseModel):
    symbol: str
    timeframe: str = "M1"
    timestamp: int  # Unix epoch seconds (bar open time)
    open: float
    high: float
    low: float
    close: float
    volume: float = 1.0
    spread_points: float = 10.0


class SymbolSpec(BaseModel):
    symbol: str  # Logical symbol e.g. XAUUSD
    broker_symbol: str  # Broker symbol e.g. XAUUSDm
    digits: int = 5
    point: float = 0.00001
    tick_size: float = 0.00001
    tick_value: float = 1.0
    contract_size: float = 100000.0
    volume_min: float = 0.01
    volume_max: float = 100.0
    volume_step: float = 0.01
    stops_level: int = 10
    freeze_level: int = 0
    filling_mode: Literal["IOC", "FOK", "RETURN"] = "IOC"
    commission_per_lot: float = 7.0


class TickSnapshot(BaseModel):
    symbol: str
    bid: float
    ask: float
    spread_points: float
    timestamp_ms: int = Field(default_factory=utc_now_ms)



class TradeSignal(BaseModel):
    symbol: str
    strategy_id: str
    side: Side
    entry_price: float
    sl_price: float
    tp_price: float
    atr: float
    confidence: float  # Raw strategy setup quality [0, 1]
    regime: MarketRegime
    reason: str = ""
    features: dict[str, float] = Field(default_factory=dict)
    # Staged targets before tp_price (nearest first). Passing one steps the stop up.
    tp_stages: list[float] = Field(default_factory=list)
    timestamp: int = 0



