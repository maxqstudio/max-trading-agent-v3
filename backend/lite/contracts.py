from dataclasses import dataclass
from enum import Enum
from backend.core.models import Side

class Style(str, Enum):
    NORMAL = "NORMAL"
    HIT_RUN = "HIT_RUN"

@dataclass(frozen=True)
class Plan:
    symbol: str
    strategy: str
    side: Side
    style: Style
    decision_time: int
    entry: float
    sl: float
    tp: float
    volume: float
    initial_risk: float

@dataclass(frozen=True)
class Outcome:
    opportunity: str
    action_id: str
    style: Style
    decision_time: int
    open_time: int
    close_time: int
    net_money: float
    net_r: float
    reason: str
    features: tuple[float, ...]
    source: str = "BACKTEST"
