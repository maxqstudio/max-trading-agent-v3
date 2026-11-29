from pydantic import BaseModel, ConfigDict, Field

class TradingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    strategies: dict[str, dict] = Field(default_factory=dict)
    starting_equity: float = Field(default=10000, gt=0)
    risk_fraction: float = Field(default=.0025, gt=0, le=.01)
    max_spread_atr: float = Field(default=.15, gt=0)
    slippage_points: float = Field(default=2, ge=0)
    fixed_sl_money: float = Field(default=2, gt=0)
    fixed_tp_money: float = Field(default=1, gt=0)
    normal_max_hold_bars: int = Field(default=10, ge=1)
    max_order_age_seconds: int = Field(default=60, ge=1, le=120)
