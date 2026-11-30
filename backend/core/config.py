from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from backend.core.models import TradingMode

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class AppConfig(BaseModel):
    name: str = "Max Trading Agent V3 Lite"
    version: str = "v3.0"
    # Paper trading by default: validated setups are logged and tracked in the
    # Shadow Arena, but nothing is sent to MT5 until the operator switches mode.
    trading_mode: TradingMode = TradingMode.SHADOW_ONLY
    auto_promote_challenger: bool = False
    database_path: str = "data/max_agent_lite_v3.db"
    kill_switch_path: str = "data/kill_switch_v3.json"
    snapshots_dir: str = "data/snapshots_v3"
    host: str = "127.0.0.1"
    port: int = 8766


class InstrumentsConfig(BaseModel):
    symbols: list[str] = Field(default_factory=lambda: ["XAUUSD", "EURUSD", "GBPUSD", "USDJPY"])
    symbol_suffix: str = ""
    primary_timeframe: str = "M1"
    confirm_timeframe: str = "M5"
    order_ttl_ms: int = 1500
    magic_number: int = 202603


class RiskConfig(BaseModel):
    risk_per_trade_pct: float = 0.50
    min_risk_pct: float = 0.20
    max_risk_pct: float = 1.00
    half_kelly_enabled: bool = True
    max_daily_drawdown_pct: float = 3.00
    max_concurrent_positions: int = 3
    max_usd_correlated_positions: int = 2
    max_spread_atr_ratio: float = 0.30
    max_cost_to_risk_ratio: float = 0.18  # block trade if (spread + commission) > 18% of SL risk
    consecutive_loss_limit: int = 3
    consecutive_loss_cooldown_min: int = 15
    min_rr_ratio: float = 1.25


class ShieldsConfig(BaseModel):
    rollover_blackout_enabled: bool = True
    rollover_start_utc: str = "21:50"
    rollover_end_utc: str = "23:10"
    news_blackout_enabled: bool = True
    news_file: str = "config/news_blackout.json"
    news_buffer_minutes: int = 15
    spread_anomaly_multiplier: float = 2.5
    shock_bar_atr_multiplier: float = 3.0
    shock_cooldown_minutes: int = 10
    friday_flatten_enabled: bool = True
    friday_flatten_utc: str = "20:45"
    preferred_sessions_only: bool = False  # legacy: true = session filter "on" (see FiltersConfig)


class AIConfig(BaseModel):
    dl_seq_len: int = 32
    dl_min_train_samples: int = 120
    dl_epochs: int = 18
    dl_lr: float = 0.008
    ml_min_probability: float = 0.56
    ml_min_train_samples: int = 80
    bandit_forgetting_factor: float = 0.985
    rl_exit_enabled: bool = True
    rl_exit_be_trigger_r: float = 0.80
    rl_exit_trail_trigger_r: float = 1.25
    rl_exit_partial_trigger_r: float = 1.50


class ExperienceConfig(BaseModel):
    source_weights: dict[str, float] = Field(default_factory=lambda: {
        "LIVE": 1.0, "PAPER": 0.85, "SHADOW": 0.85, "BACKTEST": 0.30,
    })
    # When broker labels exist, total virtual learning mass cannot exceed this multiple.
    virtual_to_broker_weight_cap: float = Field(default=1.0, gt=0, allow_inf_nan=False)


class EvolutionConfig(BaseModel):
    schedule_interval_minutes: int = 1440  # 24h retrain cadence (reduces multiple-testing selection bias)
    min_new_paired_experiences: int = 10
    min_bars_for_wfo: int = 220
    oos_min_trades: int = 20
    oos_min_profit_factor: float = 1.20
    oos_max_drawdown_pct: float = 3.00
    monte_carlo_iterations: int = 1000
    monte_carlo_p95_max_dd_pct: float = 4.50
    shadow_min_trades: int = 15
    rollback_live_dd_pct: float = 1.50
    rollback_min_trades: int = 8
    wfo_trials: int = 12
    # Expanding multi-regime window (up to 14 days = 20,160 M1 bars per symbol) with exponential recency decay.
    train_window_bars: int = 20160
    param_window_bars: int = 600
    recency_half_life_days: float = 5.0  # older regimes fade gently (floored at 0.20x) instead of being forgotten
    # Minimum OOS improvement margin required before a newly trained model replaces the Champion.
    dl_min_oos_gain: float = 0.005
    ml_min_oos_gain: float = 0.005
    # The CNN continues from the champion's weights at this fraction of the normal learning rate.
    dl_finetune_lr_mult: float = 0.5
    auto_warmup_on_backfill: bool = True


class SupervisorConfig(BaseModel):
    """AI Supervisor layer between the risk manager and MT5. See backend/engine/supervisor.py."""

    enabled: bool = True
    mode: Literal["periodic", "hybrid", "per_trade"] = "periodic"
    brief_interval_min: int = 15
    timeout_s: float = 6.0
    use_fast_model: bool = True
    effort: str = "low"
    on_unavailable: str = "block"  # block = skip the trade if the LLM is slow/down; allow = trade without veto
    max_calls_per_hour: int = 120
    daily_budget_usd: float = 5.0
    max_price_drift_atr: float = 0.25
    review_in_shadow: bool = True  # also review paper trades so you can judge the supervisor before going live


class ExitConfig(BaseModel):
    """Profit protection for the existing system (MT5 positions + 'existing' paper book)."""

    be_at_r: float = 0.85  # move SL to breakeven (+ spread + commission) once trade reaches +0.85R
    be_offset_r: float = 0.08
    trail_start_r: float = 1.25
    trail_dist_r: float = 0.55
    # Learn per symbol+regime from the two paper books whether Hit & Run beats Normal,
    # and use the winner for real MT5 positions once there is enough evidence.
    adaptive: bool = True
    adaptive_min_samples: int = 20


class HitRunConfig(BaseModel):
    """Hit & Run: close as soon as the trade is in net profit (after spread, commission, swap)."""

    # Close as soon as the net profit (after spread, commission, swap) is at least this much
    # money per trade. $1 also leaves room for slippage on the close.
    fixed_sl_money: float = Field(default=2.0, gt=0, allow_inf_nan=False)
    fixed_tp_money: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    min_net_profit: float = 1.0
    min_cost_multiple: float = 2.0  # floor: net profit must also be >= 2.0x (commission + spread)
    # Its own stop loss, tighter than Normal's (see backend/engine/hitrun_stop.py).
    own_stop: bool = True
    max_loss_mult: float = 4.0  # max loss per trade = this x min_net_profit, commission included
    sl_atr_mult: float = 1.2  # SL distance = this x ATR(M1)...
    sl_min_spread_mult: float = 3.0  # ...but never closer than this x spread
    time_stop_bars: int = 4  # close if not in net profit after this many M1 bars (0 = off)
    # Learn the best SL multiple and time stop per symbol+regime from ghost trades on paper.
    adaptive: bool = True
    adaptive_min_samples: int = 30


class PaperConfig(BaseModel):
    """Three virtual books run side by side on the same setups, in every trading mode."""

    enabled: bool = True
    start_equity: float = 10000.0
    max_hold_min: int = 240
    hit_run: HitRunConfig = Field(default_factory=HitRunConfig)
    # Broker costs for paper trades. None = automatic: learned from your closed MT5 trades,
    # or the symbol default until there are any. A number = manual override for every symbol.
    commission_per_lot: float | None = None  # round trip, account currency per 1.0 lot
    slippage_points: float | None = None  # per fill, against you, on entry and on exit


class FiltersConfig(BaseModel):
    """Direction and session filters (see backend/engine/filters.py).

    "off" never blocks, "on" always blocks, "auto" blocks only after the No Veto paper book
    shows those setups do clearly worse than the rest."""

    htf_mode: Literal["off", "on", "auto"] = "auto"
    htf_timeframe: Literal["M15", "H1", "BOTH"] = "BOTH"
    trend_strategies_require_htf: bool = False
    block_breakout_in_ranging: bool = False
    session_mode: Literal["off", "on", "auto"] = "auto"
    blocked_sessions: list[str] = Field(default_factory=lambda: ["asia", "late"])  # used by "on"
    # M15 Ichimoku checklist (price vs cloud, Tenkan vs Kijun, Chikou, price vs Kijun, future cloud):
    # each +1 with the trade / -1 against; "against" = the sum is -ichimoku_threshold or lower.
    ichimoku_mode: Literal["off", "on", "auto"] = "auto"
    ichimoku_threshold: Literal[2, 3, 4] = 3
    min_samples: int = 30


class TradingConfig(BaseModel):
    experiences: ExperienceConfig = Field(default_factory=ExperienceConfig)
    app: AppConfig = Field(default_factory=AppConfig)
    instruments: InstrumentsConfig = Field(default_factory=InstrumentsConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    shields: ShieldsConfig = Field(default_factory=ShieldsConfig)
    ai: AIConfig = Field(default_factory=AIConfig)
    strategies: dict[str, dict[str, Any]] = Field(default_factory=dict)
    evolution: EvolutionConfig = Field(default_factory=EvolutionConfig)
    supervisor: SupervisorConfig = Field(default_factory=SupervisorConfig)
    exits: ExitConfig = Field(default_factory=ExitConfig)
    paper: PaperConfig = Field(default_factory=PaperConfig)
    filters: FiltersConfig = Field(default_factory=FiltersConfig)


class EnvSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore", populate_by_name=True
    )

    # Shared secret between this server and the MT5 EA. Empty / placeholder = bridge refuses all syncs.
    bridge_auth_token: str = Field(default="", validation_alias="V3_BRIDGE_AUTH_TOKEN")
    # Secret required by the dashboard & any API call that changes state (mode, risk, kill...).
    control_api_token: str = Field(default="", validation_alias="V3_CONTROL_API_TOKEN")
    # Real-money switch. Only settable in .env, never from the dashboard, Telegram or the LLM.
    allow_live_trading: bool = Field(default=False, validation_alias="V3_ALLOW_LIVE_TRADING")
    # LLM providers are resolved by backend/llm/settings.py straight from .env + environment
    # (LLM_PROVIDER_CHAIN, ANTHROPIC_API_KEY, GEMINI_MODEL, ...). Kept here for legacy .env files only.
    llm_provider: str = ""
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    api_host: str = Field(default="127.0.0.1", validation_alias="V3_API_HOST")
    api_port: int = Field(default=8766, validation_alias="V3_API_PORT")


LOCAL_CONFIG_PATH = PROJECT_ROOT / "config" / "local.yaml"  # written by the dashboard Setup page, git-ignored


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_trading_config(
    config_path: str | Path = "config/default.yaml", local_path: str | Path | None = LOCAL_CONFIG_PATH
) -> TradingConfig:
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    raw: dict[str, Any] = {}
    if path.exists():
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    local_file = Path(local_path) if local_path else None
    if local_file is not None and not local_file.is_absolute():
        local_file = PROJECT_ROOT / local_file
    if local_file and local_file.exists():
        local = yaml.safe_load(local_file.read_text(encoding="utf-8")) or {}
        # The trading mode is never taken from the local file: every start begins in the safe default.
        if isinstance(local.get("app"), dict):
            local["app"].pop("trading_mode", None)
            for key in ("name", "version", "database_path", "snapshots_dir", "kill_switch_path", "port"):
                local["app"].pop(key, None)
        if isinstance(local.get("instruments"), dict):
            local["instruments"].pop("magic_number", None)
        raw = _deep_merge(raw, local)
    config = TradingConfig.model_validate(raw)
    # These identifiers partition V3 from every earlier bridge instance and survive stale local YAML.
    config.app.name = "Max Trading Agent V3 Lite"
    config.app.version = "v3.0"
    config.app.database_path = "data/max_agent_lite_v3.db"
    config.app.snapshots_dir = "data/snapshots_v3"
    config.app.kill_switch_path = "data/kill_switch_v3.json"
    config.app.port = 8766
    config.instruments.magic_number = 202603
    return config


def save_local_config(section: str, values: dict[str, Any], local_path: str | Path = LOCAL_CONFIG_PATH) -> None:
    """Persist one config section (e.g. supervisor) to config/local.yaml, atomically."""
    p = Path(local_path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    data = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}) if p.exists() else {}
    data[section] = values
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    tmp.replace(p)


def get_nested_value(data: dict[str, Any], dotted_path: str) -> Any:
    cur: Any = data
    for key in dotted_path.split("."):
        if not isinstance(cur, dict) or key not in cur:
            raise KeyError(f"Path '{dotted_path}' not found at segment '{key}'")
        cur = cur[key]
    return cur


def set_nested_value(data: dict[str, Any], dotted_path: str, value: Any) -> dict[str, Any]:
    out = copy.deepcopy(data)
    parts = dotted_path.split(".")
    cur: Any = out
    for key in parts[:-1]:
        if key not in cur or not isinstance(cur[key], dict):
            cur[key] = {}
        cur = cur[key]
    cur[parts[-1]] = value
    return out
