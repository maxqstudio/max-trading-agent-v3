from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np

from backend.core.models import Bar, DLPrediction, MarketRegime, Side, TradeSignal
from backend.features.htf import alignment, session_of
from backend.features.indicators import IndicatorSnapshot, atr, ema
from backend.features.structure import ALIGNED_NAMES, aligned_context

REGIME_INDEX: dict[MarketRegime, int] = {
    MarketRegime.TRENDING_BULL: 0,
    MarketRegime.TRENDING_BEAR: 1,
    MarketRegime.RANGING: 2,
    MarketRegime.HIGH_VOL_SPIKE: 3,
    MarketRegime.LOW_VOL_CHOP: 4,
}

STRATEGY_INDEX: dict[str, int] = {
    "liquidity_sweep": 0,
    "micro_breakout": 1,
    "ema_vwap_pullback": 2,
    "tick_imbalance": 3,
}
# Strategies added after the first 24 columns get their one-hot at the end instead.
LATE_STRATEGIES: tuple[str, ...] = ("structure_shift", "day_range_reversal", "band_reversion")

META_FEATURE_NAMES: list[str] = [
    "regime_bull",
    "regime_bear",
    "regime_range",
    "regime_highvol",
    "regime_chop",
    "strat_sweep",
    "strat_breakout",
    "strat_pullback",
    "strat_imbalance",
    "side_sign",
    "raw_confidence",
    "adx_norm",
    "rsi14_norm",
    "vol_ratio",
    "bb_rank",
    "wick_align",
    "body_atr_ratio",
    "spread_atr_ratio",
    "session_sin",
    "session_cos",
    "legacy_reserved_0",
    "legacy_reserved_1",
    "legacy_reserved_2",
    "legacy_reserved_3",
    # Appended later; models trained before these existed use only the first 24 columns.
    "htf_m15_align",
    "htf_h1_align",
    "session_asia",
    "session_london",
    "session_newyork",
    # Structure context (with the trade = +1, against = -1)
    "strat_structure_shift",
    "strat_day_range_reversal",
    "strat_band_reversion",
    "sd_zone_align",
    "kumo_align",
    "bb_pos_align",
    "engulf_align",
    # Ichimoku checklist (M1 and M15), Tenkan/Kijun cross, Chikou, future cloud, cloud thickness, Kijun stretch
    "ichi_score_align",
    "ichi_m15_align",
    "ichi_tk_cross_align",
    "ichi_chikou_align",
    "ichi_future_cloud_align",
    "ichi_cloud_thick_atr",
    "ichi_kijun_dist_align",
    # Trend (EMA 20 vs EMA 100 and their slope), Stochastic 14,3,3, position in yesterday's range
    "ema20_100_align",
    "stoch_align",
    "prev_day_pos_align",
    # Schema-v2 causal market shape features. No absolute-price columns are used.
    "log_return_lag_1",
    "log_return_lag_3",
    "log_return_lag_5",
    "log_return_lag_10",
    "log_return_lag_15",
    "roc_5",
    "roc_14",
    "atr_close_ratio",
    "bollinger_width_normalized",
    "bollinger_position_relative",
    "body_range_ratio",
    "upper_wick_ratio",
    "lower_wick_ratio",
    "relative_volume_20",
    "vwap_distance_atr_20",
    "weekday_sin",
    "weekday_cos",
]
BASE_META_FEATURES = 24
FEATURE_SCHEMA_VERSION = 3


def build_sequence_tensor(bars: list[Bar], seq_len: int = 32, point: float = 0.01) -> np.ndarray | None:
    """Build strictly causal normalized sequence tensor of shape (seq_len, 8) for 1D-CNN."""
    if len(bars) < seq_len + 16:
        return None
    window = bars[-(seq_len + 16) :]
    opens = np.array([b.open for b in window], dtype=np.float64)
    highs = np.array([b.high for b in window], dtype=np.float64)
    lows = np.array([b.low for b in window], dtype=np.float64)
    closes = np.array([b.close for b in window], dtype=np.float64)
    vols = np.array([max(b.volume, 1.0) for b in window], dtype=np.float64)
    spreads = np.array([b.spread_points * point for b in window], dtype=np.float64)

    atr_vals = atr(highs, lows, closes, 14)
    e21 = ema(closes, 21)

    seq = np.zeros((seq_len, 8), dtype=np.float64)
    start = len(window) - seq_len
    vol_mean = float(np.mean(vols[start:])) + 1e-9

    for idx in range(seq_len):
        i = start + idx
        a = max(float(atr_vals[i]), 1e-9)
        bar_rng = max(float(highs[i] - lows[i]), 1e-9)
        prev_c = float(closes[i - 1]) if i > 0 else float(opens[i])
        ret_atr = np.clip((closes[i] - prev_c) / a, -4.0, 4.0) / 4.0
        hl_atr = np.clip(bar_rng / a, 0.0, 4.0) / 4.0
        body_dir = np.clip((closes[i] - opens[i]) / a, -3.0, 3.0) / 3.0
        up_wick = (highs[i] - max(opens[i], closes[i])) / bar_rng
        dn_wick = (min(opens[i], closes[i]) - lows[i]) / bar_rng
        rel_vol = np.clip(vols[i] / vol_mean, 0.0, 4.0) / 4.0
        ema_dist = np.clip((closes[i] - e21[i]) / (3.0 * a), -1.0, 1.0)
        sp_atr = np.clip(spreads[i] / a, 0.0, 1.5) / 1.5

        seq[idx] = [ret_atr, hl_atr, body_dir, up_wick, dn_wick, rel_vol, ema_dist, sp_atr]
    return seq


def build_dl_training_dataset(
    bars: list[Bar],
    seq_len: int = 32,
    horizon: int = 8,
    point: float = 0.01,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (X, y_dir, y_vol) strictly causally using Triple-Barrier style horizon labels.
    y_dir: 0=down, 1=flat, 2=up; y_vol: 1 if future range expands > 1.25x current ATR else 0.
    """
    min_needed = seq_len + 20 + horizon
    if len(bars) < min_needed:
        return (
            np.empty((0, seq_len, 8), dtype=np.float64),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.float64),
        )

    highs = np.array([b.high for b in bars], dtype=np.float64)
    lows = np.array([b.low for b in bars], dtype=np.float64)
    closes = np.array([b.close for b in bars], dtype=np.float64)
    atr_vals = atr(highs, lows, closes, 14)

    xs: list[np.ndarray] = []
    ys_dir: list[int] = []
    ys_vol: list[float] = []

    for end_idx in range(seq_len + 16, len(bars) - horizon):
        seq = build_sequence_tensor(bars[: end_idx + 1], seq_len=seq_len, point=point)
        if seq is None:
            continue
        cur_close = float(closes[end_idx])
        cur_atr = max(float(atr_vals[end_idx]), 1e-9)
        up_barrier = cur_close + 0.9 * cur_atr
        dn_barrier = cur_close - 0.9 * cur_atr

        label = 1  # flat default
        fut_hi = cur_close
        fut_lo = cur_close
        for j in range(end_idx + 1, end_idx + horizon + 1):
            fut_hi = max(fut_hi, float(highs[j]))
            fut_lo = min(fut_lo, float(lows[j]))
            hit_up = highs[j] >= up_barrier
            hit_dn = lows[j] <= dn_barrier
            if hit_up and not hit_dn:
                label = 2
                break
            if hit_dn and not hit_up:
                label = 0
                break
        vol_exp = 1.0 if (fut_hi - fut_lo) >= 1.35 * cur_atr else 0.0
        xs.append(seq)
        ys_dir.append(label)
        ys_vol.append(vol_exp)

    if not xs:
        return (
            np.empty((0, seq_len, 8), dtype=np.float64),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.float64),
        )
    return np.stack(xs, axis=0), np.array(ys_dir, dtype=np.int64), np.array(ys_vol, dtype=np.float64)


def extract_meta_features(
    signal: TradeSignal,
    snap: IndicatorSnapshot,
    spread_price: float,
    dl_pred: DLPrediction,
    timestamp_sec: int,
    htf: tuple[int, int] = (0, 0),
    server_offset_sec: int = 0,
    structure: dict[str, float] | None = None,
    bars: list[Bar] | None = None,
    point: float = 0.01,
) -> np.ndarray:
    """Build a causal tabular vector from a closed M1 bar; legacy reserved columns stay zero."""
    reg_oh = [0.0] * 5
    reg_oh[REGIME_INDEX.get(signal.regime, 2)] = 1.0

    strat_oh = [0.0] * 4
    if signal.strategy_id in STRATEGY_INDEX:
        strat_oh[STRATEGY_INDEX[signal.strategy_id]] = 1.0
    elif signal.strategy_id not in LATE_STRATEGIES:
        strat_oh[0] = 1.0  # unknown ids keep the old behaviour

    is_buy = signal.side == Side.BUY
    side_sign = 1.0 if is_buy else -1.0
    wick_align = snap.lower_wick_ratio if is_buy else snap.upper_wick_ratio
    vol_ratio = snap.atr14 / max(snap.atr_baseline, 1e-9)
    spread_atr = spread_price / max(snap.atr14, 1e-9)

    timestamp_utc = timestamp_sec - server_offset_sec
    hour_utc = ((timestamp_utc % 86400) / 3600.0) if timestamp_utc > 0 else 12.0
    angle = 2.0 * math.pi * hour_utc / 24.0

    dl_align = dl_pred.prob_up if is_buy else dl_pred.prob_down
    dl_against = dl_pred.prob_down if is_buy else dl_pred.prob_up

    vec = [
        *reg_oh,
        *strat_oh,
        side_sign,
        float(signal.confidence),
        min(snap.adx14 / 50.0, 1.5),
        (snap.rsi14 - 50.0) / 50.0,
        min(vol_ratio, 3.0),
        snap.bb_width_pct_rank,
        wick_align,
        min(snap.body_atr_ratio, 3.0),
        min(spread_atr, 1.5),
        math.sin(angle),
        math.cos(angle),
        dl_align,
        dl_against,
        dl_pred.prob_flat,
        dl_pred.vol_expansion,
        float(alignment(side_sign, htf[0])),
        float(alignment(side_sign, htf[1])),
    ]
    sess = session_of(timestamp_sec, server_offset_sec) if timestamp_sec > 0 else "london"
    vec += [
        1.0 if sess == "asia" else 0.0,
        1.0 if sess in ("london", "overlap") else 0.0,
        1.0 if sess in ("newyork", "overlap") else 0.0,
    ]
    vec += [1.0 if signal.strategy_id == s else 0.0 for s in LATE_STRATEGIES]
    vec += aligned_context(structure, side_sign)
    vec += _causal_market_shape_features(bars, timestamp_utc, snap, point)
    return np.array(vec, dtype=np.float64)


def _causal_market_shape_features(
    bars: list[Bar] | None, timestamp_sec: int, snap: IndicatorSnapshot, point: float,
) -> list[float]:
    """Return schema-v2 features computed only from the closed-bar prefix."""
    zeros = [0.0] * 17
    if not bars:
        return zeros
    closes = np.asarray([b.close for b in bars], dtype=np.float64)
    if not len(closes) or not np.isfinite(closes).all() or np.any(closes <= 0):
        return zeros
    close = float(closes[-1])

    def log_return(lag: int) -> float:
        if len(closes) <= lag:
            return 0.0
        return float(np.clip(math.log(close / float(closes[-1 - lag])), -0.25, 0.25))

    returns = [log_return(lag) for lag in (1, 3, 5, 10, 15)]
    roc = [float(np.clip(close / float(closes[-1 - period]) - 1.0, -0.5, 0.5))
           if len(closes) > period else 0.0 for period in (5, 14)]
    atr_ratio = float(np.clip(max(float(snap.atr14), 0.0) / close, 0.0, 0.25))

    window = bars[-20:]
    win_close = np.asarray([b.close for b in window], dtype=np.float64)
    mean_close = float(np.mean(win_close)) if len(win_close) else close
    std_close = float(np.std(win_close)) if len(win_close) else 0.0
    upper, lower = mean_close + 2.0 * std_close, mean_close - 2.0 * std_close
    width = max(upper - lower, 0.0)
    normalized_width = float(np.clip(width / max(abs(mean_close), 1e-12), 0.0, 1.0))
    relative_position = float(np.clip((close - lower) / width, -1.0, 2.0)) if width > 1e-12 else 0.5

    last = bars[-1]
    bar_range = max(float(last.high - last.low), max(float(point), 1e-12))
    body_range = float(np.clip((last.close - last.open) / bar_range, -1.0, 1.0))
    upper_wick = float(np.clip((last.high - max(last.open, last.close)) / bar_range, 0.0, 1.0))
    lower_wick = float(np.clip((min(last.open, last.close) - last.low) / bar_range, 0.0, 1.0))
    volumes = np.asarray([max(float(b.volume), 0.0) for b in window], dtype=np.float64)
    vol_mean = float(np.mean(volumes)) if len(volumes) else 0.0
    relative_volume = float(np.clip(volumes[-1] / vol_mean, 0.0, 10.0)) if vol_mean > 0 else 0.0
    vwap_weights = volumes
    vwap = (float(np.average(win_close, weights=vwap_weights))
            if len(win_close) and float(vwap_weights.sum()) > 0 else mean_close)
    vwap_distance = float(np.clip((close - vwap) / max(float(snap.atr14), max(point, 1e-12)), -10.0, 10.0))

    # The existing hour cycle is retained; these add a UTC weekly cycle for day effects.
    weekday = datetime.fromtimestamp(max(timestamp_sec, 0), tz=timezone.utc).weekday() if timestamp_sec > 0 else 0
    week_angle = 2.0 * math.pi * weekday / 7.0
    return [*returns, *roc, atr_ratio, normalized_width, relative_position, body_range,
            upper_wick, lower_wick, relative_volume, vwap_distance,
            math.sin(week_angle), math.cos(week_angle)]


_aligned_start = META_FEATURE_NAMES.index(ALIGNED_NAMES[0])
assert META_FEATURE_NAMES[_aligned_start : _aligned_start + len(ALIGNED_NAMES)] == list(ALIGNED_NAMES)
