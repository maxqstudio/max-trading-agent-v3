from types import SimpleNamespace

import numpy as np
import pytest

from backend.core.config import TradingConfig
from backend.core.models import Bar, MarketRegime, Side, TradeSignal
from backend.evolution.backtester import CausalBacktester
from backend.evolution.experience_integrity import STYLE_FEATURE_NAMES, STYLE_FEATURE_SCHEMA, fingerprint
from backend.features.dataset import META_FEATURE_NAMES
from backend.risk.manager import DEFAULT_SPECS


def bars_fixture():
    return [Bar(symbol="XAUUSD", timestamp=1_800_000_000 + i * 60,
                open=2650., high=2650.2, low=2649.8, close=2650., spread_points=10)
            for i in range(80)]


def setup(symbol, bars, i, *args):
    if i != 48:
        return None
    signal = TradeSignal(symbol=symbol, strategy_id="liquidity_sweep", side=Side.BUY,
                         entry_price=2650., sl_price=2645., tp_price=2654.,
                         atr=1., confidence=.8, regime=MarketRegime.RANGING)
    return signal, SimpleNamespace(indicators=SimpleNamespace(atr14=1.)), .1, .07, 5., np.zeros(len(META_FEATURE_NAMES))


def collect(monkeypatch, bars, cutoff=None):
    replay = CausalBacktester()
    monkeypatch.setattr(replay, "_scan_setup", setup)
    cfg = TradingConfig()
    cfg.paper.max_hold_min = 10
    return replay.collect_style_pairs({"XAUUSD": bars}, cfg, DEFAULT_SPECS,
                                      cutoff_utc=cutoff or bars[-1].timestamp + 120)


def test_pair_same_setup_net_costs_and_distinct_mode(monkeypatch):
    bars = bars_fixture()
    bars[49] = bars[49].model_copy(update={"high": 2658., "close": 2657.})
    dataset = collect(monkeypatch, bars)
    assert dataset["feature_schema"] == STYLE_FEATURE_SCHEMA
    assert dataset["diagnostics"]["complete_pairs"] == 1
    h, n = dataset["rows"]
    assert h["style"] == "hitrun" and n["style"] == "normal"
    assert h["opportunity_id"] == n["opportunity_id"]
    assert h["open_time_utc"] == n["open_time_utc"] == bars[49].timestamp
    assert h["volume"] == .01 and n["volume"] > h["volume"]
    assert h["exit_reason"] == n["exit_reason"] == "TP"
    assert h["net_money"] == pytest.approx(.91)
    assert len(h["features"]) == len(STYLE_FEATURE_NAMES)
    assert h["features"][-5] == 1 and n["features"][-5] == 0
    assert dataset["dataset_id"] == fingerprint({k: v for k, v in dataset.items() if k != "dataset_id"})
    assert dataset == collect(monkeypatch, bars)


def test_ambiguous_fixed_stop_first_and_censoring(monkeypatch):
    bars = bars_fixture()
    bars[49] = bars[49].model_copy(update={"high": 2658., "low": 2640.})
    dataset = collect(monkeypatch, bars)
    assert [row["exit_reason"] for row in dataset["rows"]] == ["SL", "SL"]
    assert all(row["net_money"] < 0 for row in dataset["rows"])
    unresolved = collect(monkeypatch, bars_fixture())
    assert unresolved["rows"] == [] and unresolved["diagnostics"]["censored"] == 1
    gap = bars_fixture()
    gap.pop(49)
    assert collect(monkeypatch, gap)["diagnostics"]["censored"] == 1


def test_no_future_data_after_cutoff(monkeypatch):
    bars = bars_fixture()
    bars[49] = bars[49].model_copy(update={"high": 2658.})
    cutoff = bars[65].timestamp
    first = collect(monkeypatch, bars, cutoff)
    assert first["diagnostics"]["complete_pairs"] == 1
    bars[70] = bars[70].model_copy(update={"high": 3000., "close": 2900.})
    assert collect(monkeypatch, bars, cutoff) == first
    assert all(row["close_time_utc"] < cutoff for row in first["rows"])


def test_style_candidate_rejection_names_infeasible_exit_style(monkeypatch):
    import backend.evolution.backtester as module

    replay = CausalBacktester()
    signal = TradeSignal(symbol="XAUUSD", strategy_id="liquidity_sweep", side=Side.BUY,
                         entry_price=2650., sl_price=2645., tp_price=2654.,
                         atr=1., confidence=.8, regime=MarketRegime.RANGING)
    monkeypatch.setattr(replay, "_normal_research_plan", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "plan_fixed_bracket", lambda **kwargs: None)

    candidates, rejected = replay.style_candidates_with_rejections(
        signal, 1.0, np.zeros(len(META_FEATURE_NAMES)), 2650.0, 2650.1, 0.1,
        DEFAULT_SPECS["XAUUSD"], TradingConfig(), 0.0, 0.0,
    )

    assert candidates == []
    assert rejected == {
        "normal": "NORMAL_PLAN_INFEASIBLE",
        "hitrun": "FIXED_HITRUN_PLAN_INFEASIBLE",
    }
