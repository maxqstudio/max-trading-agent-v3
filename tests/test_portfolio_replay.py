from types import SimpleNamespace

import numpy as np
import pytest

from backend.core.config import TradingConfig
from backend.core.models import Bar, MarketRegime, Side, TradeSignal
from backend.evolution.backtester import CausalBacktester
from backend.evolution.portfolio import run_portfolio
from backend.features.dataset import META_FEATURE_NAMES
from backend.risk.manager import DEFAULT_SPECS


class Model:
    trained = True
    dataset_id = "fixture"
    def __init__(self, predictions):
        self.predictions = predictions
    def predict(self, features):
        return np.asarray(self.predictions)


def fixture(symbols=("XAUUSD",), *, exit_bar=True):
    bars = {sym: [Bar(symbol=sym, timestamp=1_800_000_000 + i*60, open=2650.,
                      high=2650.2, low=2649.8, close=2650., spread_points=10)
                  for i in range(80)] for sym in symbols}
    if exit_bar:
        for values in bars.values():
            values[50] = values[50].model_copy(update={"high": 2658., "close": 2657.})
    specs = {sym: DEFAULT_SPECS["XAUUSD"].model_copy(update={"symbol": sym, "broker_symbol": sym}) for sym in symbols}
    cfg = TradingConfig()
    cfg.paper.max_hold_min = 10
    cfg.shields.friday_flatten_enabled = False
    cfg.shields.rollover_blackout_enabled = False
    cfg.filters.htf_mode = "off"
    cfg.filters.session_mode = "off"
    cfg.filters.ichimoku_mode = "off"
    cfg.risk.max_usd_correlated_positions = 1
    return bars, specs, cfg


def scan(symbol, bars, i, *args):
    if bars[i].timestamp not in (1_800_000_000+48*60, 1_800_000_000+49*60):
        return None
    sig = TradeSignal(symbol=symbol, strategy_id="liquidity_sweep", side=Side.BUY,
                      entry_price=2650., sl_price=2645., tp_price=2654., atr=1.,
                      confidence=.8, regime=MarketRegime.RANGING)
    return sig, SimpleNamespace(indicators=SimpleNamespace(atr14=1.)), .1, .07, 5., np.zeros(len(META_FEATURE_NAMES))


def replay(monkeypatch, bars, specs, cfg, predictions=(.4, .9)):
    bt = CausalBacktester()
    monkeypatch.setattr(bt, "_scan_setup", scan)
    return run_portfolio(bt, bars, cfg, specs, Model(predictions),
                         start_utc=1_800_000_000+49*60, cutoff_utc=1_800_000_000+75*60)


def test_shared_capital_duplicate_symbol_correlation_and_baselines(monkeypatch):
    bars, specs, cfg = fixture(("XAUUSD", "EURUSD"))
    p = replay(monkeypatch, bars, specs, cfg)
    assert not p["activation_allowed"]
    shared = p["books"]["shared"]
    assert shared["max_positions"] == 1 and shared["max_usd_positions"] == 1
    assert shared["rejections"]["USD_CORRELATION_CAP"] >= 1
    assert shared["rejections"]["SYMBOL_ALREADY_OPEN"] >= 1
    assert shared["entries"] == {"normal": 1}
    assert shared["closed_trades"] == 1 and shared["open_positions"] == 0
    assert shared["realized_money"] > 0
    assert shared["net_money"] == pytest.approx(shared["trade_log"][0]["net_money"])
    assert shared["expected_r"] == pytest.approx(.4)
    assert shared["realized_r"] == pytest.approx(shared["trade_log"][0]["net_r"])
    assert shared["by_dimension"][0]["symbol"] == shared["trade_log"][0]["symbol"]
    assert shared["by_dimension"][0]["strategy_id"] == "liquidity_sweep"
    assert shared["by_dimension"][0]["style"] == "normal"
    assert shared["transaction_costs"]["commission"] > 0
    assert shared["transaction_costs"]["spread"] > 0
    assert shared["equity_curve"] and shared["sharpe_ratio"] is None
    assert p["books"]["no_trade"]["end_marked_equity"] == 10000.
    assert p["books"]["hitrun"]["trade_log"][0]["volume"] == .01
    assert p == replay(monkeypatch, dict(reversed(list(bars.items()))), specs, cfg)


def test_unfinished_fixed_not_time_closed_and_abstain(monkeypatch):
    bars, specs, cfg = fixture(exit_bar=False)
    p = replay(monkeypatch, bars, specs, cfg, predictions=(-.1, .3))
    assert p["books"]["shared"]["entries"] == {"hitrun": 1}
    assert p["books"]["shared"]["open_positions"] == 1
    assert p["books"]["shared"]["closed_trades"] == 0
    assert not p["checks"]["all_books_observed"]
    assert p["status"] == "PORTFOLIO_RESEARCH_REJECTED"
    abstain = replay(monkeypatch, bars, specs, cfg, predictions=(-.1, .01))
    assert abstain["books"]["shared"]["closed_trades"] == 0
    assert abstain["books"]["shared"]["open_positions"] == 0
    assert abstain["books"]["shared"]["net_money"] == 0.


def test_missing_bar_with_exposure_invalidates_evidence(monkeypatch):
    bars, specs, cfg = fixture(exit_bar=False)
    bars["XAUUSD"].pop(50)
    p = replay(monkeypatch, bars, specs, cfg, predictions=(-.1, .3))
    assert p["books"]["shared"]["data_gaps_with_exposure"] == 1
    assert p["books"]["shared"]["trade_log"][0]["exit_reason"] == "DATA_GAP"
    assert not p["checks"]["all_books_observed"]


def test_adverse_bar_stop_first_and_future_invariance(monkeypatch):
    bars, specs, cfg = fixture()
    bars["XAUUSD"][49] = bars["XAUUSD"][49].model_copy(update={"high": 2658., "low": 2640.})
    p = replay(monkeypatch, bars, specs, cfg, predictions=(-.1,.3))
    assert p["books"]["shared"]["trade_log"][0]["exit_reason"] == "SL"
    assert p["books"]["shared"]["trade_log"][0]["net_money"] < 0
    bars["XAUUSD"][78] = bars["XAUUSD"][78].model_copy(update={"high": 3000.})
    assert p == replay(monkeypatch, bars, specs, cfg, predictions=(-.1,.3))


def test_margin_cap_and_drawdown_lock(monkeypatch):
    bars, specs, cfg = fixture()
    # Tight risk budget creates a small bracket, but the low tick size with high
    # price still implies a large margin requirement for minimum lot.
    from backend.evolution.portfolio import PortfolioBook
    from backend.engine.hitrun_stop import FixedHitRunPlan
    book = PortfolioBook("normal", 10000.)
    spec = specs["XAUUSD"]
    sig = scan("XAUUSD", bars["XAUUSD"], 48)[0]
    plan = FixedHitRunPlan(2650., 2649., 2651., 100., 1., 10.)
    reason = book.admit("XAUUSD", {"style":"normal","plan":plan}, sig, spec, 2650., 1000, cfg, 7., 2.)
    assert reason == "MARGIN_PROXY_CAP"
    book.begin_day(1000)
    book.balance = 9600.
    book.mark(1000, cfg)
    assert book.daily_locked
    assert book.admit("XAUUSD", {"style":"normal","plan":plan}, sig, spec, 2650., 1000, cfg, 7., 2.) == "DRAWDOWN_OR_LIQUIDATION"
