from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from backend.bridge.simulator import SimulatedMT5Bridge
from backend.core.models import DLPrediction, MarketRegime, Side
from backend.evolution.experience_integrity import STYLE_FEATURE_NAMES
from backend.evolution.sequence_net import SequenceConvNet
from backend.features.dataset import (
    FEATURE_SCHEMA_VERSION, META_FEATURE_NAMES, build_dl_training_dataset, build_sequence_tensor,
    extract_meta_features,
)
from backend.features.indicators import compute_indicator_snapshot
from backend.features.regime import classify_regime


def test_causal_indicators_and_sequence_have_zero_lookahead() -> None:
    sim = SimulatedMT5Bridge(symbols=["XAUUSD"], seed=101)
    bars = sim.generate_bootstrap_bars(count=120)["XAUUSD"]

    snap_before = compute_indicator_snapshot(bars[:90])
    tensor_before = build_sequence_tensor(bars[:90], seq_len=32, point=0.01)
    assert snap_before is not None
    assert tensor_before is not None
    assert tensor_before.shape == (32, 8)

    # Mutate future bar 95 dramatically — past snapshot & tensor at bar 89 MUST remain identical
    mutated = [b.model_copy(deep=True) for b in bars]
    mutated[95].close *= 1.5
    mutated[95].high *= 1.6

    snap_after = compute_indicator_snapshot(mutated[:90])
    tensor_after = build_sequence_tensor(mutated[:90], seq_len=32, point=0.01)
    assert snap_after == snap_before
    assert np.allclose(tensor_before, tensor_after)


def test_regime_classifier_returns_valid_regime() -> None:
    sim = SimulatedMT5Bridge(symbols=["XAUUSD"], seed=7)
    bars = sim.generate_bootstrap_bars(count=100)["XAUUSD"]
    assess = classify_regime(bars)
    assert assess is not None
    assert isinstance(assess.regime, MarketRegime)
    assert assess.volatility_ratio > 0


def test_schema_v3_features_are_causal_and_versioned() -> None:
    sim = SimulatedMT5Bridge(symbols=["XAUUSD"], seed=53)
    bars = sim.generate_bootstrap_bars(count=180)["XAUUSD"]
    prefix = bars[:120]
    snap = compute_indicator_snapshot(prefix)
    assert snap is not None
    signal = SimpleNamespace(regime=MarketRegime.RANGING, strategy_id="band_reversion", side=Side.BUY,
                             confidence=0.7)
    args = (signal, snap, 0.1, DLPrediction(), prefix[-1].timestamp)
    before = extract_meta_features(*args, bars=prefix, point=0.01)
    future_changed = [bar.model_copy(deep=True) for bar in bars]
    future_changed[150].close *= 1.7
    future_changed[150].high *= 1.9
    after = extract_meta_features(*args, bars=future_changed[:120], point=0.01)
    np.testing.assert_array_equal(before, after)
    assert len(before) == len(META_FEATURE_NAMES)
    assert {"log_return_lag_1", "roc_14", "atr_close_ratio", "vwap_distance_atr_20"}.issubset(META_FEATURE_NAMES)
    assert FEATURE_SCHEMA_VERSION == 3
    assert not any(name.startswith("dl_") for name in STYLE_FEATURE_NAMES)
    assert all(np.isfinite(before))


def test_timestamp_features_match_across_broker_offset_and_utc() -> None:
    sim = SimulatedMT5Bridge(symbols=["EURUSD"], seed=29)
    bars = sim.generate_bootstrap_bars(count=120)["EURUSD"]
    snap = compute_indicator_snapshot(bars)
    assert snap is not None
    signal = SimpleNamespace(regime=MarketRegime.RANGING, strategy_id="micro_breakout", side=Side.SELL,
                             confidence=0.6)
    decision_server = bars[-1].timestamp + 60 + 7_200
    decision_utc = decision_server - 7_200

    server_features = extract_meta_features(
        signal, snap, 0.0001, DLPrediction(), decision_server,
        server_offset_sec=7_200, bars=bars, point=0.00001,
    )
    utc_features = extract_meta_features(
        signal, snap, 0.0001, DLPrediction(), decision_utc,
        server_offset_sec=0, bars=bars, point=0.00001,
    )

    np.testing.assert_allclose(server_features, utc_features, rtol=0.0, atol=1e-12)


def test_sequence_convnet_trains_infers_fast_and_persists(tmp_path: Path) -> None:
    sim = SimulatedMT5Bridge(symbols=["XAUUSD"], seed=21)
    bars = sim.generate_bootstrap_bars(count=240)["XAUUSD"]
    x, y_dir, y_vol = build_dl_training_dataset(bars, seq_len=32, horizon=6, point=0.01)
    assert len(x) >= 120
    assert x.shape[1:] == (32, 8)

    net = SequenceConvNet(seed=42)
    summary = net.fit(x, y_dir, y_vol, epochs=10, batch_size=32, lr=0.01)
    assert net.trained is True
    assert summary["val_loss"] > 0

    t0 = time.perf_counter()
    pred = net.predict(x[-1])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 25.0
    assert abs((pred.prob_down + pred.prob_flat + pred.prob_up) - 1.0) < 0.01
    assert 0.0 <= pred.vol_expansion <= 1.0

    weights_file = tmp_path / "dl_test.npz"
    net.save(weights_file)

    reloaded = SequenceConvNet(seed=999)
    assert reloaded.load(weights_file) is True
    pred2 = reloaded.predict(x[-1])
    assert pred2.prob_up == pred.prob_up
    assert pred2.prob_down == pred.prob_down
