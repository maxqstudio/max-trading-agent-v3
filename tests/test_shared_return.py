"""Shared regression is a research candidate, never a trading permission."""
from copy import deepcopy
import pickle

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from backend.evolution.experience_integrity import STYLE_FEATURE_NAMES, STYLE_FEATURE_SCHEMA, fingerprint
from backend.evolution.meta_labeler import (
    SharedReturnModel, merge_style_training_sources, train_shared_return, validate_style_dataset,
)


def signed(payload):
    payload.pop("dataset_id", None)
    payload["dataset_id"] = fingerprint(payload)
    return payload


def dataset(start, count, *, flip=False):
    rows = []
    for i in range(count):
        t = start + i * 60
        x = -1.0 if i % 2 == 0 else 1.0
        for style in ("hitrun", "normal"):
            loss = 2.0 if style == "hitrun" else 50.0
            net_r = (.7 if x < 0 else -.2) if style == "hitrun" else x * 1.5
            if flip:
                net_r = -net_r
            feat = np.zeros(len(STYLE_FEATURE_NAMES))
            feat[0], feat[-5], feat[-2] = x, float(style == "hitrun"), loss / 10000.
            rows.append({"opportunity_id": f"opp-{t}", "symbol": "XAUUSD", "strategy_id": "s",
                         "side": "BUY", "style": style, "decision_time_utc": t,
                         "open_time_utc": t, "close_time_utc": t+30, "planned_loss": loss,
                         "features": feat.tolist(), "net_r": net_r, "net_money": net_r * loss})
    return signed({"feature_schema": STYLE_FEATURE_SCHEMA, "feature_names": STYLE_FEATURE_NAMES,
                   "cutoff": start + (count+1)*60, "start_utc": start, "rows": rows,
                   "diagnostics": {"complete_pairs": count}, "reference_equity": 10000.,
                   "server_offset_sec": 0, "config": {}})


def test_shared_model_learns_style_conditional_return(tmp_path):
    train, validation, gate = dataset(10000, 160), dataset(30000, 40), dataset(40000, 40)
    with threadpool_limits(limits=1):
        model, report = train_shared_return(train, validation, gate)
        assert model.trained and model.train_pairs == 160
        assert report["status"] == "RESEARCH_PASS"
        assert not report["activation_allowed"]
        assert not report["artifact_saved"]
        for partition in ("validation", "gate"):
            metrics = report[partition]
            assert metrics["policy"]["normal"] == 20 and metrics["policy"]["hitrun"] == 20
            assert metrics["policy"]["no_trade"] == 0
            assert all(m["rmse_r"] < m["baseline_rmse_r"] for m in metrics["by_style"].values())
        path = tmp_path / "research.pkl"
        model.save_research(path)
        with path.open("rb") as fh:
            saved = pickle.load(fh)
        assert saved["kind"] == "RESEARCH_ONLY" and saved["schema"] == STYLE_FEATURE_SCHEMA
        assert saved["dataset_id"] == train["dataset_id"]
        assert saved["model"].n_features_in_ == len(STYLE_FEATURE_NAMES)


def test_holdout_labels_cannot_change_fitted_model():
    train, validation, gate = dataset(10000, 160), dataset(30000, 40), dataset(40000, 40)
    with threadpool_limits(limits=1):
        a, _ = train_shared_return(train, validation, gate)
        b, report = train_shared_return(train, dataset(30000, 40, flip=True), dataset(40000, 40, flip=True))
        x = [row["features"] for row in gate["rows"]]
        np.testing.assert_array_equal(a.predict(x), b.predict(x))
        assert report["status"] == "RESEARCH_REJECTED"
        assert not report["activation_allowed"]


def test_paper_source_weight_and_cross_source_opportunity_deduplication():
    historical = dataset(10000, 12)
    paper = dataset(10000, 12)
    for row in paper["rows"]:
        row["source"] = "PAPER"
    signed(paper)
    merged = merge_style_training_sources(
        historical, paper,
        source_weights={"LIVE": 1.0, "PAPER": 0.85, "SHADOW": 0.85, "BACKTEST": 0.30},
        half_life_days=5.0,
    )
    pairs = validate_style_dataset(merged)
    assert len(pairs) == 12
    assert merged["diagnostics"]["training_sources"] == {"PAPER": 12}
    assert merged["diagnostics"]["duplicate_opportunities_across_sources"] == 12
    assert all(row["source"] == "PAPER" and row["sample_weight"] > 0 for row in merged["rows"])


def test_insufficient_evidence_abstains():
    model, report = train_shared_return(dataset(10000, 99), dataset(30000, 30), dataset(40000, 30))
    assert not model.trained and report["status"] == "INSUFFICIENT_EVIDENCE"
    assert report["validation"] is None and not report["activation_allowed"]
    with pytest.raises(ValueError, match="untrained"):
        model.predict([np.zeros(len(STYLE_FEATURE_NAMES))])


@pytest.mark.parametrize("defect", ["tamper", "duplicate", "incomplete", "future", "wrong_style", "wrong_return"])
def test_reject_invalid_pairs(defect):
    data = dataset(10000, 3)
    if defect == "tamper":
        data["rows"][0]["net_money"] = 99
    elif defect == "duplicate":
        data["rows"].append(deepcopy(data["rows"][0]))
    elif defect == "incomplete":
        data["rows"].pop()
    elif defect == "future":
        data["rows"][0]["close_time_utc"] = data["cutoff"]
    elif defect == "wrong_style":
        data["rows"][0]["features"][-5] = 0.
    else:
        data["rows"][0]["net_r"] += 1
    if defect != "tamper":
        signed(data)
    with pytest.raises(ValueError):
        validate_style_dataset(data)


def test_partition_overlap_rejected():
    with pytest.raises(ValueError, match="Overlapping"):
        train_shared_return(dataset(10000, 160), dataset(11000, 40), dataset(40000, 40))


def test_predict_rejects_legacy_width_and_nonfinite():
    model = SharedReturnModel()
    with threadpool_limits(limits=1):
        model.fit(dataset(10000, 160))
        with pytest.raises(ValueError, match="schema"):
            model.predict(np.zeros((1, 24)))
        x = np.array(dataset(30000, 1)["rows"][0]["features"])[None, :]
        x[0, 0] = np.nan
        with pytest.raises(ValueError, match="schema"):
            model.predict(x)


@pytest.mark.parametrize("predictions,expected", [
    ([.2, .9], "normal"),   # 10 expected money vs 1.8
    ([-.1, .3], "hitrun"),
    ([.05, .05], "no_trade"),
    ([.01, -.1], "no_trade"),
    ([float("nan"), .8], "no_trade"),
    ([float("inf"), .8], "no_trade"),
])
def test_deterministic_policy_uses_expected_money_and_abstains(predictions, expected):
    from backend.evolution.meta_labeler import choose_style
    candidates = [{"style": "normal", "planned_loss": 50.},
                  {"style": "hitrun", "planned_loss": 2.}]
    result = choose_style(predictions, candidates)
    assert result["action"] == expected
    assert choose_style(predictions[::-1], candidates[::-1])["action"] == expected


def test_policy_tie_is_normal_and_invalid_inputs_fail_closed():
    from backend.evolution.meta_labeler import choose_style, predict_style_action
    rows = [{"style": "hitrun", "planned_loss": 2.},
            {"style": "normal", "planned_loss": 2.}]
    assert choose_style([.2, .2], rows)["action"] == "normal"
    assert choose_style([.2, .2], [rows[0], rows[0]])["action"] == "no_trade"
    assert choose_style([.2, .2], [{**rows[0], "planned_loss": 0}, rows[1]])["action"] == "no_trade"
    assert predict_style_action(None, rows)["reason"] == "SHARED_MODEL_UNAVAILABLE"
    class Broken:
        trained = True
        def predict(self, features):
            raise ValueError("bad inference")
    assert predict_style_action(Broken(), [{**r, "features": []} for r in rows])["reason"] == "MODEL_PREDICTION_FAILED"


@pytest.mark.asyncio
async def test_shared_registry_approval_restart_rollback_and_tamper(tmp_path):
    import hashlib
    from backend.core.config import TradingConfig, EnvSettings
    from backend.engine.orchestrator import TradingOrchestrator
    from backend.storage.database import Database
    from backend.evolution.meta_labeler import shared_config_hash

    cfg = TradingConfig()
    cfg.app.database_path = str(tmp_path / "registry.db")
    cfg.app.snapshots_dir = str(tmp_path / "snaps")
    cfg.app.kill_switch_path = str(tmp_path / "kill.json")
    env = EnvSettings(bridge_auth_token="a"*32, control_api_token="b"*32)
    db = Database(cfg.app.database_path)
    await db.connect()
    try:
        orch = TradingOrchestrator(cfg, env, db)
        await orch.initialize_from_storage()
        initial = orch.gate.active_snapshot.version_id
        data = [dataset(10000, 160), dataset(30000, 40), dataset(40000, 40)]
        for d in data:
            d["config"] = cfg.model_dump(mode="json")
            signed(d)
            await db.save_learning_dataset(d)
        with threadpool_limits(limits=1):
            model, report = train_shared_return(*data)
            assert report["status"] == "RESEARCH_PASS"
            artifact_id = "a"*32
            path = tmp_path / "snaps" / f"ml_shared_research_{artifact_id}.pkl"
            model.save_research(path)
            portfolio = {"status": "PORTFOLIO_RESEARCH_PASS", "checks": {"fixture": True},
                         "train_dataset_id": data[0]["dataset_id"], "cutoff_utc": data[2]["cutoff"]}
            portfolio["report_id"] = fingerprint(portfolio)
            await db.save_learning_dataset({**portfolio, "dataset_id": portfolio["report_id"]})
            manifest = {"kind": "SHARED_PREVIEW_ONLY", "activation_allowed": False,
                        "artifact_id": artifact_id, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "dataset_ids": report["dataset_ids"], "train_pairs": model.train_pairs,
                        "portfolio_id": portfolio["report_id"], "config_hash": shared_config_hash(cfg.model_dump(mode="json")),
                        "specs": {}, "server_offset_sec": 0, "reference_equity": 10000.,
                        "slippage_points": 2., "not_before": data[2]["cutoff"]}
            evidence = {"manifest": manifest, "report": report}
            evidence_id = fingerprint(evidence)
            await db.save_learning_dataset({**evidence, "dataset_id": evidence_id})
            manifest = {**manifest, "evidence_id": evidence_id}
            cand = orch.gate.submit_shared_research(cfg, manifest)
            await db.save_challenger(cand)
            assert orch.shared_preview_model is None
            assert cand.shadow_trades == 0
            original = path.read_bytes()
            path.write_bytes(b"invalid")
            assert await orch.promote_active_challenger() is None
            assert orch.gate.active_snapshot.version_id == initial
            path.write_bytes(original)
            promoted = await orch.promote_active_challenger()
            assert promoted is not None and promoted.shared_research == manifest
            assert orch.shared_preview_model.trained
            x = [row["features"] for row in data[2]["rows"]]
            expected = model.predict(x)
            reborn = TradingOrchestrator(cfg, env, db)
            await reborn.initialize_from_storage()
            assert reborn.gate.active_snapshot.version_id == promoted.version_id
            np.testing.assert_array_equal(reborn.shared_preview_model.predict(x), expected)
            assert reborn.shared_preview_view("XAUUSD")["execution_allowed"] is False
            path.write_bytes(b"invalid")
            broken = TradingOrchestrator(cfg, env, db)
            await broken.initialize_from_storage()
            assert broken.shared_preview_model is None
            assert broken.shared_preview_view("XAUUSD")["reason"] == "SHARED_SNAPSHOT_INVALID"
            restored = await reborn.rollback_champion(initial)
            assert restored is not None and reborn.shared_preview_model is None
            path.write_bytes(original)
            assert await reborn.rollback_champion(promoted.version_id)
            np.testing.assert_array_equal(reborn.shared_preview_model.predict(x), expected)
    finally:
        await db.close()
