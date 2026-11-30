from types import SimpleNamespace

import pytest

from backend.evolution.experience_integrity import fingerprint
from backend.evolution.walk_forward import (
    build_rolling_wf_windows, slice_style_dataset, summarize_oos_predictions,
)

DAY = 86_400


def bars(start: int, days: int):
    start = start // 60 * 60
    return [SimpleNamespace(timestamp=start), SimpleNamespace(timestamp=start + days * DAY - 60)]


def test_rolling_windows_use_long_market_coverage_and_keep_final_holdout():
    plan = build_rolling_wf_windows({"EURUSD": bars(1000, 110), "GBPUSD": bars(5000, 20)})
    assert plan["status"] == "READY"
    assert plan["eligible_symbols"] == ["EURUSD"]
    assert plan["excluded_symbols"]["GBPUSD"]["reason"] == "INSUFFICIENT_MARKET_COVERAGE"
    assert len(plan["folds"]) >= 3
    final = plan["final_holdout"]
    assert plan["folds"][-1]["oos_cutoff_utc"] + plan["folds"][-1]["embargo_seconds"] <= final["holdout_start_utc"]
    assert final["validation_cutoff_utc"] + final["embargo_seconds"] == final["holdout_start_utc"]
    for fold in plan["folds"]:
        assert fold["train_cutoff_utc"] < fold["validation_start_utc"]
        assert fold["validation_cutoff_utc"] < fold["oos_start_utc"]


def test_rolling_windows_report_insufficient_coverage_without_fake_folds():
    plan = build_rolling_wf_windows({"EURUSD": bars(1000, 20), "XAUUSD": bars(2000, 18)})
    assert plan["status"] == "INSUFFICIENT_COVERAGE"
    assert plan["folds"] == [] and plan["final_holdout"] is None


def test_disjoint_short_market_does_not_collapse_long_market_windows():
    plan = build_rolling_wf_windows({
        "EURUSD": bars(1000, 180),
        "GBPUSD": bars(1000 + 130 * DAY, 80),
    })

    assert plan["status"] == "READY"
    assert plan["eligible_symbols"] == ["EURUSD"]
    assert plan["excluded_symbols"]["GBPUSD"]["reason"] == "INSUFFICIENT_COMMON_MARKET_OVERLAP"


def test_bar_quality_reports_gaps_and_excludes_duplicate_or_off_grid_bars():
    valid = bars(1000, 110)
    plan = build_rolling_wf_windows({"EURUSD": valid})
    assert plan["data_quality"]["EURUSD"]["gaps_over_60_seconds"] == 1
    assert plan["data_quality"]["EURUSD"]["max_gap_seconds"] > DAY
    assert plan["eligible_symbols"] == ["EURUSD"]

    duplicate = [*valid, valid[0]]
    bad_duplicate = build_rolling_wf_windows({"GBPUSD": duplicate})
    assert "DUPLICATE_M1_TIMESTAMPS" in bad_duplicate["excluded_symbols"]["GBPUSD"]["reason"]

    off_grid = [SimpleNamespace(timestamp=1001), SimpleNamespace(timestamp=1001 + 110 * DAY - 60)]
    bad_grid = build_rolling_wf_windows({"USDJPY": off_grid})
    assert "OFF_MINUTE_TIMESTAMP" in bad_grid["excluded_symbols"]["USDJPY"]["reason"]


def test_style_partition_purges_close_after_cutoff_and_before_start():
    rows = []
    for opp, decision, close in (("in", 120, 190), ("late", 150, 240), ("old", 90, 180)):
        for style in ("normal", "hitrun"):
            rows.append({"opportunity_id": opp, "style": style, "decision_time_utc": decision,
                         "close_time_utc": close, "open_time_utc": decision + 1})
    payload = {"rows": rows, "feature_schema": "test", "cutoff": 300}
    payload["dataset_id"] = fingerprint(payload)
    sliced = slice_style_dataset(payload, start_utc=100, cutoff_utc=200)
    assert {row["opportunity_id"] for row in sliced["rows"]} == {"in"}
    assert sliced["diagnostics"]["complete_pairs"] == 1
    assert sliced["diagnostics"]["partition_rejections"] == {
        "decision_before_start": 1, "outcome_after_cutoff": 1, "incomplete_pair": 0,
    }


def test_oos_summary_groups_by_market_dimensions_without_returning_raw_predictions():
    predictions = []
    for style, realized, predicted in (("normal", .4, .2), ("hitrun", .1, .3)):
        predictions.append({
            "fold": 1, "decision_time_utc": 120, "opportunity_id": "opp-a",
            "symbol": "EURUSD", "strategy_id": "liquidity_sweep", "regime": "RANGING",
            "style": style, "selected_action": "normal", "predicted_net_r": predicted,
            "realized_net_r": realized, "realized_net_money": realized * 10,
            "training_mean_r": 0.0,
        })
    summary = summarize_oos_predictions(predictions)

    assert summary["unique_opportunities"] == 1
    assert summary["predictions"] == 2
    assert summary["policy_by_symbol"]["EURUSD"]["net_money"] == pytest.approx(4.0)
    assert len(summary["by_dimension"]) == 2
    assert summary["by_dimension"][0]["symbol"] == "EURUSD"
    assert "predictions_chronological" not in summary
