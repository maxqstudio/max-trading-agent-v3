"""Calendar-based rolling walk-forward windows and leakage-safe paired dataset slicing."""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any

from backend.evolution.experience_integrity import fingerprint

DAY = 86_400


def build_rolling_wf_windows(
    bars_by_symbol: dict[str, list[Any]], *, server_offset_sec: int = 0,
    in_sample_days: int = 60, validation_days: int = 7, oos_days: int = 7,
    step_days: int = 7, embargo_minutes: int = 12,
) -> dict[str, Any]:
    """Build aligned folds while excluding short-coverage markets from the shared calendar.

    Each fold trains on the first 53 days, validates on the last 7 days of a 60-day IS window,
    then tests on a fresh 7-day OOS window. A final 7-day holdout remains after all WFO folds.
    Outcome-close cutoffs plus the explicit embargo make the intervals disjoint.
    """
    if (in_sample_days <= validation_days or validation_days <= 0 or oos_days <= 0
            or step_days <= 0 or embargo_minutes < 12):
        raise ValueError("Invalid rolling walk-forward configuration")
    ranges = {}
    quality = {}
    for symbol, bars in bars_by_symbol.items():
        ordered = sorted(bars, key=lambda b: b.timestamp)
        if len(ordered) < 2:
            continue
        timestamps = [int(bar.timestamp) for bar in ordered]
        quality[symbol] = {
            "duplicate_timestamps": len(timestamps) - len(set(timestamps)),
            "off_minute_grid": sum(timestamp % 60 != 0 for timestamp in timestamps),
            "gaps_over_60_seconds": sum(right - left > 60 for left, right in zip(timestamps, timestamps[1:])),
            "max_gap_seconds": max((right - left for left, right in zip(timestamps, timestamps[1:])), default=0),
            "invalid_bar_identity": sum(
                (getattr(bar, "symbol", symbol) != symbol or getattr(bar, "timeframe", "M1") != "M1")
                for bar in ordered
            ),
        }
        ranges[symbol] = {
            "start_utc": int(ordered[0].timestamp - server_offset_sec),
            "end_utc": int(ordered[-1].timestamp + 60 - server_offset_sec),
            "bars": len(ordered),
            **quality[symbol],
        }
    minimum_seconds = (in_sample_days + oos_days + validation_days) * DAY + 3 * embargo_minutes * 60
    eligible_candidates = {symbol: value for symbol, value in ranges.items()
                           if value["end_utc"] - value["start_utc"] >= minimum_seconds
                           and value["duplicate_timestamps"] == 0 and value["off_minute_grid"] == 0
                           and value["invalid_bar_identity"] == 0}
    excluded = {symbol: {**value, "reason": "INSUFFICIENT_MARKET_COVERAGE"}
                for symbol, value in ranges.items() if symbol not in eligible_candidates}
    for symbol, value in ranges.items():
        if symbol in eligible_candidates:
            continue
        reasons = []
        if value["end_utc"] - value["start_utc"] < minimum_seconds:
            reasons.append("INSUFFICIENT_MARKET_COVERAGE")
        if value["duplicate_timestamps"]:
            reasons.append("DUPLICATE_M1_TIMESTAMPS")
        if value["off_minute_grid"]:
            reasons.append("OFF_MINUTE_TIMESTAMP")
        if value["invalid_bar_identity"]:
            reasons.append("INVALID_M1_BAR_IDENTITY")
        excluded[symbol]["reason"] = "+".join(reasons)
    if not eligible_candidates:
        return {"status": "INSUFFICIENT_COVERAGE", "eligible_symbols": [], "excluded_symbols": excluded,
                "coverage": ranges, "folds": [], "final_holdout": None,
                "data_quality": quality, "required_days_approx": round(minimum_seconds / DAY, 3)}

    # Keep the longest usable common history and skip shorter or disjoint markets rather
    # than allowing their start/end dates to collapse every market's rolling calendar.
    eligible = {}
    common_start = common_end = None
    for symbol, value in sorted(eligible_candidates.items(), key=lambda item: (
        -(item[1]["end_utc"] - item[1]["start_utc"]), item[0],
    )):
        next_start = max(common_start or value["start_utc"], value["start_utc"])
        next_end = min(common_end or value["end_utc"], value["end_utc"])
        if next_end - next_start >= minimum_seconds:
            eligible[symbol] = value
            common_start, common_end = next_start, next_end
        else:
            excluded[symbol] = {**value, "reason": "INSUFFICIENT_COMMON_MARKET_OVERLAP"}

    common_start = max(item["start_utc"] for item in eligible.values())
    common_end = min(item["end_utc"] for item in eligible.values())
    embargo = embargo_minutes * 60
    final_start = common_end - oos_days * DAY
    folds = []
    start = common_start
    while True:
        validation_start = start + (in_sample_days - validation_days) * DAY
        train_cutoff = validation_start - embargo
        validation_cutoff = start + in_sample_days * DAY
        oos_start = validation_cutoff + embargo
        oos_cutoff = oos_start + oos_days * DAY
        if oos_cutoff + embargo > final_start:
            break
        folds.append({
            "fold": len(folds) + 1, "in_sample_start_utc": start,
            "train_cutoff_utc": train_cutoff, "validation_start_utc": validation_start,
            "validation_cutoff_utc": validation_cutoff, "oos_start_utc": oos_start,
            "oos_cutoff_utc": oos_cutoff, "embargo_seconds": embargo,
        })
        start += step_days * DAY
    final_train_start = final_start - in_sample_days * DAY
    final_validation_cutoff = final_start - embargo
    final_train_cutoff = final_validation_cutoff - validation_days * DAY - embargo
    final_validation_start = final_train_cutoff + embargo
    holdout = {
        "in_sample_start_utc": final_train_start,
        "train_cutoff_utc": final_train_cutoff,
        "validation_start_utc": final_validation_start,
        "validation_cutoff_utc": final_validation_cutoff,
        "holdout_start_utc": final_start,
        "holdout_cutoff_utc": common_end,
        "embargo_seconds": embargo,
    }
    if final_train_start < common_start or not folds:
        status = "INSUFFICIENT_COVERAGE"
        folds = []
        holdout = None
    else:
        status = "READY"
    return {
        "status": status, "eligible_symbols": sorted(eligible), "excluded_symbols": excluded,
        "coverage": ranges, "data_quality": quality,
        "common_start_utc": common_start, "common_end_utc": common_end,
        "folds": folds, "final_holdout": holdout, "required_days_approx": round(minimum_seconds / DAY, 3),
        "configuration": {"in_sample_days": in_sample_days, "validation_days": validation_days,
                          "oos_days": oos_days, "step_days": step_days, "embargo_minutes": embargo_minutes},
    }


def slice_style_dataset(dataset: dict, *, start_utc: int, cutoff_utc: int) -> dict:
    """Select complete pairs whose outcomes were fully known before a partition cutoff."""
    if not 0 < start_utc < cutoff_utc:
        raise ValueError("Invalid paired dataset interval")
    groups: dict[str, list[dict]] = defaultdict(list)
    rejected = {"decision_before_start": 0, "outcome_after_cutoff": 0, "incomplete_pair": 0}
    for row in dataset.get("rows", []):
        groups[str(row["opportunity_id"])].append(dict(row))
    selected = []
    for group in groups.values():
        if len(group) != 2 or {row.get("style") for row in group} != {"normal", "hitrun"}:
            rejected["incomplete_pair"] += 1
            continue
        decision = min(int(row["decision_time_utc"]) for row in group)
        if decision < start_utc:
            rejected["decision_before_start"] += 1
            continue
        if any(int(row.get("close_time_utc", cutoff_utc)) >= cutoff_utc for row in group):
            rejected["outcome_after_cutoff"] += 1
            continue
        selected.extend(group)
    selected.sort(key=lambda row: (row["decision_time_utc"], row["opportunity_id"], row["style"]))
    result = {k: v for k, v in dataset.items() if k not in ("dataset_id", "rows", "diagnostics")}
    result.update({"start_utc": start_utc, "cutoff": cutoff_utc, "rows": selected,
                   "diagnostics": {**dataset.get("diagnostics", {}), "complete_pairs": len(selected) // 2,
                                   "partition_rejections": rejected}})
    result["dataset_id"] = fingerprint(result)
    return result


def filter_style_dataset_symbols(dataset: dict, symbols: set[str]) -> dict:
    rows = [dict(row) for row in dataset.get("rows", []) if row.get("symbol") in symbols]
    payload = {k: v for k, v in dataset.items() if k not in ("dataset_id", "rows", "diagnostics")}
    payload.update({"rows": rows, "diagnostics": {**dataset.get("diagnostics", {}),
                                                   "complete_pairs": len(rows) // 2,
                                                   "excluded_symbols": sorted(set(
                                                       row.get("symbol", "") for row in dataset.get("rows", [])
                                                   ) - symbols)}})
    payload["dataset_id"] = fingerprint(payload)
    return payload


def summarize_oos_predictions(rows: list[dict]) -> dict[str, Any]:
    """Aggregate prediction error and selected-policy returns from chronological fold OOS rows."""
    ordered = sorted(rows, key=lambda row: (row["decision_time_utc"], row["opportunity_id"], row["style"]))
    by_style = {}
    for style in ("normal", "hitrun"):
        subset = [row for row in ordered if row["style"] == style]
        if not subset:
            by_style[style] = {"samples": 0, "mae_r": None, "rmse_r": None, "baseline_rmse_r": None}
            continue
        errors = [row["predicted_net_r"] - row["realized_net_r"] for row in subset]
        base_errors = [row["training_mean_r"] - row["realized_net_r"] for row in subset]
        by_style[style] = {
            "samples": len(subset), "mae_r": sum(abs(v) for v in errors) / len(errors),
            "rmse_r": math.sqrt(sum(v * v for v in errors) / len(errors)),
            "baseline_rmse_r": math.sqrt(sum(v * v for v in base_errors) / len(base_errors)),
        }
    dimension_groups = defaultdict(list)
    for row in ordered:
        key = (row.get("symbol", ""), row.get("strategy_id", ""), row.get("regime", ""), row["style"])
        dimension_groups[key].append(row)
    by_dimension = []
    for key, subset in sorted(dimension_groups.items()):
        errors = [row["predicted_net_r"] - row["realized_net_r"] for row in subset]
        baseline_errors = [row["training_mean_r"] - row["realized_net_r"] for row in subset]
        by_dimension.append({
            "symbol": key[0], "strategy_id": key[1], "regime": key[2], "style": key[3],
            "samples": len(subset),
            "mean_predicted_r": sum(row["predicted_net_r"] for row in subset) / len(subset),
            "mean_realized_r": sum(row["realized_net_r"] for row in subset) / len(subset),
            "mae_r": sum(abs(error) for error in errors) / len(errors),
            "rmse_r": math.sqrt(sum(error * error for error in errors) / len(errors)),
            "baseline_rmse_r": math.sqrt(sum(error * error for error in baseline_errors) / len(baseline_errors)),
        })
    opportunities = defaultdict(list)
    for row in ordered:
        opportunities[row["opportunity_id"]].append(row)
    selected_money = []
    picks = {"normal": 0, "hitrun": 0, "no_trade": 0}
    policy_by_symbol = defaultdict(lambda: {"opportunities": 0, "normal": 0, "hitrun": 0,
                                            "no_trade": 0, "net_money": 0.0})
    for rows_for_opp in opportunities.values():
        action = rows_for_opp[0]["selected_action"]
        picks[action] += 1
        symbol = rows_for_opp[0].get("symbol", "")
        policy_by_symbol[symbol]["opportunities"] += 1
        policy_by_symbol[symbol][action] += 1
        if action == "no_trade":
            selected_money.append(0.0)
            policy_by_symbol[symbol]["net_money"] += 0.0
        else:
            money = next(row["realized_net_money"] for row in rows_for_opp if row["style"] == action)
            selected_money.append(money)
            policy_by_symbol[symbol]["net_money"] += money
    return {
        "status": "AVAILABLE" if opportunities else "INSUFFICIENT_OOS_PREDICTIONS",
        "folds": sorted({int(row["fold"]) for row in ordered}),
        "predictions": len(ordered), "unique_opportunities": len(opportunities),
        "by_style": by_style, "by_dimension": by_dimension,
        "policy_by_symbol": dict(policy_by_symbol),
        "policy": {**picks,
                   "mean_net_money_per_opportunity": sum(selected_money) / len(selected_money) if selected_money else None},
    }
