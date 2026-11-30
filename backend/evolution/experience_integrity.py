"""Stable identities and reproducible, opportunity-balanced learning datasets."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from typing import Any

import numpy as np

from backend.features.dataset import FEATURE_SCHEMA_VERSION, META_FEATURE_NAMES


def fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


FEATURE_SCHEMA = f"meta-v3-ml-only:v{FEATURE_SCHEMA_VERSION}:" + fingerprint(META_FEATURE_NAMES)[:16]

# Paired opportunity schema is intentionally incompatible with the legacy binary ML dataset.
STYLE_FEATURE_NAMES = META_FEATURE_NAMES[:20] + META_FEATURE_NAMES[24:] + [
    "style_hitrun", "planned_sl_atr", "planned_tp_atr", "planned_risk_fraction", "planned_friction_to_loss",
]
STYLE_FEATURE_SCHEMA = f"v3-style-pairs-v{FEATURE_SCHEMA_VERSION}:" + fingerprint(STYLE_FEATURE_NAMES)[:16]


def build_style_features(
    meta_features, *, style: str, planned_sl_atr: float, planned_tp_atr: float,
    planned_loss: float, reference_equity: float, friction_to_loss: float,
) -> list[float]:
    """Build the shared action-conditioned vector from an immutable pre-outcome entry snapshot."""
    vector = np.asarray(meta_features, dtype=float)
    if (style not in ("normal", "hitrun") or vector.shape != (len(META_FEATURE_NAMES),)
            or not np.isfinite(vector).all()):
        raise ValueError("Invalid base feature vector for paired style")
    action = [float(style == "hitrun"), float(planned_sl_atr), float(planned_tp_atr),
              float(planned_loss) / float(reference_equity), float(friction_to_loss)]
    result = np.concatenate((vector[:20], vector[24:], action))
    if not np.isfinite(result).all() or planned_loss <= 0 or reference_equity <= 0:
        raise ValueError("Invalid paired style entry economics")
    return result.tolist()

EXPERIENCE_COLUMNS = (
    "exp_id", "source", "book", "symbol", "strategy_id", "regime", "side", "open_time",
    "close_time", "pnl_r", "pnl_money", "mae_r", "mfe_r", "spread_points", "ml_confidence",
    "dl_confidence", "exit_reason", "features_json", "label", "source_weight", "created_at_ms",
    "opportunity_id", "feature_schema", "provenance_json",
)


def canonical_outcome(row: dict) -> dict:
    """Normalize learning identity, retaining run provenance separately in storage."""
    result = dict(row)
    provenance = json.loads(result["provenance_json"])
    if result["source"] == "BACKTEST":
        for key in ("dataset_hash", "replay_run_id", "replay_window", "replay_run"):
            provenance.pop(key, None)
        if "config_snapshot" in provenance:
            # Training windows, trust weights and local runtime paths do not define a replay policy.
            policy = {k: v for k, v in provenance["config_snapshot"].items()
                      if k not in ("app", "evolution", "experiences")}
            provenance["config_snapshot"] = policy
            provenance["config_hash"] = fingerprint(policy)
    result["provenance_json"] = json.dumps(provenance, sort_keys=True, allow_nan=False)
    identity = {k: v for k, v in result.items() if k not in ("exp_id", "created_at_ms", "source_weight")}
    result["exp_id"] = fingerprint(identity)
    # These describe ingestion, not a learning outcome; archive retains the originals.
    result.pop("created_at_ms", None)
    result.pop("source_weight", None)
    return result


def select_training_rows(rows: list[dict], *, cutoff: int, limit: int) -> list[dict]:
    """Deduplicate before per-source limits, including rows stored with older identities."""
    unique = {}
    for row in rows:
        if row.get("exit_reason") == "MANUAL_OWNER_CLOSE":
            continue
        if 0 < row["open_time"] <= row["close_time"] <= cutoff:
            canonical = canonical_outcome(row)
            unique.setdefault(canonical["exp_id"], canonical)
    selected = []
    by_source = defaultdict(list)
    for row in unique.values():
        by_source[row["source"]].append(row)
    for source_rows in by_source.values():
        selected.extend(sorted(source_rows, key=lambda r: (r["open_time"], r["exp_id"]))[-limit:])
    return selected


def opportunity_id(symbol: str, strategy: str, side: str, decision_time_utc: int) -> str:
    # M1 decision time is the closed signal candle, not the later broker fill time.
    return "opp:" + fingerprint([symbol, strategy, side, int(decision_time_utc)])


def entry_provenance(config, model_version: str, decision_time: int, spec, *, environment: str) -> dict:
    snapshot = config.model_dump(mode="json")
    return {
        "decision_time_utc": decision_time, "feature_schema": FEATURE_SCHEMA,
        "model_version": model_version, "config_hash": fingerprint(snapshot),
        "config_snapshot": snapshot, "execution_spec": spec.model_dump(mode="json"),
        "environment": environment, "attribution": "entry_snapshot",
    }


def build_dataset(rows: list[dict], *, cutoff: int, half_life: float, source_weights: dict,
                  virtual_cap: float, config_snapshot: dict) -> dict:
    eligible = []
    rejected = Counter()
    for row in rows:
        if row.get("exit_reason") == "MANUAL_OWNER_CLOSE":
            rejected["human_exit_target_semantics"] += 1
            continue
        if not 0 < row["open_time"] <= row["close_time"] <= cutoff:
            rejected["chronology"] += 1
            continue
        if row.get("feature_schema") != FEATURE_SCHEMA:
            rejected["feature_schema"] += 1
            continue
        try:
            vector = np.asarray(json.loads(row["features_json"]), dtype=float)
        except (ValueError, TypeError):
            rejected["features"] += 1
            continue
        if vector.shape != (len(META_FEATURE_NAMES),) or not np.isfinite(vector).all():
            rejected["features"] += 1
            continue
        eligible.append((row, vector))
    eligible.sort(key=lambda item: (item[0]["open_time"], item[0]["exp_id"]))
    groups = defaultdict(list)
    for i, (row, _) in enumerate(eligible):
        groups[row["opportunity_id"]].append(i)
    weights = np.zeros(len(eligible))
    for indices in groups.values():
        sources = defaultdict(list)
        for i in indices:
            sources[eligible[i][0]["source"]].append(i)
        budget = max(source_weights[source] for source in sources)
        trust_total = sum(source_weights[source] for source in sources)
        # Opportunity -> source -> distinct outcome. More policies never enlarge a source's share.
        for source, members in sources.items():
            share = source_weights[source] / trust_total / len(members)
            for i in members:
                age = max(0, cutoff - eligible[i][0]["open_time"]) / 86400
                weights[i] = budget * share * 0.5 ** (age / half_life)
    provenance = [json.loads(row["provenance_json"]) for row, _ in eligible]
    broker = np.array([row["source"] == "LIVE" and context.get("broker_verified") is True
                       and context.get("environment") in ("mt5_demo", "mt5_real")
                       for (row, _), context in zip(eligible, provenance)], dtype=bool)
    broker_mass = float(weights[broker].sum())
    virtual_mass = float(weights[~broker].sum())
    scale = min(1.0, virtual_cap * broker_mass / virtual_mass) if broker_mass and virtual_mass else 1.0
    weights[~broker] *= scale
    x = np.stack([v for _, v in eligible]) if eligible else np.empty((0, len(META_FEATURE_NAMES)))
    source_stats = {}
    for source in source_weights:
        mask = np.array([r["source"] == source for r, _ in eligible], dtype=bool)
        w = weights[mask]
        source_stats[source] = {"count": int(mask.sum()), "weight_mass": float(w.sum()),
                                "positive_label_rate": float(np.mean([r["label"] for r, _ in eligible if r["source"] == source])) if mask.any() else None}
        if mask.any() and broker.any():
            reference = x[broker]
            drift = np.abs(x[mask].mean(axis=0) - reference.mean(axis=0)) / np.maximum(reference.std(axis=0), 1e-6)
            source_stats[source]["max_standardized_mean_shift"] = float(drift.max())
        else:
            source_stats[source]["max_standardized_mean_shift"] = None
    group_weights = [float(weights[indices].sum()) for indices in groups.values()]
    def ess(w):
        w = np.asarray(w)
        if not np.any(w):
            return 0.0
        scaled = w / w.max()
        return float(scaled.sum() ** 2 / (scaled @ scaled))
    payload = {
        "cutoff": cutoff, "feature_schema": FEATURE_SCHEMA, "feature_names": list(META_FEATURE_NAMES),
        "dataset_builder_version": 2, "config_snapshot": config_snapshot,
        "weighting": {"source_weights": source_weights, "half_life_days": half_life, "virtual_cap": virtual_cap},
        "rows": [{k: v for k, v in row.items() if k != "created_at_ms"} for row, _ in eligible], "features": x.tolist(),
        "labels": [row["label"] for row, _ in eligible], "weights": weights.tolist(),
        "diagnostics": {"samples": len(eligible), "unique_opportunities": len(groups),
                        "sample_ess": ess(weights), "opportunity_ess": ess(group_weights),
                        "sources": source_stats, "virtual_scale": scale,
                        "broker_evidence": bool(broker_mass), "excluded": dict(rejected),
                        "shift_reference": "broker feature mean/std; diagnostic only"},
    }
    payload["dataset_id"] = fingerprint(payload)
    return payload


def dataset_arrays(payload: dict):
    return (np.asarray(payload["features"], dtype=float).reshape(-1, len(META_FEATURE_NAMES)),
            np.asarray(payload["labels"], dtype=np.int64), np.asarray(payload["weights"], dtype=float))
