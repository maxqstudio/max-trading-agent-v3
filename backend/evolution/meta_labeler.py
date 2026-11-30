from __future__ import annotations

import pickle
import hashlib
import io
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import brier_score_loss

from backend.features.dataset import META_FEATURE_NAMES


def effective_ml_cutoff(ml_min_probability: float, rr_ratio: float) -> float:
    """RR-aware calibrated win probability cutoff so positive-EV high-RR setups are not starved.

    For a 1:1 trade (RR=1.0, break-even WR=50%), the cutoff equals ``ml_min_probability``.
    For higher RR (e.g. RR=1.6..2.2, break-even WR=31..38%), the cutoff scales with the
    break-even win rate plus the operator's safety margin, while monotonically respecting
    any manual tightening of ``ml_min_probability``.
    """
    rr = max(0.5, float(rr_ratio))
    be_wr = 1.0 / (1.0 + rr)
    margin = max(0.02, float(ml_min_probability) - 0.50)
    ev_floor = be_wr + margin + 0.04
    return round(max(0.38, min(float(ml_min_probability), ev_floor)), 4)


class CalibratedMetaLabeler:
    """Pillar 2 (ML): Calibrated HistGradientBoosting Meta-Labeler predicting P(win | signal, regime, spread)."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.model: Any | None = None
        self.trained: bool = False
        self.brier_score: float = 0.25
        self.oos_accuracy: float = 0.50
        self.n_samples: int = 0
        self.calibration_points: list[tuple[float, float]] = []
        self.feature_importances: list[dict[str, Any]] = []

    def fit_purged_walk_forward(
        self,
        x: np.ndarray,
        y: np.ndarray,
        embargo_bars: int = 5,
        sample_weight: np.ndarray | None = None,
    ) -> dict[str, float]:
        """Train on chronological train split with embargo gap, calibrate probabilities, and evaluate on OOS split."""
        n = len(x)
        if n < 24 or len(np.unique(y)) < 2:
            return {"trained": 0.0, "brier": self.brier_score, "oos_acc": self.oos_accuracy}

        split = max(16, int(n * 0.75))
        oos_start = min(n - 6, split + embargo_bars)
        x_tr, y_tr = x[:split], y[:split]
        sw_tr = np.asarray(sample_weight[:split], dtype=np.float64) if sample_weight is not None else None
        x_oos, y_oos = x[oos_start:], y[oos_start:]

        if len(np.unique(y_tr)) < 2:
            x_tr, y_tr = x, y
            sw_tr = np.asarray(sample_weight, dtype=np.float64) if sample_weight is not None else None
            x_oos, y_oos = x[-max(8, n // 4) :], y[-max(8, n // 4) :]

        base = HistGradientBoostingClassifier(
            max_iter=80,
            max_depth=4,
            learning_rate=0.06,
            min_samples_leaf=max(5, min(15, len(x_tr) // 10)),
            l2_regularization=1.0,
            random_state=self.random_state,
        )

        class_counts = np.bincount(y_tr.astype(int))
        min_class = int(np.min(class_counts)) if len(class_counts) >= 2 else 0
        if len(x_tr) >= 40 and min_class >= 6:
            cv_folds = min(3, min_class)
            clf = CalibratedClassifierCV(base, method="sigmoid", cv=cv_folds)
            clf.fit(x_tr, y_tr, sample_weight=sw_tr)
            self.model = clf
        else:
            base.fit(x_tr, y_tr, sample_weight=sw_tr)
            self.model = base

        self.trained = True
        self.n_samples = n

        probs = self.predict_proba_batch(x_oos)
        self.brier_score = float(brier_score_loss(y_oos, probs)) if len(np.unique(y_oos)) >= 2 else 0.22
        self.oos_accuracy = float(np.mean((probs >= 0.5).astype(int) == y_oos))
        self._compute_calibration_curve(probs, y_oos)
        self._compute_feature_importances(x_oos, y_oos)

        return {
            "trained": 1.0,
            "brier": round(self.brier_score, 4),
            "oos_acc": round(self.oos_accuracy, 4),
            "samples": float(n),
        }

    def _compute_calibration_curve(self, probs: np.ndarray, y_true: np.ndarray) -> None:
        bins = np.linspace(0.0, 1.0, 7)
        pts: list[tuple[float, float]] = []
        for i in range(len(bins) - 1):
            mask = (probs >= bins[i]) & (probs < bins[i + 1] + (0.01 if i == len(bins) - 2 else 0.0))
            if np.sum(mask) >= 2:
                pts.append((round(float(np.mean(probs[mask])), 3), round(float(np.mean(y_true[mask])), 3)))
        if len(pts) >= 2:
            self.calibration_points = pts

    def _compute_feature_importances(self, x_oos: np.ndarray, y_oos: np.ndarray) -> None:
        if self.model is None or len(x_oos) < 8:
            return
        base_probs = self.predict_proba_batch(x_oos)
        base_loss = float(np.mean((base_probs - y_oos) ** 2))
        rng = np.random.default_rng(self.random_state)
        scores: list[tuple[str, float]] = []
        for col in range(min(x_oos.shape[1], len(META_FEATURE_NAMES))):
            x_perm = x_oos.copy()
            x_perm[:, col] = rng.permutation(x_perm[:, col])
            perm_probs = self.predict_proba_batch(x_perm)
            delta = max(0.0, float(np.mean((perm_probs - y_oos) ** 2)) - base_loss)
            scores.append((META_FEATURE_NAMES[col], delta))
        total = sum(s for _, s in scores)
        if total > 1e-8:
            ranked = sorted(scores, key=lambda item: item[1], reverse=True)[:8]
            self.feature_importances = [
                {"name": name, "importance": round(val / total, 4)} for name, val in ranked
            ]

    def predict_proba_batch(self, x: np.ndarray) -> np.ndarray:
        if not self.trained or self.model is None:
            # Cold-start calibrated heuristic prior combining raw confidence (idx 10), spread/ATR (idx 17)
            raw_conf = np.clip(x[:, 10], 0.35, 0.90)
            sp_pen = np.clip(x[:, 17] * 0.25, 0.0, 0.25)
            return np.clip(raw_conf - sp_pen, 0.25, 0.85)
        n_in = getattr(self.model, "n_features_in_", None)
        if n_in is not None and x.shape[1] > n_in:
            x = x[:, :n_in]  # model trained before newer features were appended
        probs = self.model.predict_proba(x)
        if probs.shape[1] == 2:
            return probs[:, 1]
        return np.full((len(x),), 0.55, dtype=np.float64)

    def score(self, x: np.ndarray, y: np.ndarray) -> float | None:
        """Brier score (lower is better) on held-out samples; None without enough evidence."""
        if not self.trained or len(x) < 10 or len(np.unique(y)) < 2:
            return None
        return round(float(brier_score_loss(y, self.predict_proba_batch(x))), 5)

    def predict_win_probability(self, feat_vec: np.ndarray) -> float:
        x = feat_vec[None, :] if feat_vec.ndim == 1 else feat_vec
        return round(float(self.predict_proba_batch(x)[0]), 4)

    def diagnostics(self) -> dict[str, Any]:
        return {
            "trained": self.trained,
            "samples": self.n_samples,
            "brier_score": round(self.brier_score, 4),
            "oos_accuracy": round(self.oos_accuracy, 4),
            "calibration_points": self.calibration_points,
            "feature_importances": self.feature_importances,
        }


    # --- Persistence (local snapshots dir only; *.pkl is git-ignored) ---
    def save(self, path: str | Path) -> None:
        if not self.trained:
            return
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        with tmp.open("wb") as fh:
            pickle.dump(self.__dict__, fh)
        tmp.replace(p)

    def load(self, path: str | Path) -> bool:
        """Load a model this app saved itself. Never point this at a file from the internet."""
        p = Path(path)
        if not p.exists():
            return False
        try:
            with p.open("rb") as fh:
                state = pickle.load(fh)  # noqa: S301 - trusted local snapshot written by save()
            self.__dict__.update(state)
            return True
        except Exception:
            return False


# V3 shared return research. The legacy binary classifier remains isolated until the
# joint policy is independently validated and wired into the existing Champion Gate.
from backend.evolution.experience_integrity import STYLE_FEATURE_NAMES, STYLE_FEATURE_SCHEMA, fingerprint

STYLE_MIN_TRAIN_PAIRS = 100
STYLE_MIN_HOLDOUT_PAIRS = 30
STYLE_MIN_EXPECTED_R = 0.05


def validate_style_dataset(payload: dict) -> list[list[dict]]:
    """Reject malformed, duplicate, incomplete or temporally invalid paired labels."""
    if (payload.get("feature_schema") != STYLE_FEATURE_SCHEMA
            or payload.get("feature_names") != STYLE_FEATURE_NAMES
            or payload.get("dataset_id") != fingerprint({k: v for k, v in payload.items() if k != "dataset_id"})):
        raise ValueError("Invalid paired dataset identity or schema")
    equity = float(payload["reference_equity"])
    if not math.isfinite(equity) or equity <= 0:
        raise ValueError("Invalid reference equity")
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in payload["rows"]:
        style = row["style"]
        feat = np.asarray(row["features"], dtype=float)
        if (style not in ("normal", "hitrun") or feat.shape != (len(STYLE_FEATURE_NAMES),)
                or not np.isfinite(feat).all() or feat[-5] != float(style == "hitrun")):
            raise ValueError("Invalid style feature vector")
        loss, net, net_r = (float(row[k]) for k in ("planned_loss", "net_money", "net_r"))
        if (not all(math.isfinite(x) for x in (loss, net, net_r)) or loss <= 0
                or not math.isclose(net / loss, net_r, rel_tol=1e-5, abs_tol=1e-6)
                or not math.isclose(feat[-2], loss / equity, rel_tol=1e-8, abs_tol=1e-12)):
            raise ValueError("Inconsistent net return label")
        start = payload.get("start_utc")
        if not (0 < row["decision_time_utc"] <= row["open_time_utc"] < row["close_time_utc"] < payload["cutoff"]):
            raise ValueError("Outcome outside chronological boundary")
        if start is not None and row["decision_time_utc"] < start:
            raise ValueError("Outcome precedes partition")
        groups[row["opportunity_id"]].append(row)
    pairs = []
    for rows in groups.values():
        if len(rows) != 2 or {r["style"] for r in rows} != {"normal", "hitrun"}:
            raise ValueError("Incomplete or duplicate opportunity")
        a, b = rows
        if any(a[k] != b[k] for k in ("symbol", "strategy_id", "side", "decision_time_utc", "open_time_utc")):
            raise ValueError("Mismatched opportunity")
        if a.get("source", "BACKTEST") != b.get("source", "BACKTEST"):
            raise ValueError("Paired outcome sources do not match")
        pairs.append(sorted(rows, key=lambda r: r["style"]))
    if payload["diagnostics"]["complete_pairs"] != len(pairs):
        raise ValueError("Incorrect pair count")
    return sorted(pairs, key=lambda p: (p[0]["decision_time_utc"], p[0]["opportunity_id"]))


def merge_style_training_sources(
    historical: dict, paper: dict, *, source_weights: dict[str, float], half_life_days: float = 5.0,
) -> dict:
    """Merge closed paired sources once per opportunity, favoring the most trusted compatible source."""
    if historical.get("feature_schema") != STYLE_FEATURE_SCHEMA or paper.get("feature_schema") != STYLE_FEATURE_SCHEMA:
        raise ValueError("Cannot mix incompatible paired feature schemas")
    equity = float(historical["reference_equity"])
    if float(paper["reference_equity"]) != equity:
        raise ValueError("Paired sources use different risk denominators")
    if float(half_life_days) <= 0:
        raise ValueError("Recency half-life must be positive")
    candidates: dict[str, tuple[float, int, list[dict]]] = {}
    source_priority = {"PAPER": 0, "SHADOW": 1, "LIVE": 2, "BACKTEST": 3}
    duplicate_sources = 0
    for dataset in (historical, paper):
        for pair in _pairs_by_identity(dataset.get("rows", [])):
            source = str(pair[0].get("source", "BACKTEST" if dataset is historical else "PAPER")).upper()
            if source not in source_weights or any(str(row.get("execution_source", source)) not in source_weights for row in pair):
                continue
            opp = str(pair[0]["opportunity_id"])
            rank = (min(float(source_weights[str(row.get("execution_source", source))]) for row in pair), -source_priority.get(source, 99))
            prior = candidates.get(opp)
            if prior is not None:
                duplicate_sources += 1
                prior_rank = (prior[0], -prior[1])
                if rank <= prior_rank:
                    continue
            candidates[opp] = (rank[0], source_priority.get(source, 99), pair)

    cutoff = int(historical["cutoff"])
    rows = []
    source_counts = defaultdict(int)
    symbol_counts = Counter()
    for weight, _, pair in candidates.values():
        source = str(pair[0].get("source", "BACKTEST")).upper()
        # Backtest replay rows predate an explicit source field.
        if source not in source_weights:
            source = "BACKTEST"
        for original in pair:
            row = dict(original)
            row["source"] = source
            row["source_weight"] = weight
            age_days = max(0.0, (cutoff - int(row["open_time_utc"])) / 86400.0)
            row["sample_weight"] = 0.5 * weight * (0.5 ** (age_days / half_life_days))
            rows.append(row)
        source_counts[source] += 1
        symbol_counts[pair[0]["symbol"]] += 1
    rows.sort(key=lambda row: (row["decision_time_utc"], row["opportunity_id"], row["style"]))
    payload = {k: v for k, v in historical.items() if k not in ("dataset_id", "rows", "diagnostics")}
    payload.update({
        "rows": rows,
        "diagnostics": {
            **historical.get("diagnostics", {}),
            "complete_pairs": len(candidates),
            "training_sources": dict(source_counts),
            "training_symbols": dict(symbol_counts),
            "paper_pairs_collected": int(paper.get("diagnostics", {}).get("complete_pairs", 0)),
            "duplicate_opportunities_across_sources": duplicate_sources,
            "paper_pair_rejections": paper.get("diagnostics", {}).get("rejected", {}),
        },
        "source_weights": dict(source_weights), "recency_half_life_days": float(half_life_days),
        "paper_dataset_id": paper.get("dataset_id"),
    })
    payload["dataset_id"] = fingerprint(payload)
    validate_style_dataset(payload)
    return payload


def _pairs_by_identity(rows: list[dict]) -> list[list[dict]]:
    groups = defaultdict(list)
    for row in rows:
        groups[str(row.get("opportunity_id", ""))].append(dict(row))
    pairs = []
    for group in groups.values():
        if len(group) == 2 and {r.get("style") for r in group} == {"normal", "hitrun"}:
            pairs.append(sorted(group, key=lambda row: row["style"]))
    return pairs


class SharedReturnModel:
    """One CPU regressor of conditional expected net R, with explicit action features."""

    def __init__(self) -> None:
        self.model = None
        self.dataset_id = None
        self.train_pairs = 0
        self.style_means = {}

    @property
    def trained(self) -> bool:
        return self.model is not None

    def fit(self, dataset: dict) -> None:
        pairs = validate_style_dataset(dataset)
        if len(pairs) < STYLE_MIN_TRAIN_PAIRS:
            raise ValueError("Insufficient distinct training opportunities")
        rows = [r for pair in pairs for r in pair]
        x = np.asarray([r["features"] for r in rows], dtype=float)
        y = np.asarray([r["net_r"] for r in rows], dtype=float)
        # Source trust and entry-time recency are assigned before fitting. No randomized
        # internal validation, holdout-driven tuning, or clipping of adverse outcomes.
        weights = np.asarray([float(r.get("sample_weight", 0.5)) for r in rows], dtype=float)
        if not np.isfinite(weights).all() or np.any(weights <= 0):
            raise ValueError("Invalid paired training weights")
        weights = weights / float(np.mean(weights)) * 0.5
        model = HistGradientBoostingRegressor(loss="squared_error", max_iter=100,
                    learning_rate=.06, max_depth=4, min_samples_leaf=20,
                    l2_regularization=1.0, early_stopping=False, random_state=42)
        model.fit(x, y, sample_weight=weights)
        self.model = model
        self.dataset_id = dataset["dataset_id"]
        self.train_pairs = len(pairs)
        self.style_means = {style: float(np.mean([r["net_r"] for r in rows if r["style"] == style]))
                            for style in ("normal", "hitrun")}

    def predict(self, features) -> np.ndarray:
        x = np.asarray(features, dtype=float)
        if not self.trained:
            raise ValueError("Shared model is untrained")
        if x.ndim != 2 or x.shape[1] != len(STYLE_FEATURE_NAMES) or not np.isfinite(x).all():
            raise ValueError("Incompatible feature schema")
        if not np.isin(x[:, -5], (0., 1.)).all() or np.any(x[:, -2] <= 0):
            raise ValueError("Invalid action or risk fraction")
        y = self.model.predict(x)
        if not np.isfinite(y).all():
            raise ValueError("Nonfinite expected return")
        return y

    def save_research(self, path: str | Path) -> None:
        if not self.trained:
            raise ValueError("Untrained research model")
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        with tmp.open("wb") as fh:
            pickle.dump({"schema": STYLE_FEATURE_SCHEMA, "kind": "RESEARCH_ONLY",
                         "dataset_id": self.dataset_id, "model": self.model,
                         "train_pairs": self.train_pairs, "style_means": self.style_means}, fh)
        tmp.replace(p)


def shared_config_hash(config: dict) -> str:
    # Registry version is bookkeeping, not a model feature or risk parameter.
    from copy import deepcopy
    normalized = deepcopy(config)
    normalized.get("app", {}).pop("version", None)
    return fingerprint(normalized)


def read_shared_research(path: Path, manifest: dict) -> SharedReturnModel:
    """Only load a trusted local artifact bound to the persisted registry digest."""
    if manifest.get("kind") != "SHARED_PREVIEW_ONLY" or manifest.get("activation_allowed") is not False:
        raise ValueError("Invalid shared research manifest")
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != manifest["sha256"]:
        raise ValueError("Shared snapshot digest mismatch")
    state = pickle.load(io.BytesIO(blob))  # trusted locally produced, digest-bound snapshot
    if (state.get("kind") != "RESEARCH_ONLY" or state.get("schema") != STYLE_FEATURE_SCHEMA
            or state.get("dataset_id") != manifest["dataset_ids"][0]
            or state.get("train_pairs") != manifest["train_pairs"]
            or not isinstance(state.get("model"), HistGradientBoostingRegressor)
            or state["model"].n_features_in_ != len(STYLE_FEATURE_NAMES)):
        raise ValueError("Incompatible shared snapshot")
    model = SharedReturnModel()
    model.model = state["model"]
    model.dataset_id = state["dataset_id"]
    model.train_pairs = state["train_pairs"]
    model.style_means = state["style_means"]
    return model


def choose_style(predictions, candidates) -> dict:
    """Same deterministic policy for offline holdout and live research preview.
    Candidates contain only information available before an outcome occurs.
    """
    fallback = {"action": "no_trade", "reason": "INVALID_CANDIDATES", "scores": {}}
    try:
        values = np.asarray(predictions, dtype=float)
        if len(candidates) != 2 or values.shape != (2,) or not np.isfinite(values).all():
            return fallback
        if {c["style"] for c in candidates} != {"normal", "hitrun"}:
            return fallback
        scores = {}
        for p, candidate in zip(values, candidates):
            loss = float(candidate["planned_loss"])
            if not math.isfinite(loss) or loss <= 0:
                return fallback
            money = float(p) * loss
            if not math.isfinite(money):
                return fallback
            scores[candidate["style"]] = {"expected_r": float(p), "expected_money": money,
                                          "planned_loss": loss, "eligible": bool(p > STYLE_MIN_EXPECTED_R)}
        eligible = [(s, v) for s, v in scores.items() if v["eligible"]]
        if not eligible:
            return {"action": "no_trade", "reason": "BELOW_EXPECTED_R", "scores": scores}
        style, _ = max(eligible, key=lambda item: (item[1]["expected_money"], item[0] == "normal"))
        return {"action": style, "reason": "POSITIVE_EXPECTED_RETURN", "scores": scores}
    except (KeyError, TypeError, ValueError, OverflowError):
        return fallback


def predict_style_action(model, candidates) -> dict:
    if model is None or not model.trained:
        return {"action": "no_trade", "reason": "SHARED_MODEL_UNAVAILABLE", "scores": {}}
    try:
        return choose_style(model.predict([c["features"] for c in candidates]), candidates)
    except Exception:
        # An invalid or failed model may never yield a trade action.
        return {"action": "no_trade", "reason": "MODEL_PREDICTION_FAILED", "scores": {}}


def evaluate_shared_return(model: SharedReturnModel, pairs: list[list[dict]], equity: float) -> dict:
    if not pairs:
        return {"pairs": 0, "by_style": {}, "policy": None}
    rows = [r for pair in pairs for r in pair]
    predictions = model.predict([r["features"] for r in rows])
    actual = np.asarray([r["net_r"] for r in rows])
    by_style = {}
    for style in ("normal", "hitrun"):
        mask = np.array([r["style"] == style for r in rows])
        p, a = predictions[mask], actual[mask]
        by_style[style] = {"samples": int(mask.sum()), "mae_r": float(np.mean(np.abs(p-a))),
                          "rmse_r": float(np.sqrt(np.mean((p-a)**2))),
                          "baseline_rmse_r": float(np.sqrt(np.mean((model.style_means[style]-a)**2))),
                          "mean_predicted_r": float(np.mean(p)), "mean_realized_r": float(np.mean(a))}
    # Diagnostic only. Selection sees predictions and planned loss, never realized targets.
    realized = []
    picks = {"normal": 0, "hitrun": 0, "no_trade": 0}
    for i, pair in enumerate(pairs):
        decision = choose_style(predictions[2*i:2*i+2],
                                [{"style": row["style"], "planned_loss": row["planned_loss"]} for row in pair])
        style = decision["action"]
        picks[style] += 1
        realized.append(next(float(r["net_money"]) for r in pair if r["style"] == style)
                        if style != "no_trade" else 0.0)
    return {"pairs": len(pairs), "by_style": by_style,
            "policy": {**picks, "mean_net_money_per_opportunity": float(np.mean(realized)),
                       "mean_account_return_per_opportunity": float(np.mean(realized)/equity),
                       "normal_baseline_mean_money": float(np.mean([r["net_money"] for r in rows if r["style"] == "normal"])),
                       "hitrun_baseline_mean_money": float(np.mean([r["net_money"] for r in rows if r["style"] == "hitrun"])),
                       "no_trade_baseline_mean_money": 0.0}}


def collect_oos_predictions(model: SharedReturnModel, dataset: dict, *, fold: int) -> list[dict]:
    """Persistable chronological predictions made only by the model trained before this OOS slice."""
    pairs = validate_style_dataset(dataset)
    if not model.trained or not pairs:
        return []
    output = []
    for pair in pairs:
        predictions = model.predict([row["features"] for row in pair])
        decision = choose_style(predictions, [
            {"style": row["style"], "planned_loss": row["planned_loss"]} for row in pair
        ])
        for row, prediction in zip(pair, predictions, strict=True):
            output.append({
                "fold": int(fold), "model_dataset_id": model.dataset_id,
                "decision_time_utc": int(row["decision_time_utc"]),
                "close_time_utc": int(row.get("close_time_utc", 0)),
                "opportunity_id": row["opportunity_id"], "symbol": row["symbol"],
                "strategy_id": row["strategy_id"], "regime": row.get("regime", ""),
                "style": row["style"], "selected_action": decision["action"],
                "predicted_net_r": float(prediction), "realized_net_r": float(row["net_r"]),
                "realized_net_money": float(row["net_money"]),
                "planned_loss": float(row["planned_loss"]),
                "training_mean_r": float(model.style_means[row["style"]]),
            })
    return sorted(output, key=lambda row: (row["decision_time_utc"], row["opportunity_id"], row["style"]))


def train_shared_return(train: dict, validation: dict, gate: dict) -> tuple[SharedReturnModel, dict]:
    """Fixed train/validation/final-holdout partitions; no fitting on either holdout."""
    datasets = (train, validation, gate)
    groups = [validate_style_dataset(d) for d in datasets]
    if not (train["cutoff"] <= validation["start_utc"] < validation["cutoff"]
            <= gate["start_utc"] < gate["cutoff"]):
        raise ValueError("Overlapping dataset boundaries")
    if any(d["reference_equity"] != train["reference_equity"] or d["config"] != train["config"]
           or d["server_offset_sec"] != train["server_offset_sec"] for d in datasets):
        raise ValueError("Inconsistent research assumptions")
    ids = [{p[0]["opportunity_id"] for p in pairs} for pairs in groups]
    if ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]:
        raise ValueError("Opportunity leakage across partitions")
    model = SharedReturnModel()
    report = {"status": "INSUFFICIENT_EVIDENCE", "model_kind": "HistGradientBoostingRegressor",
              "target": "net_r", "feature_schema": STYLE_FEATURE_SCHEMA,
              "train_pairs": len(groups[0]), "validation_pairs": len(groups[1]), "gate_pairs": len(groups[2]),
              "dataset_ids": [d["dataset_id"] for d in datasets], "validation": None, "gate": None,
              "artifact_saved": False, "activation_allowed": False,
              "min_train_pairs": STYLE_MIN_TRAIN_PAIRS, "min_holdout_pairs": STYLE_MIN_HOLDOUT_PAIRS,
              "min_expected_r": STYLE_MIN_EXPECTED_R}
    if len(groups[0]) < STYLE_MIN_TRAIN_PAIRS or min(len(groups[1]), len(groups[2])) < STYLE_MIN_HOLDOUT_PAIRS:
        return model, report
    model.fit(train)
    report["validation"] = evaluate_shared_return(model, groups[1], train["reference_equity"])
    report["gate"] = evaluate_shared_return(model, groups[2], train["reference_equity"])
    def beats_baselines(metrics):
        policy = metrics["policy"]
        return (all(v["rmse_r"] < v["baseline_rmse_r"] for v in metrics["by_style"].values())
                and policy["mean_net_money_per_opportunity"] > max(0.0, policy["normal_baseline_mean_money"],
                                                                    policy["hitrun_baseline_mean_money"]))
    report["status"] = ("RESEARCH_PASS" if all(beats_baselines(report[k]) for k in ("validation", "gate"))
                        else "RESEARCH_REJECTED")
    return model, report
