"""Offline RL training and frozen later-period comparison; no broker connection."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.core.config import load_trading_config
from backend.core.models import Bar, SymbolSpec, TickSnapshot
from backend.evolution.replay_store import ReplayConflict, ReplayStore
from backend.evolution.rl_replay import REPLAY_VERSION, HistoricalRLReplay
from backend.risk.manager import DEFAULT_SPECS


def utc_seconds(value):
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("Dates need an explicit UTC offset")
    return int(stamp.timestamp())


def read_bars(path, start, end, limit):
    conn = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        offset = 0
        if "kv_state" in tables:
            row = conn.execute("SELECT value_json FROM kv_state WHERE key='server_offset_sec'").fetchone()
            offset = int(json.loads(row[0])) if row else 0
        symbols = [r[0] for r in conn.execute("SELECT DISTINCT symbol FROM bars WHERE timeframe='M1' ORDER BY symbol")]
        result = {}
        for symbol in symbols:
            rows = conn.execute("""SELECT * FROM bars WHERE symbol=? AND timeframe='M1'
                AND timestamp >= ? AND timestamp + 60 <= ? ORDER BY timestamp DESC LIMIT ?""",
                (symbol, start + offset, end + offset, limit)).fetchall()
            if rows:
                result[symbol] = [Bar(**{**dict(r), "timestamp": r["timestamp"] - offset}) for r in reversed(rows)]
        return result
    finally:
        conn.close()


def run(args):
    start, end = utc_seconds(args.from_utc), utc_seconds(args.to_utc)
    if start >= end or not 80 <= args.max_bars <= 100000:
        raise ValueError("Choose an increasing date range and 80..100000 bars per symbol")
    if Path(args.source_db).resolve() == Path(args.artifacts).resolve():
        raise ValueError("Source and artifact databases must differ")
    config = load_trading_config(args.config, local_path=None)
    if Path(args.artifacts).resolve() == Path(config.app.database_path).resolve():
        raise ValueError("Artifact database cannot use the configured agent database path")
    bars = read_bars(args.source_db, start, end, args.max_bars)
    if not bars:
        raise ValueError("No closed bars in the requested UTC window")
    specs = {s: DEFAULT_SPECS[s].model_copy(deep=True) for s in bars if s in DEFAULT_SPECS}
    if args.specs_json:
        specs.update({s: SymbolSpec.model_validate(v) for s, v in json.loads(Path(args.specs_json).read_text()).items()})
    if set(bars) - set(specs):
        raise ValueError("Dynamic symbols require --specs-json; no guessed broker specification")
    ticks = None
    if args.ticks_json:
        raw = json.loads(Path(args.ticks_json).read_text())
        if any("timestamp_ms" not in t for values in raw.values() for t in values):
            raise ValueError("Historical ticks need explicit timestamp_ms")
        ticks = {s: [TickSnapshot.model_validate(t) for t in values if start * 1000 <= t["timestamp_ms"] <= end * 1000]
                 for s, values in raw.items()}
    calendar = Path(config.shields.news_file)
    news = json.loads(calendar.read_text()).get("events", []) if calendar.exists() else []
    store = ReplayStore(args.artifacts)
    slip = config.paper.slippage_points if config.paper.slippage_points is not None else 2.
    if args.mode == "TRAIN":
        if args.candidate_run:
            raise ValueError("Candidate comparison is only allowed in VALIDATION mode")
        engine = HistoricalRLReplay(config, bars, specs, ticks=ticks, seed=args.seed,
                                    news_events=news, slippage_points=slip)
        return engine.run(store, max_events=args.max_events)
    if not args.candidate_run:
        raise ValueError("Frozen validation requires --candidate-run")
    manifest, _, trained = store.load(args.candidate_run)
    if manifest.get("version") != REPLAY_VERSION:
        raise ValueError("Candidate replay version is unsupported; retain the old artifact and train a new candidate")
    if manifest["mode"] != "TRAIN" or not trained["completed"]:
        raise ValueError("Candidate training must be complete before validation")
    # Training coverage is immutable in the manifest, not inferred from the last profitable trade.
    if start * 1000 < manifest["market"]["data_end_ms"]:
        raise ValueError("Validation must start after the training dataset")
    if config.model_dump(mode="json") != manifest["config"]:
        raise ValueError("Validation must use the training configuration snapshot")
    results = {}
    for name, policy in (("baseline", manifest["initial_policy"]), ("candidate", trained["policy"])):
        engine = HistoricalRLReplay(config, bars, specs, ticks=ticks, seed=args.seed, mode="VALIDATION",
                                    baseline=policy, news_events=news, slippage_points=slip, exploration=0.)
        results[name] = engine.run(store, max_events=args.max_events)
    return dict(comparison=results, evidence="INSUFFICIENT_EVIDENCE", promotion_authorized=False)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-db", required=True)
    parser.add_argument("--artifacts", default="data/rl_replay.db")
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--from-utc", required=True)
    parser.add_argument("--to-utc", required=True)
    parser.add_argument("--max-bars", type=int, default=10000)
    parser.add_argument("--max-events", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=("TRAIN", "VALIDATION"), default="TRAIN")
    parser.add_argument("--candidate-run")
    parser.add_argument("--ticks-json")
    parser.add_argument("--specs-json")
    return parser


if __name__ == "__main__":
    try:
        print(json.dumps(run(build_parser().parse_args()), indent=2, allow_nan=False))
    except (ValueError, KeyError, sqlite3.Error, ReplayConflict) as exc:
        raise SystemExit(str(exc)) from exc
