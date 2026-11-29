"""CLI wrapper for offline DL (1D-CNN) + ML (Calibrated Meta-Labeler) pre-training & Scientist OOS Audit."""

from __future__ import annotations

import argparse
import asyncio
import csv
import sys
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.engine.orchestrator import TradingOrchestrator
from backend.llm.router import LLMRouter
from backend.core.config import EnvSettings, load_trading_config
from backend.evolution.backtester import CausalBacktester
from backend.evolution.pretrain import (
    CSVImportResult,
    _format_group_table,
    diagnose_overfitting as _diagnose,
    normalize_symbol_from_filename,
    parse_mt5_csv,
)
from backend.storage.database import Database

__all__ = [
    "CSVImportResult",
    "CausalBacktester",
    "_format_group_table",
    "normalize_symbol_from_filename",
    "parse_mt5_csv",
    "_diagnose",
    "main",
]


async def _import_csv_directory(csv_dir: Path, db_path: Path) -> tuple[int, int, list[str], int]:
    if not csv_dir.is_dir():
        raise FileNotFoundError(f"CSV directory not found: {csv_dir}")
    files = sorted([*csv_dir.glob("*.csv"), *csv_dir.glob("*.tsv")])
    if not files:
        return 0, 0, [], 0

    db = Database(db_path)
    await db.connect()
    try:
        server_offset = int(await db.get_kv("server_offset_sec") or 0)
        imported = 0
        skipped = 0
        symbols: list[str] = []
        for file_path in files:
            try:
                parsed = parse_mt5_csv(file_path, server_offset_sec=server_offset)
            except (OSError, ValueError, csv.Error):
                skipped += 1
                continue
            if parsed.symbol not in symbols:
                symbols.append(parsed.symbol)
            skipped += parsed.skipped_rows
            imported += len(parsed.bars)
            await db.save_bars(parsed.bars)
    finally:
        await db.close()
    return imported, skipped, symbols, server_offset


def _train(args: argparse.Namespace) -> str:
    config_path = Path(args.config)
    forbidden_local = REPO_ROOT / "config" / "local.yaml"
    if config_path.name.casefold() == "local.yaml" or config_path.resolve() == forbidden_local.resolve():
        raise ValueError("refusing to read config/local.yaml; pass config/default.yaml or another public config")
    config = load_trading_config(config_path, local_path=None)
    window_bars = int(args.window_bars or config.evolution.train_window_bars)
    if window_bars <= 0:
        raise ValueError("window-bars must be greater than zero")

    csv_summary = ""
    if args.csv_dir:
        imported, skipped, symbols, offset = asyncio.run(_import_csv_directory(Path(args.csv_dir), Path(args.db)))
        csv_summary = f"CSV import: {imported} bar(s), {skipped} invalid row/file(s); symbols: {', '.join(symbols) if symbols else 'none'}; server offset: {offset}s.\n\n"

    async def audit() -> dict:
        config.app.snapshots_dir = str(args.snapshots_dir)
        db = Database(args.db)
        await db.connect()
        try:
            orchestrator = TradingOrchestrator(config, EnvSettings(_env_file=None), db, LLMRouter(resolved=[]))
            orchestrator.server_offset_sec = int(await db.get_kv("server_offset_sec") or 0)
            snapshots = await db.list_snapshots()
            active = next((snapshot for snapshot in snapshots if snapshot.status == "ACTIVE"), None)
            if active is not None:
                orchestrator.dl_net, orchestrator.ml_labeler = orchestrator._read_version_models(active.version_id)
            return await orchestrator.run_evolution_cycle(
                window_bars=window_bars, research=True, dry_run=True, persist_audit=False,
            )
        finally:
            await db.close()

    result = asyncio.run(audit())
    if result["status"] != "completed":
        raise ValueError(result.get("message", result["status"]))
    report = csv_summary + result["audit"]["markdown_report"]
    if args.report_out:
        out_path = Path(args.report_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline DL (1D-CNN) + Calibrated ML Meta-Labeler pre-training & Scientist OOS Audit."
    )
    parser.add_argument("--db", default="data/max_agent.db", help="Path to SQLite database (default: data/max_agent.db)")
    parser.add_argument("--snapshots-dir", default="data/snapshots", help="Directory to read Champion baselines")
    parser.add_argument("--config", default="config/default.yaml", help="Path to YAML config (default: config/default.yaml)")
    parser.add_argument("--csv-dir", default=None, help="Optional folder of MT5 History Center CSV/TSV files to import")
    parser.add_argument("--window-bars", type=int, default=0, help="M1 bars per symbol (0 = config train_window_bars)")
    parser.add_argument("--dry-run", action="store_true", help="Compatibility flag. CLI runs are audit-only.")
    parser.add_argument("--report-out", default=None, help="Optional file path to save the Markdown audit report")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    report = _train(args)
    sys.stdout.write(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
