"""Read-only MT5 evidence probe; run with the optional Python 3.12 audit environment."""
from __future__ import annotations

import argparse
import json
import subprocess
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path


def compare_rates_to_sqlite(db_path, logical, rates, point):
    """Compare OHLC identities at candidate shifts without changing either data source."""
    sample = rates[::max(1, len(rates)//1000)]
    stamps = [int(row["time"]) for row in sample]
    path = Path(db_path).resolve()
    with sqlite3.connect(path.as_uri()+"?mode=ro", uri=True) as connection:
        stored = {int(row[0]): tuple(float(value) for value in row[1:]) for row in connection.execute(
            "SELECT timestamp, open, high, low, close FROM bars WHERE symbol=? AND timeframe='M1' AND timestamp BETWEEN ? AND ?",
            (logical, min(stamps)-10800, max(stamps)+10800))}
    comparisons = []
    for shift in (-10800, -7200, -3600, 0, 3600, 7200, 10800):
        compared = matched = 0
        for row in sample:
            other = stored.get(int(row["time"])+shift)
            if other is None:
                continue
            compared += 1
            prices = tuple(float(row[key]) for key in ("open", "high", "low", "close"))
            matched += all(abs(left-right) <= max(point*.0001, 1e-9) for left, right in zip(prices, other))
        comparisons.append({"db_minus_python_seconds": shift, "compared": compared, "ohlc_matches": matched,
                            "match_fraction": matched/compared if compared else None})
    return {"sampled_rates": len(sample), "comparisons": comparisons,
            "scope": "CURRENT_WEEK_ONLY_NOT_HISTORICAL_DST_PROOF"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--terminal", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--compare-db")
    args = parser.parse_args()
    processes = subprocess.run(["tasklist.exe", "/FI", "IMAGENAME eq terminal64.exe", "/FO", "CSV", "/NH"],
                               capture_output=True, text=True, check=True)
    if '"terminal64.exe"' not in processes.stdout.lower():
        raise SystemExit("MT5 terminal is not running; read-only audit will not launch it")
    import MetaTrader5 as mt5
    report = {"observed_at_utc": datetime.now(timezone.utc).isoformat(),
              "probe": "READ_ONLY_NO_ORDER_API", "package_version": mt5.__version__, "markets": {}}
    if not mt5.initialize(args.terminal, timeout=10000):
        report["status"] = "INITIALIZE_FAILED"
        report["error"] = list(mt5.last_error())
    else:
        try:
            terminal = mt5.terminal_info()
            account = mt5.account_info()
            report["terminal"] = {key: getattr(terminal, key, None) for key in ("connected", "build", "maxbars")}
            report["account"] = {key: getattr(account, key, None) for key in ("trade_mode", "margin_mode")}
            offered = mt5.symbols_get() or []
            now = datetime.now(timezone.utc)
            for logical in ("XAUUSD", "EURUSD", "GBPUSD", "USDJPY"):
                candidates = sorted((s for s in offered if logical in s.name), key=lambda s: (s.name != logical, len(s.name), s.name))
                if not candidates:
                    report["markets"][logical] = {"status": "SYMBOL_UNAVAILABLE"}
                    continue
                symbol = candidates[0]
                data = {"broker_symbol": symbol.name,
                    "spec": {key: getattr(symbol, key, None) for key in ("digits", "point", "trade_tick_size", "trade_tick_value", "volume_min", "volume_step", "volume_max", "trade_stops_level", "trade_freeze_level", "spread", "spread_float")},
                    "probes": []}
                report["markets"][logical] = data
                tick = mt5.symbol_info_tick(symbol.name)
                data["tick_epoch"] = tick.time if tick else None
                for days in (0, 30, 90, 180, 365, 541):
                    end = now-timedelta(days=days)
                    start = end-timedelta(days=7)
                    rates = mt5.copy_rates_range(symbol.name, mt5.TIMEFRAME_M1, start, end)
                    error = list(mt5.last_error())
                    item = {"requested_from_utc": start.isoformat(), "requested_to_utc": end.isoformat(),
                            "bars": len(rates) if rates is not None else 0, "error": error}
                    if rates is not None and len(rates):
                        in_range = (rates["time"] >= int(start.timestamp())) & (rates["time"] <= int(end.timestamp()))
                        item["in_range_bars"] = int(in_range.sum())
                        item["out_of_range_bars"] = int((~in_range).sum())
                        item["range_status"] = "VALID_RANGE" if bool(in_range.all()) else "OUT_OF_RANGE_RETURN_REJECTED"
                        item.update({"first_epoch": int(rates["time"].min()), "last_epoch": int(rates["time"].max()),
                            "min_spread": int(rates["spread"].min()), "max_spread": int(rates["spread"].max())})
                    if days == 0 and args.compare_db and rates is not None and len(rates):
                        data["timestamp_comparison"] = compare_rates_to_sqlite(args.compare_db, logical, rates, symbol.point)
                    data["probes"].append(item)
                    print(json.dumps({"symbol": logical, "days_ago": days, **item}), flush=True)
            report["status"] = "READ_ONLY_PROBES_COMPLETED"
        finally:
            mt5.shutdown()
    Path(args.output).write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "output": args.output}), flush=True)


if __name__ == "__main__":
    main()
