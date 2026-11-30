# Max Trading Agent V3 Lite

CPU-only Quant trading research and paper supervision for XAUUSD, EURUSD, GBPUSD
and USDJPY. Seven existing Quant strategies feed one Shared ML
`HistGradientBoostingRegressor`, which estimates realized net R after costs for
Normal and Fixed Hit & Run. A deterministic orchestrator chooses the exit style
or No Trade. Active runtime uses no LLM, CNN, deep learning, RL or Bandit.

This is a development draft. Model availability, failed research gates and data
coverage are reported explicitly. Positive OOS edge has not been established by
this change. Real-money entry remains locked by V3 portfolio validation.

## Windows startup

Run `start_all.bat` for setup and startup. It generates independent V3 credentials,
checks dependencies and frontend, then offers Simulator or MT5 paper bridge mode.
`start_all.bat --setup` repeats configuration. `setup_and_test.bat` also runs the
full regression suite. Neither requires an AI provider key.

- Dashboard and bridge: `http://127.0.0.1:8766`.
- EA: `MaxTradingBridgeLiteV3.mq5` / `.ex5`; magic `202603`.
- Credentials: `V3_BRIDGE_AUTH_TOKEN` and `V3_CONTROL_API_TOKEN` in local `.env`.
- Data: `data/max_agent_lite_v3.db`, `data/snapshots_v3`,
  `data/kill_switch_v3.json`. Simulator has separate suffixed paths.

The installer writes only V3 EA/preset filenames. Existing legacy V3
`data/max_agent.db` is copied through a non-destructive SQLite backup when the
isolated database does not exist. Original history remains intact. V2 is a separate
repository and is not modified. Port 8766 is fixed for the V3 runtime.

For MT5 paper observation, allow WebRequest to `http://127.0.0.1:8766` and attach
`MaxTradingBridgeLiteV3` to one chart. Keep dashboard mode **Paper (no orders)**.
The historical `start_mt5_live.bat` filename now launches the paper bridge; it is
not an instruction to enable real-money trading. See [MT5 setup](mql5/README_MT5_SETUP.md).

## Owner paper workflow

Execution Cockpit shows independent Quant Normal, Quant Fixed Hit & Run, Raw Normal,
Raw Fixed Hit & Run and Shared ML books. Shared ML abstains without a valid model;
Quant books continue collecting experience.

Use **Close** for one position ID, or **Close All Paper** for a confirmed market,
book or all-paper selection. Confirmation identifies the positions/books and
floating P&L. Settlement uses the executable Bid/Ask plus the existing slippage
and commission policy. Journal, Experience Hub and paper balance/position snapshot
commit atomically. Broker flattening is a separate control.

Each Owner close records an immutable intervention snapshot. A persistent virtual
position continues the original policy using subsequent observations. It has no
paper balance or broker authority. Completed comparisons report:

`Human Exit Advantage R = Manual Exit Net R - Original Policy Net R`

Unfinished observations stay pending; unobserved market intervals are censored.
Manual exits are research-only exit targets, excluded from original-policy entry
labels. Compatible completed original-policy outcomes can enter the scheduled
paired dataset. Training is batched, normally every 24 hours, with minimum new-data,
chronology, rolling walk-forward, final holdout and portfolio gates. Previous valid
models remain available while fitting or after a failed candidate.

Brain, Training Ground, Performance Report and Trade Forensics show actual filtered
human comparisons, eligibility, consumption lineage and scheduler state. The trace
contains intervention/dataset/model/fold identifiers; absent evidence is unavailable.

## Market Watch

Select Single Market or Quad Market (2×2). Each panel has independent symbol and
book overlays. Enlarge one panel, expand Market Watch, and restore without losing
other panel settings. Mobile quad stacks within a bounded scroll area. All charts
reuse one telemetry connection; hidden charts pause drawing and static layers cache.

## Historical coverage and evidence limits

M1 backfill targets 548 calendar days with timestamp cursors, acknowledged batches,
restart resume and bounded gap queries. Data is deduplicated in existing storage.
Training Ground reports actual date span, spread quality and observed gaps per market.
Session/weekend gaps are not automatically classified as missing market data.
Current server-offset display conversion does not certify historical DST alignment.

Actual MT5 read-only probes on 2026-11-30 found a 100,000-bar terminal limit and
valid week windows 90 days ago. Older requests returned out-of-range boundary bars;
these are rejected. This does not establish a broker history limit. Full 12–18 month
coverage and actual Owner-forward learning acceptance remain unverified.

- [Phase evidence and remaining acceptance](docs/supervised-controls-evidence.md)
- [Sanitized actual MT5 probe](docs/mt5-history-readonly-evidence.json)
- [Shared ML audit](docs/ml-continuous-learning-audit.md)
- [Shared ML validation](docs/ml-continuous-learning-validation.md)
- [Earlier migration history](docs/v3-lite-migration.md)

## Development checks

```powershell
.\.venv\Scripts\python.exe -m pytest -q
npm --prefix frontend test
npm --prefix frontend run build
git diff --check
```

For reproducible browser checks with synthetic market data and a temporary database:

```powershell
.\.venv\Scripts\python.exe -m scripts.smoke_supervision_ui
```

The fixture runs at port 8878 with explicitly synthetic credentials. It does not
load Owner configuration or connect to MT5. Its results are not market evidence.
The optional `scripts/audit_mt5_history_readonly.py` probe requires the official
MetaTrader5 package in a separate compatible Windows Python environment; it reads
an already-running terminal and never invokes order APIs.
