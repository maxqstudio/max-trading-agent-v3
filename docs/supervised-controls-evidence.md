# Supervised controls implementation evidence

## Phase A — bridge isolation

Base: PR #7 commit `81a568c79933bb59e66eb4b30fc733023882b94c`.

V3 uses EA `MaxTradingBridgeLiteV3`, HTTP port 8766, magic 202603,
database `max_agent_lite_v3.db`, independent V3 environment tokens,
snapshot directory and kill-switch file. Legacy V3 database migration uses
a SQLite backup and preserves the source. It does not read the V2 database.

Control commands verify the ticket, configured symbol, magic and entry comment.
Netting ownership additionally checks position deal history. New entries on
non-hedging accounts are refused. The existing real-money validation lock remains.

Validation on 2026-11-30:

- Focused bridge, installer, safety, simulator/API and pretraining regressions:
  **55 passed** using `.venv/Scripts/python.exe -m pytest`.
- MetaEditor compiled a temporary EA copy: **0 errors, 0 warnings**.
  No EA was installed and no broker command was issued by these checks.
- `git diff --check` passed (Git reported a line-ending conversion notice).

Runtime observations from the initial read-only audit: MT5 terminal was running;
port 8765 had a transient listener and port 8766 was free at that observation.
The previous effective V3 configuration still used the V2-like identities.
These observations are not evidence that the updated EA is attached or connected.

Remaining actual-runtime acceptance: attach the isolated V3 EA, verify the account
margin mode and broker specifications, and observe sync on 8766. Compilation and
synthetic regressions do not establish broker runtime acceptance.

## Phase B — acquisition reliability (partial)

The EA previously requested only 20,160 bars and advanced its shift counter before
HTTP acknowledgement. Requests now use a stable timestamp cursor with a 548-day
target and an 800,000-bar upper budget. Only HTTP success advances the cursor.
The backend returns the oldest committed M1 timestamp per symbol on startup so
restarted downloads continue from durable data. Repeated batches use existing
bar upserts. Failed MT5 reads remain retryable and log the broker error.

Read-only legacy V3 SQLite coverage on 2026-11-30:

| Symbol | M1 bars | First stored timestamp | Last stored timestamp |
|---|---:|---|---|
| XAUUSD | 20,441 | 2026-11-09 08:47 | 2026-11-30 09:20 |
| EURUSD | 20,441 | 2026-11-10 03:55 | 2026-11-30 09:20 |
| GBPUSD | 20,441 | 2026-11-10 04:22 | 2026-11-30 09:20 |
| USDJPY | 20,440 | 2026-11-10 04:23 | 2026-11-30 09:20 |

These are stored epoch values rendered as dates, not independently verified UTC
market timestamps. Broker server offset normalization still requires audit.
The counts match the old acquisition budget; they do not establish broker limits.
No MT5 history request was made during this read-only SQLite query.

Focused history ingestion/resume/restart/deduplication test passed; focused bridge,
simulator/API and pretraining tests passed (14 tests). Updated temporary EA compile:
0 errors and 0 warnings. Actual deep retrieval, gap repair, historical spread quality,
UTC audit and per-market coverage diagnostics remain pending.

## Remaining phases

Historical backfill, manual paper settlement, human counterfactual persistence,
training eligibility, market-watch layout and diagnostics are still in progress.
No profitability or autonomous exit improvement is claimed.

## Phase C — paper execution controls

Authenticated `/paper/close` settles one persistent position ID. `/paper/close-all`
accepts the confirmed ID list and validates market/book/all scope. The confirmation
list prevents a newly opened position from accidentally joining an earlier close-all
request. Per-position results report closed, failed and skipped outcomes.

Automatic exits and manual exits share settlement. A lifecycle lock serializes paper
opening, closing, automatic tick exits and reset. Journal, Experience Hub record and
the resulting paper account snapshot commit in one SQLite transaction. State changes
only after that commit. Entry identity persists with the position; legacy positions
receive a deterministic identity. Manual closes require a recent executable quote
and symbol specifications, pay the existing commission/slippage policy, and record
`MANUAL_OWNER_CLOSE`. Manual outcomes are excluded from original-policy training
and the exit-style/filter learner statistics.

Cockpit now provides individual Close and a Close All dialog with scope, count,
affected books and floating P&L. The floating header explicitly sums all paper books;
Shared ML book labels are explicit. Frontend build passed (1,598 modules).

Validation: full suite **384 passed in 49.41s** before the last manual-label exclusion
change; subsequent manual settlement/experience-integrity tests **28 passed**.
Regression covers BUY/SELL executable pricing, commission/slippage, independent
book accounting, restart recovery, concurrent duplicate/manual/SL settlement,
persistence failure, stale quotes, authentication, close-all scope and partial failure.
Browser interaction and responsive acceptance remain pending.

Human immutable intervention snapshots, original-policy counterfactual tracking,
human diagnostics and supervised ingestion are not yet implemented. This remains
a development draft, not complete human-supervision acceptance.
