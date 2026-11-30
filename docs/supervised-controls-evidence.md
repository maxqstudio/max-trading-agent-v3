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

This remains a development draft, not complete human-supervision acceptance.

## Phase D — human intervention and counterfactual tracking

Manual settlement now inserts an immutable human snapshot and manual outcome in
the same database transaction as the paper journal/account settlement. Persistent
counterfactual state advances independently using subsequent observed ticks. It
uses the same exit-decision and execution-value functions as automatic paper exits,
with the effective exit policy, broker specification and cost policy frozen at
intervention time. It never enters broker commands, paper balance or exposure.

Snapshots include entry provenance/features/schema, original bracket when available,
current bracket, executable quote, causal closed-bar indicators, entry/exit regime,
holding time, MFE/MAE, costs and planned-loss denominator. Missing legacy original
brackets/indicators remain unavailable. A missing entry planned loss is explicitly
marked reconstructed from paper risk and commission; it is not silently presented
as an original entry snapshot. Future bars are excluded from close indicators.

Comparison statuses are PENDING, COMPLETE or CENSORED. A tick observation gap over
120 seconds censors the comparison without inventing a close label. This threshold
is an observation-integrity rule, not a trading timeout. Completed comparisons
report manual minus original-policy net R and human/robot/equivalent classification.

Experience Hub exposes actual filtered summary and records through authenticated
`GET /paper/human-experiences`, with symbol, strategy, style, regime and date filters.
Manual exit targets remain research-only: no exit model or autonomous exit policy
was added. Eligible exit training and consumption are explicitly zero with the
research gate reason. Original-policy training integration is described below.

Validation: full regression **389 passed in 49.65s** before the diagnostic-view
addition; afterward **34 focused manual/experience-integrity tests passed**.
Tests cover immutable snapshots, restart, pending/completed/censored outcomes,
fixed bracket/spec/cost isolation, no ledger/broker effects, deduplication, atomic
rollback, future-bar exclusion, comparison arithmetic and diagnostic filtering.
Actual Owner-intervention runtime evidence and frontend diagnostics remain pending.

## Phase E — original-policy training integration

Experience Hub includes completed, cutoff-known human counterfactual outcomes from
raw Normal/Fixed Hit & Run books with compatible original entry schema and planned
loss. Manual net R remains excluded. Pending/censored observations, filtered-book
duplicates and reconstructed legacy denominators cannot become entry labels.

Pairing accepts actual PAPER alongside corresponding original-policy SHADOW outcomes.
Rows retain execution source/provenance; combined pairs are classified SHADOW and use
the lower configured source trust. Existing cross-source opportunity deduplication,
chronological partitions, purging and validation gates remain. No missing pair is filled.

After successful fold/final model fitting, the scheduler persists unique intervention,
dataset, model and phase consumption records. Dry runs and failed fits do not record
consumption; repeated records are idempotent. Diagnostics distinguish research-only
manual-exit targets from eligible/consumed original-policy outcomes.

Validation: full regression **391 passed in 52.03s**; subsequent focused manual,
scheduler lifecycle and Shared ML tests **40 passed**. After adding conservative
mixed-source weighting and reconnect persistence assertions, manual suite **13 passed**.
Synthetic integration covers pending exclusion, virtual/virtual and actual/virtual
pairs, cutoff exclusion, lineage into merged rows and persistent consumption records.
These fixtures are not actual Owner trades or evidence of profitability. Actual
scheduled training with new Owner experiences remains unobserved; coverage is short.

## Phase F — Market Watch implementation

Existing canvas engine now sits in a Market Watch component with Single Market and
responsive 2×2 Quad Market modes, independent symbol/book selectors, per-panel enlarge,
expanded dashboard view and restore. Four panels retain their state while hidden;
hidden/offscreen charts skip canvas painting. Mobile quad stacks in a bounded scroll
region rather than expanding the whole cockpit. Expansion can be restored with Escape.

The existing single telemetry connection supplies every panel. A stale closure in the
fallback polling interval was corrected so it no longer polls while WebSocket is open.
Charts retain at most 180 input bars. Static closed candles, grid and indicator layers
are cached; live candle, quote, position rails/P&L and crosshair paint separately.
Cache invalidates on history, dimensions, settings, position bracket, markers or price
range changes. UTC-normalized display bars align manual-close markers with execution
events. Backend storage/training timestamps are unchanged by this display normalization.

Overlay selection names the exact book and never substitutes a different book's
position. Shared ML labels are explicit. Paper settlement events include book/position
identity, exit price/reason and close time for manual-close chart markers.

Validation so far: TypeScript/Vite build passed (1,599 modules); focused paper/lifecycle/
API simulation tests **21 passed**. Browser interaction, canvas rendering/performance,
desktop/mobile and expanded-mode acceptance are still pending. Chrome DevTools MCP
is not configured in this session; browser validation will use available computer-use
capabilities with an isolated synthetic runtime.

## Phase G — human diagnostics and browser repair loop

Existing Brain Inspector, Training Ground, Performance Report and Trade Forensics
now embed the same Human Supervision view. Filters cover symbol, strategy, exit
style, entry regime and date range. It displays manual/compared P&L with explicit
scope, completed/pending/censored counts, human/robot/equivalent counts, advantage R,
eligible versus consumed original-policy outcomes, research-only manual targets,
rejection reasons, watermark, scheduler status and schedule. Each record exposes
its immutable snapshot/outcomes and model/dataset/phase consumption trace.

The reproducible synthetic smoke runtime is `python -m scripts.smoke_supervision_ui`
after building frontend. It uses port 8878, a temporary database and synthetic
control/bridge identities, does not load Owner local YAML/.env, and cannot route
orders to MT5. Its market observations and paper outcomes are fixtures.

Interactive browser evidence on 2026-11-30:

- Quad desktop at 1440×1000: independent panel symbol/book selection; 701px panels
  in two columns; no document horizontal overflow. Enlarge showed only selected
  panel; Restore retained its unchecked Ichimoku setting and symbol/book choices.
- Expanded/restore and mobile quad at 320×780: panels stacked at approximately
  285px, bounded scrolling; expanded height 764px and no horizontal document overflow.
- Individual XAUUSD paper Close succeeded and the active position disappeared on
  the next telemetry frame. Close All confirmation listed three remaining XAUUSD
  positions and their books/P&L; all three returned CLOSED individually.
- Training Ground displayed four persistent human interventions, all pending, with
  zero completed comparisons/consumed outcomes and INSUFFICIENT_EVIDENCE. Filtering
  EURUSD returned zero records. Initial stale-quote partial failures were accurately
  displayed before the fixture bug below was repaired.
- No browser error/warning console entries observed during these checks.

Smoke uncovered an existing simulator timestamp defect: newly closed M1 bars used
current time as their open time, so feature decisions could follow actual entries.
Simulator now emits open time `now - 60`. Runtime also refuses to store/evaluate
live closed-bar payloads whose closing timestamp is still in the future. Integrity
rejection was retained; no chronological acceptance gate was relaxed.

Validation: frontend build passed (1,600 modules); pre-repair full regression
**392 passed in 55.94s**; after the chronology fix and two dedicated regressions,
focused paper/lifecycle/API tests **31 passed**. Full post-repair regression, CI,
secret scan and actual broker-runtime evidence remain pending. Synthetic fixture
service was stopped after interactive checks. No real orders or Owner data changes.

## Phase B follow-up — gap retrieval and quality evidence

Backend now persists bounded gap queries and returns them through the existing
bridge sync. The EA retrieves at most 500 calendar minutes per query with the
date-range CopyRates overload, sends bars and a synchronization/error result, then
accepts the next backend request. Backend advances only acknowledged, synchronized,
error-free queries. Failed queries back off 30 seconds; restart retains the pending
request. An empty broker response does not generate bars or establish a market
closure. Queried intervals are retained for 24 hours before another audit attempt.
Gap scans are bounded to 32 recent observed intervals per market every 15 minutes,
prioritizing XAUUSD. Long gaps paginate; this is not a claim of complete gap repair.

Training Ground now reports per-market historical span status, spread statistics,
zero/invalid spread counts, observed gaps and timezone evidence limits. Historical
quality queries are cached for one minute. Raw broker-server timestamps remain in
storage; current-offset display conversion does not prove historical DST alignment.
Reference: https://www.mql5.com/en/docs/series/copyrates (official API semantics).

Read-only actual V3 legacy database quality on 2026-11-30:

| Symbol | Observed gap intervals | Max interval seconds | Spread min / mean / max (points) |
|---|---:|---:|---|
| XAUUSD | 16 | 184620 | 12 / 25.00 / 158 |
| EURUSD | 27 | 172980 | 1 / 3.11 / 105 |
| GBPUSD | 15 | 172920 | 6 / 10.60 / 150 |
| USDJPY | 15 | 172920 | 8 / 12.62 / 166 |

All four markets had zero off-minute timestamps, invalid spreads and zero spreads.
The stored current server offset was 7,200 seconds; historical offset changes remain
unverified.
These gaps include sessions/weekends; missing market bars remain unconfirmed.
No history retrieval or Owner-database write occurred in this SQLite audit.

Validation: gap persistence/bounds/retry/source priority/unknown-response and quality
tests **3 passed**; focused history/API/pretraining tests **11 passed**; latest frontend
build passed. Updated temporary EA compilation: **0 errors, 0 warnings**. Gap handling
has not yet been observed through the actual broker bridge. Python MT5 connector is
absent in both local Python 3.15 and 3.12; this is a tooling observation, not proof
that broker history is unavailable. Deep broker-history and historical timezone
evidence are still required.

## Actual MT5 read-only probe after Owner started terminal

At 2026-11-30 08:38 UTC (16:38 Singapore), the existing terminal was connected,
build 6333, `maxbars=100000`, account `trade_mode=0` / `margin_mode=2` (demo/hedging).
All four logical markets resolved to `.m` broker symbols. XAUUSD.m reported point
and tick size 0.01, tick value 1.0 and minimum/step volume 0.01. These are current
specifications, not proof of historical specifications or commission/slippage.

Tooling used an isolated temporary Python 3.12 environment with MetaTrader5 5.0.6231.
The audit script reads terminal/account mode, symbol specs, ticks and six one-week
M1 windows per market; it contains no order API calls. It refuses to initialize
when no terminal64 process is running. No application dependency or Owner SQLite
database was changed. Raw sanitized evidence is `docs/mt5-history-readonly-evidence.json`.

All markets returned valid week windows at present, 30 and 90 days ago. XAUUSD
returned 6,899 in-range M1 bars for the 90-day-old week; the other markets returned
7,189–7,194. Thus 20-day local coverage was an acquisition limit, not all accessible
history. The 180-, 365- and 541-day-old probes returned one bar outside their requested
interval, despite success status. Such returns are explicitly rejected in the report
and now also rejected in EA gap/deep retrieval before ingestion or cursor progress.

Official Python API documentation states chart-history access is bounded by terminal
Max bars in chart: https://www.mql5.com/en/docs/python_metatrader5/mt5copyratesrange_py.
The observed 100,000-bar terminal setting is a demonstrated retrieval constraint;
it does not prove the broker lacks older history. No terminal setting was changed,
no EA was installed, and the terminal was not restarted by this probe. Historical
DST mapping, full 12–18 month coverage and commission evidence remain unverified.

Validation: full suite at pre-range-guard tree **397 passed in 51.20s**. After adding
the range guards: focused history/bridge/installer **19 passed** and temporary EA
compile **0 errors, 0 warnings**. GitHub Actions at `ea2b23a` independently reported
tests, frontend-build and secret-scan success. Final-head checks remain pending.

## Phase H progress — startup contract and regression

README and `.env.example` now describe the active V3 architecture, paper workflow,
book identity, historical limits, diagnostics and validation commands. LLM provider
setup instructions/keys were removed from the active template; legacy modules remain
isolated. Startup no longer probes the retired provider SDK as a runtime dependency.
Real-money startup messaging reflects the V3 validation lock.

The runtime and installer preflights refuse non-8766 ports before database migration
or EA installation, preventing a configurable backend port from diverging from the
fixed EA/proxy identity. Standalone synthetic fixture port 8878 remains separate.

Full regression on this implementation tree: **400 passed in 51.21s**. The added
CPU-fitting concurrency test runs HistGradientBoostingRegressor in an executor while
paper manual close and counterfactual settlement complete, and verifies the previous
model reference remains unchanged. Focused startup/manual/lifecycle tests **29 passed**.
`python -m backend.main --port 8765` rejected the conflicting port before startup;
`git diff --check` passed. V2 worktree remained clean on its existing branch.
Final-head GitHub checks, remaining interaction/accessibility audit and requirement
completion audit are still pending. Actual 12–18 month coverage and Owner-forward
training acceptance are not claimed.

## Final audit follow-up — keyboard, contrast and clock identity

Full local regression at `dbb2fee`: **405 passed in 50.81s**. GitHub Actions at that
same revision reported tests, frontend-build and secret-scan success. This is not
the final revision after the UI/audit follow-up below.

AFTER audit 002 found a reproducible Close All keyboard defect: Escape did not close
the custom modal and Tab could reach background paper controls. It now uses a native
modal dialog. Browser verified `:modal`, background inertness, keyboard cycling back
to the scope field, Escape cancellation and trigger focus restoration. Busy settlement
cannot be dismissed through Escape. New control boundaries measured 1.72:1 before
repair and 3.62:1 afterward (non-text threshold 3:1); primary/muted text pairings measured
14.64:1 and 6.12:1. Pointer/disabled cursors and explicit focus outlines were added.
Build passed (1,600 modules) and browser console capture was empty. See audit 002
for scope and non-certification limits. Synthetic service was stopped afterward.

The read-only MT5 probe now optionally compares sampled OHLC values against existing
SQLite bars at candidate timestamp shifts. Current-week samples matched all four
OHLC fields at shift zero: XAUUSD 1,102/1,102, EURUSD 1,027/1,027, GBPUSD and USDJPY
1,028/1,028 each; all tested nonzero shifts had zero matches. This proves matching
clock representation for those samples, not absolute UTC or historical DST correctness.
It does not authorize reinterpreting stored timestamps. Two synthetic regression cases
verify the comparison detects zero/7,200-second shifts without modifying database bytes.

## Settlement push and real fitter consumption regression

Manual paper settlement now schedules a tracked telemetry push immediately after
the committed close. The UI no longer depends on a subsequent market tick to remove
the position or update book equity. A websocket-frame regression closes a position
without sending another tick and verifies the resulting position/equity/exit event.

The WFO and final fit now share one `_fit_shared_partition` wrapper around the existing
executor and `train_shared_return`. The human-pair integration regression passes its
eligible original-policy outcomes through that exact production fit path, combined
with explicitly synthetic historical fixtures. HistGradientBoosting fits 121 pairs;
the persisted consumption records bind to that fitted dataset/model. Dry-run fitting
does not record consumption and neither fit replaces the active model. This is stronger
synthetic pipeline evidence, not actual Owner-forward training evidence.

Live forming candles now retain observed intrabar high/low across price reversals,
reset at the next candle or symbol, and preserve prior bars immutably. Three Node
built-in frontend regressions cover those cases; CI runs them before frontend build.
No test framework or runtime dependency was added. Existing canvas engine is retained.

Validation: full Python suite **408 passed in 50.97s**; focused manual/training/CLI
tests **34 passed**; frontend regressions **3 passed**; production build passed
(1,601 modules); whitespace check passed. Final-head GitHub checks remain pending.

## CI entrypoint parity repair

GitHub Actions at `aeacc48` passed secret-scan and frontend tests/build, but Python
collection failed because the console `pytest` entrypoint could not import the
repository's un-packaged `scripts` namespace. The previously used local
`python -m pytest` entrypoint includes the working directory automatically.
The failure was reproduced locally with `pytest.exe` on the probe test.

Pytest configuration now explicitly includes the repository root in `pythonpath`,
so both supported invocations resolve the same sources. No test was skipped or
weakened. The formerly failing probe plus bridge/manual suites passed via the
console entrypoint: **30 passed**. Full console-entrypoint regression and new-head
CI are being rerun; `aeacc48` must not be described as all-green CI.
