# ML Training and Continuous Learning Audit

Audit date: 2026-11-30  
Source: `origin/main` at `69d88e813e8d14e56ef51478b070045979f4d616` (working tree matched the audited source tree before this branch).  
Scope: read-only inspection of source, local SQLite state, saved research reports, effective file/environment configuration, and installed runtime processes. No database writes or broker commands were made.

## Confirmed findings

### Runtime and effective configuration

- No API process was listening on port 8765 and no MT5 terminal process was present during this audit. The active in-memory runtime configuration and current broker account/specifications therefore could not be verified. The local next-start configuration was reconstructed from `config/default.yaml`, optional local override presence, and environment variable presence; secret values were not read into this report.
- Reconstructed settings were `SHADOW_ONLY`, `allow_live=false`, symbols XAUUSD/EURUSD/GBPUSD/USDJPY, M1/M5, 0.5% risk/trade, 3% daily drawdown, max spread/ATR 0.30, max cost/risk 0.18, minimum RR 1.25, HTF/session/Ichimoku auto filters, and source weights LIVE 1.00, PAPER 0.85, SHADOW 0.85, BACKTEST 0.30. Paper commission/slippage overrides were unset. This is not evidence of an active runtime setting.
- Local database `data/max_agent.db` was inspected through SQLite read-only mode (`query_only=ON`); it was not migrated or modified. It used schema version 21 and contained 80,983 M1 bars, 200 decisions, 90 trades, 90 experiences, 90 lineage rows, 8 learning datasets, 0 challengers, 1 model snapshot, and 6 key/value state records.
- Per-market M1 coverage was only about 20 days, far below the requested 12–18 months. Broker-server timestamps were offset by +7,200 seconds in stored metadata. After offset correction, bars ranged from 2026-11-09/10 through 2026-11-30. The four markets had unique composite-key timestamps and valid OHLC bounds; observed gaps include market closures and are not classified as feed failures without a session calendar. Historical coverage cannot support the specified 60-day in-sample rolling folds.
- The stored latest all-market broker-spec snapshot described `.m` symbols, FX contract size 100,000, gold contract size 100, minimum/step lot 0.01, and symbol-specific digits/tick values. It is a historical research snapshot, not current terminal verification. Actual paper outcomes recorded zero slippage while research defaults used two points; cost parity needs explicit reconciliation.

### Shared ML, paper experiences, and research

- Active scan code still supplies neutral legacy `ml_prob=0.5`; this value is not a trained prediction. `Shared ML` is used in offline paired-return research and a research preview only. The four paper books remain Raw Normal, Raw Fixed Hit & Run, Quant Filtered Normal, and Quant Filtered Fixed Hit & Run. The UI states that Shared ML selection is not active.
- No valid Shared ML artifact was loaded from the sole `v2.2` snapshot; its shared research model reference was empty. The challenger table was empty. The persisted latest evolution status was `RESEARCH_REJECTED` and portfolio status was `PORTFOLIO_RESEARCH_REJECTED`; activation was false. Raw and quant paper books can continue without a model.
- The local experience table contained 90 PAPER outcomes, all XAUUSD. There were 33 unique opportunity IDs: 12 complete Normal/Hit & Run pairs, 21 Hit & Run-only opportunities, and four open paper positions across books that must not be labeled as completed. The two raw books duplicate some filtered-book opportunity outcomes, so row counts are not independent opportunity counts.
- Stored paper experiences used legacy schemas (`fixed-hitrun-pending-shared-ml` and `v3-quant-comparison-only`) with 46 features; current paired Shared ML uses a distinct 47-feature schema. Stored rows do not carry a normalized planned-loss denominator in the training interface. These legacy rows are incompatible and are rejected by the strict schema gate; assigning them to the new schema would fabricate parity.
- Source weights exist in configuration and `UnifiedExperienceHub`, but the Shared ML research cycle builds pairs directly from historical replay and does not consume Experience Hub paper samples. Existing experience construction can ingest completed trades, but the active paper closure path did not yet create paired, action-conditioned Shared ML experiences.
- Historical pair construction excludes opportunities when either exit style is infeasible or censored. Aggregate counts are retained, but detailed per-opportunity rejection reasons are incomplete. This creates selection risk that must be reported; missing labels cannot be synthesized.
- Latest saved four-market portfolio report was rejected: shared portfolio net -366.02, 79 closed trades, profit factor 0.819, maximum drawdown 8.374%, with a data gap while exposed. Normal and Hit & Run books were also negative. A separate persisted model audit showed prediction RMSE worse than the mean baseline on validation and final holdout. No positive OOS edge is established; no candidate should be promoted from these results.
- Existing training uses per-symbol index-based chronological partitions (65% train, 17.5% validation, remainder final gate) and a 12-minute embargo, not rolling 60/7/7-day folds. The existing HistGradientBoostingRegressor and paired outcome contract are retained.
- The scheduler runs heavy work in a single-process background executor and waits 24 hours between attempts, but it does not persist a next-run time or dataset watermark and has no `INSUFFICIENT_NEW_DATA` status. `run_evolution_cycle` returns early when a challenger awaits review; that can prevent scheduled progress. This is a code-path risk, not an observed current deadlock because no challenger was active.
- `FilterLearner` statistics are keyed by HTF timeframe, session, and Ichimoku threshold, not symbol. They are updated from the Raw Normal book. Since recorded paper outcomes are all XAUUSD, XAU-derived evidence can influence other symbols. The structural cross-market coupling is confirmed; its performance effect is not established.

### Multi-market rejection evidence

- Recorded decision logs contained concentrated `SPREAD_ATR_GATE` and `COST_TO_RISK_GATE` reasons for EURUSD, GBPUSD, and USDJPY; XAUUSD had the recorded paper trades. The current decision logs do not record all analyzed bars, candidate sets, portfolio/sizing rejections, pair feasibility, and censoring, so they cannot by themselves form the requested full rejection funnel.
- A bounded, read-only in-memory proxy replay over the latest 3,000 bars per symbol (300-bar warm-up excluded; saved historical research specs and current configured hard gates) found: EURUSD 495 spread/ATR rejections and 920 candidate bars, all top-ranked candidates failing cost/risk; GBPUSD 2,434 spread/ATR rejections and 106 candidate bars, all top-ranked candidates failing cost/risk; USDJPY 2,669 spread/ATR rejections and 8 candidate bars, all top-ranked candidates failing cost/risk; XAUUSD 140 spread/ATR rejections, 1,124 candidate bars, and 1,056 candidates passing the evaluated pre-risk filters. This is a diagnostic proxy, not broker replay or P&L evidence: no live quotes/news, account exposure, or full portfolio sizing were modeled.
- The orchestrator chooses the highest-confidence candidate before later cost/filter/risk checks. In the bounded proxy, only 3 of 434 multi-candidate bars had a lower-ranked candidate passing where the selected candidate failed; this does not establish a portfolio-level impact. Preserve deterministic selection while adding explicit diagnostic counts; do not weaken hard gates.

## Suspected causes

1. XAUUSD concentration is chiefly explained by current spread/ATR and cost-to-risk gate outcomes in the observed sample, compounded by short and uneven market coverage. Filter coupling may add cross-market distortion, but it was not the leading observed rejection category in the bounded proxy.
2. Paper learning is disconnected from active Shared ML because paper snapshots use incompatible schemas and only the legacy single-style closure path is ingested. Raw/filtered book duplicates and missing paired outcomes also create source contamination risks if rows are simply appended.
3. A fixed chronological split over uneven per-market data can give markets very different date ranges in a common partition and does not meet rolling walk-forward requirements.

## Evidence still missing

- Active service configuration, live account state, current broker specifications, real-time spread/commission/slippage, and current terminal safety state (no service or terminal was running).
- At least 60 days of aligned M1 data for rolling folds, and 12–18 months of historical bars for requested coverage. No synthetic market data was created.
- Complete historical decision funnel with explicit stage/reason counts, all strategy candidates, session/regime attribution, portfolio/risk sizing, per-style feasibility, censoring, and actual paper-entry linkage.
- A valid current-schema paired paper dataset, independent model performance evidence, and positive untouched OOS/forward edge.

## Repair sequence

1. Preserve this source/data audit as the Phase 01 record.
2. Add reason-coded funnel diagnostics and symbol-scoped FilterLearner statistics with a sample-size fallback that preserves current hard gates.
3. Version a causal feature schema shared by training and runtime; preserve paired Normal/Fixed Hit & Run net-R outcomes and strict schema isolation.
4. Add rolling walk-forward fold construction, close-time purging and embargo. With current coverage, report the unavailable-fold status and keep all promotion gates closed.
5. Integrate completed, immutable paper opportunity snapshots and virtual paired outcomes through Experience Hub; deduplicate by opportunity/provenance and exclude incomplete/infeasible pairs.
6. Persist scheduler status, watermark and schedule; train off-loop from a consistent snapshot, preserve the prior artifact on failure, and continue Raw/Quant paper operation without a valid model.
7. Add a separately attributed Shared ML paper/shadow evaluation only when a valid research model is available; retain all four existing baseline books.
8. Expose actual per-market decisions and training/data status in existing AI Brain and Training Ground views, then perform the requested post-implementation UI audit.
9. Run focused and full regression tests, preserve `RESEARCH_REJECTED` where evidence does not pass, create phase-separated commits, and open a draft PR without merging.

## Safety finding outside this repair scope

Static MQL5 review confirmed that `CLOSE`, `PARTIAL_CLOSE`, and `MODIFY` select a ticket and operate on it without checking that it belongs to the configured bridge instance, symbol, or magic number. V2/V3 also share the `MaxTradingBridge` EA name, port 8765, and magic 202602 in the inspected repository history. No MT5 terminal was active, and no order was sent. This is a P0 co-running safety issue; no bridge/installer change is included in this ML repair. Do not run V2 and V3 bridge instances together until ticket ownership isolation is repaired and independently reviewed.
