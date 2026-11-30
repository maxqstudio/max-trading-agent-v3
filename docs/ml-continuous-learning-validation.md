# ML repair validation

Baseline: 69d88e813e8d14e56ef51478b070045979f4d616. See the companion runtime/data audit for evidence and missing inputs.

Implemented in the existing pipeline: market-scoped filters and reason-coded funnel, schema-v3 causal features, rolling calendar walk-forward with close-time purging, paired completed paper ingestion and source deduplication, persisted background retraining lifecycle, independent Shared ML paper evaluation, and decision/training UI diagnostics. HistGradientBoostingRegressor and all seven Quant strategies remain in use.

Validation on 2026-11-30: full pytest suite 370 passed in 262.84 seconds; frontend TypeScript/Vite build passed (1,597 modules); compileall and git diff --check passed. Focused lifecycle, feature, filter, paired-outcome, portfolio, API, and restart tests are included. UI repair follow-up is in anti-slop/follow-up-001-2026-11-30.md.

Actual local historical data spans about 20 days per market, insufficient for the calendar walk-forward baseline (about 74.5 days including embargo and separate final holdout). Therefore no new actual-data OOS profitability, MAE/RMSE, equity curve or before/after performance is claimed. Existing negative research evidence remains rejected; no acceptance gate was relaxed. Legacy incompatible paper schemas are rejected rather than relabeled. Complete new-schema experiences must accumulate after runtime restart.

The UI smoke run used a temporary empty SQLite database. It returned INSUFFICIENT_COVERAGE without fitting and used no broker terminal. Current broker specifications, execution costs and forward paper acceptance remain unavailable. The prior audit's P0 bridge ticket-ownership/isolation issue remains open in issue #6. This change must not be interpreted as deployment or live-trading approval.

Phase commits group related modules; the existing orchestrator integrates multiple dependent phases in the continuous-learning commit. The full final tree, rather than each intermediate commit, is the tested artifact.
