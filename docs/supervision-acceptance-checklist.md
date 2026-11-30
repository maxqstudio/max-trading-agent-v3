# Supervision acceptance audit

Scope: Owner attachment, Continuous Learning & Human Supervision, sections 1–13.
Baseline dependency: PR #7. Delivery remains dependent Draft PR #8. This checklist
does not equate synthetic regression success with Owner/broker runtime acceptance.

| Requirement | Owning evidence inspected | Current conclusion |
|---|---|---|
| Existing architecture, one CPU Shared ML, seven Quant strategies | orchestrator, strategy registry, shared-return model, full regression | Preserved; no new model or autonomous exit policy |
| V3 EA/EX5/preset/port/magic/tokens/database/runtime namespace | config, main, startup/install scripts, MQL source; bridge isolation and installer tests | Implemented and compiled; actual updated EA not deployed |
| CLOSE/PARTIAL_CLOSE/MODIFY/FLATTEN ownership and accurate acknowledgements | IsBridgeOwnedPosition, TradeRequestSucceeded, command branches; compile/static regressions | Implemented; actual foreign-ticket execution intentionally untested |
| Netting versus hedging | backend entry guard, EA entry/ownership guards, sanitized MT5 probe | New non-hedging entries refused; actual account reports demo/hedging |
| Preserve V2 and Owner history | clean V2 worktree; non-destructive database-copy tests | Verified locally; no V2 changes or historical reset |
| Automatic 12–18 month M1 history, XAU priority | EA deep cursor, gap coordinator, restart/dedup tests, actual MT5 probe | Retrieval implemented; terminal maxbars=100000 prevents proving full target |
| Incremental sync, chunking, resume and gap detection | bridge sync and persistent gap requests; history tests | Implemented; actual updated EA gap handshake not observed |
| Broker suffix mapping and specifications | EA resolver and actual .m symbol probe | Current mapping/specs verified; historical specs/commission not verified |
| Historical spread/time quality and coverage by market | SQL audit, Research status/view, actual read-only SQLite | Current dataset has no invalid/zero spreads or off-minute timestamps; session gaps remain unclassified |
| UTC normalization and historical DST | current offset=7200, native storage/display conversion | Current offset known; historical DST remains unverified |
| Close by unique position ID with executable quote/costs | shared settlement helper and authenticated endpoint; BUY/SELL cost tests | Verified by tests and individual synthetic browser close |
| Duplicate/race protection and atomic balance/journal/experience state | lifecycle lock and save_trade transaction; race/failure/restart tests | Verified by regression; no independent settlement path |
| Close All market/book/all scope and partial results | endpoint and confirmation UI; book/all tests and market browser workflow | Verified in synthetic API/browser checks; all scope is fixture-tested |
| Paper authority remains separate from broker flatten/mode | route handlers; no-command assertions | Preserved; no broker commands issued by paper controls |
| Immutable human record, IDs and entry/exit snapshots | human_interventions schema and atomic insert; snapshot/dedup tests | Implemented; missing legacy fields explicitly unavailable |
| Causal close-time ATR/ADX/momentum/trend/spread/structure | closed-bar filter, structure_context and normalized human_exit_features_v1 | Verified by causal structure/momentum regression; not an entry-model target |
| Original-policy counterfactual, independent accounting and restart | shared exit/execution primitives, persistent state; restart/frozen-policy tests | Verified by synthetic tests; real Owner-forward comparison unobserved |
| Pending/censored labels and no invented exits | observation-gap handling; pending/censored tests | Verified; gaps over 120s censor rather than fabricate labels |
| Human minus robot net-R comparison, all classifications | comparison arithmetic; human-better/robot-better/equivalent tests | Verified in fixtures; no actual advantage claim |
| Correct target semantics and fixed bracket invariants | paired builder, source merge, human schema and exit helpers | Manual labels excluded; original-policy labels eligible only with compatible complete pairs |
| Source weighting, dedup and chronological cutoffs | Experience Hub, merge_style_training_sources; integrity/mixed-source tests | Preserved; mixed actual/virtual pair uses conservative trust |
| Scheduled batching, minimum samples, prior model retention/concurrency | existing scheduler and executor; lifecycle, fitting/paper-concurrency tests | Verified by regression; no per-trade fitting |
| Actual training consumption and persistence | production fit wrapper, real HistGradientBoosting fit of fixture + eligible human pairs, per-fit ledger and restart tests | Synthetic fitter consumption proven; actual Owner outcome consumption remains missing |
| ML-unavailable abstention, Quant paper collection | Shared ML status/action and independent paper books; existing tests | Preserved; no silent ML-to-Quant fallback |
| Single/quad, independent selectors, enlarge/expand/restore | MarketWatch component; recorded synthetic browser workflow | Verified at desktop and 320px; panel settings retained |
| Existing chart engine/indicators, book overlays and manual marker identity | LiveCandleChart, UTC display bars, settlement metadata; chart identity test | Implemented; chart renderer preserves existing engine/theme |
| One telemetry connection, bounded bars, hidden pause and cached layers | one useLiveTelemetry owner, chart layer cache/visibility guard | Source verified and browser no-console-error smoke; no quantitative performance benchmark claimed |
| Human diagnostics/filtering in existing four pages | HumanSupervisionView, authenticated endpoint, ledger-derived summaries | Implemented; symbol filtering browser-verified, other filters regression/source-verified |
| Full regression/build/secret scan/CI at final head | evidence report and GitHub Actions diagnostics | Local Python 408 passed, frontend 3 passed/build passed; final follow-up revision CI pending |
| Browser/accessibility/antislop AFTER audit | recorded desktop/mobile smoke, audits 001/002 and keyboard retest | Scoped modal/focus/contrast defects repaired and browser verified; no whole-application accessibility certification |
| Owner final workflow and independent forward acceptance | actual broker probe versus synthetic workflow evidence | Not yet proven on updated EA and actual Owner experiences |

Remaining work is not a profitability failure: deeper historical access, historical
time/cost provenance and actual Owner-forward consumption require additional runtime
evidence. No gate was relaxed, no merge/deploy occurred, and no real-money trading
was activated. See `supervised-controls-evidence.md` for measured runs and limitations.
