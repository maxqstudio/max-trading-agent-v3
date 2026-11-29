# V3 Lite architecture and implementation gates

Owner direction: deterministic, advanced orchestration without LLM veto or LLM orchestrator. Keep separate V3 repository. Target efficient CPU-first scalping; complexity must earn its place.

## M01 — Foundation (this change)
Import reviewed V2 feature/strategy primitives at pinned main; narrow contracts; deterministic completed-bar candidates; min lot fixed bracket and risk-sized Normal; small supervised expected net R research fit; default abstention. Tests/CI.

## M02 — Causal market replay and shared execution kernel
Read-only V2 historical import with explicit timestamp/account provenance; bid/ask tick first, conservative M1 stop-first fallback; next-observation entry reauthorization, fixed immutable bracket; deterministic normal exit baseline, chronological portfolio, costs, margin, position reservations, news/spread/stale and kill controls. Separate paper/shadow books for paired alternatives, no-trade baseline; immutable outcomes and source-aware weighting. Reuse/adapt accepted V2 code after reviewing dependencies and tests. No broker dispatch.

## M03 — Training and evidence
Combined Normal/Hit & Run data, bounded stratified historical + recent rebuild baseline, model registry/unique IDs/training exposure ledger, immutable Champion and independent Challenger. Calibrated supervised outcome estimates; conservative action selection with uncertainty. Purged chronological train/selection/holdout, source/style-balanced weights, tick stress, per-regime evidence, realistic execution costs. Keep simpler quant/no-trade comparators. Incremental/hybrid, CNN/RL only if clear measured value and separate authorization.

## M04 — Orchestrator service, paper/shadow and dashboard
Typed state machine; single event ownership, bounded queues/backpressure, dedup, durable checkpoints and CAS; quote ingestion -> hard preflight -> strategy candidate -> ML score -> risk reservation -> fill/exit -> journal; isolated training worker and versioned policies. Observable heartbeat, health, stale data/unknown state fail closed; restart/reconciliation and deterministic replay. Reuse the pinned V2 frontend layout, components, assets, charts, styling and navigation without redesign or wholesale refactor. Adapt API contracts and bindings to V3, removing only UI tied exclusively to discarded LLM/DL/RL/adaptive learner capabilities. Keep supported Cockpit/Brain/Evolution/Research/Report/Paper/Journal/Risk/Setup workflows; explicit unavailable states until backend is ready. Separate Normal, Hit & Run and selected-policy metrics within existing layouts. Verify build, API interactions and baseline screenshots. No remote LLM calls.

## M05 — Demo bridge and execution safety
Adapt V2 MT5 bridge with demo-only explicit authorization; verify compiled EA and actual demo runtime; no legacy dispatch imported blindly. Authentication, loopback, order TTL/idempotency, risk parity, pending reconciliation, kill and restart. No live switch until separate approval and independent evidence.

## M06 — Validation and owner acceptance
Realistic tick + demo forward validation, adequate independent opportunities, net expectancy/risk/uncertainty; atomic whole-policy promotion/rollback. Production/live explicitly locked until separate Owner decision. No profitability guarantee.

All milestones require focused PR, regression tests, exact-head CI, recorded limits. Keep V2 and historical evidence intact.
