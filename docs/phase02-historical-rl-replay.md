# Phase 02: Historical replay for adaptive policies

Baseline main: `5357e2f73154bab47249b32e26112c541d56d47d` after Owner-authorized merge of #34. Main CI [46244932066](https://github.com/maxqstudio/max-trading-agent-v2/actions/runs/46244932066) passed all 205 baseline tests, frontend build and secret scan. Local main was synchronized before creating `codex/phase02-historical-rl-replay`. Implementation plan and acceptance: issue #35; roadmap #33.

## Objective and implementation

Reduce cold start using deterministic historical observations while leaving active Champion execution isolated. Existing strategy classes, indicators/regime/HTF/day levels, risk manager, shields, profit lock, hitrun plans and all five adaptive learners are reused. No AI model or strategy was added.

`ReplayMarket` accepts historical bid/ask ticks in preference to candles for each symbol. Only bars completed at an observed tick are available to the scanner. With no ticks, an M1 interval has constant recorded spread, adverse entry/exit slippage, stop-first dual-touch handling and adverse gap fills. Decisions made at a candle close act on the following interval; a missing next quote beyond the configured order TTL rejects the pending entry; newly tightened stops do not retroactively protect that candle. These assumptions do not provide tick-level accuracy.

`HistoricalRLReplay` scans the existing quantitative suite and selects a strategy using the contextual bandit. Historical exploration observes risk-authorized raw setups before adaptive entry filters, so rejected-strategy filter buckets can continue acquiring outcomes. Frozen validation applies the existing adaptive filter rules, exit-style selector and hitrun tuner. Hard risk/shield gates remain enabled. Risk calculations use explicit broker specifications; dynamic symbols need supplied specifications. A strict actual risk-budget check additionally prevents the existing minimum-lot fallback from overspending its individual authorization in this replay path. The global live sizing issue remains Phase 06 work.

Accounts are independent per symbol and events are sorted by observation time. One selected/reference position per symbol affects that symbol's balance, daily drawdown and cooldown. Other exit-policy arms are explicitly counterfactual; their P&L does not enter reference account totals. This is a policy research environment, not the shared-margin portfolio backtester required in Phase 03. Margin, swap, partial broker fills, latency, economic-calendar completeness and portfolio correlation are not claimed to be modeled accurately.

## Learner audit

| Existing learner | Historical learning | Isolation and limitations |
|---|---|---|
| Contextual Thompson Bandit | One net-R outcome per completed normal-policy setup; seed/RNG state persisted | Strategy weighting/exploration uses the existing implementation; no active arms changed |
| Q-Learning Exit | Bellman updates from observed step transitions, masked next-action bootstrap; terminal has no bootstrap | Validated state/action/reward/next-state, times, eligibility, regime and execution costs are recorded; the legacy online final-trade update is retained |
| Exit Style Selector | Normal and configured hitrun outcome statistics on related opportunities | Existing sample/evidence requirements retained; exact snapshot/restore added |
| Hit & Run Tuner | Existing feasible stop/time arms are followed independently; net-money outcome recorded at close | Counterfactual arms are not account profits; `own_stop=false` uses the shared normal stop and configured default arm |
| Adaptive Entry Filters | HTF, session and Ichimoku bucket net-R outcomes from raw authorized setups | Existing sample/evidence requirements retained; frozen evaluation uses these rules |

No DL/ML/LLM inference is invoked in this offline raw-quant research path. The existing components remain intact. The Q state records DL alignment as unavailable/false, and risk sizing uses an explicitly declared neutral untrained ML input p=0.5. This is not an evaluation of the full hybrid AI stack; cohort attribution is Phase 04.

## Transitions and reward

Transitions contain discretized state, selected action, reward, next state, terminal status, current/next action eligibility, entry regime, observation times and incurred execution friction in initial-risk units. Decisions and masks precede execution. A later gap can invalidate a previously feasible modification; the request is not optimistically filled and an invalid-execution penalty is recorded. Broker minimum/step restrictions prevent invalid partial closes.

Reward is the change in net liquidation value divided by the initial authorized risk (including estimated commission), minus incremental adverse excursion, drawdown, elapsed exposure and invalid-execution penalties. Spread, commission, partial realizations and slippage enter net value; incurred friction is separately recorded once per entry/exit allocation, not repeatedly charged for every HOLD. Reward coefficients, Q discount, schemas, seed, configuration, initial learner snapshots, data hashes, news snapshot and broker assumptions are included in the immutable run manifest. Coefficients are research defaults, not proven optimums.

## Exactly-once persistence

`ReplayStore` requires a separate artifact database and refuses existing agent tables such as snapshots, experiences, trades and kv_state. Every step atomically commits its candidate policy state, RNG, open reference/counterfactual positions, pending decisions, account/shield state, cursor and transition/event ledger. Compare-and-swap cursor updates reject a stale/concurrent writer. SQL failure rolls back both state and ledger. A failed worker discards in-memory updates and reloads the committed checkpoint on retry. Reusing the same manifest/run ID returns the completed artifact without applying learning again.

The same sorted-key serialization/learner snapshot boundary is used on uninterrupted and restarted runs. A single-event batching stress test caught and fixed an early bug where dict ordering reassigned RNG draws after restart; version 2 separates these artifacts from earlier development checkpoints. Python/NumPy/Pydantic versions are recorded in the manifest, and unsupported training artifact versions are rejected by validation without deleting old artifacts. Deterministic regression compares complete events, final policy state and reports, including process exit/restart during an open episode. SQLite uses WAL and synchronous FULL. Actual power-loss/storage-failure durability remains NOT VERIFIED.

Historical updates target newly instantiated candidate learners only. No broker bridge or Champion promotion dependency exists in the engine. There is no deployment/import/promote command. Existing online learners continue to use their original live/paper persistence and final-trade learning paths; this phase audits but does not claim exactly-once online updates or full adaptive-state rollback. Those must be completed with Phase 05 governance before historical policies can become Champion.

## Operator use

Run from repository root:

```powershell
.venv/Scripts/python.exe scripts/replay_rl.py --source-db data/max_agent.db --artifacts data/rl_replay.db --from-utc 2026-11-24T07:00:00Z --to-utc 2026-11-24T11:00:00Z --max-bars 240
```

The JSON result contains `run_id`. To compare that complete candidate with its frozen initial baseline on a later period, substitute its ID:

```powershell
.venv/Scripts/python.exe scripts/replay_rl.py --source-db data/max_agent.db --artifacts data/rl_replay.db --mode VALIDATION --candidate-run <run_id> --from-utc 2026-11-25T07:00:00Z --to-utc 2026-11-25T11:00:00Z --max-bars 240
```

Dates require a timezone. Source bars are read with SQLite `mode=ro`; stored broker offset is converted to UTC. Validation must begin at/after the training dataset end, use the same configuration snapshot, and use a completed TRAIN artifact. Both peers use the same quotes, capital and cost assumptions; neither learner snapshot changes. Prior training samples are not validation trades. `--max-events` supports bounded training batches/resume; repeat the exact command to continue. This CLI is not wired to automatic retraining or the dashboard in this phase.

`--ticks-json` accepts a JSON object mapping symbols to arrays of explicit `timestamp_ms`, `bid`, `ask`, `spread_points`, `symbol` records. Missing timestamps and unknown bar contexts are rejected. `--specs-json` maps symbols to existing SymbolSpec fields. No guessed XAUUSD specification is used for unknown symbols. No automatic historical tick downloader or EA modification is introduced.

## Proof and benchmarks

Synthetic regression evidence: Bellman targets exclude ineligible actions; action masks cannot be defeated by very negative Q values; bad transitions fail; exact selector snapshot restore; deterministic retry/restart with open positions; checkpoint abort/CAS conflict; frozen validation/caller policy isolation; source DB unchanged; no execution/promote calls; min-lot individual budget; historical news gate; completed-bar visibility/tick priority; future-tail invariance; stop-first/gap handling; cost accounting; process exit/restart; and CLI later-period comparison.

Before Phase 02, the historical path supplied no persistent stepwise Q transition ledger. In the bounded stored-data smoke run (four symbols, 240 M1 bars each on 24 November 2026, 07:00-11:00 UTC), replay produced 19 normal/reference closed setups and 116 valid transitions; all five candidate learner states changed. Same-input retry produced the identical result without extra updates. [Machine-readable smoke evidence](phase02-smoke-evidence.json) records input hashes, run IDs, runtime versions and changed learners. These results use replay version 2 with canonical serialization. Training virtual net was approximately -$146.31 across independent accounts; it is in-sample and does not establish an edge.

On 25 November 2026, 07:00-11:00 UTC, the frozen baseline made 11 reference trades with approximately -$364.85 simulated net; the candidate made 10 trades with approximately -$356.45 simulated net. Candidate improvement was not demonstrated. No historical tick archive was available for this smoke test; all four symbols used M1 fallback and default/manual research broker assumptions. Actual fills, complete historical news coverage, statistical confidence and optimal weighting remain unverified. The result is INSUFFICIENT_EVIDENCE, not profitability PASS.

Final commit, test totals, CI URLs and any later limitations are recorded on the Phase 02 PR. Isolated compilation of the unchanged MQL source with installed MetaEditor64 passed: 0 errors, 0 warnings (4464 ms). No new MT5 runtime or broker-account verification is claimed.

## Acceptance status

- IMPLEMENTED / regression VERIFIED: deterministic offline replay, valid Q transitions and costs, five isolated learners, transactional candidate checkpoints, retry/concurrency protection, restart recovery, baseline/frozen validation comparison and no live execution/promotion path.
- PASS only where supported by test/build/CI results attached to the PR; existing tests are retained.
- NOT VERIFIED: real historical tick dataset execution, broker runtime, OS power-loss fault injection and complete online-policy rollback.
- INSUFFICIENT EVIDENCE: sustainable positive net expectancy, candidate superiority and empirical reward/weight optimality.
- Owner approval is required before any Phase 02 merge. Research artifacts do not authorize trading or promotion. Full portfolio simulation and broader promotion eligibility remain subsequent phases.

Files: `backend/evolution/{replay_market,replay_policies,replay_store,rl_replay,rl_exit_agent}.py`, `backend/engine/exit_selector.py`, `scripts/replay_rl.py`, `tests/test_rl_replay.py`, README, the smoke evidence JSON and this report. No historical experiences, active snapshots or online learning state are deleted or reset.


## Final hardening after technical review of 5d6f357

### Proven findings and scope

- **PROVEN temporal bias:** identical controlled flat prices over three minutes produced 3 Q updates at M1 cadence and 1,800 updates at 100 ms cadence. A discount of .95 per transition had an e-fold horizon of about 19.50 transitions: 19.50 minutes for M1 versus 1.95 seconds at 10 Hz. Repeated Q updates also changed effective adaptation speed and consumed extra exploration draws without additional decision time.
- **NOT PROVEN exposure-coefficient bias:** the existing .001 exposure penalty already integrated elapsed minutes. This coefficient is unchanged. New tests verify total exposure penalty and aggregate costs on equivalent flat/monotonic paths with different observation frequencies.
- **PROVEN rounded-stop risk error:** with entry 2000.004, a rounded BUY stop can make the plan report $3.90 estimated risk while actual rounded-stop risk is about $4.02, above its $4 individual hitrun cap. Normal-authorized-risk overflow was not established for valid standard plans bounded by an already authorized normal position; explicit authorization is nevertheless enforced again on every final plan.

### Implementation

Replay version **3** uses a 60,000 ms policy decision cadence. Normal RL actions and profit-lock revisions are chosen at decision boundaries; an action is applied once at the next observation, not on every tick. Hard SL/TP checks, risk/time exits and hitrun take checks still observe every supplied quote. Rewards, incurred costs and invalid-action flags accumulate until a decision boundary or an early terminal flush. Accumulators, pending-action flags and the decision clock are part of each transactional checkpoint.

The replay explicitly passes a 60,000 ms discount period to the existing Bellman API: `gamma_effective = .95 ** (elapsed_ms / 60000)`. Missing observations do not manufacture additional decisions; long intervals use their actual elapsed discount. Terminal transitions do not bootstrap. The .95 base discount has a half-life of about 13.51 minutes and an e-fold horizon of about 19.50 minutes in either observation mode. The standalone API preserves legacy per-transition semantics unless an elapsed-time period is supplied. Existing online summary learning is unchanged.

Fixed cadence is not a promise that all tick and OHLC executions coincide. The controlled-frequency tests avoid execution-trigger differences to isolate learning time. Real intrabar paths, stop/target ordering, first available quote after a decision, gaps, and missing observations can produce different fills and outcomes. More observed excursions are real information; they are not erased to force equality with a candle path.

The shared pure `plan_stop` builder now prices the rounded SL first. `authorize_plan` uses decimal budget/volume arithmetic and floors to the broker step, includes estimated commission, validates side, positive stop distance, stop level, price tick grid, min/max volume and available budget. If minimum volume cannot fit, the plan is rejected. Replay revalidates every counterfactual and selected hitrun plan against the individual authorization and, for own-stop plans, the tighter hitrun money cap. With `own_stop=false`, the copied normal plan is also revalidated. Risk metadata is recomputed from the final SL/volume. This changes sizing safety logic, not active learner state; no deployment or promotion was performed.

Reward coefficients, initial capital, strategies, seed, source bar hashes, training window (24 Nov 2026 07:00–11:00 UTC), and validation window (25 Nov 2026 07:00–11:00 UTC) remain fixed. Version-2 artifacts and the original negative [smoke evidence](phase02-smoke-evidence.json) are preserved. Unsupported old artifact versions are retained rather than silently resumed under new temporal semantics.

### Benchmark evidence: closed reference trades only

[Hardening evidence JSON](phase02-hardening-evidence.json) includes both metrics reconstructed from the retained version-2 ledger and the fresh version-3 run. P&L, counts and the metrics below remain the same on this M1 validation slice after the correctness fixes.

| Metric | Frozen baseline | Frozen candidate |
|---|---:|---:|
| Net simulated P&L | -$364.85 | -$356.45 |
| Expectancy, net R per trade | -0.773893 | -0.832992 |
| Average P&L per trade | -$33.168182 | -$35.645000 |
| Closed reference trades | 11 | 10 |
| Sum of initial risk on closed trades | $469.52 | $427.68 |
| Mean initial risk per trade | $42.683636 | $42.768000 |
| Maximum individual initial risk | $44.52 | $44.52 |
| Estimated transaction costs | $57.34 | $50.86 |

Initial risk includes stop-distance risk and estimated commission; the sum is not concurrent portfolio exposure or guaranteed maximum loss. Transaction costs are estimated commission plus incurred spread and slippage, counted once. Counterfactual outcomes do not enter these totals. No risk-adjusted superiority follows from the candidate losing less aggregate money with fewer trades: its mean R and cash P&L per trade are worse in this sample. Profitability remains **INSUFFICIENT_EVIDENCE**.

### Verification and acceptance

- All original 230 tests retained; full local suite **324 PASS** and frontend production build PASS. Final head CI results and commit reference are recorded on PR #36.
- New tests cover flat/monotonic equivalent-price paths at 100 ms versus 60 s sampling; fixed update counts/Q values/RNG usage; discount intervals 0/1/30/60/120 s; terminal exposure flush before a minute; invalid periods; tick restart between cadence boundaries with pending reward; selected/counterfactual hitrun authorization with/without own stop; BUY/SELL, volume steps .01/.03, min lots .01/.5, high commission, small/large budgets; and the exact commission-inclusive minimum-lot boundary.
- Source data and active learning state are not mutated. Old snapshots/artifacts are retained. The pure shared sizing helper is covered by existing hitrun and bridge regression tests; no real-money switch or policy activation is introduced.
- MQL source is unchanged by this hardening; previously recorded compilation evidence is not broker runtime verification. Real historical tick execution, actual broker runtime and physical power-loss recovery remain NOT VERIFIED.
- Technical implementation is ready for independent review. PR #36 remains unmerged pending Owner authorization. Phase 03 must wait for technical acceptance and authorized merge.
