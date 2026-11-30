# V3 Lite migration — step 1: retire LLM from active runtime

Source: exact V2 baseline restored at aa760e9260ada235251c259781223bb8c4cfe74c. This change edits the existing V2 orchestrator, API, dashboard and launcher in place. It is not a new architecture.

- Removed supervisor and reflection calls, provider initialization, brief scheduler, setup/LLM routes and obsolete frontend cards. Retained raw versus deterministic-filtered paper/shadow comparisons, existing risk checks, bridge, storage and model gate.
- Legacy standalone provider/reflector/supervisor modules and their isolated regression tests remain temporarily; the Anthropic SDK is dev-only until those modules are retired. The old constructor argument is accepted only for compatibility, never attached. No runtime provider calls or credential setup.
- Removed tests for retired runtime/API behavior, added tests for unavailable endpoints, unchanged credentials, deterministic filters and no provider attachment. Legacy provider-specific isolated tests remain. Existing historical rows/config fields are not deleted.
- CNN, RL, bandit and legacy Hit & Run behavior are still present; next in-place pruning must handle their shared call graph, dataset schema, model artifacts and compatible UI. Do not label this a complete Lite release.
- No UI redesign, broker orders, deployment or promotion. Imported V2 live mode remains subject to existing hard safety; do not use this intermediate branch with real accounts.


## Step 2 — retire active Bandit and RL exits

- Existing strategy scans now rank by confidence with a stable strategy/side tie-break, including shadow and causal replay. No active stochastic strategy weighting or Bandit/RL updates, restoration or writes.
- Normal positions retain the existing deterministic ProfitLock and staged targets. Legacy Hit & Run exits remain pending replacement by fixed brackets. Removed RL discretionary partial closes, immediate exits and secondary stop moves. Protection no longer depends on the legacy RL enable flag.
- Risk sizing ignores the legacy bandit weight argument; historical journal fields remain readable. Replay uses configured Normal BE/trailing settings, not RL thresholds. WFO no longer searches retired RL thresholds.
- Removed active RL/Bandit diagnostics from the existing Brain and Cockpit UI. Historical exit trace remains readable in Forensics. Standalone historical RL research modules, scripts and isolated tests are retained for now; not part of the live orchestration or active WFO. CNN, adaptive style/filter/tuner and joint ML migration remain unfinished. No demo/live activation or deployment.

## Step 3 — retire active CNN

- Removed CNN inference, WFO training, runtime initialization and model persistence. Existing ML gate and UI remain. Legacy vector slots 20–23 are constant zero in the active replay/live path to retain database width; no CNN probabilities are inferred. A distinct feature schema excludes old V2 experiences and versioned ml_lite snapshots prevent reuse of incompatible V2 weights. Old files and rows are preserved, not migrated automatically.
- Isolated CNN module/tests and historical RL research remain temporarily. ML-only training, audit and promotion/rollback use existing V2 infrastructure. The shared style-aware ML/Fixed Hit & Run migration is still pending. Do not enable demo/live trading yet.

## Step 4 — fixed Hit & Run bracket

- Minimum broker lot. Research defaults are gross 2 account-currency units SL and 1 unit TP, configurable for future entries; actual net return is lower after costs, and gap losses may exceed estimates. Decimal tick-grid rounding and broker stop/freeze constraints, cost-to-risk and risk-budget checks reject infeasible brackets. No automatic fallback into Normal after an invalid fixed plan.
- No Hit & Run adaptive tuner, ghost trades, time stops, breakeven, trailing or partial exits in active runtime. Existing emergency controls retained. Fixed paper positions use a new book namespace and journal version; old dynamic H&R positions/equity remain archived in original KV, not auto-converted. Normal books restore normally. Existing MT5 positions marked hitrun retain broker brackets without dynamic changes; migration requires flat accounts and operator review.
- Existing ML still predicts Normal-oriented win probability. Fixed H&R experiences are explicitly tagged incompatible pending style-aware training, to avoid mixing labels. Old style selector is comparison only; MT5 selection currently defaults Normal, not a validated joint orchestrator. This commit is not production ready. No broker activation. Joint historical replay and shared net-return model are subsequent steps.

## Step 5 — paired opportunity research dataset

Training Ground now also collects a versioned paired dataset through the existing CausalBacktester scanner and learning_datasets store. Each accepted setup is priced from the same next M1 opening quote using lagged spread and adverse slippage, with Normal risk-based lot and Fixed Hit & Run broker-minimum lot. Both outcomes have one opportunity ID, explicit style, bracket/risk/friction features and net currency/R targets. No model-derived features. Same-side bid/ask simulation, stop-first intrabar ambiguity, adverse opening gaps, deterministic Normal protection, and fixed H&R brackets. Missing observation, unfinished trade or infeasible plan excludes the pair; count these separately. Close times must be strictly before the global train cutoff. Dry run does not write; normal research persists the immutable dataset. Reference equity is fixed and opportunities may overlap: this is an opportunity study, NOT a portfolio backtest. No swaps, tick data, news or margin simulation in this dataset. Censoring and feasibility may introduce selection bias. Current V2-derived binary classifier and WFO remain isolated until a shared return model and independent holdout/portfolio gate are implemented. No deployment or broker activation.
