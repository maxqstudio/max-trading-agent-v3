# V3 Lite migration — step 1: retire LLM from active runtime

Source: exact V2 baseline restored at aa760e9260ada235251c259781223bb8c4cfe74c. This change edits the existing V2 orchestrator, API, dashboard and launcher in place. It is not a new architecture.

- Removed supervisor and reflection calls, provider initialization, brief scheduler, setup/LLM routes and obsolete frontend cards. Retained raw versus deterministic-filtered paper/shadow comparisons, existing risk checks, bridge, storage and model gate.
- Legacy standalone provider/reflector/supervisor modules and their isolated regression tests remain temporarily; the Anthropic SDK is dev-only until those modules are retired. The old constructor argument is accepted only for compatibility, never attached. No runtime provider calls or credential setup.
- Removed tests for retired runtime/API behavior, added tests for unavailable endpoints, unchanged credentials, deterministic filters and no provider attachment. Legacy provider-specific isolated tests remain. Existing historical rows/config fields are not deleted.
- CNN, RL, bandit and legacy Hit & Run behavior are still present; next in-place pruning must handle their shared call graph, dataset schema, model artifacts and compatible UI. Do not label this a complete Lite release.
- No UI redesign, broker orders, deployment or promotion. Imported V2 live mode remains subject to existing hard safety; do not use this intermediate branch with real accounts.
