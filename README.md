# MAX Trading Agent V3 — Lite

**M01: deterministic offline research foundation; not a deployable trading robot.**

CPU-first Quant + supervised ML, M1 entry context, M5 trend features, tick-oriented execution planned. No CNN, RL, LLM, external AI API, automatic broker orders or live promotion in the active V3 baseline. Normal and fixed minimum-lot Hit & Run are action alternatives, not independent AI agents. No Trade is the default without positive model evidence.

## Start
```sh
python -m venv .venv
# activate the venv for your platform
python -m pip install -e ".[dev]"
python -m pytest -q
```

## Source provenance
Quant strategy and indicator modules copied from [V2 main @ 80ffb5e](https://github.com/maxqstudio/max-trading-agent-v2/tree/80ffb5e5edb437dde23c2a712bfb5783893e1189). Core contracts narrowed, risk planner and orchestrator rewritten. No V2 database, model artifact, credential, real account, or broker dispatch code copied. V2 unchanged. The Phase 03 V2 PR was not used as an accepted baseline.

## Scope
- Seven imported research strategies, causal closed-bar candidate generation, Normal/fixed Hit & Run proposals and explicit abstention.
- Fixed money targets are **gross research assumptions**, costs separately estimated; nominal defaults are examples, not live recommendations.
- A lightweight HistGradientBoosting net-R regressor with chronological training cutoff, grouped opportunity weights and a research-only validation report.
- Initial planner is individual-risk only; no portfolio admission, market replay/fills, persistent model registry, demo/MT5 transport or execution-ready Champion. Model prediction is not sufficient evidence of profit. Do not use for live trading.
- See `docs/ROADMAP.md` for next gates.
