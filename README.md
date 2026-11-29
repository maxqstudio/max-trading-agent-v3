# Max Trading Agent v2

**Battle-Ready Autonomous Self-Improving MT5 Scalping Agent** (`XAUUSD`, `EURUSD`, `GBPUSD`, `USDJPY` — M1/M5) featuring a **4-Pillar Full Hybrid AI Brain** (**Lightweight NumPy 1D-CNN DL** + **Calibrated HistGradientBoosting ML** + **Dual RL [Contextual Thompson Bandit + Q-Learning Dynamic Exit]** + **LLM Post-Mortem Reflection**), guarded by a **4-Stage Anti-Overfit Champion/Challenger Gate**, a **Zero-DLL Idempotent MQL5 Execution Bridge**, an **Institutional Quant Cockpit Web Dashboard**, and a **Telegram Control Bot**.

## Quick Start: `start_all.bat` (Windows)

Double-click **`start_all.bat`**. The first time it installs everything (venv, dependencies, dashboard, MT5 EA, tests), creates the security tokens, offers to set up your Claude/Gemini/OpenAI key, asks Simulator or MT5 bridge, then starts the bot and opens the dashboard (the login token is copied to your clipboard). Every run after that goes **straight to the dashboard**. Run `start_all.bat --setup` to change mode or redo setup. It always starts in paper trading / simulator; real money stays locked unless you set `ALLOW_LIVE_TRADING=true` in `.env` yourself.

## One-Click Setup & Launch (Windows)

After cloning on any Windows PC (or VPS):

```powershell
git clone https://github.com/maxqstudio/max-trading-agent-v2.git
cd max-trading-agent-v2
```

1. **Double-click `setup_and_test.bat`** (runs `scripts/setup_all.py`):
   - Automatically creates `.env` with a strong random `BRIDGE_AUTH_TOKEN`
   - Creates `.venv` and installs all Python dependencies (`fastapi`, `numpy`, `scikit-learn`, `aiosqlite`, `pytest`, etc.)
   - Installs & builds the React **Institutional Quant Cockpit** (`frontend/dist`)
   - Auto-detects MetaTrader 5, deploys `MaxTradingBridge.mq5` with your matching `BRIDGE_AUTH_TOKEN` pre-filled, and compiles `MaxTradingBridge.ex5` via `metaeditor64.exe`
   - `start_all.bat` (MT5 mode) and `start_mt5_live.bat` re-check this on every start: when the repo EA or your token changed, the old copy is saved as `.bak`, the new one is copied and recompiled. MetaEditor is found through the terminal's `origin.txt`, so broker builds work too. Manual run: `python scripts/mt5_ea.py`.
   - Runs the full automated `pytest` verification suite (16 tests)

2. **Test immediately in Built-in Simulator Mode (No MT5 needed)**:
   - Double-click **`start_simulator.bat`** → opens **`http://127.0.0.1:8765`**

3. **Run Live with MetaTrader 5 (Demo Account First!)**:
   - In MT5: **Tools → Options → Expert Advisors** → check *Allow Algorithmic Trading* + *Allow WebRequest for listed URL* → add `http://127.0.0.1:8765`
   - Double-click **`start_mt5_live.bat`** → opens **`http://127.0.0.1:8765`**
   - In MT5 Navigator, drag **`MaxTradingBridge`** onto 1 chart (`XAUUSD` M1). Token is already pre-configured. Broker symbol names are detected automatically (e.g. `XAUUSD.m`, `XAUUSDm`, `pro.XAUUSD`): the EA learns the prefix/suffix from the chart, skips watchlist symbols the broker doesn't offer, and also trades the chart's own symbol. Symbols the EA sends that aren't in `config/default.yaml` are picked up by the backend automatically. If a sync fails, the Experts tab and the chart say why (URL not allowed, wrong token, backend not running).

## Dashboard Setup page

Sidebar **Setup (AI, Supervisor)**: paste an API key, click **Cek model** to pull the model list from the provider (works for Ollama / llama.cpp too), pick the main, fast and fallback models, and order the providers (first answers, the rest are fallbacks). A failing model first falls back to the same provider's fallback models, then to the next provider. Keys are written only to your local `.env` and are shown masked. Supervisor settings are saved to `config/local.yaml` (git-ignored). `ALLOW_LIVE_TRADING`, the tokens and the trading mode at start-up cannot be changed from the browser.

## AI Providers (Claude first)

Double-click **`llm_setup.bat`** (or `python scripts/llm_setup.py`): pick providers in order, paste keys, accept or change the models, and it tests each connection. Everything is written to your local `.env` only.

| Provider | Key in `.env` | Notes |
|---|---|---|
| Claude (default, 1st) | `ANTHROPIC_API_KEY` | Official SDK, structured outputs, tool use, prompt caching, refusal fallback. `ANTHROPIC_MODEL=claude-opus-5-5` (reflection), `ANTHROPIC_FAST_MODEL=claude-haiku-5-5` (scalping supervisor) |
| Gemini (2nd) | `GEMINI_API_KEY` | Set `GEMINI_MODEL` to the exact id you use |
| OpenAI (3rd) | `OPENAI_API_KEY` | |
| OpenRouter, Groq, DeepSeek, Mistral, xAI, Together | `<NAME>_API_KEY` | OpenAI-compatible presets |
| Ollama, llama.cpp | none | Local and free; `OLLAMA_BASE_URL` / `LLAMACPP_BASE_URL` |
| Custom | `CUSTOM_BASE_URL`, `CUSTOM_MODEL`, `CUSTOM_API_KEY` | Any OpenAI-compatible server |

`LLM_PROVIDER_CHAIN=anthropic,gemini,openai` sets the order; the next provider is tried when one fails or times out, and the deterministic quant reflector is the last resort. `GET /api/llm/status` shows the chain, masked keys, latency and spend; `POST /api/llm/test` pings each provider.

LLM suggestions can never raise risk: patches are whitelisted, clamped, capped at a 20% step, risk-increasing directions are discarded, and every change still has to pass walk-forward + Monte Carlo + shadow trading before a human approves it.

## Claude Trade Supervisor (veto layer)

Every trade the quant engine wants to take (strategy → bandit → ML filter → risk-sized) is sent to the supervisor before it reaches MT5. It answers **APPROVE**, **REDUCE** (0.25–0.9× size) or **REJECT** with a one-line reason that shows up in the dashboard decision log. It can never enlarge a trade, move SL/TP or open anything by itself.

Tuned for M1 scalping (`supervisor:` in `config/default.yaml`):
- one call with a compact (~400 token) context, `ANTHROPIC_FAST_MODEL` (default `claude-haiku-5-5`) at `effort: low`, 6 s timeout; it runs off the bridge loop so the EA never waits
- `on_unavailable: block` (default) skips the trade if the model is slow, down, invalid or over budget; `allow` trades without a veto instead
- after the answer, kill switch / pause / open position / price drift (`max_price_drift_atr`) are re-checked
- `max_calls_per_hour` and `daily_budget_usd` cap spend; `GET /api/llm/status` shows approve/reduce/reject counts and spend
- `review_in_shadow: true` lets you judge the supervisor on paper trades before going live

## Safety Rails (read before trading real money)

- **Paper trading by default.** `trading_mode: SHADOW_ONLY` logs and shadow-tracks every validated setup but sends nothing to MT5.
- **Real money is opt-in in `.env` only.** New entries on a real account are refused unless `ALLOW_LIVE_TRADING=true` **and** the mode is `MT5_LIVE` (switching to it also needs the confirmation code `LIVE`). The dashboard, Telegram and the LLM cannot flip this flag.
- **Persistent kill switch.** `FLATTEN_KILL` is written to `data/kill_switch.json` and survives restarts. Pause/resume cannot clear it; release it explicitly (dashboard → type `RELEASE`, or Telegram `/unkill confirm`). The engine stays paused after release.
- **Authenticated control API.** Everything under `/api` except `/api/health` needs `X-Control-Token` (`CONTROL_API_TOKEN` in `.env`, generated by setup). CORS only allows the local dashboard, so other websites cannot drive the bot.
- **No secrets in git.** `.env`, compiled `.ex5` files and key files are git-ignored; empty or placeholder tokens are rejected; CI runs gitleaks on every push/PR. Optional local hook: `pip install pre-commit && pre-commit install`.

See [mql5/README_MT5_SETUP.md](mql5/README_MT5_SETUP.md) for detailed MT5 configuration and [config/default.yaml](config/default.yaml) for risk, shields, and evolution settings.

## Training Ground and Evolution

MT5 backfill and CSV imports feed the same M1 `bars` table. Training Ground replays the bars into `experiences` as `BACKTEST` (0.30×). The four Paper books write `PAPER` (0.85×), the Challenger arenas write `SHADOW` (0.85×), and EA 2.22 supplies confirmed broker closes for `LIVE` (1.00×). Paper, Shadow, and MT5 capture model features at entry. Legacy journal records without entry features remain available in the journal.

Evolution uses closed bars for the 1D-CNN and labeled experiences for the ML meta-labeler. It multiplies each source weight by exponential recency decay. Both trade timestamps must fall within the training cutoff. Model selection uses a separate window from the final OOS and Monte Carlo gate.

Run Training Ground or Evolution from the dashboard to stage eligible candidates. Passing OOS and Monte Carlo opens Shadow Arena. A candidate that passes Shadow Arena becomes `PENDING_APPROVAL` for the operator. Promotion and rollback switch the versioned configuration and DL/ML bundle together. The offline CLI produces the audit report. Simulator runs use separate database and snapshot paths.

## Offline historical RL research

Phase 02 provides deterministic historical replay into isolated candidate bandit, exit-Q, exit-style, hitrun and filter policies. Use `scripts/replay_rl.py` with a read-only source database, explicit UTC period and separate artifact database. It supports checkpoint/resume and frozen later-period baseline/candidate comparisons. Artifacts cannot activate a Champion or authorize broker orders. See [Phase 02 usage, evidence and limitations](docs/phase02-historical-rl-replay.md).
