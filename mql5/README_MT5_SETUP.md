# V3 Lite MT5 Bridge

V3 uses a separate bridge identity so V2 can remain installed beside it:

- EA and preset: `MaxTradingBridgeLiteV3`
- API and WebRequest allowlist: `http://127.0.0.1:8766`
- Magic number: `202603`
- Credentials: `V3_BRIDGE_AUTH_TOKEN` and `V3_CONTROL_API_TOKEN`
- Database: `data/max_agent_lite_v3.db`
- Snapshots and kill switch: `data/snapshots_v3` and `data/kill_switch_v3.json`

Run `start_all.bat` from this V3 repository. Setup creates independent V3 tokens, checks that port 8766 is free before installing the EA, and writes only the V3 EA and preset filenames. It does not replace `MaxTradingBridge.mq5`, its EX5, or its preset. Existing `data/max_agent.db` history is copied into the V3 database on first non-simulator startup; the source remains in place.

In MetaTrader 5, add `http://127.0.0.1:8766` under **Tools → Options → Expert Advisors → Allow WebRequest for listed URL**, then attach **MaxTradingBridgeLiteV3** to one XAUUSD M1 chart. The EA resolves the other configured symbols from the same terminal and sends one shared sync stream.

The application defaults to paper mode. MT5 order entry is fail-closed outside a verified hedging account. The EA checks ticket, V3 magic, V3 order comment, configured symbol, and—on netting/exchange accounts—the full position deal history before any close, partial close, modify, or flatten. Ambiguous ownership is rejected and never flattened.

Use the V3 dashboard at `http://127.0.0.1:8766`. Its API token is independent from the V2 dashboard token. If the bridge reports an identity or token error, rerun V3 setup and confirm the attached EA is **MaxTradingBridgeLiteV3**.
