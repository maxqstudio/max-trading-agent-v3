# Supervised controls implementation evidence

## Phase A — bridge isolation

Base: PR #7 commit `81a568c79933bb59e66eb4b30fc733023882b94c`.

V3 uses EA `MaxTradingBridgeLiteV3`, HTTP port 8766, magic 202603,
database `max_agent_lite_v3.db`, independent V3 environment tokens,
snapshot directory and kill-switch file. Legacy V3 database migration uses
a SQLite backup and preserves the source. It does not read the V2 database.

Control commands verify the ticket, configured symbol, magic and entry comment.
Netting ownership additionally checks position deal history. New entries on
non-hedging accounts are refused. The existing real-money validation lock remains.

Validation on 2026-11-30:

- Focused bridge, installer, safety, simulator/API and pretraining regressions:
  **55 passed** using `.venv/Scripts/python.exe -m pytest`.
- MetaEditor compiled a temporary EA copy: **0 errors, 0 warnings**.
  No EA was installed and no broker command was issued by these checks.
- `git diff --check` passed (Git reported a line-ending conversion notice).

Runtime observations from the initial read-only audit: MT5 terminal was running;
port 8765 had a transient listener and port 8766 was free at that observation.
The previous effective V3 configuration still used the V2-like identities.
These observations are not evidence that the updated EA is attached or connected.

Remaining actual-runtime acceptance: attach the isolated V3 EA, verify the account
margin mode and broker specifications, and observe sync on 8766. Compilation and
synthetic regressions do not establish broker runtime acceptance.

## Remaining phases

Historical backfill, manual paper settlement, human counterfactual persistence,
training eligibility, market-watch layout and diagnostics are still in progress.
No profitability or autonomous exit improvement is claimed.
