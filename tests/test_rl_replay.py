import pytest

from backend.core.models import MarketRegime, RLExitAction
from backend.evolution.rl_exit_agent import ExitTransition, RLExitAgent
from backend.engine.exit_selector import ExitStyleSelector


def scenario(seed=42, mode="TRAIN", baseline=None, ticks=None, tail_jump=0, news=(), volume_min=None,
             exploration=.1, configure=None, spec_updates=None, slippage_points=2.):
    from backend.core.config import TradingConfig
    from backend.core.models import Bar, Side, TradeSignal
    from backend.risk.manager import DEFAULT_SPECS
    from backend.evolution.rl_replay import HistoricalRLReplay

    cfg = TradingConfig()
    cfg.exits.be_at_r = .5
    if configure:
        configure(cfg)
    bars = [Bar(symbol="XAUUSD", timestamp=1736150400 + i * 60, open=2000 + i * .05,
                high=2000.2 + i * .05, low=1999.8 + i * .05, close=2000.05 + i * .05,
                spread_points=2) for i in range(110)]
    for bar in bars[95:]:
        bar.high += tail_jump
    spec = DEFAULT_SPECS["XAUUSD"].model_copy(deep=True)
    if volume_min is not None:
        spec.volume_min = volume_min
    if spec_updates:
        spec = spec.model_copy(update=spec_updates)
    engine = HistoricalRLReplay(cfg, {"XAUUSD": bars}, {"XAUUSD": spec},
                                seed=seed, mode=mode, baseline=baseline, ticks=ticks, news_events=news,
                                exploration=exploration, slippage_points=slippage_points)
    def controlled_signal(symbol, known_bars, snapshot, regime, context=None):
        price = known_bars[-1].close
        return [TradeSignal(symbol=symbol, strategy_id="micro_breakout", side=Side.BUY,
            entry_price=price, sl_price=price-1, tp_price=price+2, atr=1, confidence=.8, regime=regime)]
    engine.suite.scan_all = controlled_signal
    return engine


def transition(**updates):
    values = dict(state="0:0:0:1", action=RLExitAction.HOLD, reward=-.2, next_state="1:0:0:1",
                  terminal=False, eligible=(RLExitAction.HOLD,), next_eligible=(RLExitAction.HOLD,),
                  regime=MarketRegime.RANGING, time_ms=1000, next_time_ms=2000, execution_cost_r=.1)
    return ExitTransition(**{**values, **updates})


def test_bellman_step_uses_only_eligible_next_actions_and_terminal_does_not_bootstrap():
    agent = RLExitAgent(alpha=1.)
    agent.q_table["1:0:0:1"] = {"HOLD": .5, "MOVE_BE": 100}
    agent.update_transition(transition(), discount=.9)
    assert agent.q_table["0:0:0:1"]["HOLD"] == pytest.approx(.25)
    agent.update_transition(transition(terminal=True, next_state=None, next_eligible=()))
    assert agent.q_table["0:0:0:1"]["HOLD"] == -.2


@pytest.mark.parametrize("changes", [dict(action=RLExitAction.MOVE_BE), dict(reward=float("nan")),
                                      dict(next_time_ms=0), dict(next_eligible=()),
                                      dict(terminal=True), dict(execution_cost_r=-1), dict(state="99:0:0:0")])
def test_invalid_rl_transition_rejected(changes):
    with pytest.raises(ValueError):
        transition(**changes)


def test_action_mask_cannot_be_outscored_by_large_negative_q_values():
    agent = RLExitAgent()
    key = agent.encode_state(-1, 0, MarketRegime.RANGING, True)
    agent.q_table[key] = {a.value: -100 for a in RLExitAction}
    agent.q_table[key]["MOVE_BE"] = 100
    assert agent.select_action(-1, 0, MarketRegime.RANGING, True) in (RLExitAction.HOLD, RLExitAction.EXIT_NOW)


def test_exit_selector_snapshot_exactly_restores_statistics():
    selector = ExitStyleSelector()
    selector.record("normal", "XAUUSD", "RANGING", .123456789)
    restored = ExitStyleSelector()
    restored.load_dict(selector.to_dict())
    assert restored.to_dict() == selector.to_dict()


def test_replay_deterministic_resume_retry_and_all_five_learners(tmp_path):
    from backend.evolution.replay_store import ReplayStore

    engine = scenario()
    store = ReplayStore(tmp_path / "one.db")
    partial = engine.run(store, max_events=82)
    assert not partial["completed"]
    assert any(store.load(engine.run_id)[2]["books"].values())
    report = scenario().run(store)
    _, cursor, saved = store.load(engine.run_id)
    uninterrupted = ReplayStore(tmp_path / "two.db")
    other = scenario().run(uninterrupted)
    assert report == other
    assert store.events(engine.run_id) == uninterrupted.events(engine.run_id)
    assert store.load(engine.run_id) == uninterrupted.load(engine.run_id)
    before = store.events(engine.run_id)
    assert scenario().run(store) == report
    assert store.events(engine.run_id) == before
    assert report["trades"] > 0
    assert all(saved["policy"][key] != engine.initial_policy[key] for key in ("bandit", "exit", "styles", "filters", "tuner"))
    transitions = [e["transition"] for e in before if e["kind"] == "TRANSITION"]
    assert transitions and any(t["terminal"] for t in transitions)
    assert all(t["action"] in t["eligible"] and t["next_time_ms"] >= t["time_ms"] for t in transitions)
    assert all(t["execution_cost_r"] >= 0 for t in transitions)
    assert sum(t["execution_cost_r"] for t in transitions) > 0


def test_single_event_batches_preserve_rng_assignment_and_event_ledger(tmp_path):
    from backend.evolution.replay_store import ReplayStore

    engine = scenario(exploration=1.)
    full_store, batched_store = ReplayStore(tmp_path / "full.db"), ReplayStore(tmp_path / "batched.db")
    full = engine.run(full_store)
    batched = scenario(exploration=1.)
    for _ in batched.market.events:
        result = batched.run(batched_store, max_events=1)
    assert full["counts"]["OPEN"] > 2
    assert full == result
    assert full_store.events(engine.run_id) == batched_store.events(batched.run_id)


def test_checkpoint_conflict_and_failure_do_not_double_learn(tmp_path):
    import sqlite3
    from backend.evolution.replay_store import ReplayStore, ReplayConflict

    engine = scenario()
    store = ReplayStore(tmp_path / "artifact.db")
    _, _, state = store.start(engine.run_id, engine.manifest, engine.initial_state())
    next_state, events = engine.step(state, 0)
    with store.connect() as conn:
        conn.execute("CREATE TRIGGER fail_checkpoint BEFORE INSERT ON replay_events BEGIN SELECT RAISE(ABORT, 'injected failure'); END")
    with pytest.raises(sqlite3.IntegrityError):
        store.checkpoint(engine.run_id, 0, next_state, events)
    assert store.load(engine.run_id)[1:] == (0, state)
    with store.connect() as conn:
        conn.execute("DROP TRIGGER fail_checkpoint")
    store.checkpoint(engine.run_id, 0, next_state, events)
    with pytest.raises(ReplayConflict):
        store.checkpoint(engine.run_id, 0, next_state, events)
    assert store.load(engine.run_id)[1] == 1


def test_frozen_validation_and_caller_champion_are_never_updated(tmp_path):
    from backend.evolution.replay_store import ReplayStore
    from backend.evolution.experience_integrity import fingerprint

    champion = scenario().initial_policy
    before = fingerprint(champion)
    engine = scenario(mode="VALIDATION", baseline=champion)
    store = ReplayStore(tmp_path / "validation.db")
    engine.run(store)
    assert fingerprint(champion) == before
    assert store.load(engine.run_id)[2]["policy"] == champion


@pytest.mark.parametrize("table", ["snapshots", "bars"])
def test_replay_artifacts_refuse_main_agent_database(tmp_path, table):
    import sqlite3
    from backend.evolution.replay_store import ReplayStore

    path = tmp_path / "active.db"
    with sqlite3.connect(path) as conn:
        conn.execute(f"CREATE TABLE {table} (version TEXT)")
    with pytest.raises(ValueError, match="separate"):
        ReplayStore(path)


def test_checkpoint_survives_process_exit_and_resumes_identically(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    from backend.evolution.replay_store import ReplayStore

    path = tmp_path / "process.db"
    program = (f"import runpy, os; m=runpy.run_path({str(Path(__file__).resolve())!r}); "
               f"from backend.evolution.replay_store import ReplayStore; "
               f"m['scenario']().run(ReplayStore({str(path)!r}), max_events=82); os._exit(73)")
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=60)
    assert result.returncode == 73, result.stderr
    engine = scenario()
    resumed = engine.run(ReplayStore(path))
    assert resumed == scenario().run(ReplayStore(tmp_path / "fresh.db"))


def test_supplied_ticks_take_priority_and_only_completed_bars_are_visible():
    from backend.core.models import TickSnapshot

    end = (1736150400 + 85 * 60) * 1000
    quotes = {"XAUUSD": [TickSnapshot(symbol="XAUUSD", bid=2004, ask=2004.03, spread_points=3, timestamp_ms=end-1),
                         TickSnapshot(symbol="XAUUSD", bid=2004.1, ask=2004.13, spread_points=3, timestamp_ms=end)]}
    engine = scenario(ticks=quotes)
    assert engine.market.manifest["modes"]["XAUUSD"] == "BID_ASK_TICKS"
    assert len(engine.market.events) == 2
    assert engine.market.closed_bars(engine.market.events[0])[1] == 84
    assert engine.market.closed_bars(engine.market.events[1])[1] == 85


def test_future_prices_cannot_change_earlier_replay_transitions(tmp_path):
    from backend.evolution.replay_store import ReplayStore

    a, b = scenario(), scenario(tail_jump=500)
    assert a.run_id != b.run_id
    first, second = ReplayStore(tmp_path / "a.db"), ReplayStore(tmp_path / "b.db")
    a.run(first, max_events=90)
    b.run(second, max_events=90)
    assert first.events(a.run_id) == second.events(b.run_id)


def test_replay_never_dispatches_or_promotes_and_rejects_minimum_lot_excess(tmp_path, monkeypatch):
    from backend.bridge.state_machine import IdempotentOrderStateMachine
    from backend.evolution.champion_gate import ChampionChallengerGate
    from backend.evolution.replay_store import ReplayStore

    def forbidden(*args, **kwargs):
        pytest.fail("Offline replay reached an execution/promotion path")
    monkeypatch.setattr(IdempotentOrderStateMachine, "enqueue", forbidden)
    monkeypatch.setattr(ChampionChallengerGate, "promote_active_challenger", forbidden)
    engine = scenario(volume_min=.5)
    store = ReplayStore(tmp_path / "guard.db")
    report = engine.run(store)
    assert report["trades"] == 0
    assert any(e.get("reason") == "ACTUAL_RISK_BUDGET" for e in store.events(engine.run_id))
    assert scenario().run(ReplayStore(tmp_path / "normal.db"))["trades"] > 0


def test_missing_next_quote_cannot_fill_an_expired_historical_order():
    engine = scenario()
    events = []
    engine._open(engine.initial_state(), {"decision_ms": 0},
                 {"symbol": "XAUUSD", "start_ms": engine.config.instruments.order_ttl_ms + 1}, None, None, events)
    assert events == [{"kind": "BLOCK", "symbol": "XAUUSD", "reason": "ORDER_EXPIRED"}]


def test_historical_news_snapshot_blocks_entries(tmp_path):
    from datetime import datetime, timezone
    from backend.evolution.replay_store import ReplayStore

    news = [dict(title="fixture event", currencies=["USD"], timestamp_utc=datetime.fromtimestamp(
        1736150400 + i * 60, timezone.utc).isoformat()) for i in range(0, 120, 15)]
    engine = scenario(news=news)
    store = ReplayStore(tmp_path / "news.db")
    engine.run(store)
    assert not any(e["kind"] == "OPEN" for e in store.events(engine.run_id))
    assert any(e.get("reason") == "NEWS_BLACKOUT" for e in store.events(engine.run_id))


def test_rewards_are_net_risk_adjusted_and_costs_are_not_counted_each_hold_step(tmp_path):
    from collections import defaultdict
    from backend.evolution.replay_store import ReplayStore

    engine = scenario()
    store = ReplayStore(tmp_path / "rewards.db")
    engine.run(store)
    grouped = defaultdict(list)
    for event in store.events(engine.run_id):
        grouped[event.get("opportunity")].append(event)
    checked = 0
    for events in grouped.values():
        opened = next((e for e in events if e["kind"] == "OPEN"), None)
        closed = next((e for e in events if e["kind"] == "CLOSE" and e["style"] == "normal"), None)
        transitions = [e["transition"] for e in events if e["kind"] == "TRANSITION"]
        if not opened or not closed:
            continue
        assert sum(t["reward"] for t in transitions) <= closed["net_r"] + 1e-8
        spec = engine.specs["XAUUSD"]
        friction = ((2 * engine.slippage * spec.point + 2 * spec.point) * spec.tick_value / spec.tick_size
                    + spec.commission_per_lot) * opened["volume"] / opened["initial_risk_money"]
        assert sum(t["execution_cost_r"] for t in transitions) == pytest.approx(friction)
        checked += 1
    assert checked > 0


def test_ohlc_dual_touch_is_stop_first_and_gap_fill_is_adverse():
    from copy import deepcopy
    from backend.evolution.replay_policies import ReplayPolicies

    engine = scenario()
    state = engine.initial_state()
    for i in range(len(engine.market.events)):
        state, events = engine.step(state, i)
        if any(e["kind"] == "OPEN" for e in events):
            position = next(p for p in state["books"]["XAUUSD"] if p["style"] == "normal")
            break
    else:
        pytest.fail("Fixture must produce an open position")
    policy = ReplayPolicies(engine.config, engine.seed, state["policy"])
    event = {**engine.market.events[i+1], "open": position["entry"],
             "low": position["sl"] - 1, "high": position["tp"] + 1}
    for gap in (False, True):
        p, observed = deepcopy(position), []
        p.update(action="HOLD", eligible=["HOLD"], pending_sl=p["sl"])
        sample = {**event, "open": position["sl"] - 2} if gap else event
        assert engine._advance(p, sample, policy, state["accounts"]["XAUUSD"], observed, False)
        close = next(e for e in observed if e["kind"] == "CLOSE")
        assert close["reason"] == ("STOP_GAP" if gap else "STOP")
        assert close["net_r"] < -1 if gap else close["net_r"] < 0


def test_offline_cli_reads_source_without_mutation_and_requires_later_validation(tmp_path):
    import sqlite3
    import yaml
    from datetime import datetime, timezone
    from scripts.replay_rl import build_parser, run

    setup = scenario()
    source = tmp_path / "source.db"
    with sqlite3.connect(source) as conn:
        conn.execute("CREATE TABLE bars (symbol TEXT, timeframe TEXT, timestamp INTEGER, open REAL, high REAL, low REAL, close REAL, volume REAL, spread_points REAL)")
        for shift in (0, 86400):
            conn.executemany("INSERT INTO bars VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [(b.symbol, b.timeframe, b.timestamp+shift, b.open, b.high, b.low, b.close, b.volume, b.spread_points)
                 for b in setup.market.bars["XAUUSD"]])
        before = list(conn.iterdump())
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(setup.config.model_dump(mode="json")))
    fmt = lambda n: datetime.fromtimestamp(n, timezone.utc).isoformat()
    common = ["--source-db", str(source), "--artifacts", str(tmp_path / "policies.db"), "--config", str(config)]
    start = setup.market.bars["XAUUSD"][0].timestamp
    train_args = build_parser().parse_args(common + ["--from-utc", fmt(start), "--to-utc", fmt(start+110*60)])
    trained = run(train_args)
    assert trained["completed"] and not trained.get("promotion_authorized", False)
    validation = build_parser().parse_args(common + ["--mode", "VALIDATION", "--candidate-run", trained["run_id"],
        "--from-utc", fmt(start+86400), "--to-utc", fmt(start+86400+110*60)])
    result = run(validation)
    assert set(result["comparison"]) == {"baseline", "candidate"}
    assert not result["promotion_authorized"]
    assert all(r["completed"] for r in result["comparison"].values())
    validation.from_utc = fmt(start)
    with pytest.raises(ValueError, match="after the training"):
        run(validation)
    with sqlite3.connect(source) as conn:
        assert list(conn.iterdump()) == before
