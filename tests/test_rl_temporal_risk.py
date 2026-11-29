from copy import deepcopy

import pytest

from test_rl_replay import scenario
from backend.core.models import MarketRegime, Side, TradeSignal
from backend.evolution.replay_policies import ReplayPolicies


def flat_path(period_ms, *, duration_ms=180000, slope=0.):
    engine = scenario(exploration=0.)
    policy = ReplayPolicies(engine.config, engine.seed, engine.initial_policy)
    regime = MarketRegime.RANGING
    p = dict(symbol="XAUUSD", side="BUY", strategy="micro_breakout", regime=regime.value,
        opportunity="flat", entry=2000., sl=1990., tp=2010., risk=10., initial_risk_money=1007.,
        initial_volume=1., volume=1., authorized_risk_money=1007., open_ms=0, state_ms=0,
        context=dict(m15=0,h1=0,session="asia",ichi=0),
        entry_spread=.02, entry_cost_recorded=False, realized=0., value_r=0., peak=0., adverse=0.,
        partial=False, at_be=False, action="HOLD", eligible=["HOLD", "EXIT_NOW"],
        state=policy.exit.encode_state(0, 0, regime, False), style="normal", account_role=True)
    events = []
    for ms in range(period_ms, duration_ms+1, period_ms):
        price = 2000.1 + slope * ms
        quote = dict(symbol="XAUUSD", time_ms=ms, start_ms=ms, open=price,
                     high=price, low=price, close=price, spread=.02)
        engine._advance(p, quote, policy, dict(balance=10000, day_start=10000), events, ms == duration_ms)
    return policy, [e["transition"] for e in events if e["kind"] == "TRANSITION"]


@pytest.mark.parametrize("slope", [0., .000001])
def test_equivalent_flat_price_path_has_frequency_independent_learning_and_exposure(slope):
    sparse, a = flat_path(60000, slope=slope)
    dense, b = flat_path(100, slope=slope)
    assert len(a) == len(b) == 3
    assert sparse.exit.q_table == dense.exit.q_table
    assert sparse.snapshot()["rng"] == dense.snapshot()["rng"]
    assert sum(t["reward"] for t in a) == pytest.approx(sum(t["reward"] for t in b), abs=1e-12)
    assert sum(t["execution_cost_r"] for t in a) == pytest.approx(sum(t["execution_cost_r"] for t in b))


def test_terminal_flush_integrates_subminute_exposure_without_extra_decisions():
    _, transitions = flat_path(100, duration_ms=45000)
    assert len(transitions) == 1
    t = transitions[0]
    assert t["terminal"] and t["time_ms"] == 0 and t["next_time_ms"] == 45000
    net_r = ((2000.1 - .02 - 2000.) * 100 - 7) / 1007.
    assert t["reward"] == pytest.approx(net_r - .001 * .75, abs=1e-12)


@pytest.mark.parametrize("elapsed", [0, 1000, 30000, 60000, 120000])
def test_discount_is_per_elapsed_minute_and_not_per_observation(elapsed):
    from test_rl_replay import transition
    from backend.evolution.rl_exit_agent import RLExitAgent
    agent = RLExitAgent(alpha=1.)
    agent.q_table["1:0:0:1"] = {"HOLD": .5}
    agent.update_transition(transition(time_ms=0, next_time_ms=elapsed), discount=.95, discount_period_ms=60000)
    assert agent.q_table["0:0:0:1"]["HOLD"] == pytest.approx(-.2 + .5 * .95 ** (elapsed / 60000), abs=1e-8)


@pytest.mark.parametrize("period", [0, -1, float("nan"), float("inf")])
def test_invalid_discount_period_rejected(period):
    from test_rl_replay import transition
    from backend.evolution.rl_exit_agent import RLExitAgent
    with pytest.raises(ValueError):
        RLExitAgent().update_transition(transition(), discount_period_ms=period)


def open_rounding_case(**kwargs):
    def configure(cfg):
        cfg.paper.hit_run.sl_atr_mult = 1.
        cfg.paper.hit_run.sl_min_spread_mult = 0.
    engine = scenario(configure=configure, spec_updates={"stops_level": 0}, slippage_points=0., **kwargs)
    now = 1736150400000
    signal = TradeSignal(symbol="XAUUSD", strategy_id="micro_breakout", side=Side.BUY, entry_price=2000.004,
        sl_price=1999., tp_price=2002., atr=.1, confidence=.8, regime=MarketRegime.RANGING)
    state = engine.initial_state()
    state["accounts"]["XAUUSD"] = dict(balance=10000, day_start=10000, losses=0, cooldown=0)
    pending = dict(signal=signal.model_dump(mode="json"), decision_ms=now, opportunity="rounding", weight=.25,
                   context=dict(m15=0,h1=0,session="london",ichi=0), selected_style="normal", selected_arm="1|4")
    event = dict(symbol="XAUUSD", start_ms=now, time_ms=now, open=2000.004, spread=0.)
    engine._open(state, pending, event, engine._shields(state), ReplayPolicies(engine.config, engine.seed), [])
    return engine, state


def test_every_hitrun_plan_uses_rounded_stop_and_respects_its_money_cap():
    engine, state = open_rounding_case()
    spec = engine.specs["XAUUSD"]
    for p in state["books"]["XAUUSD"]:
        actual = p["initial_volume"] * (abs(p["entry"] - p["sl"]) * spec.tick_value / spec.tick_size + spec.commission_per_lot)
        assert p["initial_risk_money"] == pytest.approx(actual, abs=1e-9)
        if p["style"] == "hitrun":
            h = engine.config.paper.hit_run
            assert actual <= h.max_loss_mult * h.min_net_profit + 1e-9


@pytest.mark.parametrize("side", [Side.BUY, Side.SELL])
@pytest.mark.parametrize("budget", [.1, 4., 50.])
@pytest.mark.parametrize("minimum", [.01, .5])
@pytest.mark.parametrize("step", [.01, .03])
@pytest.mark.parametrize("commission", [0., 7., 1000.])
def test_final_hitrun_risk_and_broker_grid_boundaries(side, budget, minimum, step, commission):
    import math
    from backend.risk.manager import DEFAULT_SPECS
    from backend.engine.hitrun_stop import HitRunArm, HitRunPlan, authorize_plan
    spec = DEFAULT_SPECS["XAUUSD"].model_copy(update={"volume_min":minimum,"volume_step":step,"stops_level":0})
    sl = 1999.9 if side == Side.BUY else 2000.1
    raw = HitRunPlan(sl, 1., 999., 0., HitRunArm(1., 4))  # Stale pre-adjustment metadata must never be trusted.
    p = authorize_plan(raw, side=side, entry=2000.004, spec=spec,
                       commission_per_lot=commission, authorized_risk_money=budget)
    per_lot = abs(2000.004 - sl) * 100 + commission
    if p is None:
        smallest = math.ceil(minimum / step - 1e-12) * step
        assert smallest > 1. or smallest * per_lot > budget - 1e-9
    else:
        actual = per_lot * p.volume
        assert actual <= budget + 1e-9
        assert minimum <= p.volume <= min(1., spec.volume_max)
        assert p.volume / step == pytest.approx(round(p.volume / step), abs=1e-9)
        assert p.risk_dist == pytest.approx(abs(2000.004 - sl))
        assert p.max_loss == pytest.approx(actual)


def test_benchmark_metrics_count_only_closed_reference_trades(tmp_path):
    from backend.evolution.replay_store import ReplayStore
    engine = scenario()
    store = ReplayStore(tmp_path / "metrics.db")
    result = engine.run(store)
    closed = [e for e in store.events(engine.run_id) if e["kind"] == "CLOSE" and e["account_role"]]
    assert result["trades"] == len(closed) > 0
    assert result["net_money"] == pytest.approx(sum(e["net_money"] for e in closed))
    assert result["expectancy_r"] == pytest.approx(sum(e["net_r"] for e in closed) / len(closed))
    assert result["average_pnl_per_trade"] == pytest.approx(result["net_money"] / len(closed))
    assert result["initial_risk_exposure"]["total"] == pytest.approx(sum(e["initial_risk_money"] for e in closed))
    assert result["transaction_costs"]["total"] == pytest.approx(sum(e["transaction_costs"] for e in closed))


def test_tick_replay_restart_preserves_pending_cadence_reward_and_one_shot_actions(tmp_path):
    from backend.core.models import TickSnapshot
    from backend.evolution.replay_store import ReplayStore
    start = (1736150400 + 80 * 60) * 1000
    ticks = {"XAUUSD": [TickSnapshot(symbol="XAUUSD", bid=2004., ask=2004.02,
        spread_points=2, timestamp_ms=start+i*1000) for i in range(181)]}
    first, second = scenario(ticks=ticks, exploration=0), scenario(ticks=ticks, exploration=0)
    a, b = ReplayStore(tmp_path / "tick-a.db"), ReplayStore(tmp_path / "tick-b.db")
    full = first.run(a)
    second.run(b, max_events=90)
    _, _, checkpoint = b.load(second.run_id)
    p = next(p for p in checkpoint["books"]["XAUUSD"] if p["style"] == "normal")
    assert 0 < p["state_ms"] - p["rl_time_ms"] < 60000
    assert p["q_reward"] != 0
    resumed = scenario(ticks=ticks, exploration=0).run(b)
    assert full == resumed
    assert a.events(first.run_id) == b.events(second.run_id)
    assert full["counts"]["TRANSITION"] <= 3


@pytest.mark.parametrize("mode", ["TRAIN", "VALIDATION"])
@pytest.mark.parametrize("own_stop", [True, False])
def test_all_selected_and_counterfactual_hitrun_plans_obey_individual_authorization(mode, own_stop):
    def configure(cfg):
        cfg.paper.hit_run.min_net_profit = 1000.
        cfg.paper.hit_run.max_loss_mult = 1000.
        cfg.paper.hit_run.own_stop = own_stop
    prototype = scenario(configure=configure)
    learners = ReplayPolicies(prototype.config, prototype.seed)
    for _ in range(30):
        learners.styles.record("normal", "XAUUSD", "RANGING", -1.)
        learners.styles.record("hitrun", "XAUUSD", "RANGING", 1.)
    engine = scenario(configure=configure, mode=mode, baseline=learners.snapshot())
    state = engine.initial_state()
    for i in range(len(engine.market.events)):
        state, events = engine.step(state, i)
        if any(e["kind"] == "OPEN" for e in events):
            break
    plans = state["books"]["XAUUSD"]
    assert len(plans) > 1
    normal = next(p for p in plans if p["style"] == "normal")
    assert all(p["initial_risk_money"] <= p["authorized_risk_money"] + 1e-9 for p in plans)
    assert all(p["authorized_risk_money"] <= normal["authorized_risk_money"] for p in plans)
    if mode == "VALIDATION":
        assert next(p for p in plans if p["account_role"])["style"] == "hitrun"


@pytest.mark.parametrize("delta,allowed", [(0., True), (-1e-12, False), (1e-12, True)])
def test_exact_minimum_lot_budget_boundary_includes_commission(delta, allowed):
    from backend.risk.manager import DEFAULT_SPECS
    from backend.engine.hitrun_stop import HitRunArm, HitRunPlan, authorize_plan
    spec = DEFAULT_SPECS["XAUUSD"]
    p = authorize_plan(HitRunPlan(1999., 1., 1., 0., HitRunArm(1., 4)), side=Side.BUY,
        entry=2000., spec=spec, commission_per_lot=7., authorized_risk_money=1.07+delta)
    assert (p is not None) == allowed
    if p:
        assert p.volume == .01
