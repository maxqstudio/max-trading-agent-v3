from dataclasses import replace
from types import SimpleNamespace
import json
import sqlite3
import pytest
from backend.core.config import TradingConfig
from backend.core.models import Bar, SymbolSpec, Side, TradeSignal, MarketRegime, TickSnapshot
from backend.lite.contracts import Style
from backend.lite.market import Market
from backend.lite.replay import PortfolioReplay, Assumptions
from backend.lite.ledger import Ledger
from backend.lite.import_v2 import read_bars
from backend.lite.cli import run

START=1736150400

def setup(symbols=("XAUUSD",),*,ticks=None,assumptions=None,bar_change=None,side=Side.BUY):
    bs={s:[Bar(symbol=s,timestamp=START+i*60,open=2000.,high=2002.,low=1999.9,
              close=2000.,volume=10.,spread_points=2.) for i in range(85)] for s in symbols}
    if bar_change: bar_change(bs)
    specs={s:SymbolSpec(symbol=s,broker_symbol=s,point=.01,tick_size=.01,tick_value=1.,
                       volume_min=.01,volume_step=.01,stops_level=0) for s in symbols}
    settings=dict(dataset_namespace="TEST_FEED",account_currency="USD",margin_per_lot={s:1000. for s in symbols})
    settings.update(assumptions or {})
    engine=PortfolioReplay(Market(bs,specs,ticks),TradingConfig(),settings)
    def signals(symbol,bars,snap,regime,context):
        price=bars[-1].close; sign=1 if side==Side.BUY else -1
        return [TradeSignal(symbol=symbol,strategy_id="micro_breakout",side=side,
          entry_price=price,sl_price=price-sign*2,tp_price=price+sign*4,
          atr=2.1,confidence=.8,regime=MarketRegime.RANGING)]
    engine.orchestrator.suite.scan_all=signals
    return engine

def test_m1_paired_books_and_account_reconciliation(tmp_path):
    e=setup()
    report=e.run()
    assert report["simulation_only"] and report["paired_opportunities"]>0
    assert report["books"]["NORMAL"]["trades"]>0 and report["books"]["HIT_RUN"]["trades"]>0
    for style in Style:
        rows=[o for o in e.outcomes if o.style==style]
        assert report["books"][style.value]["net_money"]==pytest.approx(sum(o.net_money for o in rows))
        assert all(o.decision_time<=o.open_time<=o.close_time for o in rows)
    assert not any(x["kind"]=="MOVE_SL" and x["style"]=="HIT_RUN" for x in e.events)
    assert all(d["plan"]["volume"]==.01 for d in e.details if d["plan"]["style"]=="HIT_RUN")
    assert [x["time_ms"] for x in e.events]==sorted(x["time_ms"] for x in e.events)
    original=list(e.events); outcomes=list(e.outcomes)
    ledger=Ledger(tmp_path/"research.db")
    ledger.commit(e,report)
    assert e.run()==report and e.events==original and e.outcomes==outcomes
    ledger.commit(e,report)
    rows=list(ledger.training_rows(START+85*60+1))
    assert len(rows)==report["training_eligible"]
    assert all(o.reason!="DATA_END" for o in rows)
    with sqlite3.connect(ledger.path) as db:
        assert db.execute("SELECT count(*) FROM v3_runs").fetchone()[0]==1
        assert db.execute("SELECT count(*) FROM v3_outcomes").fetchone()[0]==len(outcomes)
    with pytest.raises(ValueError,match="conflicting run"):
        ledger.commit(e,{**report,"paired_opportunities":-1})

def test_conservative_stop_first_and_gap():
    def change(bs):
        # First scan after 35 bars, fill bar 35; both bracket levels crossed in it.
        b=bs["XAUUSD"][35]; b.high=2006; b.low=1995
    e=setup(bar_change=change); e.run()
    first={s:next(d for d in e.details if d["plan"]["style"]==s) for s in Style}
    assert all(d["reason"]=="STOP" for d in first.values())
    def gap(bs):
        b=bs["XAUUSD"][36]; b.open=1990; b.low=1989; b.close=1990; b.high=1991
    g=setup(bar_change=gap);g.run()
    normal=next(d for d in g.details if d["plan"]["style"]=="NORMAL")
    assert normal["reason"]=="STOP" and normal["exit_price"]<normal["plan"]["sl"]

def test_no_future_interval_funds_prior_fill():
    def mutate(bs):
        b=bs["XAUUSD"][45]; b.high=2200;b.low=1800;b.close=2100
    a,b=setup(),setup(bar_change=mutate);a.run();b.run()
    cutoff=(START+45*60)*1000
    # Same opening observations; altered interval is not known until its close.
    assert [x for x in a.events if x["time_ms"]<=cutoff]==[x for x in b.events if x["time_ms"]<=cutoff]
    assert a.run_id!=b.run_id

def test_shared_margin_and_position_caps():
    syms=("XAUUSD","XAUUSD.m")
    e=setup(syms,assumptions={"max_positions":1});r=e.run()
    assert all(v["max_positions"]<=1 for v in r["books"].values())
    assert r["blocks"]["POSITION_CAP"]>0
    m=setup(syms,assumptions={"margin_per_lot":{s:1e9 for s in syms}});q=m.run()
    assert not any(x["kind"]=="OPEN" for x in m.events)
    assert q["blocks"]["MARGIN"]>0

def test_tick_entry_strictly_later_and_spread_costs():
    start=(START+35*60)*1000
    def tick(t,bid,ask):
        return TickSnapshot(symbol="XAUUSD",timestamp_ms=t,bid=bid,ask=ask,spread_points=(ask-bid)/.01)
    ticks={"XAUUSD":[tick(start,2000,2000.02),tick(start,2000.01,2000.03),
                     tick(start+1000,2000,2000.02),tick(start+2000,2002,2002.02),tick(start+3000,2000,2000.02)]}
    e=setup(ticks=ticks); e.run()
    opens=[x for x in e.events if x["kind"]=="OPEN"]
    assert opens and all(x["time_ms"]>x["decision_ms"] for x in opens)
    h=next(d for d in e.details if d["plan"]["style"]=="HIT_RUN")
    assert h["reason"]=="TARGET"
    assert h["net"]==pytest.approx(1-.02-.07,abs=.011)
    assert h["mode"]=="BID_ASK_TICKS" and h["simulated"]

def test_expiry_and_blackout():
    start=(START+35*60)*1000
    ts={"XAUUSD":[TickSnapshot(symbol="XAUUSD",timestamp_ms=t,bid=2000,ask=2000.02,spread_points=2)
                   for t in (start,start+61000,start+62000,start+63000)]}
    e=setup(ticks=ts);r=e.run()
    assert r["blocks"]["EXPIRED"]>=1
    a=setup(assumptions={"blackout_ms":[[0,10**15]]});r=a.run()
    assert r["blocks"]["BLACKOUT"]>0 and not a.outcomes

def test_kill_persistent_and_fixed_brackets():
    t=(START+36*60)*1000
    e=setup(assumptions={"kill_at_ms":t});r=e.run()
    assert all(b["killed"] for b in r["books"].values())
    assert all(x["time_ms"]<t for x in e.events if x["kind"]=="OPEN")
    assert any(d["reason"]=="KILL" for d in e.details)
    assert all(d["final_sl"]==d["plan"]["sl"] for d in e.details if d["plan"]["style"]=="HIT_RUN")

def test_daily_lock_liquidation_survives_midnight_without_quote():
    e=setup()
    b=e.books[Style.NORMAL]
    b.daily_locked=True
    b.liquidation_due.add("XAUUSD")
    b.day=1
    e._new_day(2*86400000)
    assert not b.daily_locked and "XAUUSD" in b.liquidation_due

def test_invalid_market_and_assumptions():
    def invalid(bs): bs["XAUUSD"][1].timestamp+=1
    with pytest.raises(ValueError,match="invalid UTC"): setup(bar_change=invalid)
    with pytest.raises(ValueError,match="margin"): setup(assumptions={"margin_per_lot":{}})
    with pytest.raises(ValueError,match="blackout"): setup(assumptions={"blackout_ms":[[10,0]]})

def test_readonly_v2_cli(tmp_path):
    e=setup()
    src=tmp_path/"v2.db"
    with sqlite3.connect(src) as db:
        db.execute("CREATE TABLE bars (symbol TEXT,timeframe TEXT,timestamp INTEGER,open REAL,high REAL,low REAL,close REAL,volume REAL,spread_points REAL)")
        db.executemany("INSERT INTO bars VALUES (?,?,?,?,?,?,?,?,?)",
            [tuple(b.model_dump().values()) for b in e.market.bars["XAUUSD"]])
    before=src.read_bytes()
    assert len(read_bars(src,["XAUUSD"],START,START+85*60,server_utc_offset_seconds=0)["XAUUSD"])==85
    spec=tmp_path/"spec.json"; spec.write_text(json.dumps({s:v.model_dump(mode="json") for s,v in e.market.specs.items()}))
    assumptions=tmp_path/"assumptions.json"; assumptions.write_text(json.dumps(e.a.model_dump(mode="json")))
    args=SimpleNamespace(source_db=str(src),ledger=str(tmp_path/"out.db"),specs=str(spec),
        assumptions=str(assumptions),config=None,ticks=None,start_utc=START,end_utc=START+85*60,server_utc_offset_seconds=0)
    report=run(args)
    assert report["simulation_only"] and src.read_bytes()==before
    args.ledger=str(src)
    with pytest.raises(ValueError,match="ledger must differ"):run(args)
