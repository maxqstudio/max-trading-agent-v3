from dataclasses import replace
import pytest
from backend.core.config import TradingConfig
from backend.core.models import Bar, MarketRegime, Side, SymbolSpec, TradeSignal
from backend.lite.contracts import Style, Outcome
from backend.lite.risk import plan
from backend.lite.orchestrator import Orchestrator
from backend.lite.training import fit_candidate

def spec():
    return SymbolSpec(symbol="XAUUSD",broker_symbol="XAUUSD",point=.01,tick_size=.01,
                      tick_value=1.,digits=2,stops_level=0)
def signal(side):
    sign=1 if side==Side.BUY else -1
    return TradeSignal(symbol="XAUUSD",strategy_id="micro_breakout",side=side,
        entry_price=2000,sl_price=2000-sign*2,tp_price=2000+sign*4,
        atr=2,confidence=.8,regime=MarketRegime.RANGING)
@pytest.mark.parametrize("side",[Side.BUY,Side.SELL])
def test_fixed_lot_risk(side):
    cfg=TradingConfig()
    p=plan(signal(side),Style.HIT_RUN,spec(),2000,2000.02,10000,cfg,60)
    assert p is not None and p.volume==spec().volume_min
    assert 0<p.initial_risk<=10000*cfg.risk_fraction
    assert plan(signal(side),Style.HIT_RUN,spec(),2000,2000.02,10,cfg,60) is None
@pytest.mark.parametrize("style",list(Style))
def test_cost_and_spread_rejection(style):
    assert plan(signal(Side.BUY),style,spec(),2000,2001,10000,TradingConfig(),60) is None
def test_untrained_abstains_and_future_bar_rejected():
    engine=Orchestrator(TradingConfig())
    assert engine.select([object()]) is None
    b=Bar(symbol="XAUUSD",timestamp=60,open=2000,high=2001,low=1999,close=2000)
    with pytest.raises(ValueError):
        engine.candidates([b],spec(),10000,61)
def test_candidate_generation_and_selection():
    engine=Orchestrator(TradingConfig())
    bars=[Bar(symbol="XAUUSD",timestamp=i*60,open=2000,high=2001,low=1999,close=2000,
              volume=10,spread_points=2) for i in range(300)]
    engine.suite.scan_all=lambda *a,**kw:[signal(Side.BUY)]
    candidates=engine.candidates(bars,spec(),10000,18000)
    assert {c.plan.style for c in candidates}==set(Style)
    assert candidates[0].opportunity==candidates[1].opportunity
    class Predictor:
        def predict(self,x):return [-1.]*len(x)
    assert engine.select(candidates,Predictor()) is None
def test_training_is_grouped_and_research_only():
    rows=[]
    for i in range(120):
        for j,s in enumerate(Style):
            rows.append(Outcome(opportunity=str(i), action_id=f"{i}-{j}", style=s,
                                decision_time=i*100, open_time=i*100+1, close_time=i*100+2,
                                net_money=float(j), net_r=float(j), reason="TEST",
                                features=(float(i),float(j))))
    model,result=fit_candidate(rows+rows,cutoff=11000)
    assert model is not None
    assert result["unique_opportunities"]==110 and result["train_rows"]==220
    assert result["status"]=="RESEARCH_ONLY"
    with pytest.raises(ValueError):
        fit_candidate(rows+[replace(rows[0],net_r=10)],cutoff=11000)
def test_one_style_not_enough():
    rows=[Outcome(opportunity=str(i), action_id=str(i), style=Style.NORMAL,
                  decision_time=i*100, open_time=i*100+1, close_time=i*100+2,
                  net_money=1., net_r=1., reason="TEST", features=(1.,)) for i in range(120)]
    assert fit_candidate(rows,cutoff=11000)[0] is None
