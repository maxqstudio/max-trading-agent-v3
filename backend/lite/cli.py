"""Offline CLI. No broker integration, no training/promotion."""
import argparse
import json
from pathlib import Path
from backend.core.config import TradingConfig
from backend.core.models import SymbolSpec, TickSnapshot
from backend.lite.import_v2 import read_bars
from backend.lite.market import Market
from backend.lite.replay import PortfolioReplay, Assumptions
from backend.lite.ledger import Ledger

def load(path): return json.loads(Path(path).read_text(encoding="utf-8"))

def run(args):
    source=Path(args.source_db).resolve(); target=Path(args.ledger).resolve()
    if source==target or (target.exists() and source.exists() and source.samefile(target)):
        raise ValueError("ledger must differ from source")
    specs={s:SymbolSpec.model_validate(v) for s,v in load(args.specs).items()}
    cfg=TradingConfig.model_validate(load(args.config)) if args.config else TradingConfig()
    assumptions=Assumptions.model_validate(load(args.assumptions))
    bars=read_bars(source,specs,args.start_utc,args.end_utc,server_utc_offset_seconds=args.server_utc_offset_seconds)
    raw_ticks=load(args.ticks) if args.ticks else {}
    if any("timestamp_ms" not in v for vs in raw_ticks.values() for v in vs):
        raise ValueError("explicit historical tick timestamp required")
    ticks={s:[TickSnapshot.model_validate(v) for v in vs] for s,vs in raw_ticks.items()}
    engine=PortfolioReplay(Market(bars,specs,ticks),cfg,assumptions)
    report=engine.run()
    Ledger(target).commit(engine,report)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-db",required=True); p.add_argument("--ledger",required=True)
    p.add_argument("--specs",required=True); p.add_argument("--assumptions",required=True)
    p.add_argument("--config"); p.add_argument("--ticks")
    p.add_argument("--start-utc",type=int,required=True); p.add_argument("--end-utc",type=int,required=True)
    p.add_argument("--server-utc-offset-seconds",type=int,required=True)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))

if __name__=="__main__": main()
