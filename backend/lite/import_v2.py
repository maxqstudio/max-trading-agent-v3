"""Read-only import of V2 M1 bars. Caller must explicitly specify UTC offset."""
from pathlib import Path
import sqlite3
from backend.core.models import Bar

def read_bars(path,symbols,start,end,*,server_utc_offset_seconds):
    if not symbols or not 0<=start<end or abs(server_utc_offset_seconds)>86400:
        raise ValueError("invalid import scope/offset")
    result={}
    uri=Path(path).resolve().as_uri()+"?mode=ro"
    with sqlite3.connect(uri,uri=True) as db:
        db.row_factory=sqlite3.Row
        db.execute("BEGIN")
        for symbol in sorted(set(symbols)):
            rows=db.execute("""SELECT symbol,timeframe,timestamp,open,high,low,close,volume,spread_points
                FROM bars WHERE symbol=? AND timeframe='M1' AND timestamp>=? AND timestamp<?
                ORDER BY timestamp""",(symbol,start+server_utc_offset_seconds,end+server_utc_offset_seconds))
            bs=[]
            for row in rows:
                d=dict(row); d["timestamp"]-=server_utc_offset_seconds; bs.append(Bar.model_validate(d))
            if not bs: raise ValueError(f"no bars for {symbol}")
            result[symbol]=bs
    return result
