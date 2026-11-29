"""Append-only research ledger. All completed-run outputs commit atomically."""
from dataclasses import asdict
from pathlib import Path
import json
import sqlite3
from backend.lite.contracts import Outcome, Style

def encode(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False)

class Ledger:
    def __init__(self,path):
        self.path=Path(path).resolve()
        with sqlite3.connect(self.path) as db:
            tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
            if tables and tables!={"v3_runs","v3_outcomes","v3_run_outcomes","v3_events"}:
                raise ValueError("not a V3 research ledger")
            db.executescript("""
            CREATE TABLE IF NOT EXISTS v3_runs (id TEXT PRIMARY KEY, manifest TEXT NOT NULL, report TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS v3_outcomes (id TEXT PRIMARY KEY, payload TEXT NOT NULL, detail TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS v3_run_outcomes (run_id TEXT NOT NULL, outcome_id TEXT NOT NULL, ordinal INTEGER NOT NULL,
                PRIMARY KEY(run_id,outcome_id), UNIQUE(run_id,ordinal));
            CREATE TABLE IF NOT EXISTS v3_events (run_id TEXT NOT NULL, ordinal INTEGER NOT NULL, payload TEXT NOT NULL,
                PRIMARY KEY(run_id,ordinal));
            """)

    def commit(self,replay,report):
        run=replay.run_id
        if report["run_id"]!=run: raise ValueError("run mismatch")
        payload=(encode(replay.manifest),encode(report))
        with sqlite3.connect(self.path,timeout=30) as db:
            db.execute("BEGIN IMMEDIATE")
            prior=db.execute("SELECT manifest,report FROM v3_runs WHERE id=?",(run,)).fetchone()
            if prior is not None and prior!=payload: raise ValueError("conflicting run")
            if prior is None: db.execute("INSERT INTO v3_runs VALUES(?,?,?)",(run,*payload))
            for i,(o,d) in enumerate(zip(replay.outcomes,replay.details,strict=True)):
                pair=(encode(asdict(o)),encode(d))
                old=db.execute("SELECT payload,detail FROM v3_outcomes WHERE id=?",(o.action_id,)).fetchone()
                if old is not None and old!=pair: raise ValueError("conflicting outcome")
                if old is None: db.execute("INSERT INTO v3_outcomes VALUES(?,?,?)",(o.action_id,*pair))
                if prior is None: db.execute("INSERT INTO v3_run_outcomes VALUES(?,?,?)",(run,o.action_id,i))
                elif db.execute("SELECT outcome_id FROM v3_run_outcomes WHERE run_id=? AND ordinal=?",(run,i)).fetchone()!=(o.action_id,):
                    raise ValueError("conflicting run outcome order")
            for i,event in enumerate(replay.events):
                val=encode(event)
                if prior is None: db.execute("INSERT INTO v3_events VALUES(?,?,?)",(run,i,val))
                elif db.execute("SELECT payload FROM v3_events WHERE run_id=? AND ordinal=?",(run,i)).fetchone()!=(val,):
                    raise ValueError("conflicting run event")
            for table,expected in (("v3_run_outcomes",len(replay.outcomes)),("v3_events",len(replay.events))):
                if db.execute(f"SELECT count(*) FROM {table} WHERE run_id=?",(run,)).fetchone()[0]!=expected:
                    raise ValueError("conflicting run size")

    def training_rows(self,cutoff):
        # Backtest evidence only. DATA_END censored; no fake broker outcome.
        with sqlite3.connect(self.path) as db:
            for payload,detail in db.execute("SELECT payload,detail FROM v3_outcomes ORDER BY id"):
                d=json.loads(detail); p=json.loads(payload)
                if d["training_eligible"] and d["close_ms"]<cutoff*1000:
                    p["style"]=Style(p["style"]); p["features"]=tuple(p["features"])
                    yield Outcome(**p)
