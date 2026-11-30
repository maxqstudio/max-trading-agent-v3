"""Transactional checkpoints for isolated offline policies; never opens an agent database."""
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path


class ReplayConflict(RuntimeError):
    pass


class ReplayStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if tables & {"bars", "kv_state", "snapshots", "experiences", "trades"}:
                raise ValueError("Replay artifacts require a separate database")
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS replay_runs (
                    run_id TEXT PRIMARY KEY, manifest TEXT NOT NULL, cursor INTEGER NOT NULL, state TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS replay_events (
                    run_id TEXT NOT NULL, cursor INTEGER NOT NULL, payload TEXT NOT NULL,
                    PRIMARY KEY (run_id, cursor)
                );
            """)

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path, timeout=10)
        try:
            conn.execute("PRAGMA synchronous=FULL")
            with conn:
                yield conn
        finally:
            conn.close()

    def start(self, run_id: str, manifest: dict, initial: dict):
        with self.connect() as conn:
            conn.execute("INSERT OR IGNORE INTO replay_runs VALUES (?, ?, 0, ?)",
                         (run_id, json.dumps(manifest, sort_keys=True, allow_nan=False),
                          json.dumps(initial, sort_keys=True, allow_nan=False)))
        return self.load(run_id)

    def load(self, run_id: str):
        with self.connect() as conn:
            row = conn.execute("SELECT manifest, cursor, state FROM replay_runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(run_id)
        return json.loads(row[0]), row[1], json.loads(row[2])

    def checkpoint(self, run_id: str, expected: int, state: dict, events: list[dict]):
        encoded = json.dumps(state, sort_keys=True, allow_nan=False)
        payload = json.dumps(events, sort_keys=True, allow_nan=False)
        with self.connect() as conn:
            changed = conn.execute("UPDATE replay_runs SET cursor=?, state=? WHERE run_id=? AND cursor=?",
                                   (expected + 1, encoded, run_id, expected)).rowcount
            if changed != 1:
                raise ReplayConflict("Checkpoint advanced; reload before continuing")
            conn.execute("INSERT INTO replay_events VALUES (?, ?, ?)", (run_id, expected, payload))

    def events(self, run_id: str):
        with self.connect() as conn:
            return [event for (payload,) in conn.execute(
                "SELECT payload FROM replay_events WHERE run_id=? ORDER BY cursor", (run_id,))
                for event in json.loads(payload)]
