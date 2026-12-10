"""SQLite life log: metrics, events, sleeps, daydreams, benchmarks. Both clocks on every row."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, created_real REAL, parent TEXT,
                                 config TEXT, notes TEXT);
CREATE TABLE IF NOT EXISTS metrics (step INTEGER, world_t REAL, real_t REAL, name TEXT,
                                    value REAL);
CREATE INDEX IF NOT EXISTS metrics_name_step ON metrics(name, step);
CREATE TABLE IF NOT EXISTS events (step INTEGER, world_t REAL, real_t REAL, body INTEGER,
                                   type TEXT, data TEXT);
CREATE INDEX IF NOT EXISTS events_type ON events(type, step);
CREATE TABLE IF NOT EXISTS sleeps (body INTEGER, start_step INTEGER, end_step INTEGER,
                                   start_world_t REAL, end_world_t REAL, start_real_t REAL,
                                   end_real_t REAL, updates INTEGER, wm_loss_before REAL,
                                   wm_loss_after REAL, pruned INTEGER, dreams INTEGER,
                                   data TEXT);
CREATE TABLE IF NOT EXISTS daydreams (step INTEGER, world_t REAL, real_t REAL, seed_index INTEGER,
                                      horizon INTEGER, predicted_return REAL, data TEXT);
CREATE TABLE IF NOT EXISTS benchmarks (real_t REAL, step INTEGER, name TEXT, variant TEXT,
                                       seed INTEGER, score REAL, passed INTEGER, data TEXT);
CREATE TABLE IF NOT EXISTS lifelog (step INTEGER, world_t REAL, real_t REAL, kind TEXT,
                                    message TEXT);
CREATE TABLE IF NOT EXISTS inner_voice (step INTEGER, world_t REAL, real_t REAL, body INTEGER,
                                        token INTEGER, syllable TEXT);
CREATE TABLE IF NOT EXISTS episodes (body INTEGER, life INTEGER, kind TEXT, start_step INTEGER,
                                     end_step INTEGER, start_world_t REAL, end_world_t REAL,
                                     ended_by TEXT, peak_surprise REAL, data TEXT);
"""


class LifeLog:
    def __init__(self, path: str | Path, flush_every: int = 500):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path), check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        self.lock = threading.Lock()
        self.buf_metrics: list[tuple] = []
        self.buf_events: list[tuple] = []
        self.flush_every = flush_every
        self.step = 0
        self.world_t = 0.0

    def set_clock(self, step: int, world_t: float) -> None:
        self.step, self.world_t = step, world_t

    def scalar(self, name: str, value: float) -> None:
        self.buf_metrics.append((self.step, self.world_t, time.time(), name, float(value)))
        if len(self.buf_metrics) >= self.flush_every:
            self.flush()

    def scalars(self, d: dict[str, float], prefix: str = "") -> None:
        for k, v in d.items():
            self.scalar(prefix + k, v)

    def event(self, etype: str, data: dict[str, Any] | None = None, body: int = 0) -> None:
        self.buf_events.append((self.step, self.world_t, time.time(), body, etype,
                                json.dumps(data or {}, default=float)))
        if len(self.buf_events) >= self.flush_every:
            self.flush()

    def note(self, kind: str, message: str) -> None:
        with self.lock:
            self.db.execute("INSERT INTO lifelog VALUES (?,?,?,?,?)",
                            (self.step, self.world_t, time.time(), kind, message))
            self.db.commit()

    def insert(self, table: str, row: dict[str, Any]) -> None:
        cols = ",".join(row)
        q = ",".join("?" for _ in row)
        vals = [json.dumps(v, default=float) if isinstance(v, dict | list) else v for v in row.values()]
        with self.lock:
            self.db.execute(f"INSERT INTO {table} ({cols}) VALUES ({q})", vals)
            self.db.commit()

    def insert_many(self, table: str, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        cols = list(rows[0])
        q = ",".join("?" for _ in cols)
        vals = [[json.dumps(r[c], default=float) if isinstance(r[c], dict | list) else r[c] for c in cols]
                for r in rows]
        with self.lock:
            self.db.executemany(f"INSERT INTO {table} ({','.join(cols)}) VALUES ({q})", vals)
            self.db.commit()

    def flush(self) -> None:
        with self.lock:
            if self.buf_metrics:
                self.db.executemany("INSERT INTO metrics VALUES (?,?,?,?,?)", self.buf_metrics)
                self.buf_metrics = []
            if self.buf_events:
                self.db.executemany("INSERT INTO events VALUES (?,?,?,?,?,?)", self.buf_events)
                self.buf_events = []
            self.db.commit()

    def query(self, sql: str, args: tuple = ()) -> list[tuple]:
        self.flush()
        with self.lock:
            return self.db.execute(sql, args).fetchall()

    def close(self) -> None:
        self.flush()
        self.db.close()
