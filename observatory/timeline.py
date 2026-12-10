"""Timeline storage for replay: low-rate state records, eye thumbnails, events, captions, bookmarks.

One SQLite file per run (<run>/observatory/timeline.sqlite), written only by the observatory.
A rolling cap removes the oldest frames that no bookmark covers; positions, events and captions are
kept (they are small), so heat maps and the event feed survive the cap.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import zlib
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS frames (idx INTEGER PRIMARY KEY, step INTEGER, world_t REAL, real_t REAL, state BLOB);
CREATE INDEX IF NOT EXISTS frames_real ON frames(real_t);
CREATE INDEX IF NOT EXISTS frames_step ON frames(step);
CREATE TABLE IF NOT EXISTS thumbs (idx INTEGER, body INTEGER, eye BLOB, ghost BLOB, PRIMARY KEY (idx, body));
CREATE TABLE IF NOT EXISTS positions (idx INTEGER, body INTEGER, world_t REAL, x REAL, z REAL, heading REAL,
                                      PRIMARY KEY (idx, body));
CREATE INDEX IF NOT EXISTS positions_t ON positions(body, world_t);
CREATE TABLE IF NOT EXISTS layouts (idx INTEGER, body INTEGER, data BLOB, PRIMARY KEY (idx, body));
CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY AUTOINCREMENT, idx INTEGER, step INTEGER, body INTEGER,
                                   kind TEXT, type TEXT, text TEXT, real_t REAL, world_t REAL, data TEXT);
CREATE TABLE IF NOT EXISTS captions (idx INTEGER, body INTEGER, text TEXT, source TEXT, real_t REAL);
CREATE TABLE IF NOT EXISTS bookmarks (id INTEGER PRIMARY KEY AUTOINCREMENT, idx_from INTEGER, idx_to INTEGER,
                                      label TEXT, created REAL);
CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT);
"""


def _default(o: Any) -> Any:
    tolist = getattr(o, "tolist", None)  # numpy scalars and arrays
    if tolist is not None:
        return tolist()
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def _pack(obj: Any) -> bytes:
    return zlib.compress(json.dumps(obj, separators=(",", ":"), default=_default).encode(), 3)


def _unpack(b: bytes) -> Any:
    return json.loads(zlib.decompress(b))


class Timeline:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA auto_vacuum=INCREMENTAL")  # only effective on a new file
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)
        row = self.db.execute("SELECT MAX(idx) FROM frames").fetchone()
        self.next_idx = (row[0] + 1) if row[0] is not None else 0
        self.deleted_frames = 0

    def close(self) -> None:
        with self.lock:
            self.db.close()

    # ------------------------------------------------------------------ writing
    def append(self, rec: dict[str, Any], eyes: list[bytes | None], ghosts: list[bytes | None]) -> int:
        """`rec` must already be stripped of image arrays (they go into thumbs)."""
        with self.lock:
            idx = self.next_idx
            self.next_idx += 1
            cur = self.db.cursor()
            cur.execute("BEGIN")
            world_t = rec["world_t"][0] if rec.get("world_t") else 0.0
            state = {k: v for k, v in rec.items() if k != "worlds"}
            state["worlds"] = [{k: v for k, v in w.items() if k != "layout"} for w in rec["worlds"]]
            cur.execute("INSERT INTO frames VALUES (?,?,?,?,?)",
                        (idx, rec["step"], world_t, rec["real_t"], _pack(state)))
            for b, w in enumerate(rec["worlds"]):
                if "layout" in w:
                    cur.execute("INSERT OR REPLACE INTO layouts VALUES (?,?,?)", (idx, b, _pack(w["layout"])))
                cur.execute("INSERT INTO positions VALUES (?,?,?,?,?,?)",
                            (idx, b, rec["world_t"][b], w["pos"][0], w["pos"][1], w["heading"]))
                eye = eyes[b] if b < len(eyes) else None
                gh = ghosts[b] if b < len(ghosts) else None
                if eye is not None or gh is not None:
                    cur.execute("INSERT INTO thumbs VALUES (?,?,?,?)", (idx, b, eye, gh))
            cur.execute("COMMIT")
            return idx

    def add_event(self, idx: int, ev: dict[str, Any]) -> int:
        with self.lock:
            cur = self.db.execute(
                "INSERT INTO events (idx, step, body, kind, type, text, real_t, world_t, data) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (idx, ev.get("step"), ev.get("body", 0), ev.get("kind"), ev.get("type"), ev.get("text"),
                 ev.get("real_t", time.time()), ev.get("world_t"), json.dumps(ev.get("data", {}), default=_default)))
            return int(cur.lastrowid or 0)

    def add_caption(self, idx: int, body: int, text: str, source: str = "rule") -> None:
        with self.lock:
            self.db.execute("INSERT INTO captions VALUES (?,?,?,?,?)", (idx, body, text, source, time.time()))

    def add_bookmark(self, idx_from: int, idx_to: int, label: str) -> int:
        with self.lock:
            cur = self.db.execute("INSERT INTO bookmarks (idx_from, idx_to, label, created) VALUES (?,?,?,?)",
                                  (min(idx_from, idx_to), max(idx_from, idx_to), label, time.time()))
            return int(cur.lastrowid or 0)

    def kv_set(self, key: str, value: Any) -> None:
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO kv VALUES (?,?)", (key, json.dumps(value, default=_default)))

    def kv_get(self, key: str, default: Any = None) -> Any:
        with self.lock:
            row = self.db.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    # ------------------------------------------------------------------ rolling cap
    def size_bytes(self) -> int:
        with self.lock:
            pc = self.db.execute("PRAGMA page_count").fetchone()[0]
            ps = self.db.execute("PRAGMA page_size").fetchone()[0]
            fl = self.db.execute("PRAGMA freelist_count").fetchone()[0]
        return int((pc - fl) * ps)

    def enforce_cap(self, cap_bytes: float, batch: int = 200) -> int:
        """Delete the oldest frames outside bookmarks until under the cap. Returns frames removed."""
        removed = 0
        while (size := self.size_bytes()) > cap_bytes:
            with self.lock:
                n = self.db.execute("SELECT COUNT(*) FROM frames").fetchone()[0]
                # about as many frames as the excess holds (frames + thumbs dominate), at most `batch`
                k = int(min(batch, max(1, (size - cap_bytes) / max(size / max(n, 1), 1.0) + 1)))
                rows = self.db.execute(
                    "SELECT idx FROM frames f WHERE NOT EXISTS (SELECT 1 FROM bookmarks b WHERE f.idx BETWEEN "
                    "b.idx_from AND b.idx_to) ORDER BY idx LIMIT ?", (k,)).fetchall()
                if not rows:
                    break
                ids = [r[0] for r in rows]
                q = ",".join("?" * len(ids))
                self.db.execute("BEGIN")
                self.db.execute(f"DELETE FROM frames WHERE idx IN ({q})", ids)
                self.db.execute(f"DELETE FROM thumbs WHERE idx IN ({q})", ids)
                self.db.execute("COMMIT")
                self.db.execute("PRAGMA incremental_vacuum").fetchall()  # runs only while stepped
            removed += len(ids)
        if removed:
            with self.lock:  # in WAL mode the file shrinks only when the log is checkpointed
                self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        self.deleted_frames += removed
        return removed

    # ------------------------------------------------------------------ reading
    def bounds(self) -> tuple[int | None, int | None, int]:
        with self.lock:
            a, b, n = self.db.execute("SELECT MIN(idx), MAX(idx), COUNT(*) FROM frames").fetchone()
        return a, b, n

    def nearest(self, idx: int) -> int | None:
        """The stored frame closest to idx (frames may have been removed by the cap)."""
        with self.lock:
            row = self.db.execute("SELECT idx FROM frames ORDER BY ABS(idx - ?) LIMIT 1", (idx,)).fetchone()
        return row[0] if row else None

    def idx_at_real_t(self, t: float) -> int | None:
        with self.lock:
            row = self.db.execute("SELECT MAX(idx) FROM frames WHERE real_t <= ?", (t,)).fetchone()
        return row[0]

    def record(self, idx: int) -> dict[str, Any] | None:
        with self.lock:
            row = self.db.execute("SELECT state FROM frames WHERE idx=?", (idx,)).fetchone()
        return _unpack(row[0]) if row else None

    def thumbs(self, idx: int, body: int) -> tuple[bytes | None, bytes | None]:
        with self.lock:
            row = self.db.execute("SELECT eye, ghost FROM thumbs WHERE idx=? AND body=?", (idx, body)).fetchone()
        return (row[0], row[1]) if row else (None, None)

    def layout_at(self, idx: int, body: int) -> dict[str, Any] | None:
        with self.lock:
            row = self.db.execute("SELECT data FROM layouts WHERE body=? AND idx<=? ORDER BY idx DESC LIMIT 1",
                                  (body, idx)).fetchone()
            if row is None:  # the first layout was removed by the cap: use the oldest one left
                row = self.db.execute("SELECT data FROM layouts WHERE body=? ORDER BY idx LIMIT 1", (body,)).fetchone()
        return _unpack(row[0]) if row else None

    def trail(self, idx: int, body: int, n: int) -> list[tuple[float, float]]:
        with self.lock:
            rows = self.db.execute("SELECT x, z FROM positions WHERE body=? AND idx<=? ORDER BY idx DESC LIMIT ?",
                                   (body, idx, n)).fetchall()
        return [(r[0], r[1]) for r in reversed(rows)]

    def locate(self, body: int, world_t: float) -> tuple[float, float] | None:
        with self.lock:
            row = self.db.execute("SELECT x, z, ABS(world_t - ?) AS d FROM positions WHERE body=? "
                                  "ORDER BY d LIMIT 1", (world_t, body)).fetchone()
        if row is None or row[2] > 120.0:
            return None
        return float(row[0]), float(row[1])

    def events(self, limit: int = 100, kinds: tuple[str, ...] = ("first", "concern", "info"),
               before_real_t: float | None = None) -> list[dict[str, Any]]:
        q = ",".join("?" * len(kinds))
        sql = f"SELECT id, idx, step, body, kind, type, text, real_t, world_t FROM events WHERE kind IN ({q})"
        args: list[Any] = list(kinds)
        if before_real_t is not None:
            sql += " AND real_t <= ?"
            args.append(before_real_t)
        sql += " ORDER BY id DESC LIMIT ?"
        args.append(limit)
        with self.lock:
            rows = self.db.execute(sql, args).fetchall()
        keys = ("id", "idx", "step", "body", "kind", "type", "text", "real_t", "world_t")
        return [dict(zip(keys, r)) for r in rows]

    def caption_at(self, idx: int, body: int) -> str | None:
        with self.lock:
            row = self.db.execute("SELECT text FROM captions WHERE body=? AND idx<=? ORDER BY idx DESC LIMIT 1",
                                  (body, idx)).fetchone()
        return row[0] if row else None

    def bookmarks(self) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.db.execute("SELECT id, idx_from, idx_to, label, created FROM bookmarks "
                                   "ORDER BY idx_from").fetchall()
        return [dict(zip(("id", "idx_from", "idx_to", "label", "created"), r)) for r in rows]
