"""Summarise a life from its SQLite log: survival, foraging, drives, learning curves."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any


def summarise(run_dir: str | Path, windows: int = 4) -> dict[str, Any]:
    db = sqlite3.connect(str(Path(run_dir) / "life.sqlite"))
    q = lambda s, a=(): db.execute(s, a).fetchall()  # noqa: E731
    n_steps = q("SELECT MAX(step) FROM metrics")[0][0] or 0
    t0, t1 = q("SELECT MIN(world_t), MAX(world_t) FROM metrics")[0]
    bodies = q("SELECT COUNT(DISTINCT body) FROM events")[0][0] or 1
    world_h = (t1 - t0) / 3600.0 * bodies if t0 is not None else 0.0
    ev = dict(q("SELECT type, COUNT(*) FROM events GROUP BY type"))
    deaths = q("SELECT data FROM events WHERE type='died'")
    causes: dict[str, int] = {}
    for (d,) in deaths:
        c = json.loads(d).get("cause", "?")
        causes[c] = causes.get(c, 0) + 1

    def series(name: str) -> list[float | None]:
        """Mean of a metric in `windows` equal step windows (a coarse learning curve)."""
        out: list[float | None] = []
        for i in range(windows):
            lo, hi = n_steps * i / windows, n_steps * (i + 1) / windows
            v = q("SELECT AVG(value) FROM metrics WHERE name=? AND step>=? AND step<?", (name, lo, hi))[0][0]
            out.append(None if v is None else round(v, 4))
        return out

    per_h = lambda k: round(ev.get(k, 0) / world_h, 3) if world_h else 0.0  # noqa: E731
    return {
        "steps": n_steps, "body_world_hours": round(world_h, 3), "deaths": sum(causes.values()),
        "death_causes": causes, "deaths_per_body_hour": per_h("died"),
        "ate_per_hour": per_h("ate"), "drank_per_hour": per_h("drank"),
        "bitter_per_hour": per_h("ate_bitter"), "hurt_per_hour": per_h("hurt"),
        "vocal_per_hour": per_h("vocal"),
        "curve": {k: series(k) for k in ("drives/hunger", "drives/thirst", "drives/pain", "drives/stress",
                                          "reward/total", "intero/asleep", "brainstem/blend", "wm/loss",
                                          "agent/surprise")},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    a = ap.parse_args()
    for r in a.run_dirs:
        print(Path(r).name, json.dumps(summarise(r), indent=1))


if __name__ == "__main__":
    main()
