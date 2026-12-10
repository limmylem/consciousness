"""Run the developmental benchmark suite on a life: `python -m evals.run --run <id>`."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml

from brain.config import load_config
from brain.logdb import LifeLog

from .benchmarks import run_suite


def format_table(results: list[dict]) -> str:
    lines = ["| benchmark | score | passed | notes |", "|---|---|---|---|"]
    for r in results:
        s = "–" if r.get("score") is None else f"{r['score']:.3f}"
        p = {True: "yes", False: "no", None: "n/a"}[r.get("passed")]
        note = r.get("note", "") or (f"±{r['std']:.3f} over {r['n']} seeds" if "std" in r else "")
        lines.append(f"| {r['name']} | {s} | {p} | {note} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--run", default=None, help="life to evaluate (omit for a newborn brain)")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--only", default=None, help="comma-separated benchmark names")
    ap.add_argument("--variant", default="full")
    ap.add_argument("--thresholds", default="configs/benchmarks.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    thr = yaml.safe_load(open(a.thresholds))
    run_dir = Path(a.runs_dir) / a.run if a.run else None
    res = run_suite(cfg, run_dir, thr, thr["seeds"], a.only.split(",") if a.only else None)
    print(format_table(res))
    if run_dir is not None:
        log = LifeLog(run_dir / "life.sqlite")
        for r in res:
            log.insert("benchmarks", {"real_t": time.time(), "step": None, "name": r["name"], "variant": a.variant,
                                      "seed": None, "score": r.get("score"),
                                      "passed": None if r.get("passed") is None else int(r["passed"]),
                                      "data": json.loads(json.dumps(r, default=float))})
        log.close()


if __name__ == "__main__":
    main()
