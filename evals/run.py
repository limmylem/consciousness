"""Run the developmental benchmark suite on a life: `python -m evals.run --run <id>`.

Stage A body: the Stage A scenarios (evals/benchmarks.py). Infant body: the life-log benchmarks and
reach-and-grasp (evals/body_benchmarks.py). Both: the Phase 5 indicator benchmarks
(evals/indicator_benchmarks.py) unless --no-indicators. Results go to the life's benchmarks table and,
with --out, to a JSON file (the long-run report reads it)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml

from brain.checkpoint import resolve_run
from brain.config import load_config
from brain.logdb import LifeLog

from .benchmarks import Harness, run_suite
from .body_benchmarks import reach_and_grasp
from .indicator_benchmarks import NAMES as INDICATOR_NAMES
from .indicator_benchmarks import run_indicators

LOG_BENCHMARKS = ["reflex_integration", "time_awareness", "stability"]


def format_table(results: list[dict]) -> str:
    lines = ["| benchmark | score | passed | notes |", "|---|---|---|---|"]
    for r in results:
        s = "–" if r.get("score") is None else f"{r['score']:.3f}"
        p = {True: "yes", False: "no", None: "n/a"}[r.get("passed")]
        note = r.get("note", "") or (f"±{r['std']:.3f} over {r['n']} seeds" if "std" in r else "")
        lines.append(f"| {r['name']} | {s} | {p} | {note} |")
    return "\n".join(lines)


def evaluate(cfg, run_dir: Path | None, thresholds: str = "configs/benchmarks.yaml", only: list[str] | None = None,
             indicators: bool = True, body_seed: int = 1000, seeds: list[int] | None = None) -> list[dict]:
    """Every benchmark that applies to this config's body, plus the indicator benchmarks."""
    thr = yaml.safe_load(open(thresholds))
    seeds = seeds or thr["seeds"]
    if cfg.world.body.name == "infant":
        res = run_suite(cfg, run_dir, thr, seeds, [n for n in LOG_BENCHMARKS if only is None or n in only])
        if only is None or "reach_and_grasp" in only:
            res.append({"name": "reach_and_grasp", **reach_and_grasp(cfg, run_dir, thr["reach_and_grasp"], body_seed)})
    else:
        res = run_suite(cfg, run_dir, thr, seeds, only)
    if indicators and (only is None or any(n in only for n in INDICATOR_NAMES)):
        res += run_indicators(Harness(cfg, run_dir), thr, seeds, only)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--run", default=None, help="life to evaluate (omit for a newborn brain)")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--only", default=None, help="comma-separated benchmark names")
    ap.add_argument("--variant", default="full")
    ap.add_argument("--thresholds", default="configs/benchmarks.yaml")
    ap.add_argument("--no-indicators", action="store_true", help="skip the Phase 5 indicator benchmarks")
    ap.add_argument("--body-seed", type=int, default=1000, help="seed of the reach-and-grasp toy layout")
    ap.add_argument("--seeds", default=None, help="comma-separated seeds (default: thresholds file)")
    ap.add_argument("--out", default=None, help="also write the results as JSON here")
    a = ap.parse_args()
    a.run = resolve_run(a.run, a.runs_dir)
    cfg = load_config(a.config, a.set)
    res = evaluate(cfg, Path(a.runs_dir) / a.run if a.run else None, a.thresholds,
                   a.only.split(",") if a.only else None, not a.no_indicators, a.body_seed,
                   [int(x) for x in a.seeds.split(",")] if a.seeds else None)
    print(format_table(res))
    run_dir = Path(a.runs_dir) / a.run if a.run else None
    if a.out:
        Path(a.out).write_text(json.dumps(res, default=float, indent=1))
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
