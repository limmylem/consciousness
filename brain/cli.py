"""Command line entry point: `python -m brain.cli <command>`."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .config import load_config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mind")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("random", "life", "childhood"):
        p = sub.add_parser(name)
        p.add_argument("--config", default="configs/default.yaml")
        p.add_argument("--set", action="append", default=[], help="override, e.g. run.seed=3")
        p.add_argument("--steps", type=int, default=None)
    k = sub.add_parser("kill")
    k.add_argument("--run", required=True)
    a = ap.parse_args(argv)

    if a.cmd == "kill":
        print("kill switch arrives with the runtime (M4)")
        return 1
    cfg = load_config(a.config, a.set)
    if a.cmd == "random":
        run_dir = Path(cfg.run.runs_dir) / (cfg.run.run_id or time.strftime("random-%Y%m%d-%H%M%S"))
        from .random_life import run_random

        log = run_random(cfg, a.steps or 2000, run_dir)
        n = log.query("SELECT COUNT(*) FROM events")[0][0]
        print(f"random life finished: {run_dir} ({n} events logged)")
        log.close()
        return 0
    print(f"'{a.cmd}' mode arrives with the runtime (M4); try 'random'")
    return 1


if __name__ == "__main__":
    sys.exit(main())
