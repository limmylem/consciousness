"""Command line entry point: `python -m brain.cli <command>`."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .config import load_config


def _life_loop(cfg, run_id: str | None, resume: bool, steps: int | None) -> int:
    from .runtime import Life

    parent = None
    while True:
        life = Life(cfg, run_id=run_id, resume=resume)
        server = None
        if cfg.run.dashboard:
            try:
                from dashboard.server import start_dashboard

                server = start_dashboard(life, cfg.run.dashboard_host, cfg.run.dashboard_port)
                print(f"dashboard: http://{cfg.run.dashboard_host}:{cfg.run.dashboard_port}")
            except ImportError:
                print("dashboard not available yet")
        print(f"life {life.run_id} running in {life.run_dir} (mode={cfg.run.mode}, bodies={life.B})")
        reason = life.run(steps)
        print(f"stopped: {reason}; deaths so far: {len(life.deaths)}")
        if server is not None:
            server.should_exit = True
        life.close()
        if reason != "new_life":
            return 0
        # a fresh random brain in a new run that records its parent
        parent = life.run_id
        run_id = time.strftime("life-%Y%m%d-%H%M%S")
        new_dir = Path(cfg.run.runs_dir) / run_id
        new_dir.mkdir(parents=True, exist_ok=True)
        (new_dir / "PARENT").write_text(f"{parent}:died")
        resume = False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mind")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("random", "life", "childhood"):
        p = sub.add_parser(name)
        p.add_argument("--config", default="configs/default.yaml")
        p.add_argument("--set", action="append", default=[], help="override, e.g. run.seed=3")
        p.add_argument("--no-adopted", action="store_true",
                       help="ignore human-approved experiment changes in configs/adopted.yaml")
        p.add_argument("--steps", type=int, default=None)
        p.add_argument("--run", default=None, help="run id (with --resume: the life to continue)")
        p.add_argument("--resume", action="store_true")
    k = sub.add_parser("kill", help="kill switch: the life checkpoints and exits")
    k.add_argument("--run", required=True)
    k.add_argument("--runs-dir", default="runs")
    f = sub.add_parser("fork", help="copy a life's latest checkpoint into a new run")
    f.add_argument("--run", required=True)
    f.add_argument("--to", required=True)
    f.add_argument("--runs-dir", default="runs")
    a = ap.parse_args(argv)

    if a.cmd == "kill":
        runs = Path(a.runs_dir)
        target = runs / a.run
        if a.run == "latest":
            dirs = sorted((p for p in runs.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime)
            target = dirs[-1]
        from .killswitch import request

        request(target)
        print(f"kill switch set for {target.name}")
        return 0
    if a.cmd == "fork":
        from .checkpoint import fork

        d = fork(Path(a.runs_dir) / a.run, Path(a.runs_dir) / a.to)
        print(f"forked {a.run} -> {a.to} ({d.name}); continue with: life --run {a.to} --resume")
        return 0

    from .approval import adopted_overrides

    adopted = [] if a.no_adopted else adopted_overrides()
    cfg = load_config(a.config, [*adopted, *a.set])
    if adopted:
        print(f"applying human-approved overrides from configs/adopted.yaml: {adopted}")
    if a.cmd == "random":
        run_dir = Path(cfg.run.runs_dir) / (a.run or time.strftime("random-%Y%m%d-%H%M%S"))
        from .random_life import run_random

        log = run_random(cfg, a.steps or 2000, run_dir)
        print(f"random life finished: {run_dir}")
        log.close()
        return 0
    if a.cmd == "childhood":
        upd = {"mode": "childhood", "time_multiplier": 0.0, "dashboard": False}
        if not any(s.startswith("run.n_worlds") for s in a.set):
            upd["n_worlds"] = 4
        cfg = cfg.model_copy(update={"run": cfg.run.model_copy(update=upd)})
    return _life_loop(cfg, a.run, a.resume, a.steps)


if __name__ == "__main__":
    sys.exit(main())
