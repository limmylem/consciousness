"""Command line entry point: `python -m brain.cli <command>`."""

from __future__ import annotations

import argparse
import json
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
        observatory = None
        oc = cfg.observatory
        if oc.enabled and (cfg.run.dashboard or oc.force):
            try:  # a separate process; the life only publishes records into its queue (one-way)
                from observatory.service import ObservatoryHandle

                from .publish import Publisher

                observatory = ObservatoryHandle(cfg, life.run_dir)
                life.publisher = Publisher(oc, observatory.queue)
                print(f"observatory: {observatory.url}"
                      + (f" (spectator: http://{oc.host}:{oc.spectator_port})" if oc.spectator_port else ""))
            except ImportError as e:
                print(f"observatory not available ({e}); pip install pillow")
        print(f"life {life.run_id} running in {life.run_dir} (mode={cfg.run.mode}, bodies={life.B})")
        reason = life.run(steps)
        print(f"stopped: {reason}; deaths so far: {len(life.deaths)}")
        if observatory is not None:
            life.publisher = None
            observatory.close()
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
        p.add_argument("--run", default=None,
                       help="run id (with --resume: the life to continue; 'latest' or none = the newest run)")
        p.add_argument("--resume", action="store_true")
    sp = sub.add_parser("speed", help="measure steps per second of childhood mode on this machine")
    sp.add_argument("--config", default="configs/default.yaml")
    sp.add_argument("--set", action="append", default=[])
    sp.add_argument("--worlds", default="4", help="comma list of body counts, e.g. 4,8")
    sp.add_argument("--parallel", default="serial,process", help="comma list: serial, process")
    sp.add_argument("--seconds", type=float, default=60.0, help="measuring time per setting")
    sp.add_argument("--warmup-steps", type=int, default=300, help="untimed steps first (learning starts)")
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
    if a.cmd == "speed":
        from .speedtest import run_speedtest

        cfg = load_config(a.config, a.set)
        for row in run_speedtest(cfg, [int(x) for x in a.worlds.split(",")], a.parallel.split(","),
                                 a.seconds, a.warmup_steps):
            print(json.dumps(row))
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
        # headless, 4 bodies, unlimited speed (run.time_multiplier=null), unless set with --set
        upd: dict = {"mode": "childhood"}
        for key, val in (("dashboard", False), ("n_worlds", 4)):
            if not any(s.startswith(f"run.{key}") for s in a.set):
                upd[key] = val
        cfg = cfg.model_copy(update={"run": cfg.run.model_copy(update=upd)})
    run_id = a.run
    if a.resume and run_id in (None, "latest"):
        from .checkpoint import latest_run

        dirs = [Path(cfg.run.runs_dir)] + ([Path(cfg.run.mirror_dir)] if cfg.run.mirror_dir else [])
        run_id = latest_run(*dirs)
        if run_id is None:
            print("nothing to resume: starting a new life")
            a.resume = False
        else:
            print(f"resuming the newest life: {run_id}")
    return _life_loop(cfg, run_id, a.resume, a.steps)


if __name__ == "__main__":
    sys.exit(main())
