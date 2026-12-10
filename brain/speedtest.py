"""Measure childhood-mode speed (steps per second) for a few settings on this machine."""

from __future__ import annotations

import tempfile
import time
from typing import Any

from . import compute
from .config import Config, config_with


def run_speedtest(cfg: Config, worlds: list[int], parallel: list[str], seconds: float,
                  warmup_steps: int) -> list[dict[str, Any]]:
    from .runtime import Life

    rows = []
    for B in worlds:
        for par in parallel:
            c = config_with(cfg, **{"run.runs_dir": tempfile.mkdtemp(prefix="mind-speed-"), "run.n_worlds": B,
                                    "run.mode": "childhood", "run.time_multiplier": 0.0, "run.dashboard": False,
                                    "run.checkpoint_every_min": 1e9, "run.milestone_every_steps": None,
                                    "world.parallel": par, "train.warmup_steps": min(cfg.train.warmup_steps, 200),
                                    "curriculum.enabled": False})
            life = Life(c, run_id="speed")
            life.run(warmup_steps)
            u0 = getattr(life.agent, "updates", 0)
            s0, t0 = life.step, time.time()
            while time.time() - t0 < seconds:
                life.run(20)
            wall = time.time() - t0
            n = life.step - s0
            row: dict[str, Any] = {"bodies": B, "parallel": par, "seconds": round(wall, 1), "steps": n,
                                   "steps_per_s": round(n / wall, 2), "body_steps_per_s": round(B * n / wall, 2),
                                   "updates_per_s": round((getattr(life.agent, "updates", 0) - u0) / wall, 2),
                                   "params": life.agent.n_params(), "gpu": compute.gpu_name()}
            row.update({k.split("/")[1]: round(v, 1) for k, v in life.compute_stats().items()
                        if k.startswith("compute/") and ("gpu" in k or "ram_rss" in k)})
            life.close()
            rows.append(row)
    return rows
