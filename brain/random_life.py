"""M1 closed loop: a random-action body living in the world, everything logged.

This is the baseline the learning brain replaces; it also exercises the bridge.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from bridge.schema import Action, load_body, validate_obs

from .config import Config
from .env import make_env
from .logdb import LifeLog
from .seeding import seed_everything

INTERO = ("energy", "hydration", "body_temp", "damage", "sleep_pressure", "asleep")


def run_random(cfg: Config, steps: int, run_dir: str | Path) -> LifeLog:
    rng = seed_everything(cfg.run.seed)
    env = make_env(cfg)
    log = LifeLog(Path(run_dir) / "life.sqlite")
    log.insert("runs", {"run_id": Path(run_dir).name, "created_real": time.time(),
                        "parent": None, "config": cfg.model_dump_json(), "notes": "random agent"})
    obs = env.reset(cfg.run.seed)
    body = cfg.world.body.name
    validate_obs(obs, cfg.world.image_size, cfg.world.depth, body)
    n_cont = load_body(body).n_cont
    for step in range(steps):
        a = Action(rng.uniform(-1, 1, n_cont).astype(np.float32),
                   vocal=int(rng.integers(1, 13)) if rng.random() < 0.02 else 0,
                   sleep=int(obs["intero"][4] > 0.9))
        obs = env.step(a)
        log.set_clock(step, float(obs["time"][0]))
        for e in obs.get("events", []):
            log.event(e["type"], e)
        if step % cfg.run.metrics_every == 0:
            log.scalars(dict(zip(INTERO, obs["intero"].tolist())), "intero/")
            log.scalar("audio/loudness", float(obs["audio_dir"][2]))
    env.close()
    log.flush()
    return log
