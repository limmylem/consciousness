"""Body benchmarks for the infant body (immutable core: the experiment loop may not edit this file).

reach_and_grasp
    The classic infant reaching paradigm: a small toy is presented, floating as if held on a stick,
    at a random place within arm's reach in front of the seated infant (seeded). An episode succeeds
    if the infant grasps the toy and holds it for `hold_s` without letting go, within `steps`
    control steps. Nothing else is in reach; the caregiver is away; no learning happens.

    The same seeded episodes are run for several controllers:
      agent          the life's brain (latest checkpoint) with its brainstem (reflexes at the life's
                     current inhibition), learning off
      reflexes_only  a brain that outputs zeros, so only the innate brainstem acts (newborn priors)
      policy_only    the life's brain with every reflex switched off
      random         uniform random actions every step (the baseline the brief names)
    The benchmark passes if the agent's success rate beats the random baseline by `margin` and a
    one-sided two-proportion z-test gives p < `alpha`, and, when the reflexes-only controller is run,
    beats it by `learning_margin`, so a pass that comes from the innate grasp reflex alone fails.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from brain.config import Config, config_with
from brain.runtime import Life
from bridge.schema import Action, load_body

Result = dict[str, Any]

EVAL_OVERRIDES = {"world.parallel": "serial", "world.caregiver": False, "world.weather": False,
                  "physiology.mortal": False,
                  "world.body.falls": False, "world.start_phase": 0.45}


def toy_positions(seed: int, n: int) -> list[tuple[float, float, float]]:
    """(forward, left, height of the toy's centre) in metres, relative to the infant's hips.
    Accepted only within 0.15-0.27 m of the nearer shoulder (reachable, not touching)."""
    rng = np.random.default_rng(seed)
    g = load_body("infant").raw["geometry"]
    out: list[tuple[float, float, float]] = []
    while len(out) < n:
        f, lft, z = rng.uniform(0.1, 0.3), rng.uniform(-0.18, 0.18), rng.uniform(0.15, 0.42)
        d = min(math.dist((f, lft, z), (0.0, s * g["shoulder_lat"], g["shoulder_h"])) for s in (1, -1))
        if 0.15 <= d <= 0.27:
            out.append((float(f), float(lft), float(z)))
    return out


def _setup(w: Any, pos: tuple[float, float, float]) -> int:
    """Clear the scene around a freshly seated infant and present one toy. Returns its oid."""
    for o in w.objs:
        if np.hypot(*(o.pos - w.pos)) < 3.0 or o.held_by is not None:
            o.hidden, o.held_by = True, None
    w.held = [None, None]
    w.command("set_posture", {"posture": "sit"})
    w.command("set_joints", {n: float(w.rest[i]) for i, n in enumerate(w.jnames) if n != "trunk_pitch"})
    w.asleep = False
    f, lft = np.array([np.cos(w.heading), np.sin(w.heading)]), np.array([-np.sin(w.heading), np.cos(w.heading)])
    xy = w.pos + f * pos[0] + lft * pos[1]
    oid = int(w.command("spawn", {"kind": "rattle", "pos": xy.tolist(), "radius": 0.04, "height": 0.1,
                                  "color": [250, 120, 40]})["oid"])
    w.objs[oid].y_base = pos[2] - 0.05
    return oid


def _held_for(held: list[bool], need: int) -> tuple[bool, int | None]:
    """Was the toy held for `need` consecutive steps? Returns (yes, step at which the hold completed)."""
    run = 0
    for t, h in enumerate(held):
        run = run + 1 if h else 0
        if run >= need:
            return True, t
    return False, None


def run_episodes(policy: Callable[[Life | None, Any, np.random.Generator], Any], life: Life | None, world: Any,
                 positions: list[tuple[float, float, float]], steps: int, hold_steps: int, seed: int) -> Result:
    """`policy(life, world, rng)` performs one control step (and returns nothing)."""
    rng = np.random.default_rng(seed + 991)
    succ, touched, grasped, times = 0, 0, 0, []
    for _ep, pos in enumerate(positions):
        oid = _setup(world, pos)
        if life is not None:
            life.obs = [world._observe()]
            life.agent.reset_body(0)
            life.brainstem.reset_body(0)
        held: list[bool] = []
        did_touch = did_grasp = False
        for _ in range(steps):
            policy(life, world, rng)
            h = oid in world.held
            held.append(h)
            did_grasp |= h
            did_touch |= h or any(world._contact(world.hands[i], world.objs[oid]) for i in (0, 1))
        ok, t = _held_for(held, hold_steps)
        succ += ok
        touched += did_touch
        grasped += did_grasp
        if ok and t is not None:
            times.append(t + 1)
    n = len(positions)
    return {"success": succ / n, "touched": touched / n, "grasped": grasped / n, "n": n,
            "mean_steps_to_hold": float(np.mean(times)) if times else None}


def _random_policy(life: Life | None, world: Any, rng: np.random.Generator) -> None:
    n = len(world.spec.cont_labels)
    world.step(Action(rng.uniform(-1, 1, n).astype(np.float32), 0, 0))


def _life_policy(life: Life | None, world: Any, rng: np.random.Generator) -> None:
    assert life is not None
    life.tick()


def _z_test(p1: float, p2: float, n: int) -> float:
    """One-sided p-value that p1 > p2 (two proportions, n episodes each)."""
    p = (p1 + p2) / 2
    se = math.sqrt(max(2 * p * (1 - p) / n, 1e-12))
    z = (p1 - p2) / se
    return 0.5 * math.erfc(z / math.sqrt(2))


def reach_and_grasp(cfg: Config, run_dir: Path | None, thr: dict, seed: int = 0,
                    controllers: tuple[str, ...] = ("agent", "reflexes_only", "policy_only", "random")) -> Result:
    """Run the benchmark. `cfg` must be an infant-body config; `run_dir` the life (None = newborn brain)."""
    from evals.benchmarks import Harness  # the immutable harness: loads weights and the life's reflex betas

    if cfg.world.body.name != "infant":
        return {"score": None, "passed": None, "note": "reach_and_grasp needs the infant body"}
    steps, hold = int(thr["steps"]), int(thr["hold_steps"])
    positions = toy_positions(seed, int(thr["episodes"]))
    base = config_with(cfg, **EVAL_OVERRIDES)
    out: Result = {"steps": steps, "hold_steps": hold, "episodes": len(positions)}
    for name in controllers:
        if name == "random":
            from simworld.world import make_world

            w = make_world(base.world, base.physiology)
            w.reset(seed)
            out[name] = run_episodes(_random_policy, None, w, positions, steps, hold, seed)
            continue
        h = Harness(base, run_dir if name != "reflexes_only" else None)
        extra: dict[str, Any] = {}
        if name == "reflexes_only":
            extra["train.enabled"] = False
        if name == "policy_only":
            extra["brainstem.enabled"] = False
        life = h.life(seed, **extra)
        try:
            out[name] = run_episodes(_life_policy, life, life.envs[0].world, positions, steps, hold, seed)  # type: ignore[attr-defined]
        finally:
            life.close()
    a = out.get("agent", {}).get("success")
    r = out.get("random", {}).get("success")
    if a is None or r is None:
        return out | {"score": a, "passed": None}
    p = _z_test(a, r, len(positions))
    passed = a - r >= float(thr["margin"]) and p < float(thr["alpha"])
    # D-045: a pass must come from learning, not from the innate priors alone. When the reflexes-only
    # controller was run, the agent must also beat it by learning_margin (a reflex-only newborn passed
    # the agent-vs-random test in the Phase 4 life).
    rf = out.get("reflexes_only", {}).get("success")
    if rf is not None:
        out["over_reflexes"] = a - rf
        passed = passed and a - rf >= float(thr.get("learning_margin", 0.0))
    out |= {"score": a - r, "p_value": p, "passed": bool(passed)}
    return out
