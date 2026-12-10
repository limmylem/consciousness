"""Developmental benchmarks (immutable core: the self-improvement loop may not edit this file).

Two kinds:
* log benchmarks read a life's SQLite log (reflex integration, time awareness, stability);
* scenario benchmarks load the life's latest weights into a fresh single-body brain, set up a
  scripted situation in a new world with a fixed seed, and measure behaviour or surprise.
  No learning happens during a scenario (weights frozen; the retrieval index still records).

Each returns {"score": float | None, "passed": bool | None, ...details}. Thresholds live in
configs/benchmarks.yaml. Scores are reported as measured; a failing benchmark is a result.
"""

from __future__ import annotations

import json
import math
import sqlite3
import tempfile
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from brain import checkpoint
from brain.config import Config, config_with
from brain.memory import encode_action
from brain.runtime import Life, stack_obs
from bridge.schema import Action

Result = dict[str, Any]


# ---------------------------------------------------------------------------- harness
class Harness:
    """Builds evaluation lives that share the weights of a trained life (or a newborn brain)."""

    def __init__(self, cfg: Config, run_dir: Path | None, workdir: Path | None = None):
        self.cfg = config_with(cfg, **{"run.n_worlds": 1, "run.mode": "childhood", "run.time_multiplier": 0.0,
                                        "run.dashboard": False, "memory.capacity": 4000,
                                        "memory.index_capacity": 4000, "run.checkpoint_every_min": 1e9,
                                        "brainstem.inhibition": False,
                                        "curriculum.enabled": False})  # beta frozen at the life's value
        self.run_dir = run_dir
        self.ckpt = checkpoint.latest(run_dir) if run_dir is not None else None
        self.workdir = workdir or Path(tempfile.mkdtemp(prefix="mind-eval-"))

    def life(self, seed: int, **overrides: Any) -> Life:
        c = config_with(self.cfg, **{"run.seed": seed, "run.runs_dir": str(self.workdir), **overrides})
        life = Life(c, run_id=f"eval-{uuid.uuid4().hex[:8]}")
        life.learn = False
        if self.ckpt is not None:
            load_weights(life.agent, self.ckpt)
            st = checkpoint.load_state(self.ckpt)["brainstem"]
            life.brainstem.beta = dict(st["beta"])
            life.brainstem.competence = float(st["competence"])
        return life


def load_weights(agent: Any, ckpt: Path) -> None:
    """Networks and semantic/retrieval memory only (not per-body state or the replay buffer)."""
    if not hasattr(agent, "MODULE_NAMES"):
        return
    d = torch.load(ckpt / "brain.pt", map_location=agent.device, weights_only=False)
    for k, mod in zip(agent.MODULE_NAMES, agent.modules()):
        mod.load_state_dict(d["nets"][k])
    agent.index.load_state_dict(d["index"])
    agent.concepts.load_state_dict(d["concepts"])
    agent.updates = int(d["state"]["updates"])
    (agent.surprise_mean.value, agent.loss_fast.value, agent.loss_slow.value,
     agent.intr_scale.value, agent.ret_scale.value) = d["state"]["ema"]


def _world(life: Life) -> Any:
    return life.envs[0].world  # type: ignore[attr-defined]  # scenarios need the in-process world


def passive_step(life: Life, action: Action | None = None) -> dict[str, np.ndarray]:
    """Perceive and update the latent state, but execute a scripted action (for looking tasks)."""
    ob = stack_obs(life.obs)
    out = life.agent.act(ob, life.drives.x, life.clocks.features())
    a = action or Action.zero()
    life.obs = [life.envs[0].step(a)]
    nob = stack_obs(life.obs)
    life.clocks.tick(nob, life.dt, life.drives["arousal"], np.zeros(1))
    agent: Any = life.agent
    if hasattr(agent, "prev_action"):
        agent.prev_action = agent._t(encode_action(a.cont[None], np.array([a.vocal]),
                                                             np.array([a.sleep])))
        agent.first[:] = False
    return out.info


def _surprise(info: dict[str, np.ndarray]) -> float:
    return float(np.asarray(info.get("surprise_kl", info.get("surprise", [0.0])))[0])


def _turn(v: float) -> Action:
    return Action(np.array([0, v, 0, 0, 0, 0, 0], np.float32))


# ---------------------------------------------------------------------------- log benchmarks
def _db(run_dir: Path) -> sqlite3.Connection:
    return sqlite3.connect(str(run_dir / "life.sqlite"))


def reflex_integration(run_dir: Path, thr: dict) -> Result:
    db = _db(run_dir)
    rows = db.execute("SELECT value FROM metrics WHERE name='brainstem/blend' ORDER BY step").fetchall()
    if len(rows) < 10:
        return {"score": None, "passed": None, "note": "not enough log"}
    v = np.array([r[0] for r in rows])
    k = max(1, len(v) // 10)
    first, last = float(v[:k].mean()), float(v[-k:].mean())
    return {"score": last, "passed": bool(last <= thr["max_final_blend"] and last < first),
            "first": first, "last": last}


def time_awareness(run_dir: Path, thr: dict, day_length_s: float) -> Result:
    """Do sleep onsets cluster at a consistent time of day, and is it night?"""
    db = _db(run_dir)
    ts = [r[0] for r in db.execute("SELECT world_t FROM events WHERE type='fell_asleep'").fetchall()]
    if len(ts) < 4:
        return {"score": None, "passed": None, "note": f"only {len(ts)} sleep onsets"}
    ph = 2 * np.pi * (np.array(ts) / day_length_s % 1.0)
    R = float(np.abs(np.exp(1j * ph).mean()))
    mean_phase = float((np.angle(np.exp(1j * ph).mean()) / (2 * np.pi)) % 1.0)
    night = mean_phase > 0.75 or mean_phase < 0.25
    return {"score": R, "passed": bool(thr["min_concentration"] <= R and night), "mean_phase": mean_phase,
            "n": len(ts), "note": "interval timing not yet tested"}


def stability(run_dir: Path, thr: dict) -> Result:
    from evals.summary import summarise

    s = summarise(run_dir)
    db = _db(run_dir)
    lo, hi = db.execute("SELECT MIN(value), MAX(value) FROM metrics WHERE name LIKE 'drives/%'").fetchone()
    nan = db.execute("SELECT COUNT(*) FROM metrics WHERE value != value").fetchone()[0]
    in_range = lo is not None and lo >= 0 and hi <= 1
    ok = in_range and nan == 0 and s["deaths_per_body_hour"] <= thr["max_deaths_per_body_hour"]
    return {"score": s["deaths_per_body_hour"], "passed": bool(ok), "drives_in_range": bool(in_range),
            "nan_metrics": nan, "deaths": s["deaths"], "body_hours": s["body_world_hours"]}


# ---------------------------------------------------------------------------- scenario benchmarks
def foraging(h: Harness, seed: int, thr: dict) -> Result:
    life = h.life(seed, **{"world.caregiver": False})
    w = _world(life)
    rng = np.random.default_rng(seed)
    bush = w.layout.bushes[0]
    ang = rng.uniform(0, 2 * np.pi)
    w.command("teleport", {"pos": (bush + 4.0 * np.array([np.cos(ang), np.sin(ang)])).tolist(),
                           "heading": float(rng.uniform(-np.pi, np.pi))})
    w.command("set_physiology", {"energy": 0.3, "hydration": 0.9, "sleep_pressure": 0.1})
    life.obs = [w._observe()]
    steps = thr["steps"]
    ate_at = None
    for i in range(steps):
        life.tick()
        if any(e["type"] == "ate" for e in life.obs[0]["events"]):
            ate_at = i
            break
    life.close()
    return {"score": 1.0 if ate_at is not None else 0.0, "steps_to_eat": ate_at}


def object_permanence(h: Harness, seed: int, thr: dict) -> Result:
    """Violation of expectation: look at a ball, look away, look back. In the 'vanish' condition
    the ball was removed while out of sight. Surprise at look-back should be higher when it vanished."""
    out = {}
    for cond in ("stays", "vanishes"):
        life = h.life(seed, **{"world.caregiver": False, "world.weather": False})
        w = _world(life)
        w.command("teleport", {"pos": [6.0, 9.0], "heading": 0.0, "pitch": -0.15})
        oid = w.command("spawn", {"kind": "ball", "pos": [7.5, 9.0], "radius": 0.2, "height": 0.35})["oid"]
        life.obs = [w._observe()]
        for _ in range(8):
            passive_step(life)
        for _ in range(6):
            passive_step(life, _turn(1.0))
        for _ in range(6):
            passive_step(life)
        if cond == "vanishes":
            w.command("hide_object", {"oid": oid})
        for _ in range(6):
            passive_step(life, _turn(-1.0))
        s = [_surprise(passive_step(life)) for _ in range(3)]
        out[cond] = float(np.mean(s))
        life.close()
    diff = out["vanishes"] - out["stays"]
    return {"score": diff, "stays": out["stays"], "vanishes": out["vanishes"]}


def causal_prediction(h: Harness, seed: int, thr: dict) -> Result:
    """Open-loop prediction of a rolling ball vs. a 'nothing changes' baseline (copy last frame)."""
    life = h.life(seed, **{"world.caregiver": False, "world.weather": False})
    agent: Any = life.agent
    if not hasattr(agent, "dec"):
        life.close()
        return {"score": None, "note": "no world model"}
    w = _world(life)
    w.command("teleport", {"pos": [20.0, 20.0], "heading": 0.0, "pitch": -0.1})
    rng = np.random.default_rng(seed)
    oid = w.command("spawn", {"kind": "ball", "pos": [22.5, 19.0], "radius": 0.2, "height": 0.35})["oid"]
    life.obs = [w._observe()]
    for _ in range(6):
        passive_step(life)
    w.command("move_object", {"oid": oid, "pos": [22.5, 19.0], "vel": [0.0, float(rng.uniform(1.5, 2.5))]})
    passive_step(life)
    K = thr["horizon"]
    hcur, zcur = agent.h.clone(), agent.z.clone()
    last = life.obs[0]["vision"].astype(np.float32) / 255.0
    preds, actual = [], []
    with torch.no_grad():
        a0 = agent._t(encode_action(np.zeros((1, 7), np.float32), np.zeros(1), np.zeros(1)))
        for _ in range(K):
            hcur, prior = agent.rssm.img_step(hcur, zcur, a0)
            zcur = prior.mean
            img = agent.dec.vision(torch.cat([hcur, zcur], -1))[0].movedim(0, -1).add(0.5).clamp(0, 1)
            preds.append(img.cpu().numpy())
            life.obs = [w.step(Action.zero())]
            actual.append(life.obs[0]["vision"].astype(np.float32) / 255.0)
    life.close()
    err_model = float(np.mean([(p - a) ** 2 for p, a in zip(preds, actual)]))
    err_copy = float(np.mean([(last - a) ** 2 for a in actual]))
    return {"score": 1.0 - err_model / max(err_copy, 1e-9), "err_model": err_model, "err_copy": err_copy}


def habituation(h: Harness, seed: int, thr: dict) -> Result:
    """Repeated syllable -> surprise should fall; a novel syllable -> it should rise again."""
    life = h.life(seed, **{"world.weather": False})
    w = _world(life)
    w.command("caregiver", {"action": "take_over"})
    cg = w.caregiver
    cg.pos = w.pos + w.forward() * 1.5
    life.obs = [w._observe()]
    rng = np.random.default_rng(seed)
    tok, novel = rng.choice(np.arange(1, 13), 2, replace=False)
    for _ in range(4):
        passive_step(life)
    rep = []
    for _ in range(thr["repeats"]):
        cg.say([int(tok)])
        rep.append(_surprise(passive_step(life)))
        for _ in range(3):
            passive_step(life)
    cg.say([int(novel)])
    nov = _surprise(passive_step(life))
    life.close()
    slope = float(np.polyfit(np.arange(len(rep)), rep, 1)[0])
    return {"score": -slope, "slope": slope, "first": rep[0], "last": rep[-1], "novel": nov,
            "dishabituation": nov > rep[-1]}


def memory_use(h: Harness, seed: int, thr: dict) -> Result:
    """Eat, wander off (teleported), get hungry, and find food again: is the second search faster?"""
    life = h.life(seed, **{"world.caregiver": False})
    w = _world(life)
    times = []
    for _trial in range(2):
        w.command("teleport", {"pos": [16.0, 20.0], "heading": 0.0})
        w.command("set_physiology", {"energy": 0.3, "hydration": 0.9, "sleep_pressure": 0.1})
        life.obs = [w._observe()]
        t_eat = thr["steps"]
        for i in range(thr["steps"]):
            life.tick()
            if any(e["type"] == "ate" for e in life.obs[0]["events"]):
                t_eat = i
                break
        times.append(t_eat)
        for _ in range(thr["delay"]):
            passive_step(life)
    life.close()
    return {"score": float(times[0] - times[1]), "first": times[0], "second": times[1]}


def social_following(h: Harness, seed: int, thr: dict) -> Result:
    """The caregiver points to one side; does the body turn toward the pointed side?"""
    correct = 0
    trials = 4
    for k in range(trials):
        life = h.life(seed * 10 + k, **{"world.weather": False})
        w = _world(life)
        w.command("caregiver", {"action": "take_over"})
        w.command("teleport", {"pos": [20.0, 20.0], "heading": 0.0})
        cg = w.caregiver
        cg.pos = np.array([21.5, 20.0])
        side = 1.0 if k % 2 == 0 else -1.0  # +1 = agent's left
        target = np.array([20.5, 20.0 + 2.5 * side])
        w.command("spawn", {"kind": "ball", "pos": target.tolist()})
        life.obs = [w._observe()]
        h0 = w.heading
        for _ in range(thr["steps"]):
            cg.pointing, cg.gaze = target.copy(), target.copy()
            life.tick()
        dyaw = math.atan2(math.sin(w.heading - h0), math.cos(w.heading - h0))
        correct += int(np.sign(dyaw) == side)
        life.close()
    return {"score": correct / trials, "trials": trials}


WORDS = ("ball", "block", "cup", "box")  # object kinds the caregiver names (baba, bodo, kapa, boka)


def _spawn_kind(w: Any, kind: str, pos: list[float]) -> int:
    from simworld.layout import OBJECT_KINDS

    r, hgt, pal, _movable, _graspable, name = OBJECT_KINDS[kind]
    return int(w.command("spawn", {"kind": kind, "pos": pos, "radius": r, "height": hgt, "color": pal[0],
                                   "name": name})["oid"])


def _quiet_scene(life: Life) -> Any:
    """Agent at (20, 20) facing +x, caregiver under script control, every toy hidden."""
    w = _world(life)
    w.command("caregiver", {"action": "take_over"})
    w.command("teleport", {"pos": [20.0, 20.0], "heading": 0.0, "pitch": -0.2})
    for o in w.objs:
        if o.name and not o.edible:
            o.hidden = True
    w.caregiver.pos = np.array([20.0, 23.5])  # off to the side, out of the forward view
    return w


def _say(life: Life, w: Any, word: str, cg_pos: list[float]) -> list[dict[str, np.ndarray]]:
    from simworld.caregiver import word_tokens

    w.caregiver.pos = np.array(cg_pos)
    toks = word_tokens(word)
    w.command("caregiver", {"action": "say", "tokens": toks + toks})
    frames = []
    for _ in range(2 * len(toks) + 2):
        passive_step(life)
        frames.append(life.obs[0])
    return frames


def language_grounding(h: Harness, seed: int, thr: dict) -> Result:
    """Word comprehension (probe), looking at the named object, and naming (vocal choice).

    probe: for each of the four toy words, does the heard word's embedding pick out the view of
           the right toy among the four (chance 0.25)? Uses the cross-modal projections, so it
           tests the representation, not behaviour.
    look:  two toys ahead, left and right; the caregiver says one name; does the body turn
           toward it within `look_steps` (chance 0.5)? Behavioural, policy frozen.
    name:  with a toy in view, which of the four words' syllables does the vocal head prefer
           (chance about 0.25; bodo and boka share their first syllable)?
    """
    from simworld.layout import OBJECT_KINDS

    life = h.life(seed, **{"world.weather": False})
    agent: Any = life.agent
    if not hasattr(agent, "word_embedding"):
        life.close()
        return {"score": None, "note": "no learning brain"}
    w = _quiet_scene(life)
    names = [OBJECT_KINDS[k][5] for k in WORDS]
    tf = life.clocks.features()
    views, heard = [], []
    for kind, word in zip(WORDS, names):
        oid = _spawn_kind(w, kind, [21.2, 20.0])
        passive_step(life)
        passive_step(life)
        _, v = agent.word_embedding(stack_obs(life.obs), tf)
        views.append(v[0])
        frames = _say(life, w, word, [21.6, 20.6])  # caregiver beside the toy, as when naming
        loud = [f for f in frames if f["audio_dir"][2] > life.cfg.language.loud_threshold] or frames
        a, _ = agent.word_embedding(stack_obs(loud), np.repeat(tf, len(loud), 0))
        heard.append(a.mean(0))
        w.objs[oid].hidden = True
        w.caregiver.pos = np.array([20.0, 23.5])
    sim = np.stack(heard) @ np.stack(views).T
    probe = float(np.mean(sim.argmax(1) == np.arange(len(WORDS))))

    # naming: vocal preference while looking at each toy
    from simworld.caregiver import word_tokens

    naming = 0
    for i, kind in enumerate(WORDS):
        oid = _spawn_kind(w, kind, [21.2, 20.0])
        passive_step(life)
        info = passive_step(life)
        x = torch.cat([torch.cat([agent.h, agent.z], -1), agent._t(np.concatenate(
            [life.drives.x, life.clocks.features()], -1), torch.float32)], -1)
        with torch.no_grad():
            p = agent.actor.dists(x)[1].probs[0].cpu().numpy()
        scores = [np.mean([p[t] for t in word_tokens(nm)]) for nm in names]
        naming += int(int(np.argmax(scores)) == i)
        w.objs[oid].hidden = True
        del info
    life.close()

    look = 0
    trials = 4
    for k in range(trials):
        life = h.life(seed * 10 + k, **{"world.weather": False})
        w = _quiet_scene(life)
        a, b = k % len(WORDS), (k + 1) % len(WORDS)
        side = 1.0 if k % 2 == 0 else -1.0  # +1: the named toy is on the agent's left
        _spawn_kind(w, WORDS[a], [21.5, 20.0 + 1.2 * side])
        _spawn_kind(w, WORDS[b], [21.5, 20.0 - 1.2 * side])
        life.obs = [w._observe()]
        h0 = w.heading
        w.caregiver.pos = np.array([19.0, 20.0])  # behind the agent: the voice gives no direction cue
        w.command("caregiver", {"action": "say", "tokens": word_tokens(names[a]) * 2})
        for _ in range(thr.get("look_steps", 12)):
            life.tick()
        dyaw = math.atan2(math.sin(w.heading - h0), math.cos(w.heading - h0))
        look += int(np.sign(dyaw) == side)
        life.close()
    return {"score": probe, "probe": probe, "look": look / trials, "naming": naming / len(WORDS),
            "note": "score = word-to-view probe (chance 0.25); look chance 0.5; naming chance ~0.25"}


SCENARIOS: dict[str, Callable[[Harness, int, dict], Result]] = {
    "foraging": foraging, "object_permanence": object_permanence, "causal_prediction": causal_prediction,
    "habituation": habituation, "memory_use": memory_use, "social_following": social_following,
    "language_grounding": language_grounding,
}


def aggregate(name: str, results: list[Result], thr: dict) -> Result:
    scores = [r["score"] for r in results if r.get("score") is not None]
    if not scores:
        return {"name": name, "score": None, "passed": None, "replicates": results}
    m = float(np.mean(scores))
    passed = m >= thr["pass_score"]
    if name == "habituation":
        passed = passed and np.mean([r["dishabituation"] for r in results]) >= 0.5
    return {"name": name, "score": m, "passed": bool(passed), "std": float(np.std(scores)),
            "n": len(scores), "replicates": results}


def run_suite(cfg: Config, run_dir: Path | None, thresholds: dict, seeds: list[int],
              only: list[str] | None = None) -> list[Result]:
    out: list[Result] = []
    want = lambda n: only is None or n in only  # noqa: E731
    if run_dir is not None and (run_dir / "life.sqlite").exists():
        if want("reflex_integration"):
            out.append({"name": "reflex_integration", **reflex_integration(run_dir, thresholds["reflex_integration"])})
        if want("time_awareness"):
            out.append({"name": "time_awareness", **time_awareness(run_dir, thresholds["time_awareness"],
                                                                    cfg.world.day_length_s)})
        if want("stability"):
            out.append({"name": "stability", **stability(run_dir, thresholds["stability"])})
    h = Harness(cfg, run_dir)
    for name, fn in SCENARIOS.items():
        if not want(name):
            continue
        thr = thresholds.get(name, {})
        res = [fn(h, s, thr) for s in seeds]
        out.append(aggregate(name, res, thr))
    return out


def to_json(results: list[Result]) -> str:
    return json.dumps(results, default=float, indent=1)
