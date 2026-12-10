"""The continuous life loop. Nobody prompts it: it senses, acts, learns, sleeps, forever.

One brain, B bodies (B = run.n_worlds; B > 1 in childhood mode). Weights are shared;
drives, clocks and recurrent state are per body.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from bridge.schema import OBS_KEYS, Action, load_schema

from . import checkpoint, killswitch
from .agent import Agent, NullAgent, Transition
from .brainstem import INHIBITABLE, Brainstem
from .clocks import Clocks
from .config import Config
from .curriculum import Curriculum
from .drives import IDX, NAMES, DriveInputs, Drives
from .env import Env, InProcessEnv, make_env
from .governor import Governor
from .logdb import LifeLog
from .seeding import seed_everything
from .selfmodel import TRAITS, SelfModel
from .vision_quality import VisionMonitor
from .vision_quality import label as vision_label

SYLLABLES: list[str] = load_schema()["syllables"]

INTERO = ("energy", "hydration", "body_temp", "damage", "sleep_pressure", "asleep")


def stack_obs(obs_list: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    return {k: np.stack([o[k] for o in obs_list]) for k in OBS_KEYS if k in obs_list[0]}


def make_agent(cfg: Config, B: int) -> Agent:
    if not cfg.train.enabled:
        return NullAgent(B)
    try:
        from .learner import LearningAgent
    except ImportError:
        return NullAgent(B)
    return LearningAgent(cfg, B)


class Life:
    def __init__(self, cfg: Config, run_id: str | None = None, resume: bool = False,
                 envs: list[Env] | None = None, agent: Agent | None = None):
        self.cfg = cfg
        self.B = cfg.run.n_worlds
        self.dt = cfg.world.dt
        rid = run_id or cfg.run.run_id or time.strftime(f"{cfg.run.mode}-%Y%m%d-%H%M%S")
        self.run_id = rid
        self.run_dir = Path(cfg.run.runs_dir) / rid
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.rng = seed_everything(cfg.run.seed)
        self.log = LifeLog(self.run_dir / "life.sqlite")
        self.envs: list[Env] = envs or [make_env(cfg) for _ in range(self.B)]
        self.drives = Drives(cfg.drives, self.B)
        self.brainstem = Brainstem(cfg.brainstem, self.B, self.rng)
        self.clocks = Clocks(self.B, cfg.world.day_length_s, self.rng)
        self.governor = Governor(cfg.governor, cfg.model)
        self.agent: Agent = agent or make_agent(cfg, self.B)
        self.governor.check_params(self.agent.n_params())
        self.step = 0
        self.kill_event = threading.Event()
        self.paused = threading.Event()
        self.lock = threading.Lock()
        self.snapshot: dict[str, Any] = {}
        self.recent_events: deque[dict[str, Any]] = deque(maxlen=200)
        self.deaths: list[dict[str, Any]] = []
        self.birth_world_t = np.zeros(self.B)
        self.sleep_start: list[dict[str, Any] | None] = [None] * self.B
        self.surprise_ema = np.zeros(self.B, np.float32)
        self.last_ckpt = time.time()
        self.achieved_multiplier = 0.0
        self.caregiver_queue: deque[tuple[int, str, dict]] = deque()
        self.learn = True  # False in evaluation: act and record, but no gradient updates
        self.curriculum = Curriculum(cfg.curriculum)
        self.selfmodel = SelfModel(cfg.selfmodel, self.B)
        self.vision = VisionMonitor(cfg.vision.dark_threshold, cfg.vision.day_light)

        resumed = checkpoint.latest(self.run_dir) if resume else None
        if resumed is not None:
            self._restore(resumed)
        else:
            self.obs = [e.reset(cfg.run.seed + i) for i, e in enumerate(self.envs)]
            self.birth_world_t = np.array([o["time"][0] for o in self.obs], np.float64)
            self.log.insert("runs", {"run_id": rid, "created_real": time.time(),
                                     "parent": self._parent(), "config": cfg.model_dump_json(),
                                     "notes": f"mode={cfg.run.mode} B={self.B}"})
            self.log.note("birth", f"life {rid} begins with {self.B} body(ies); brain params="
                                   f"{self.agent.n_params()}")
            if cfg.curriculum.enabled:
                self.curriculum.apply(self.envs, regenerate=self.curriculum.current.level != cfg.world.level)

    def _parent(self) -> str | None:
        p = self.run_dir / "PARENT"
        return p.read_text() if p.exists() else None

    # ------------------------------------------------------------------ persistence
    def _state(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "B": self.B, "drives": self.drives.state_dict(),
                "brainstem": self.brainstem.state_dict(), "clocks": self.clocks.state_dict(),
                "rng": self.rng.bit_generator.state, "deaths": self.deaths,
                "birth_world_t": self.birth_world_t.tolist(), "time_multiplier": self.cfg.run.time_multiplier,
                "curriculum": self.curriculum.state_dict(), "selfmodel": self.selfmodel.state_dict(),
                "vision": self.vision.state_dict()}

    def save_checkpoint(self) -> Path:
        inproc = all(isinstance(e, InProcessEnv) for e in self.envs)
        envs = self.envs if inproc else None
        self.log.flush()
        d = checkpoint.save(self.run_dir, self.step, self._state(), self.agent, envs)  # type: ignore[arg-type]
        self.last_ckpt = time.time()
        self.log.note("checkpoint", f"saved {d.name}")
        return d

    def _restore(self, d: Path) -> None:
        st = checkpoint.load_state(d)
        self.step = int(st["step"])
        self.drives.load_state_dict(st["drives"])
        self.brainstem.load_state_dict(st["brainstem"])
        self.clocks.load_state_dict(st["clocks"])
        self.rng.bit_generator.state = st["rng"]
        self.deaths = st["deaths"]
        self.birth_world_t = np.asarray(st["birth_world_t"], np.float64)
        if "curriculum" in st:
            self.curriculum.load_state_dict(st["curriculum"])
        if "selfmodel" in st:
            self.selfmodel.load_state_dict(st["selfmodel"])
        if "vision" in st:
            self.vision.load_state_dict(st["vision"])
        self.agent.load(d)
        worlds = checkpoint.load_worlds(d)
        if worlds is not None and all(isinstance(e, InProcessEnv) for e in self.envs):
            for e, w in zip(self.envs, worlds):
                e.world = w  # type: ignore[attr-defined]
            self.obs = [w._observe() for w in worlds]
        else:
            self.obs = [e.reset(self.cfg.run.seed + i) for i, e in enumerate(self.envs)]
        gap = time.time() - float(st["saved_real_t"])
        self.clocks.wake_from_blackout(gap)
        self.log.note("blackout", f"resumed from {d.name} after a gap of {gap:.1f} s")
        self.log.event("blackout", {"gap_real_s": gap, "checkpoint": d.name})

    # ------------------------------------------------------------------ control (thread-safe)
    def kill(self) -> None:
        self.kill_event.set()

    def caregiver(self, body: int, action: str, args: dict | None = None) -> None:
        self.caregiver_queue.append((body, action, args or {}))

    # ------------------------------------------------------------------ main loop
    def run(self, max_steps: int | None = None) -> str:
        max_steps = max_steps if max_steps is not None else self.cfg.run.max_steps
        start_step, t0 = self.step, time.time()
        world_t0 = float(np.mean([o["time"][0] for o in self.obs]))
        reason = "max_steps"
        try:
            while max_steps is None or self.step - start_step < max_steps:
                if self.kill_event.is_set() or (self.step % 10 == 0 and killswitch.requested(self.run_dir)):
                    reason = "killed"
                    break
                if self.governor.out_of_time():
                    reason = "out_of_time"
                    break
                if self.paused.is_set():
                    time.sleep(0.05)
                    continue
                outcome = self.tick()
                if outcome is not None:
                    reason = outcome
                    break
                self._pace(t0, start_step)
                if (time.time() - self.last_ckpt) / 60.0 >= self.cfg.run.checkpoint_every_min:
                    self.save_checkpoint()
        finally:
            wall = time.time() - t0
            world = float(np.mean([o["time"][0] for o in self.obs])) - world_t0
            self.achieved_multiplier = world / max(wall, 1e-9)
            self.log.note("stop", f"reason={reason} steps={self.step - start_step} wall={wall:.1f}s "
                                  f"multiplier={self.achieved_multiplier:.2f}")
            self.save_checkpoint()
            if reason == "killed":
                killswitch.clear(self.run_dir)
            self.log.flush()
        return reason

    def _pace(self, t0: float, start_step: int) -> None:
        m = self.cfg.run.time_multiplier
        if self.cfg.run.mode != "life" or m <= 0:
            return
        target = (self.step - start_step) * self.dt / m
        ahead = target - (time.time() - t0)
        if ahead > 0:
            time.sleep(ahead)

    def tick(self) -> str | None:
        """One control step for all bodies. Returns a stop reason or None."""
        cfg, B, dt = self.cfg, self.B, self.dt
        while self.caregiver_queue:
            b, act, args = self.caregiver_queue.popleft()
            self.envs[b].command("caregiver", dict(args, action=act))
        ob = stack_obs(self.obs)
        tfeat = self.clocks.features()
        out = self.agent.act(ob, self.drives.x, tfeat)
        prop, ract, vocal_r, sleep_r = self.brainstem.propose(ob, self.drives.x, dt)
        a, w = self.brainstem.blend(out.cont, prop, ract)
        vocal = np.where(vocal_r > 0, vocal_r, out.vocal)
        sleep = np.maximum(sleep_r, out.sleep)

        if cfg.brainstem.inhibition and self.step % max(cfg.brainstem.inhibition_eval_every, 1) == 0:
            bs = self.brainstem
            ov = {r: bs.reflex_override(r, prop) for r in INHIBITABLE if bs.enabled(r)}
            active = {r: ract[r] >= cfg.brainstem.competence_active for r in ov}
            outcomes = self.agent.competence_probe(ov, active)
            if outcomes:
                bs.update_competence(outcomes)

        new_obs = [e.step(Action(a[i], int(vocal[i]), int(sleep[i]))) for i, e in enumerate(self.envs)]
        nob = stack_obs(new_obs)
        terminal = np.array([bool(o.get("terminal", False)) for o in new_obs])

        info = out.info
        surprise = np.asarray(info.get("surprise", np.zeros(B)), np.float32)
        progress = np.asarray(info.get("progress", np.zeros(B)), np.float32)
        self.surprise_ema += 0.05 * (surprise - self.surprise_ema)
        gentle = nob["touch"][:, 6]
        asleep = nob["intero"][:, 5]
        reward = self.drives.update(nob["intero"], DriveInputs(
            loudness=nob["audio_dir"][:, 2], surprise=surprise, progress=progress,
            caregiver_touch=gentle, caregiver_voice=np.zeros(B, np.float32), asleep=asleep,
            self_vocal=(vocal > 0).astype(np.float32)), dt)
        if cfg.vision.enabled:
            br, code, _ = vision_label(nob, cfg.vision.dark_threshold, cfg.vision.blank_std, terminal)
            light = np.array([o.get("debug", {}).get("light", np.nan) for o in new_obs], np.float32)
            self.vision.update(br, code, asleep, nob.get("eyes_closed"),
                               None if np.isnan(light).any() else light)
        if cfg.neuromod.enabled:
            reward = reward + cfg.neuromod.social_reward_gain * gentle * self.drives["social_need"] * dt
        gamma = cfg.neuromod.gamma_max
        reward = np.where(terminal, reward + self.drives.death_reward(gamma, dt), reward).astype(np.float32)
        boredom = np.clip(1.0 - 3.0 * self.surprise_ema - self.drives["arousal"], 0, 1)
        self.clocks.tick(nob, dt, self.drives["arousal"], boredom)

        self.agent.observe(Transition(obs=ob, action=a, vocal=vocal, sleep=sleep, reward=reward,
                                      terminal=terminal, drives=self.drives.x.copy(), tfeat=tfeat,
                                      world_t=nob["time"][:, 0].copy(), real_t=time.time(),
                                      reflex_weight=w, next_obs=nob))
        train_metrics = self.agent.train(self.governor, asleep > 0.5) if self.learn else {}
        social = (gentle > 0) | (nob["audio_dir"][:, 2] > cfg.language.loud_threshold)
        self.selfmodel.tick(self.step, nob["time"][:, 0], a, vocal, self.drives.x, asleep, social, surprise,
                            [o.get("events", []) for o in new_obs], info)

        self.step += 1
        self.log.set_clock(self.step, float(nob["time"][0, 0]))
        stop = self._bookkeeping(new_obs, nob, reward, terminal, w, info, train_metrics)
        self.obs = new_obs
        return stop

    # ------------------------------------------------------------------ logging, sleep, death
    def _bookkeeping(self, new_obs, nob, reward, terminal, w, info, train_metrics) -> str | None:
        cfg = self.cfg
        for b, o in enumerate(new_obs):
            for e in o.get("events", []):
                self.log.event(e["type"], e, body=b)
                self.recent_events.append(dict(e, body=b, step=self.step))
            self._track_sleep(b, o)
        if self.step % cfg.run.metrics_every == 0:
            L = self.log
            for i, n in enumerate(NAMES):
                L.scalar(f"drives/{n}", float(self.drives.x[:, i].mean()))
            for i, n in enumerate(INTERO):
                L.scalar(f"intero/{n}", float(nob["intero"][:, i].mean()))
            L.scalar("reward/total", float(reward.mean()))
            L.scalar("brainstem/blend", self.brainstem.mean_blend())
            L.scalar("brainstem/competence", self.brainstem.competence)
            for r in INHIBITABLE:
                L.scalar(f"brainstem/beta/{r}", self.brainstem.beta[r])
                L.scalar(f"brainstem/competence/{r}", self.brainstem.effective_competence(r))
            if cfg.vision.enabled:
                L.scalars(self.vision.metrics())
            slot_sim = getattr(self.agent, "slot_similarity", None)
            if slot_sim is not None and slot_sim() is not None:
                L.scalar("ws/slot_sim", float(slot_sim()))
            L.scalar("brainstem/reflex_weight", float(w.mean()))
            L.scalar("time/felt_rate", float(self.clocks.felt_rate.mean()))
            L.scalar("time/circ_phase", float(self.clocks.phase[0]))
            for k, v in info.items():
                L.scalar(f"agent/{k}", float(np.mean(v)))
            L.scalars(train_metrics)
            L.scalars(self.governor.stats())
            L.scalar("curriculum/stage", float(self.curriculum.stage))
            if cfg.selfmodel.enabled:
                for k, v in self.selfmodel.traits().items():
                    if v is not None and k in TRAITS:
                        L.scalar(f"self/temperament/{k}", v)
                L.scalar("self/body_err", float(np.mean(self.selfmodel.body_err)))
                L.scalar("self/intero_err", float(np.mean(self.selfmodel.intero_err)))
        for rec in getattr(self.agent, "pop_daydreams", list)():
            self.log.insert("daydreams", rec)
        inner: list[dict[str, Any]] = getattr(self.agent, "pop_inner_voice", list)()
        if inner:
            now = time.time()
            self.log.insert_many("inner_voice", [dict(r, real_t=now, syllable=SYLLABLES[r["token"] - 1])
                                                 for r in inner])
        self.log.insert_many("episodes", self.selfmodel.pop_episodes())
        if self.step % cfg.run.snapshot_every == 0:
            self._snapshot(new_obs, nob, reward, w, info)
        if (cfg.curriculum.enabled and self.learn and self.step > 0
                and self.step % cfg.curriculum.check_every_steps == 0):
            self.curriculum.check(self)

        stop: str | None = None
        for b in np.nonzero(terminal)[0]:
            ev: dict[str, Any] = next((e for e in new_obs[b].get("events", []) if e["type"] == "died"), {})
            lifespan = float(nob["time"][b, 0] - self.birth_world_t[b])
            rec = {"body": int(b), "step": self.step, "cause": ev.get("cause", "?"),
                   "world_t": float(nob["time"][b, 0]), "lifespan_world_s": lifespan}
            self.deaths.append(rec)
            self.log.note("death", f"body {b} died ({rec['cause']}) after {lifespan:.0f} world-s")
            self.log.scalar("life/lifespan_world_s", lifespan)
            policy = cfg.run.on_death
            if policy == "rebirth":
                self.envs[b].command("respawn")
                self.drives.reset_body(int(b))
                self.brainstem.reset_body(int(b))
                self.clocks.reset_body(int(b))
                self.agent.reset_body(int(b))
                self.birth_world_t[b] = nob["time"][b, 0]
                self.log.note("birth", f"body {b} reborn; brain and memories carried over")
            else:
                stop = "death_stop" if policy == "stop" else "new_life"
        return stop

    def _track_sleep(self, b: int, o: dict[str, Any]) -> None:
        asleep = o["intero"][5] > 0.5
        cur = self.sleep_start[b]
        if asleep and cur is None:
            self.sleep_start[b] = {"step": self.step, "world_t": float(o["time"][0]), "real_t": time.time()}
        elif not asleep and cur is not None:
            rec: dict[str, Any] = getattr(self.agent, "pop_sleep_record", lambda b: {})(b)
            self.log.insert("sleeps", {
                "body": b, "start_step": cur["step"], "end_step": self.step,
                "start_world_t": cur["world_t"], "end_world_t": float(o["time"][0]),
                "start_real_t": cur["real_t"], "end_real_t": time.time(),
                "updates": rec.get("updates", 0), "wm_loss_before": rec.get("wm_loss_before"),
                "wm_loss_after": rec.get("wm_loss_after"), "pruned": rec.get("pruned", 0),
                "dreams": rec.get("dreams", 0), "data": rec})
            self.sleep_start[b] = None

    def _snapshot(self, new_obs, nob, reward, w, info) -> None:
        snap = {
            "run_id": self.run_id, "step": self.step, "real_t": time.time(),
            "world_t": nob["time"][:, 0].tolist(), "mode": self.cfg.run.mode,
            "time_multiplier": self.cfg.run.time_multiplier,
            "vision": nob["vision"][0], "audio": nob["audio_spec"][0].tolist(),
            "touch": nob["touch"][0].tolist(), "intero": nob["intero"][0].tolist(),
            "drives": {n: float(self.drives.x[0, IDX[n]]) for n in NAMES},
            "reward": float(reward[0]), "blend": self.brainstem.mean_blend(),
            "beta": dict(self.brainstem.beta),
            "competence": {r: self.brainstem.effective_competence(r) for r in INHIBITABLE},
            "competence_raw": dict(self.brainstem.competence_r), "competence_evals": dict(self.brainstem.evals_r),
            "vision_quality": self.vision.current(),
            "reflexes": {k: float(v[0]) for k, v in self.brainstem.last_activation.items()},
            "time_features": self.clocks.features()[0].tolist(),
            "felt_rate": float(self.clocks.felt_rate[0]),
            "info": {k: float(np.asarray(v)[0]) for k, v in info.items()},
            "deaths": self.deaths[-20:], "events": list(self.recent_events)[-30:],
            "debug": new_obs[0].get("debug", {}), "paused": self.paused.is_set(),
            "agent": self.agent.snapshot(),
        }
        with self.lock:
            self.snapshot = snap

    def close(self) -> None:
        for e in self.envs:
            e.close()
        self.log.close()
