"""The continuous life loop. Nobody prompts it: it senses, acts, learns, sleeps, forever.

One brain, B bodies (B = run.n_worlds; B > 1 in childhood mode). Weights are shared;
drives, clocks and recurrent state are per body.
"""

from __future__ import annotations

import random
import signal
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from bridge.schema import OBS_KEYS, Action, load_schema

from . import checkpoint, compute, killswitch
from .agent import Agent, NullAgent, Transition
from .brainstem import INHIBITABLE, Brainstem
from .clocks import Clocks
from .config import Config
from .curriculum import Curriculum
from .drives import IDX, NAMES, DriveInputs, Drives
from .env import Env, has_world, make_envs, step_all
from .governor import Governor
from .logdb import LifeLog
from .publish import Publisher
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
        self.envs: list[Env] = envs or make_envs(cfg, self.B)
        self.drives = Drives(cfg.drives, self.B)
        self.brainstem = Brainstem(cfg.brainstem, self.B, self.rng)
        self.clocks = Clocks(self.B, cfg.world.day_length_s, self.rng)
        self.governor = Governor(cfg.governor, cfg.model)
        self.agent: Agent = agent or make_agent(cfg, self.B)
        self.governor.check_params(self.agent.n_params())
        self.step = 0
        self.kill_event = threading.Event()
        self.ckpt_event = threading.Event()
        self._next_t: float | None = None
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
        self.meta = {"run_id": rid, "seed": cfg.run.seed, "git_commit": checkpoint.git_commit(),
                     "mode": cfg.run.mode, "n_worlds": self.B}
        self.mirror: checkpoint.Mirror | None = None
        if cfg.run.mirror_dir:
            mdir = Path(cfg.run.mirror_dir) / rid
            self.mirror = checkpoint.Mirror(self.run_dir, mdir, cfg.run.keep_checkpoints, cfg.run.mirror_log_every_min)
            if resume and checkpoint.restore_from_mirror(self.run_dir, mdir):
                print(f"restored the newest checkpoint of {rid} from the mirror {mdir}")
        self.publisher: Publisher | None = None  # set by the CLI when the observatory runs (one-way)
        self.meter = compute.RateMeter()
        self.compute: dict[str, Any] = {}
        self._compute_t = 0.0
        self.last_ckpt_name: str | None = None
        self.milestone_pending: str | None = None
        self.stop_signal: str | None = None
        self.last_ckpt_seconds = 0.0
        self.resumed_from: str | None = None
        self.blackout_gap_s: float | None = None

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
                "birth_world_t": self.birth_world_t.tolist(), "time_multiplier": self.time_multiplier,
                "curriculum": self.curriculum.state_dict(), "selfmodel": self.selfmodel.state_dict(),
                "vision": self.vision.state_dict(), "meta": self.meta, "config": self.cfg.model_dump()}

    def _transient(self) -> dict[str, Any]:
        """Per-step state that JSON cannot hold; with it a resumed life continues bit-for-bit."""
        return {"obs": self.obs, "surprise_ema": self.surprise_ema, "sleep_start": self.sleep_start,
                "episodes": self.selfmodel.episodes, "np_global": np.random.get_state(),
                "py_random": random.getstate()}

    def _child_pids(self) -> list[int]:
        pool = getattr(self.envs[0], "pool", None) if self.envs else None
        return list(getattr(pool, "pids", []))

    def compute_stats(self) -> dict[str, Any]:
        target = self.cfg.run.target_steps or self.cfg.run.max_steps
        out = compute.stats(self.meter, self.step, self.B, target, self.dt, self._child_pids())
        out["compute/time_multiplier"] = self.time_multiplier
        out["ckpt/last_seconds"] = self.last_ckpt_seconds
        out["ckpt/age_s"] = time.time() - self.last_ckpt
        if self.mirror is not None:
            out.update(self.mirror.stats())
        return out

    def save_checkpoint(self, milestone: str | None = None, final: bool = False) -> Path:
        t0 = time.time()
        envs = self.envs if all(has_world(e) for e in self.envs) else None
        self.log.flush()
        d = checkpoint.save(self.run_dir, self.step, self._state(), self.agent, envs,  # type: ignore[arg-type]
                            keep=self.cfg.run.keep_checkpoints, transient=self._transient(), milestone=milestone)
        self.last_ckpt = time.time()
        self.last_ckpt_seconds = self.last_ckpt - t0
        self.last_ckpt_name = d.name
        stats = getattr(self.agent, "persist_stats", {})
        self.log.note("checkpoint", f"saved {d.name}" + (f" (milestone: {milestone})" if milestone else "")
                      + f" in {self.last_ckpt_seconds:.1f} s; replay chunks written {stats.get('chunks_written', 0)}")
        self.log.scalar("ckpt/seconds", self.last_ckpt_seconds)
        if self.mirror is not None:
            if final:
                self.mirror.wait()
            self.mirror.submit(d, force_log=final)
            if final:
                self.mirror.wait()
                if self.mirror.last_error:
                    self.log.note("mirror", f"mirror copy failed: {self.mirror.last_error}")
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
        old_commit = st.get("meta", {}).get("git_commit")
        if old_commit and old_commit != self.meta["git_commit"]:
            self.log.note("code", f"resuming a checkpoint made with {old_commit} on code {self.meta['git_commit']}")
        self.agent.load(d, store=checkpoint.ckpt_root(self.run_dir) / checkpoint.STORE)
        tr = checkpoint.load_transient(d)
        worlds = checkpoint.load_worlds(d)
        if worlds is not None and all(has_world(e) for e in self.envs):
            for e, w in zip(self.envs, worlds):
                e.world = w  # type: ignore[attr-defined]
            # the saved observation, not a fresh one: observing again would consume world rng
            self.obs = tr["obs"] if "obs" in tr else [w._observe() for w in worlds]
        else:  # a bridge world cannot be checkpointed: the body starts again in a new world
            self.obs = [e.reset(self.cfg.run.seed + i) for i, e in enumerate(self.envs)]
        if tr:
            self.surprise_ema = np.asarray(tr["surprise_ema"], np.float32)
            self.sleep_start = list(tr["sleep_start"])
            self.selfmodel.episodes = list(tr["episodes"])
            np.random.set_state(tr["np_global"])
            random.setstate(tr["py_random"])
        self.log.set_clock(self.step, float(self.obs[0]["time"][0]))
        gap = time.time() - float(st["saved_real_t"])
        self.resumed_from, self.blackout_gap_s = d.name, gap
        if self.cfg.run.blackout_signal:
            self.clocks.wake_from_blackout(gap)
        self.log.note("blackout", f"resumed from {d.name} after a gap of {gap:.1f} s"
                                  + ("" if self.cfg.run.blackout_signal else " (blackout signal off)"))
        self.log.event("blackout", {"gap_real_s": gap, "checkpoint": d.name, "signal": self.cfg.run.blackout_signal})

    # ------------------------------------------------------------------ control (thread-safe)
    def kill(self) -> None:
        self.kill_event.set()

    def request_checkpoint(self) -> None:
        """Thread-safe: the life loop saves at the next step (never while a step is half done)."""
        self.ckpt_event.set()

    @property
    def time_multiplier(self) -> float:
        m = self.cfg.run.time_multiplier
        if m is None:
            return 1.0 if self.cfg.run.mode == "life" else 0.0
        return m

    def _on_signal(self, signum: int, frame: Any) -> None:
        self.stop_signal = signal.Signals(signum).name
        self.kill_event.set()  # the loop stops at the next step and the finally-block checkpoints

    def caregiver(self, body: int, action: str, args: dict | None = None) -> None:
        self.caregiver_queue.append((body, action, args or {}))

    # ------------------------------------------------------------------ main loop
    def run(self, max_steps: int | None = None) -> str:
        max_steps = max_steps if max_steps is not None else self.cfg.run.max_steps
        start_step, t0 = self.step, time.time()
        self.meter.reset()
        world_t0 = float(np.mean([o["time"][0] for o in self.obs]))
        reason = "max_steps"
        prev_handler = None
        if self.cfg.run.handle_sigterm and threading.current_thread() is threading.main_thread():
            prev_handler = signal.signal(signal.SIGTERM, self._on_signal)
        ms = self.cfg.run.milestone_every_steps
        try:
            while max_steps is None or self.step - start_step < max_steps:
                if self.kill_event.is_set() or (self.step % 10 == 0 and killswitch.requested(self.run_dir)):
                    reason = "sigterm" if self.stop_signal == "SIGTERM" else "killed"
                    break
                if self.governor.out_of_time():
                    reason = "out_of_time"
                    break
                if self.paused.is_set():
                    self.meter.reset()
                    time.sleep(0.05)
                    continue
                outcome = self.tick()
                if outcome is not None:
                    reason = outcome
                    break
                self._pace()
                self.meter.mark(self.step)
                if ms and self.step % ms == 0:
                    self.milestone_pending = self.milestone_pending or f"step {self.step}"
                if self.milestone_pending:
                    self.save_checkpoint(milestone=self.milestone_pending)
                    self.milestone_pending = None
                elif (self.ckpt_event.is_set()
                      or (time.time() - self.last_ckpt) / 60.0 >= self.cfg.run.checkpoint_every_min):
                    self.ckpt_event.clear()
                    self.save_checkpoint()
        finally:
            wall = time.time() - t0
            world = float(np.mean([o["time"][0] for o in self.obs])) - world_t0
            self.achieved_multiplier = world / max(wall, 1e-9)
            self.log.note("stop", f"reason={reason} steps={self.step - start_step} wall={wall:.1f}s "
                                  f"multiplier={self.achieved_multiplier:.2f}")
            self.save_checkpoint(final=True)
            if reason == "killed":
                killswitch.clear(self.run_dir)
            if prev_handler is not None:
                signal.signal(signal.SIGTERM, prev_handler)
            self.log.flush()
        return reason

    def _pace(self) -> None:
        """Hold world time to `time_multiplier` x wall time (life and childhood alike).

        Paced step by step, so a speed change from the dashboard takes effect at once; after a
        stall (a long checkpoint, a pause) the life does not race to catch up."""
        m = self.time_multiplier
        if m <= 0:
            self._next_t = None
            return
        now = time.time()
        if self._next_t is None or now - self._next_t > 1.0:
            self._next_t = now
        self._next_t += self.dt / m
        ahead = self._next_t - time.time()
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

        new_obs = step_all(self.envs, [Action(a[i], int(vocal[i]), int(sleep[i])) for i in range(B)])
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
        if self.publisher is not None:
            self.publisher.maybe_publish(self, new_obs, nob)
        self.obs = new_obs
        return stop

    # ------------------------------------------------------------------ logging, sleep, death
    def _bookkeeping(self, new_obs, nob, reward, terminal, w, info, train_metrics) -> str | None:
        cfg = self.cfg
        for b, o in enumerate(new_obs):
            for e in o.get("events", []):
                self.log.event(e["type"], e, body=b)
                self.recent_events.append(dict(e, body=b, step=self.step))
            if self.publisher is not None and o.get("events"):
                self.publisher.add_events(b, self.step, o["events"])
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
            if self.publisher is not None:
                L.scalars(self.publisher.stats())
            if time.time() - self._compute_t >= 2.0:  # /proc and CUDA queries: every few seconds
                self._compute_t = time.time()
                self.compute = self.compute_stats()
                L.scalars({k: v for k, v in self.compute.items() if isinstance(v, float)})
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
            stage = self.curriculum.stage
            self.curriculum.check(self)
            if self.curriculum.stage != stage and cfg.run.milestone_on_curriculum:
                self.milestone_pending = f"curriculum stage {self.curriculum.stage}"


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
            "time_multiplier": self.time_multiplier,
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
            "compute": dict(self.compute, gpu=compute.gpu_name(), n_worlds=self.B,
                            parallel=self.cfg.world.parallel, step=self.step,
                            target_steps=self.cfg.run.target_steps or self.cfg.run.max_steps,
                            last_checkpoint=self.last_ckpt_name or self.resumed_from,
                            resumed_from=self.resumed_from, blackout_gap_s=self.blackout_gap_s,
                            mirror=None if self.mirror is None else {
                                "dir": str(self.mirror.mirror_run), "last_ok": self.mirror.last_ok,
                                "error": self.mirror.last_error, "busy": self.mirror.busy}),
        }
        with self.lock:
            self.snapshot = snap

    def close(self) -> None:
        for e in self.envs:
            e.close()
        self.log.close()
