"""The fallback world: a seeded 40x40 m garden-and-house simulator speaking the bridge schema."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from bridge.schema import Action

from . import audio
from .caregiver import Caregiver
from .layout import BED, CELL, DEEP, FLOOR, HOT, SHALLOW, Layout, Obj, generate

BODY_R = 0.25
MAX_SPEED = 1.5
TURN_RATE = 2.0
PITCH_MAX = 0.7  # rad
HAND_LAT = 0.15


def _wall_push(p: np.ndarray, r: float, walls: list) -> tuple[np.ndarray, bool]:
    hit = False
    for w in walls:
        e = w.b - w.a
        t = float(np.clip(np.dot(p - w.a, e) / max(np.dot(e, e), 1e-9), 0, 1))
        c = w.a + t * e
        d = p - c
        dist = float(np.hypot(*d))
        if dist < r:
            hit = True
            p = c + (d / max(dist, 1e-6)) * r
    return p, hit


def _move(p: np.ndarray, v: np.ndarray, dt: float, r: float, walls: list
          ) -> tuple[np.ndarray, np.ndarray, bool]:
    """Swept move in sub-steps no longer than r/2, so nothing tunnels through a wall.

    Returns new position, velocity with the into-wall component removed, and whether a wall was hit.
    """
    n = max(1, int(np.ceil(float(np.hypot(*v)) * dt / (0.5 * r))))
    hit_any = False
    for _ in range(n):
        q = p + v * dt / n
        q2, hit = _wall_push(q, r, walls)
        if hit:
            hit_any = True
            push = q2 - q
            nrm = push / max(float(np.hypot(*push)), 1e-9)
            v = v - min(0.0, float(np.dot(v, nrm))) * nrm
        p = q2
    return p, v, hit_any


class World:
    """One world instance with one body. `reset(seed)` then `step(action)` forever."""

    def __init__(self, cfg: Any | None = None, physiology: Any | None = None):
        from brain.config import PhysiologyCfg, WorldCfg

        self.cfg = cfg or WorldCfg()
        self.phys = physiology or PhysiologyCfg()
        from .render import Renderer

        self.renderer = Renderer(self.cfg.image_size, self.cfg.fov_deg)

    # ------------------------------------------------------------------ setup
    def reset(self, seed: int = 0) -> dict[str, Any]:
        c = self.cfg
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.layout: Layout = generate(seed, c.size_m, c.n_bushes, c.n_objects, c.level)
        self.objs: list[Obj] = self.layout.objects
        self.t = c.start_phase * c.day_length_s
        self.step_i = 0
        self.pos = self.layout.agent_start.astype(float).copy()
        self.heading = self.layout.agent_heading
        self.pitch = 0.0
        self.vel = np.zeros(2)
        self.prev_vel = np.zeros(2)
        self.yaw_rate = 0.0
        self.grip = np.zeros(2)
        self.reach = 0.0
        self.held: list[int | None] = [None, None]
        self.asleep = False
        self.sleep_t = 0.0
        # physiology, all in [0,1]; body_temp 0.5 = comfortable
        self.energy, self.hydration, self.body_temp = 0.75, 0.8, 0.5
        self.damage, self.sleep_pressure = 0.0, 0.2
        self.taste = np.zeros(4, np.float32)
        self.alive = True
        self.lives = 1
        self.terminal = False
        self._dying_t = 0.0
        self._starve_t = 0.0
        self.rain = False
        self.rain_t = 0.0
        self.sounds_now: list[audio.Sound] = []
        self._last_sounds: list[audio.Sound] = []
        self._touch = np.array([0, 0, 0, 0, 0, 0.3, 0], np.float32)
        self.last_vocal_t = -1e9
        self.bush_timer = [0.0] * len(self.layout.bushes)
        self.caregiver = Caregiver(self.layout.caregiver_home.copy(), self.layout.caregiver_home.copy()) \
            if c.caregiver else None
        for b in range(len(self.layout.bushes)):
            for _ in range(2):
                self._grow_fruit(b)
        self.events: list[dict] = []
        self.pending_events: list[dict] = []
        return self._observe()

    def _grow_fruit(self, b: int) -> None:
        n_on = sum(1 for o in self.objs if o.bush == b and o.held_by is None and not o.hidden)
        if n_on >= 3:
            return
        ang = self.rng.uniform(0, 2 * np.pi)
        p = self.layout.bushes[b] + 0.75 * np.array([np.cos(ang), np.sin(ang)])
        self.objs.append(Obj(len(self.objs), "fruit", p, 0.09, 0.14, (230, 50, 90), y_base=0.25,
                             movable=True, graspable=True, edible=True, taste="sweet", bush=b,
                             name="nana"))

    def _spawn_fruit_at(self, p: np.ndarray) -> None:
        self.objs.append(Obj(len(self.objs), "fruit", p.copy(), 0.09, 0.14, (230, 50, 90),
                             movable=True, graspable=True, edible=True, taste="sweet",
                             name="nana"))

    # ------------------------------------------------------------------ world state helpers
    def material(self, p: np.ndarray) -> int:
        n = self.layout.ground.shape[0]
        i = int(np.clip(p[0] / CELL, 0, n - 1))
        j = int(np.clip(p[1] / CELL, 0, n - 1))
        return int(self.layout.ground[i, j])

    def day_phase(self) -> float:
        return (self.t / self.cfg.day_length_s) % 1.0

    def light(self) -> float:
        # phase 0 = midnight, 0.5 = noon
        sun = 0.5 - 0.5 * np.cos(2 * np.pi * self.day_phase())
        base = float(np.clip((sun - 0.2) / 0.6, 0.0, 1.0))
        return base * (0.6 if self.rain else 1.0)

    def sky_rgb(self) -> np.ndarray:
        L = self.light()
        day = np.array([130, 180, 235], np.float32)
        night = np.array([10, 12, 30], np.float32)
        grey = np.array([120, 125, 135], np.float32)
        sky = night + (day - night) * L
        return sky * 0.6 + grey * 0.4 if self.rain else sky

    def indoors(self, p: np.ndarray) -> bool:
        x0, z0, x1, z1 = self.layout.house
        return x0 < p[0] < x1 and z0 < p[1] < z1

    def ambient_temp(self) -> float:
        if self.indoors(self.pos):
            amb = 0.5
        else:
            amb = 0.3 + 0.3 * self.light() - (0.08 if self.rain else 0.0)
        m = self.material(self.pos)
        if m == HOT:
            amb = 1.0
        elif m == DEEP:
            amb = 0.05
        elif m == SHALLOW:
            amb = min(amb, 0.3)
        elif m == BED:
            amb = 0.55
        return amb

    def forward(self) -> np.ndarray:
        return np.array([np.cos(self.heading), np.sin(self.heading)])

    def hand_pos(self, i: int) -> np.ndarray:
        f = self.forward()
        lat = np.array([-f[1], f[0]]) * (HAND_LAT if i == 0 else -HAND_LAT)
        return self.pos + f * (0.3 + 0.45 * self.reach) + lat

    def mouth_pos(self) -> np.ndarray:
        return self.pos + self.forward() * 0.28

    # ------------------------------------------------------------------ step
    def step(self, action: Action) -> dict[str, Any]:
        a = action.clipped()
        dt = self.cfg.dt
        # events raised by commands between steps (rebirth, world change) are reported now
        self.events, self.pending_events = getattr(self, "pending_events", []), []
        self._last_sounds = self.sounds_now
        self.sounds_now = []
        self.terminal = False
        if not self.alive:  # a dead body does nothing until `respawn`
            self.t += dt
            self.step_i += 1
            return self._observe()
        fwd, turn, look, gl, gr, reach, bite = (float(x) for x in a.cont)
        damage_in = 0.0

        # --- sleep state machine
        if self.asleep:
            self.sleep_t += dt
            loud_wake = any(s.loud >= 2.5 and (s.pos is None or np.hypot(*(s.pos - self.pos)) < 3.0)
                            for s in self._last_sounds)
            if (a.sleep == 0 and self.sleep_t >= self.phys.min_sleep_s) or self.damage > 0.5 \
                    or loud_wake or (self.sleep_pressure <= 0.01 and self.sleep_t >= self.phys.min_sleep_s):
                self.asleep = False
                self.events.append({"type": "woke", "slept_s": self.sleep_t})
        elif a.sleep == 1 and float(np.hypot(*self.vel)) < 0.5 \
                and self.sleep_pressure >= self.phys.min_sleep_pressure_to_sleep:
            self.asleep = True
            self.sleep_t = 0.0
            self.events.append({"type": "fell_asleep", "on_bed": self.material(self.pos) == BED})

        vocal_tok = a.vocal
        if self.asleep:
            fwd = turn = look = reach = bite = 0.0
            gl = gr = -1.0
            vocal_tok = 0  # a sleeping body makes no deliberate sound

        # --- locomotion
        self.prev_vel = self.vel.copy()
        self.yaw_rate = turn * TURN_RATE
        self.heading = float((self.heading + self.yaw_rate * dt + np.pi) % (2 * np.pi) - np.pi)
        speed = fwd * MAX_SPEED * (0.5 if fwd < 0 else 1.0)
        if self.material(self.pos) in (SHALLOW, DEEP):
            speed *= 0.5
        target_v = self.forward() * speed
        self.vel = self.vel + (target_v - self.vel) * min(1.0, 6.0 * dt)
        newp, self.vel, hit_wall = _move(self.pos, self.vel, dt, BODY_R, self.layout.walls)
        front_touch = back_touch = 0.0
        if hit_wall:
            if fwd >= 0:
                front_touch = 0.6
            else:
                back_touch = 0.6
        # collisions with objects
        for o in self.objs:
            if o.hidden or o.held_by is not None or o.kind == "fruit" and o.y_base > 0:
                continue
            d = newp - o.pos
            dist = float(np.hypot(*d))
            mind = BODY_R + o.radius
            if dist < mind:
                n = d / max(dist, 1e-6)
                along = float(np.dot(self.forward(), -n))
                if along > 0.3:
                    front_touch = max(front_touch, 0.5 + 0.5 * abs(speed) / MAX_SPEED)
                else:
                    back_touch = max(back_touch, 0.4)
                if o.sharp:
                    damage_in += 0.15
                    self.events.append({"type": "hurt", "cause": "thorn"})
                if o.movable:
                    o.vel = o.vel - n * max(0.0, float(np.dot(self.vel, -n))) * 1.2
                    o.pos = newp - n * mind
                else:
                    newp = o.pos + n * mind
        if self.caregiver is not None:
            d = newp - self.caregiver.pos
            dist = float(np.hypot(*d))
            if dist < BODY_R + 0.3:
                newp = self.caregiver.pos + d / max(dist, 1e-6) * (BODY_R + 0.3)
                front_touch = max(front_touch, 0.5)
        self.pos = np.clip(newp, 0.3, self.layout.size - 0.3)

        # --- head
        self.pitch = float(np.clip(self.pitch + look * 1.5 * dt, -PITCH_MAX, PITCH_MAX))

        # --- hands
        self.reach = float(np.clip(self.reach + reach * 2.0 * dt, 0.0, 1.0))
        for i, g in enumerate((gl, gr)):
            closing = g > 0.0
            was_closed = self.grip[i] > 0.5
            self.grip[i] = float(np.clip(self.grip[i] + (1 if closing else -1) * 4.0 * dt, 0, 1))
            hp = self.hand_pos(i)
            if self.held[i] is None and self.grip[i] > 0.5 and not was_closed:
                cand = [o for o in self.objs if o.graspable and o.held_by is None and not o.hidden
                        and np.hypot(*(o.pos - hp)) < 0.3 + o.radius]
                if cand:
                    o = min(cand, key=lambda o: np.hypot(*(o.pos - hp)))
                    o.held_by = "hand_l" if i == 0 else "hand_r"
                    o.bush = None
                    self.held[i] = o.oid
                    self.events.append({"type": "grasped", "oid": o.oid, "kind": o.kind})
            elif (hid := self.held[i]) is not None and self.grip[i] <= 0.5:
                o = self.objs[hid]
                o.held_by = None
                o.pos = hp.copy()
                o.y_base = 0.0
                o.vel = self.vel + self.forward() * max(0.0, reach) * 2.5
                self.held[i] = None
                self.events.append({"type": "released", "oid": o.oid, "kind": o.kind,
                                    "speed": float(np.hypot(*o.vel))})
            if (hid := self.held[i]) is not None:
                o = self.objs[hid]
                o.pos = hp.copy()
                o.y_base = 0.15 + 0.15 * (1 - self.reach)

        # --- mouth
        self.taste *= 0.5
        mouth_touch = 0.0
        mp = self.mouth_pos()
        if bite > 0.5 and not self.asleep:
            near_mouth = [o for o in self.objs if o.edible and not o.hidden and
                          (np.hypot(*(o.pos - mp)) < 0.25 + o.radius or
                           (o.held_by in ("hand_l", "hand_r") and self.reach < 0.35))]
            if near_mouth:
                o = near_mouth[0]
                self._consume(o)
                mouth_touch = 1.0
            elif self.material(mp) in (SHALLOW, DEEP) and self.pitch < -0.25:
                self.hydration = min(1.0, self.hydration + self.phys.drink_hydration)
                self.taste[2] = 1.0
                mouth_touch = 0.7
                self.events.append({"type": "drank"})
                self.sounds_now.append(audio.Sound(mp, 0.4, audio.NOISE_SIGS["splash"], "drink"))
            else:
                self.taste[3] = 0.5
        for o in self.objs:
            if not o.hidden and o.held_by is None and np.hypot(*(o.pos - mp)) < 0.2 + o.radius:
                mouth_touch = max(mouth_touch, 0.4)

        self._object_physics(dt)

        # --- caregiver
        cried = vocal_tok > 0
        if cried:
            self.last_vocal_t = self.t
            self.sounds_now += audio.syllable_sound([vocal_tok], self.pos.copy(), 1.5, "self")
            self.events.append({"type": "vocal", "token": vocal_tok})
        care_touch = False
        if self.caregiver is not None:
            cg = self.caregiver
            ev = cg.step(dt, self.pos, self.t - self.last_vocal_t < 2.0 and cried, self.energy,
                         not self.asleep, self.objs, self.rng)
            for e in ev:
                if e["type"] == "caregiver_feeds":
                    self._spawn_fruit_at(np.array(e["pos"]))
                self.events.append(e)
            if cried:
                cg.mirror(vocal_tok, self.rng)
            if cg.holding is not None:
                o = self.objs[cg.holding]
                f = np.array([np.cos(cg.heading), np.sin(cg.heading)])
                o.pos = cg.pos + f * 0.45
                o.y_base = 0.7
            if cg.say_queue:
                tok = cg.say_queue.pop(0)
                self.sounds_now += audio.syllable_sound([tok], cg.pos.copy(), 2.0, "caregiver")
                self.events.append({"type": "caregiver_says", "token": tok})
            if cg.touching:
                care_touch = True
                self.events.append({"type": "caregiver_touch"})
            if float(np.hypot(*(cg.pos - self.pos))) > 0.1 and self.rng.random() < 0.1 \
                    and cg.mode not in ("idle",):
                self.sounds_now.append(audio.Sound(cg.pos.copy(), 0.6, audio.NOISE_SIGS["steps"],
                                                   "steps"))

        self._weather_and_ambient(dt)

        # --- physiology
        m = self.material(self.pos)
        burn = 0.5 if self.asleep else (1.0 + 0.5 * abs(fwd))
        self.energy -= self.phys.energy_decay * burn * dt
        self.hydration -= self.phys.hydration_decay * burn * dt
        if self.asleep:
            fall = self.phys.sleep_pressure_fall * (self.phys.bed_sleep_bonus if m == BED else 1.0)
            self.sleep_pressure -= fall * dt
        else:
            self.sleep_pressure += self.phys.sleep_pressure_rise * dt
        amb = self.ambient_temp()
        self.body_temp += (amb - self.body_temp) * self.phys.temp_rate * dt * (
            4.0 if m in (HOT, DEEP) else 1.0)
        if m == HOT:
            damage_in += 0.25 * dt
            if self.rng.random() < 0.3:
                self.events.append({"type": "hurt", "cause": "hot"})
        if self.body_temp > 0.85 or self.body_temp < 0.15:
            damage_in += 0.02 * dt
        if self.energy <= 0 or self.hydration <= 0:
            damage_in += 0.01 * dt
            self._starve_t += dt
        else:
            self._starve_t = 0.0
        self.damage += damage_in - self.phys.damage_heal * dt * self.damage
        self.energy, self.hydration = float(np.clip(self.energy, 0, 1)), float(np.clip(self.hydration, 0, 1))
        self.body_temp = float(np.clip(self.body_temp, 0, 1))
        self.damage = float(np.clip(self.damage, 0, 1))
        self.sleep_pressure = float(np.clip(self.sleep_pressure, 0, 1))
        if damage_in > 0.05:
            self.sounds_now.append(audio.Sound(self.pos.copy(), 0.2, audio.NOISE_SIGS["thump"], "hit"))

        self._regrow(dt)

        palm = [1.0 if self.held[i] is not None else self._palm_contact(i) for i in (0, 1)]
        self._touch = np.array([mouth_touch, palm[0], palm[1],
                                max(front_touch, 0.8 if care_touch else 0.0),
                                max(back_touch, 0.5 if care_touch else 0.0),
                                0.3 if m != DEEP else 0.0,
                                1.0 if care_touch else 0.0], np.float32)
        if self.asleep:
            self._touch[5] = 0.1
            self._touch[4] = max(self._touch[4], 0.3)
        self._check_death(dt)
        self.t += dt
        self.step_i += 1
        return self._observe()

    def _object_physics(self, dt: float) -> None:
        for o in self.objs:
            if o.hidden or o.held_by is not None or not o.movable:
                continue
            sp = float(np.hypot(*o.vel))
            if sp < 1e-3:
                o.vel[:] = 0
                continue
            v_in = o.vel.copy()
            p2, v_out, hit = _move(o.pos, o.vel, dt, max(o.radius, 0.05), self.layout.walls)
            if hit:  # bounce: reflect the removed component at half strength
                o.vel = v_out - 0.5 * (v_in - v_out)
                if sp > 1.5:
                    self.sounds_now.append(audio.Sound(o.pos.copy(), 2.5, audio.NOISE_SIGS["thump"],
                                                       "thump"))
                    self.events.append({"type": "thump", "oid": o.oid})
            o.pos = p2
            o.vel = o.vel * max(0.0, 1 - 1.5 * dt)
            if o.kind == "fruit":
                o.y_base = 0.0

    def _weather_and_ambient(self, dt: float) -> None:
        if self.cfg.weather:
            self.rain_t -= dt
            if self.rain_t <= 0:
                self.rain = (not self.rain) and self.rng.random() < 0.3
                self.rain_t = float(self.rng.uniform(60, 300))
            if self.rain:
                self.sounds_now.append(audio.Sound(None, 0.6, audio.NOISE_SIGS["rain"], "rain"))
                if self.rng.random() < 0.002:
                    self.sounds_now.append(audio.Sound(None, 4.0, audio.NOISE_SIGS["thunder"],
                                                       "thunder"))
                    self.events.append({"type": "thunder"})
        L = self.light()
        if L < 0.2:
            self.sounds_now.append(audio.Sound(None, 0.25, audio.NOISE_SIGS["crickets"], "crickets"))
        elif self.rng.random() < 0.05:
            self.sounds_now.append(audio.Sound(None, 0.3, audio.NOISE_SIGS["birds"], "birds"))

    def _regrow(self, dt: float) -> None:
        for b in range(len(self.layout.bushes)):
            self.bush_timer[b] += dt
            if self.bush_timer[b] >= self.cfg.fruit_regrow_s:
                self.bush_timer[b] = 0.0
                self._grow_fruit(b)

    def _check_death(self, dt: float) -> None:
        if not self.phys.mortal:
            return
        self._dying_t = self._dying_t + dt if self.damage >= self.phys.death_damage else 0.0
        cause = None
        if self._dying_t >= self.phys.death_hold_s:
            cause = "injury"
        elif self._starve_t >= self.phys.starve_s:
            cause = "starvation" if self.energy <= 0 else "dehydration"
        if cause is None:
            return
        self.alive = False
        self.terminal = True
        self.asleep = False
        for i, hid in enumerate(self.held):
            if hid is not None:
                self.objs[hid].held_by = None
                self.objs[hid].y_base = 0.0
                self.held[i] = None
        self.vel = np.zeros(2)
        self.events.append({"type": "died", "cause": cause, "life": self.lives,
                            "world_t": self.t, "pos": self.pos.tolist()})

    def _regenerate(self) -> None:
        """Rebuild the layout at the current level, keeping time, weather and the body.

        The house, bed and stove are fixed across levels; food, hazards and toys move.
        Objects the body holds are dropped. The body stays where it is unless that
        spot is now inside a wall, in which case it goes to the start position.
        """
        c = self.cfg
        self.layout = generate(self.seed, c.size_m, c.n_bushes, c.n_objects, c.level)
        self.objs = self.layout.objects
        self.held = [None, None]
        self.grip = np.zeros(2)
        self.bush_timer = [0.0] * len(self.layout.bushes)
        for b in range(len(self.layout.bushes)):
            for _ in range(2):
                self._grow_fruit(b)
        if _wall_push(self.pos.copy(), BODY_R, self.layout.walls)[1]:
            self.pos = self.layout.agent_start.astype(float).copy()
        if self.caregiver is not None:
            cg = self.caregiver
            cg.mode, cg.target, cg.target_obj, cg.holding = "idle", None, None, None
        self.pending_events.append({"type": "world_changed", "level": c.level})

    def respawn(self) -> None:
        """A new body is born at the start position. The world (time, objects) carries on."""
        self.alive = True
        self.lives += 1
        self.pos = self.layout.agent_start.astype(float).copy()
        self.heading = self.layout.agent_heading
        self.pitch, self.reach = 0.0, 0.0
        self.vel, self.prev_vel, self.grip = np.zeros(2), np.zeros(2), np.zeros(2)
        self.energy, self.hydration, self.body_temp = 0.75, 0.8, 0.5
        self.damage, self.sleep_pressure = 0.0, 0.2
        self._dying_t = self._starve_t = 0.0
        self.taste[:] = 0
        self.pending_events.append({"type": "born", "life": self.lives})

    def _palm_contact(self, i: int) -> float:
        hp = self.hand_pos(i)
        for o in self.objs:
            if o.graspable and o.held_by is None and not o.hidden and \
                    np.hypot(*(o.pos - hp)) < 0.3 + o.radius:
                return 0.5
        return 0.0

    def _consume(self, o: Obj) -> None:
        if o.held_by in ("hand_l", "hand_r"):
            i = 0 if o.held_by == "hand_l" else 1
            self.held[i] = None
        o.hidden = True
        o.held_by = None
        if o.taste == "sweet":
            self.energy = min(1.0, self.energy + self.phys.fruit_energy)
            self.hydration = min(1.0, self.hydration + 0.03)
            self.taste[0] = 1.0
            self.events.append({"type": "ate", "kind": o.kind, "oid": o.oid})
        else:
            self.taste[1] = 1.0
            self.damage = min(1.0, self.damage + 0.1)
            self.events.append({"type": "ate_bitter", "kind": o.kind, "oid": o.oid})

    # ------------------------------------------------------------------ observation
    def _smell(self, p: np.ndarray) -> float:
        s = 0.0
        for o in self.objs:
            if o.edible and o.taste == "sweet" and not o.hidden and o.held_by != "caregiver":
                s += float(np.exp(-np.hypot(*(o.pos - p)) / 3.0))
        return s

    def _observe(self) -> dict[str, Any]:
        extra = self.caregiver.body_parts() if self.caregiver is not None else []
        if self.asleep or not self.alive:
            vision = np.zeros((self.cfg.image_size, self.cfg.image_size, 3), np.uint8)
            depth = np.ones((self.cfg.image_size, self.cfg.image_size), np.float16)
        else:
            vision, depth = self.renderer.render(self.layout, self.objs, self.pos, self.heading,
                                                 self.pitch, self.light(), self.sky_rgb(), extra)
        spec, adir = audio.mix(self.sounds_now, self.pos, self.heading, self.rng)
        f = self.forward()
        lat = np.array([-f[1], f[0]])
        s0 = self._smell(self.pos)
        gf = self._smell(self.pos + f * 0.5) - self._smell(self.pos - f * 0.5)
        gl = self._smell(self.pos + lat * 0.5) - self._smell(self.pos - lat * 0.5)
        chem = np.array([np.tanh(s0), np.tanh(4 * gf), np.tanh(4 * gl), *self.taste], np.float32)
        acc = (self.vel - self.prev_vel) / self.cfg.dt
        vf = float(np.dot(self.vel, f))
        vl = float(np.dot(self.vel, lat))
        proprio = np.array([
            self.pitch / PITCH_MAX, self.grip[0] * 2 - 1, self.grip[1] * 2 - 1, self.reach * 2 - 1,
            vf / MAX_SPEED, vl / MAX_SPEED, self.yaw_rate / TURN_RATE,
            np.tanh(float(np.dot(acc, f)) / 5), np.tanh(float(np.dot(acc, lat)) / 5),
            0.0, 1.0 if self.held[0] is not None else -1.0, 1.0 if self.held[1] is not None else -1.0,
        ], np.float32)
        intero = np.array([self.energy, self.hydration, self.body_temp, self.damage,
                           self.sleep_pressure, 1.0 if self.asleep else 0.0], np.float32)
        skin_light = 0.0 if self.indoors(self.pos) else self.light()
        obs: dict[str, Any] = {
            "vision": vision,
            "audio_spec": spec,
            "audio_dir": adir,
            "touch": self._touch.copy(),
            "proprio": np.clip(proprio, -1, 1),
            "chem": chem,
            "intero": intero,
            "time": np.array([self.t, skin_light], np.float32),
            "events": list(self.events),
            "terminal": self.terminal,
            "debug": self.debug_state(),
        }
        if self.cfg.depth:
            obs["depth"] = depth
        return obs

    def debug_state(self) -> dict[str, Any]:
        """Ground truth for evaluation and dashboards. Never fed to the brain."""
        cg = self.caregiver
        return {
            "pos": self.pos.tolist(), "heading": self.heading, "t": self.t,
            "day_phase": self.day_phase(), "light": self.light(), "rain": self.rain,
            "asleep": self.asleep, "material": self.material(self.pos),
            "alive": self.alive, "lives": self.lives,
            "indoors": self.indoors(self.pos),
            "caregiver": None if cg is None else {"pos": cg.pos.tolist(), "mode": cg.mode,
                                                  "human": cg.human},
            "held": list(self.held),
        }

    # ------------------------------------------------------------------ commands
    def command(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        """Out-of-band control: caregiver takeover, curriculum level, eval setups."""
        args = args or {}
        if name == "state":  # read-only: no RNG, no state change (the observatory relies on this)
            out = self.debug_state() | {"objects": [
                {"oid": o.oid, "kind": o.kind, "pos": o.pos.tolist(), "hidden": o.hidden,
                 "held_by": o.held_by, "radius": o.radius, "height": o.height, "y_base": o.y_base,
                 "color": list(o.color), "bush": o.bush} for o in self.objs],
                "energy": self.energy, "hydration": self.hydration, "damage": self.damage,
                "sleep_pressure": self.sleep_pressure, "body_temp": self.body_temp}
            if args.get("layout"):
                L = self.layout
                out["layout"] = {"size": L.size, "cell": CELL, "ground": L.ground.astype(int).tolist(),
                                 "walls": [{"a": w.a.tolist(), "b": w.b.tolist(), "height": w.height,
                                            "color": list(w.color)} for w in L.walls],
                                 "bushes": [b.tolist() for b in L.bushes], "house": list(L.house),
                                 "caregiver_home": L.caregiver_home.tolist(), "level": self.cfg.level,
                                 "day_length_s": self.cfg.day_length_s}
            return out
        if name == "set_level":
            self.cfg = self.cfg.model_copy(update={"level": int(args["level"])})
            if args.get("regenerate"):
                self._regenerate()
            return {"level": self.cfg.level}
        if name == "scaffold":  # curriculum: how much the caregiver helps
            if self.caregiver is None:
                return {"error": "no caregiver"}
            for k in ("feeds", "demonstrates"):
                if k in args:
                    setattr(self.caregiver, k, bool(args[k]))
            return {"feeds": self.caregiver.feeds, "demonstrates": self.caregiver.demonstrates}
        if name == "teleport":
            if "pos" in args:
                self.pos = np.array(args["pos"], float)
            if "heading" in args:
                self.heading = float(args["heading"])
            if "pitch" in args:
                self.pitch = float(args["pitch"])
            return {}
        if name == "spawn":
            kind = args.get("kind", "ball")
            o = Obj(len(self.objs), kind, np.array(args["pos"], float), float(args.get("radius", 0.15)),
                    float(args.get("height", 0.3)), tuple(args.get("color", (220, 40, 40))),
                    movable=True, graspable=kind != "box", edible=kind == "fruit",
                    taste="sweet" if kind == "fruit" else "bland", name=args.get("name", ""))
            if "vel" in args:
                o.vel = np.array(args["vel"], float)
            self.objs.append(o)
            return {"oid": o.oid}
        if name == "hide_object":
            self.objs[int(args["oid"])].hidden = bool(args.get("hidden", True))
            return {}
        if name == "move_object":
            o = self.objs[int(args["oid"])]
            o.pos = np.array(args["pos"], float)
            if "vel" in args:
                o.vel = np.array(args["vel"], float)
            return {}
        if name == "set_physiology":
            for k, v in args.items():
                if k in ("energy", "hydration", "body_temp", "damage", "sleep_pressure"):
                    setattr(self, k, float(v))
            return {}
        if name == "respawn":
            self.respawn()
            return {"life": self.lives}
        if name == "kill":  # for tests and evaluation scripts only
            self.damage, self._dying_t = 1.0, self.phys.death_hold_s
            self._check_death(0.0)
            return {"alive": self.alive}
        if name == "set_time":
            self.t = float(args["t"])
            return {}
        if name == "push":  # agency tests: an external shove (world-frame velocity change, m/s; optional spin)
            self.vel = self.vel + np.asarray(args.get("dv", (0.0, 0.0)), float)
            if "dheading" in args:
                self.heading = float((self.heading + float(args["dheading"]) + np.pi) % (2 * np.pi) - np.pi)
            return {"vel": self.vel.tolist()}
        if name == "caregiver":
            return self._caregiver_command(args)
        raise ValueError(f"unknown command {name!r}")

    def _caregiver_command(self, args: dict[str, Any]) -> dict[str, Any]:
        cg = self.caregiver
        if cg is None:
            return {"error": "no caregiver"}
        act = args.get("action")
        if act == "take_over":
            cg.human, cg.mode = True, "human"
        elif act == "release":
            cg.human, cg.mode, cg.target = False, "idle", None
        elif act == "goto":
            cg.target = np.array(args["pos"], float)
        elif act == "come":
            cg.target = self.pos + (cg.pos - self.pos) / max(np.hypot(*(cg.pos - self.pos)), 1e-6) * 0.8
        elif act == "say":
            toks = args.get("tokens") or []
            if isinstance(toks, str):
                from .caregiver import word_tokens
                toks = word_tokens(toks)
            cg.say([int(t) for t in toks])
        elif act == "feed":
            d = cg.pos - self.pos
            self._spawn_fruit_at(self.pos + d / max(np.hypot(*d), 1e-6) * 0.3)
            self.pending_events.append({"type": "caregiver_feeds", "by": "human"})
        elif act == "comfort":
            cg.mode, cg.timer = "comfort", 0.0
        elif act == "give":
            o = self.objs[int(args["oid"])]
            o.held_by, o.hidden = None, False
            o.pos = self.mouth_pos() + self.forward() * 0.1
        else:
            return {"error": f"unknown caregiver action {act!r}"}
        return {"ok": True}

    def clone(self) -> World:
        return copy.deepcopy(self)


def make_world(cfg: Any | None = None, physiology: Any | None = None) -> World:
    """The world for the configured body (world.body.name): Stage A or the infant (Stage B/C)."""
    if cfg is not None and cfg.body.name == "infant":
        from .infant import InfantWorld

        return InfantWorld(cfg, physiology)
    return World(cfg, physiology)


def floor_material_name(m: int) -> str:
    return ["grass", "floor", "shallow", "deep", "hot", "bed", "sand", "path"][m]


__all__ = ["World", "make_world", "floor_material_name", "FLOOR"]
